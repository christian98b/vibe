use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;

use super::transcriptions::{limits, ALLOW_LOCAL_PATH_ENV};
use crate::server::{
    error, AppState, ModelInfo, ModelListResponse, ModelLoadRequest, ModelMetadataRequest, ModelMetadataResponse,
    ModelStatusResponse,
};

/// A model route names a file on this machine, so it takes the same gate as the
/// transcription `path` field: the server must have opted in with
/// `VIBE_SERVER_ALLOW_LOCAL_PATH=1`, and the request must come from a loopback host — a
/// web page that reached the server through a rebound hostname carries that hostname and
/// must not probe local files.
fn local_path_allowed(headers: &axum::http::HeaderMap) -> bool {
    limits().for_host(headers).local_path
}

fn path_not_allowed() -> Response {
    error(
        StatusCode::BAD_REQUEST,
        "invalid_request",
        &format!(
            "model paths are read from this machine; only a loopback client of a server started with {ALLOW_LOCAL_PATH_ENV}=1 may name one"
        ),
    )
}

#[utoipa::path(
    post,
    path = "/v1/models/metadata",
    request_body = ModelMetadataRequest,
    responses(
        (status = 200, description = "Model metadata", body = ModelMetadataResponse),
        (status = 400, description = "Unsupported or invalid model", body = crate::server::ErrorResponse)
    )
)]
pub(in crate::server) async fn model_metadata(
    headers: axum::http::HeaderMap,
    Json(request): Json<ModelMetadataRequest>,
) -> Response {
    if request.path.trim().is_empty() {
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "request body must contain a model path",
        );
    }
    if !local_path_allowed(&headers) {
        return path_not_allowed();
    }
    let path = request.path.clone();
    match tokio::task::spawn_blocking(move || {
        // Probing a whisper model with the GGUF readers only makes ggml log a
        // magic mismatch, so files that are not GGUF go straight to whisper.
        if !crate::engine::is_gguf(&path) {
            return whisper_rs::validate_model_file(&path)
                .map(|()| crate::engine::whisper_capabilities())
                .map_err(|err| {
                    tracing::error!(model = path, "model metadata check failed: {err}");
                    err.to_string()
                });
        }

        crate::engine::probe_gguf(&path)
            .map(|(_, capabilities)| capabilities)
            .map_err(|err| {
                tracing::error!(model = path, "model metadata check failed: {err:#}");
                format!("{err:#}")
            })
    })
    .await
    {
        Ok(Ok(capabilities)) => (
            StatusCode::OK,
            Json(ModelMetadataResponse {
                format: if capabilities.engine == "whisper" { "whisper" } else { "gguf" },
                capabilities,
            }),
        )
            .into_response(),
        Ok(Err(message)) => error(StatusCode::BAD_REQUEST, "unsupported_model", &message),
        Err(err) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &format!("metadata task failed: {err}"),
        ),
    }
}

#[utoipa::path(
    post,
    path = "/v1/models/load",
    request_body = ModelLoadRequest,
    responses(
        (status = 200, description = "Model loaded", body = ModelStatusResponse),
        (status = 400, description = "Invalid request", body = crate::server::ErrorResponse),
        (status = 500, description = "Load failed", body = crate::server::ErrorResponse)
    )
)]
pub(in crate::server) async fn load_model(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    Json(request): Json<ModelLoadRequest>,
) -> Response {
    if request.path.trim().is_empty() {
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "request body must contain {\"path\": \"...\"}",
        );
    }
    if !local_path_allowed(&headers) {
        return path_not_allowed();
    }

    let ModelLoadRequest { path, gpu_device, no_gpu } = request;
    let gpu_device = gpu_device.unwrap_or(-1);
    let mut model = state.unload_timeout.acquire(state.inner.clone()).await;
    // Loading maps and prepares the model, which blocks for seconds; run it off the
    // async executor so /health keeps answering, like model_metadata already does.
    let loaded = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
        model.load_model(&path, gpu_device, no_gpu)?;
        Ok(model.model_name.clone())
    })
    .await;
    match loaded {
        Ok(Ok(model_name)) => (
            StatusCode::OK,
            Json(ModelStatusResponse {
                status: "loaded",
                model: model_name,
            }),
        )
            .into_response(),
        Ok(Err(err)) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            // A backend can only fail a load that was headed for a GPU.
            crate::failure::failure_code(&err, no_gpu != Some(true)),
            &format!("failed to load model: {err:#}"),
        ),
        Err(err) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &format!("model load task failed: {err}"),
        ),
    }
}

#[utoipa::path(
    delete,
    path = "/v1/models",
    responses((status = 200, description = "Model unloaded", body = serde_json::Value))
)]
pub(in crate::server) async fn unload_model(State(state): State<AppState>) -> impl IntoResponse {
    state.inner.lock().await.unload_model();
    (StatusCode::OK, Json(serde_json::json!({ "status": "unloaded" })))
}

#[utoipa::path(
    get,
    path = "/v1/models",
    responses((status = 200, description = "OpenAI-style model list", body = ModelListResponse))
)]
pub(in crate::server) async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    let state = state.inner.lock().await;
    let data = if let Some(engine) = state.ctx.as_ref() {
        vec![ModelInfo {
            id: state.model_name.clone(),
            object: "model",
            created: now_unix(),
            owned_by: "local",
            capabilities: engine.capabilities(),
        }]
    } else {
        Vec::new()
    };
    (StatusCode::OK, Json(ModelListResponse { object: "list", data }))
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or_default()
}
