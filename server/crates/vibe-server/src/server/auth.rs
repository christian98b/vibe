//! Authentication for the HTTP API. Every route but `/health` and `/ready` requires
//! `Authorization: Bearer <token>`. The token comes from `VIBE_SERVER_AUTH_TOKEN`, or is
//! generated per run and printed in the ready line as `auth_token`, so the process that
//! started the server (the desktop app, or a person running `vibe-server serve`) can
//! present it.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use subtle::ConstantTimeEq;

/// The env var a parent sets to choose the token itself.
pub(super) const AUTH_TOKEN_ENV: &str = "VIBE_SERVER_AUTH_TOKEN";

/// The token protected routes require: from [`AUTH_TOKEN_ENV`] when set and non-empty,
/// otherwise freshly generated. Either way it goes into the ready line as `auth_token`.
pub(super) fn token_from_env_or_generate() -> anyhow::Result<String> {
    resolve_token(std::env::var(AUTH_TOKEN_ENV).ok())
}

fn resolve_token(env: Option<String>) -> anyhow::Result<String> {
    match env {
        Some(token) if !token.is_empty() => Ok(token),
        _ => generate_token(),
    }
}

/// 32 bytes from the OS CSPRNG as 64 lowercase hex chars: 256 bits, and plain ASCII
/// that survives a header value and a JSON line unchanged.
fn generate_token() -> anyhow::Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|err| anyhow::anyhow!("could not generate an auth token: {err}"))?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut token = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        token.push(HEX[(byte >> 4) as usize] as char);
        token.push(HEX[(byte & 0x0f) as usize] as char);
    }
    Ok(token)
}

/// Require `Authorization: Bearer <token>`, answering 401 with an empty body when the
/// credential is missing or wrong. The comparison is constant-time: the token must not
/// be recoverable byte by byte from response timing.
pub(super) async fn require_auth(State(token): State<Arc<str>>, request: Request, next: Next) -> Response {
    let presented = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    let authorized =
        presented.is_some_and(|credential| bool::from(credential.as_bytes().ct_eq(token.as_bytes())));
    if authorized {
        next.run(request).await
    } else {
        StatusCode::UNAUTHORIZED.into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;
    use axum::Router;
    use utoipa::OpenApi;
    use utoipa_swagger_ui::SwaggerUi;

    /// The shape `serve` builds: open routes (health, the Swagger docs) next to a
    /// protected group carrying the auth layer.
    async fn test_server(token: &str) -> String {
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .merge(SwaggerUi::new("/docs").url("/openapi.json", super::super::ApiDoc::openapi()))
            .merge(
                Router::new()
                    .route("/v1/models", get(|| async { "models" }))
                    .layer(axum::middleware::from_fn_with_state(Arc::from(token), require_auth)),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn a_protected_route_refuses_a_missing_or_wrong_token_with_an_empty_401() {
        let base = test_server("test-token").await;
        let client = reqwest::Client::new();
        for authorization in [None, Some("Bearer wrong"), Some("test-token"), Some("Bearer ")] {
            let mut request = client.get(format!("{base}/v1/models"));
            if let Some(value) = authorization {
                request = request.header("authorization", value);
            }
            let response = request.send().await.unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{authorization:?}");
            assert!(response.bytes().await.unwrap().is_empty(), "the 401 body must be empty");
        }
    }

    #[tokio::test]
    async fn the_right_token_reaches_the_route_and_open_routes_stay_open() {
        let base = test_server("test-token").await;
        let client = reqwest::Client::new();
        let response = client
            .get(format!("{base}/v1/models"))
            .header("authorization", "Bearer test-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.text().await.unwrap(), "models");
        // No token needed for the route that must stay open.
        let health = client.get(format!("{base}/health")).send().await.unwrap();
        assert_eq!(health.status(), StatusCode::OK);
    }

    /// The desktop opens the Swagger docs in the system browser, which cannot carry an
    /// Authorization header: /docs and /openapi.json must answer without a token, while
    /// the API itself stays gated.
    #[tokio::test]
    async fn the_docs_stay_open_while_the_api_stays_gated() {
        let base = test_server("test-token").await;
        let client = reqwest::Client::new();
        // reqwest follows the /docs -> /docs/ redirect on its own.
        let docs = client.get(format!("{base}/docs")).send().await.unwrap();
        assert!(docs.status().is_success(), "GET /docs without a token: {}", docs.status());
        let spec = client.get(format!("{base}/openapi.json")).send().await.unwrap();
        assert_eq!(spec.status(), StatusCode::OK, "GET /openapi.json without a token");
        assert!(spec.text().await.unwrap().contains("\"openapi\""));

        let gated = client.get(format!("{base}/v1/models")).send().await.unwrap();
        assert_eq!(gated.status(), StatusCode::UNAUTHORIZED, "a gated route without a token");
        let gated = client
            .get(format!("{base}/v1/models"))
            .header("authorization", "Bearer test-token")
            .send()
            .await
            .unwrap();
        assert_eq!(gated.status(), StatusCode::OK, "a gated route with a valid token");
    }

    #[test]
    fn a_generated_token_is_64_lowercase_hex_chars_and_differs_per_run() {
        let first = generate_token().unwrap();
        let second = generate_token().unwrap();
        assert_eq!(first.len(), 64);
        assert!(first.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
        assert_ne!(first, second);
    }

    #[test]
    fn the_env_token_wins_and_an_empty_or_missing_one_is_generated() {
        assert_eq!(resolve_token(Some("chosen".to_string())).unwrap(), "chosen");
        for env in [None, Some(String::new())] {
            assert_eq!(resolve_token(env).unwrap().len(), 64, "an empty or missing env value is replaced");
        }
    }
}
