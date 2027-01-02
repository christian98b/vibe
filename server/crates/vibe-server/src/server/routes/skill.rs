use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use axum::extract::State;
use axum::response::IntoResponse;

use crate::server::AppState;

const TEMPLATE: &str = r#"# vibe-server Local Transcription API

You are using vibe-server, a local transcription HTTP API on ggml.

Base URL: {{base_url}}
OpenAPI schema: {{base_url}}/openapi.json
Swagger docs: {{base_url}}/docs

Before calling the API, fetch the OpenAPI schema from /openapi.json and use it as the source of truth for routes, request fields, response shapes, errors, and supported options.

Every route except /health, /ready and the Swagger docs (/docs, /openapi.json) requires the header `Authorization: Bearer <token>`; without it the answer is 401 with an empty body. The docs stay open so they can be read in a plain browser. The token is printed in the server's ready line on stdout as `auth_token`, or was set by whoever started the server through the VIBE_SERVER_AUTH_TOKEN environment variable.

Recommended flow:

1. Call GET /health.
2. Call GET /ready.
3. If the server is not ready, load a model with the model loading endpoint described in /openapi.json. Naming a model path reads a file on this machine, so like the `path` field below it works only when the server was started with VIBE_SERVER_ALLOW_LOCAL_PATH=1 and the request comes from a loopback host.
4. Transcribe audio with the transcription endpoint described in /openapi.json.
5. Prefer the OpenAPI schema over this document whenever details differ.

Audio is sent to POST /v1/audio/transcriptions as the multipart `file` part. A client on the server's own machine can send the multipart text field `path` instead, holding the absolute path of the file, which the server then reads in place; this works only when the server was started with VIBE_SERVER_ALLOW_LOCAL_PATH=1 and is refused with invalid_request otherwise.

Errors are JSON, `{"error": {"code", "message"}}`. Codes worth acting on: `no_model` (load a model first), `busy` (another transcription held the model for 15 s; try again later), `gpu_error` and `gpu_out_of_memory` (load the model again with `"no_gpu": true` and retry), `out_of_memory` (pick a smaller model, or split a long file), `disk_full` (free space in the temporary folder named in the message), `invalid_audio` (the file could not be decoded).

Example:

~~~sh
curl {{base_url}}/health
curl {{base_url}}/openapi.json
~~~

If the API returns no_model, ask the user for a local whisper.cpp ggml model path and load it before transcribing.
"#;

#[utoipa::path(
    get,
    path = "/skill",
    responses((status = 200, description = "Agent instructions", content_type = "text/markdown"))
)]
pub(in crate::server) async fn skill(State(state): State<AppState>) -> impl IntoResponse {
    // The base URL is the address the server bound, never the request's Host header: a
    // page that reached the server through a rebound hostname must not get that hostname
    // reflected back as the API's address. Bound to all interfaces, name the loopback of
    // the same family, which is where a local client reaches the server.
    let bound = state.local_addr;
    let ip = if bound.ip().is_unspecified() {
        if bound.is_ipv4() {
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        } else {
            IpAddr::V6(Ipv6Addr::LOCALHOST)
        }
    } else {
        bound.ip()
    };
    let base_url = SocketAddr::new(ip, bound.port()).to_string();
    (
        [("content-type", "text/markdown; charset=utf-8")],
        TEMPLATE.replace("{{base_url}}", &format!("http://{base_url}")),
    )
}
