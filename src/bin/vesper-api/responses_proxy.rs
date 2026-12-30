//! `/v1/responses`: authenticated pass-through to the OpenAI Responses API
//! (`VESPER_BACKEND=openai`, used by Codex).

use axum::{
    body::Body,
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::Response,
    Json,
};
use serde_json::Value;

use crate::auth::{presented_token, tokens_match};
use crate::protocol::openai_error;
use crate::AppState;

/// Client headers forwarded upstream.
const FORWARDED_HEADERS: &[&str] = &[
    "openai-organization",
    "openai-project",
    "openai-beta",
    "idempotency-key",
];

#[derive(Clone)]
pub struct ResponsesProxy {
    pub client: reqwest::Client,
    pub api_key: String,
    pub codex_token: String,
    pub base_url: String,
}

pub async fn responses_api(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    let Some(proxy) = state.responses_proxy else {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Responses API requires VESPER_BACKEND=openai",
        );
    };

    // Constant-time comparison (was `==`).
    let authorized = presented_token(&headers)
        .is_some_and(|presented| tokens_match(presented, &proxy.codex_token));
    if !authorized {
        return openai_error(StatusCode::UNAUTHORIZED, "invalid or missing bearer token");
    }

    let mut upstream_request = proxy
        .client
        .post(format!("{}/responses", proxy.base_url))
        .bearer_auth(&proxy.api_key)
        .json(&request);
    for name in FORWARDED_HEADERS {
        if let Some(value) = headers.get(*name) {
            upstream_request = upstream_request.header(*name, value);
        }
    }

    let upstream = match upstream_request.send().await {
        Ok(response) => response,
        Err(error) => {
            eprintln!("OpenAI Responses request failed: {error}");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                "upstream Responses API request failed",
            );
        }
    };
    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
    let request_id = upstream.headers().get("x-request-id").cloned();
    let mut response = Response::new(Body::from_stream(upstream.bytes_stream()));
    *response.status_mut() = status;
    if let Some(value) = content_type {
        response.headers_mut().insert(header::CONTENT_TYPE, value);
    }
    if let Some(value) = request_id {
        response.headers_mut().insert("x-request-id", value);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::test_state;
    use axum::{
        body::to_bytes,
        http::HeaderValue,
        response::IntoResponse,
        routing::post,
        Router,
    };
    use serde_json::json;

    async fn mock_responses(headers: HeaderMap, Json(request): Json<Value>) -> Response {
        let valid_auth = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            == Some("Bearer upstream-secret");
        if !valid_auth
            || request["model"] != "example-model"
            || request["tools"][0]["name"] != "run_command"
        {
            return StatusCode::BAD_REQUEST.into_response();
        }

        (
            [(header::CONTENT_TYPE, "text/event-stream")],
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"function_call\",\"name\":\"run_command\"}}\n\nevent: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"delta\":\"{}\"}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\"}\n\n",
        )
            .into_response()
    }

    #[tokio::test]
    async fn responses_proxy_forwards_stream_and_uses_upstream_key() {
        let app = Router::new().route("/responses", post(mock_responses));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer codex-secret"),
        );
        let response = responses_api(
            State(test_state(format!("http://{address}"))),
            headers,
            Json(json!({
                "model": "example-model",
                "stream": true,
                "tools": [{"type": "function", "name": "run_command"}]
            })),
        )
        .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        let body = std::str::from_utf8(&body).unwrap();
        assert!(body.contains("response.completed"));
        assert!(body.contains("function_call_arguments.delta"));
        server.abort();
    }

    #[tokio::test]
    async fn responses_proxy_rejects_invalid_codex_token() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer incorrect"),
        );
        let response = responses_api(
            State(test_state("http://127.0.0.1:1".to_owned())),
            headers,
            Json(json!({"model": "example-model"})),
        )
        .await;

        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }
}
