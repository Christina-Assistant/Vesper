//! Request-level access control: API token and `Host` allow-list.
//!
//! Before this, every `/v1/*` route was unauthenticated. That is risky even on
//! 127.0.0.1: `/v1/tools/call` can write files (with `VESPER_WORKSPACE`) and the agent
//! tools spend Anthropic credits, and any web page the user visits can reach a loopback
//! server through DNS rebinding. Now:
//! * `VESPER_API_TOKEN` (optional) protects every `/v1/*` route with
//!   `Authorization: Bearer <token>` or `x-api-key: <token>`. The Responses proxy and
//!   knowledge ingestion keep their own tokens (`VESPER_CODEX_TOKEN`,
//!   `VESPER_INGEST_TOKEN`).
//! * When listening on loopback, requests whose `Host` is not a loopback name are refused
//!   (blocks DNS rebinding). `VESPER_ALLOWED_HOSTS` adds names; `*` disables the check.
//! * `main` refuses to listen on a non-loopback address without `VESPER_API_TOKEN`
//!   unless `VESPER_ALLOW_UNAUTHENTICATED=1`.

use std::{net::SocketAddr, sync::Arc};

use axum::{
    extract::{Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use sha2::{Digest, Sha256};

use crate::protocol::{anthropic_error, api_error};

/// Routes under `/v1/` that authenticate themselves.
const SELF_AUTHENTICATED_ROUTES: &[&str] = &["/v1/responses", "/v1/knowledge/ingest"];

#[derive(Debug, Default, Clone)]
pub struct AccessPolicy {
    pub api_token: Option<String>,
    /// Accepted `Host` names (lowercase, without port). `None` disables the check.
    pub allowed_hosts: Option<Vec<String>>,
}

impl AccessPolicy {
    pub fn from_env(bind: SocketAddr) -> Self {
        Self {
            api_token: std::env::var("VESPER_API_TOKEN")
                .ok()
                .map(|token| token.trim().to_owned())
                .filter(|token| !token.is_empty()),
            allowed_hosts: allowed_hosts(std::env::var("VESPER_ALLOWED_HOSTS").ok().as_deref(), bind),
        }
    }
}

/// Default allow-list: loopback names plus the bound IP, but only when bound to loopback
/// (a server on 0.0.0.0 is reached under arbitrary names). Configured names are added
/// to the defaults; `*` disables the check.
pub fn allowed_hosts(configured: Option<&str>, bind: SocketAddr) -> Option<Vec<String>> {
    let mut hosts: Vec<String> = ["localhost", "127.0.0.1", "::1"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    if !bind.ip().is_unspecified() {
        hosts.push(bind.ip().to_string());
    }
    match configured.map(str::trim).filter(|value| !value.is_empty()) {
        Some("*") => None,
        Some(list) => {
            hosts.extend(
                list.split(',')
                    .map(normalize_host)
                    .filter(|host| !host.is_empty()),
            );
            Some(hosts)
        }
        None if bind.ip().is_loopback() => Some(hosts),
        None => None,
    }
}

/// `"Example.COM:8000"` → `"example.com"`, `"[::1]:8000"` → `"::1"`.
pub fn normalize_host(raw: &str) -> String {
    let raw = raw.trim();
    let host = if let Some(rest) = raw.strip_prefix('[') {
        rest.split(']').next().unwrap_or(rest)
    } else if raw.matches(':').count() == 1 {
        raw.split(':').next().unwrap_or(raw)
    } else {
        raw
    };
    host.trim_end_matches('.').to_ascii_lowercase()
}

/// Token from `Authorization: Bearer <token>` or `x-api-key: <token>`.
pub fn presented_token(headers: &HeaderMap) -> Option<&str> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            let (scheme, token) = value.trim().split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
        });
    bearer
        .or_else(|| {
            headers
                .get("x-api-key")
                .and_then(|value| value.to_str().ok())
                .map(str::trim)
        })
        .filter(|token| !token.is_empty())
}

/// Constant-time comparison (hashing first also hides the token length).
pub fn tokens_match(presented: &str, expected: &str) -> bool {
    let presented = Sha256::digest(presented.as_bytes());
    let expected = Sha256::digest(expected.as_bytes());
    presented
        .iter()
        .zip(expected.iter())
        .fold(0u8, |difference, (a, b)| difference | (a ^ b))
        == 0
}

fn requires_api_token(path: &str) -> bool {
    path.starts_with("/v1/") && !SELF_AUTHENTICATED_ROUTES.contains(&path)
}

fn error_for(path: &str, status: StatusCode, message: &str) -> Response {
    if path == "/v1/messages" {
        anthropic_error(status, message)
    } else {
        api_error(status, message).into_response()
    }
}

pub async fn access_guard(
    State(policy): State<Arc<AccessPolicy>>,
    request: Request,
    next: Next,
) -> Response {
    let path = request.uri().path().to_owned();

    if let Some(allowed) = &policy.allowed_hosts {
        let host = request
            .headers()
            .get(header::HOST)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
            .or_else(|| request.uri().authority().map(|authority| authority.to_string()));
        // Requests without any host (HTTP/1.0 tools) carry no rebinding risk.
        if let Some(host) = host {
            let host = normalize_host(&host);
            if !allowed.iter().any(|allowed| *allowed == host) {
                return error_for(
                    &path,
                    StatusCode::FORBIDDEN,
                    &format!("host '{host}' is not allowed; add it to VESPER_ALLOWED_HOSTS"),
                );
            }
        }
    }

    if let Some(expected) = &policy.api_token {
        if requires_api_token(&path) {
            let authorized = presented_token(request.headers())
                .is_some_and(|presented| tokens_match(presented, expected));
            if !authorized {
                let mut response = error_for(
                    &path,
                    StatusCode::UNAUTHORIZED,
                    "invalid or missing API token (VESPER_API_TOKEN)",
                );
                response
                    .headers_mut()
                    .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
                return response;
            }
        }
    }

    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{middleware, routing::get, Router};

    #[test]
    fn hosts_are_normalized() {
        assert_eq!(normalize_host("LocalHost:8000"), "localhost");
        assert_eq!(normalize_host("[::1]:8000"), "::1");
        assert_eq!(normalize_host("[::1]"), "::1");
        assert_eq!(normalize_host("example.com."), "example.com");
        assert_eq!(normalize_host("127.0.0.1"), "127.0.0.1");
    }

    #[test]
    fn allowed_hosts_defaults() {
        let loopback: SocketAddr = "127.0.0.1:8000".parse().unwrap();
        let public: SocketAddr = "0.0.0.0:8000".parse().unwrap();
        let hosts = allowed_hosts(None, loopback).unwrap();
        assert!(hosts.contains(&"localhost".to_owned()));
        assert!(allowed_hosts(None, public).is_none());
        assert!(allowed_hosts(Some("*"), loopback).is_none());
        let hosts = allowed_hosts(Some("Vesper.LAN, box:9000"), public).unwrap();
        assert!(hosts.contains(&"vesper.lan".to_owned()));
        assert!(hosts.contains(&"box".to_owned()));
        assert!(hosts.contains(&"localhost".to_owned()));
    }

    #[test]
    fn tokens_are_read_from_bearer_or_api_key() {
        let mut headers = HeaderMap::new();
        assert_eq!(presented_token(&headers), None);
        headers.insert(header::AUTHORIZATION, HeaderValue::from_static("bearer abc"));
        assert_eq!(presented_token(&headers), Some("abc"));
        let mut headers = HeaderMap::new();
        headers.insert("x-api-key", HeaderValue::from_static("xyz"));
        assert_eq!(presented_token(&headers), Some("xyz"));
        assert!(tokens_match("xyz", "xyz"));
        assert!(!tokens_match("xyz", "xy"));
    }

    #[test]
    fn self_authenticated_routes_skip_the_api_token() {
        assert!(requires_api_token("/v1/chat/completions"));
        assert!(requires_api_token("/v1/tools/call"));
        assert!(!requires_api_token("/v1/responses"));
        assert!(!requires_api_token("/v1/knowledge/ingest"));
        assert!(!requires_api_token("/health"));
        assert!(!requires_api_token("/"));
    }

    #[tokio::test]
    async fn access_guard_checks_token_and_host() {
        let policy = Arc::new(AccessPolicy {
            api_token: Some("secret".to_owned()),
            allowed_hosts: allowed_hosts(None, "127.0.0.1:0".parse().unwrap()),
        });
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/tools", get(|| async { "tools" }))
            .route("/v1/messages", get(|| async { "messages" }))
            .layer(middleware::from_fn_with_state(policy, access_guard));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = reqwest::Client::new();
        let url = |path: &str| format!("http://{address}{path}");

        let response = client.get(url("/health")).send().await.unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);

        let response = client.get(url("/v1/tools")).send().await.unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::UNAUTHORIZED);

        let response = client
            .get(url("/v1/tools"))
            .bearer_auth("secret")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);

        let response = client
            .get(url("/v1/messages"))
            .header("x-api-key", "wrong")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::UNAUTHORIZED);
        let body: serde_json::Value = response.json().await.unwrap();
        assert_eq!(body["error"]["type"], "authentication_error");

        // DNS rebinding: a foreign Host header is refused even with a valid token.
        let response = client
            .get(url("/v1/tools"))
            .header(reqwest::header::HOST, "attacker.example")
            .bearer_auth("secret")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::FORBIDDEN);

        server.abort();
    }
}
