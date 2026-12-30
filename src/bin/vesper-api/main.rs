//! Vesper HTTP API: OpenAI Chat Completions, Anthropic Messages, an OpenAI Responses
//! proxy, the knowledge base, local tools, the agent loop and multi-agent orchestration.
//!
//! Previously all of this lived in one 2,800-line `src/bin/vesper-api.rs`; it is now split
//! by concern:
//! * [`protocol`] — shared message types, validation, error bodies and ids;
//! * [`tool_parse`] — `<tool_call>` parsing, including incremental parsing for streams;
//! * [`worker`] — supervisor for the Python model worker (queue, cancel, restart);
//! * [`streaming`] — SSE plumbing shared by both streaming protocols;
//! * [`openai`], [`anthropic`], [`responses_proxy`], [`knowledge_api`], [`agent`] — routes;
//! * [`auth`] — API token and `Host` allow-list middleware.

mod agent;
mod anthropic;
mod auth;
mod knowledge_api;
mod openai;
mod protocol;
mod responses_proxy;
mod streaming;
mod tool_parse;
mod worker;

use std::{
    env,
    path::{Path as FsPath, PathBuf},
    sync::Arc,
};

use anyhow::{bail, Context, Result};
use axum::{
    extract::State,
    middleware,
    response::Html,
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};

use vesper::knowledge::KnowledgeStore;
use vesper::tools::ToolRegistry;

use crate::auth::AccessPolicy;
use crate::responses_proxy::ResponsesProxy;
use crate::worker::{WorkerConfig, WorkerHandle};

#[derive(Clone)]
pub struct AppState {
    /// Local model worker (`VESPER_BACKEND=local`).
    pub worker: Option<WorkerHandle>,
    /// Responses API pass-through (`VESPER_BACKEND=openai`).
    pub responses_proxy: Option<ResponsesProxy>,
    pub knowledge: Option<KnowledgeStore>,
    pub ingest_root: PathBuf,
    pub ingest_token: Option<String>,
    pub model: String,
    pub tool_registry: Arc<ToolRegistry>,
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    let worker = state.worker.as_ref().map(WorkerHandle::status_json);
    let healthy = state.worker.as_ref().map_or(true, WorkerHandle::is_ready);
    Json(json!({
        "status": if healthy { "ok" } else { "degraded" },
        "model": state.model,
        "worker": worker,
    }))
}

async fn knowledge_page() -> Html<&'static str> {
    Html(include_str!("../../../web/knowledge.html"))
}

async fn chat_page() -> Html<&'static str> {
    Html(include_str!("../../../web/chat.html"))
}

fn env_flag(name: &str) -> bool {
    matches!(
        env::var(name)
            .ok()
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

fn load_mysql_url() -> Result<Option<String>> {
    let path = FsPath::new(env!("CARGO_MANIFEST_DIR")).join("mysql-url.local");
    match std::fs::read_to_string(&path) {
        Ok(contents) => {
            let database_url = contents.trim();
            if database_url.is_empty() {
                bail!("mysql-url.local must contain a MySQL connection URL");
            }
            Ok(Some(database_url.to_owned()))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("Failed to read {}", path.display())),
    }
}

fn router(state: AppState, access: Arc<AccessPolicy>) -> Router {
    Router::new()
        .route("/", get(chat_page))
        .route("/knowledge", get(knowledge_page))
        .route("/health", get(health))
        .route("/api/hello", get(health).head(health))
        .route("/v1/knowledge/ingest", post(knowledge_api::ingest_knowledge))
        .route(
            "/v1/knowledge/documents",
            get(knowledge_api::list_knowledge_documents)
                .post(knowledge_api::add_knowledge_document),
        )
        .route(
            "/v1/knowledge/documents/{id}",
            get(knowledge_api::get_knowledge_document)
                .delete(knowledge_api::delete_knowledge_document),
        )
        .route("/v1/knowledge/search", post(knowledge_api::search_knowledge))
        .route("/v1/responses", post(responses_proxy::responses_api))
        .route("/v1/messages", post(anthropic::anthropic_messages))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/tools", get(agent::list_tools))
        .route("/v1/tools/call", post(agent::call_tool))
        .route("/v1/orchestrate", post(agent::orchestrate_endpoint))
        .route("/v1/agent", post(agent::agent))
        .with_state(state)
        .layer(middleware::from_fn_with_state(access, auth::access_guard))
}

#[tokio::main]
async fn main() -> Result<()> {
    let backend = env::var("VESPER_BACKEND").unwrap_or_else(|_| "local".to_owned());
    if !matches!(backend.as_str(), "local" | "openai") {
        bail!("VESPER_BACKEND must be either local or openai");
    }

    // Bind and check the access policy first, so a misconfiguration fails before the
    // (slow) model load instead of after it.
    let address = env::var("VESPER_BIND").unwrap_or_else(|_| "127.0.0.1:8000".to_owned());
    let listener = tokio::net::TcpListener::bind(&address)
        .await
        .with_context(|| format!("Failed to bind API listener at {address}"))?;
    let bound = listener.local_addr()?;
    let access = AccessPolicy::from_env(bound);
    if !bound.ip().is_loopback() && access.api_token.is_none() {
        if env_flag("VESPER_ALLOW_UNAUTHENTICATED") {
            println!(
                "Warning: listening on {bound} without VESPER_API_TOKEN; anyone who can reach \
                 this address can run tools and spend API credits"
            );
        } else {
            bail!(
                "refusing to listen on non-loopback address {bound} without VESPER_API_TOKEN \
                 (set VESPER_API_TOKEN, or VESPER_ALLOW_UNAUTHENTICATED=1 to override)"
            );
        }
    }
    if access.allowed_hosts.is_none() && bound.ip().is_loopback() {
        println!("Warning: VESPER_ALLOWED_HOSTS=* disables the Host check (DNS rebinding protection)");
    }

    let ingest_root = env::var_os("VESPER_INGEST_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| FsPath::new(env!("CARGO_MANIFEST_DIR")).join("knowledge_sources"));
    std::fs::create_dir_all(&ingest_root).context("Failed to create VESPER_INGEST_ROOT")?;
    let ingest_root =
        std::fs::canonicalize(&ingest_root).context("Failed to resolve VESPER_INGEST_ROOT")?;
    let ingest_token = env::var("VESPER_INGEST_TOKEN")
        .ok()
        .map(|token| token.trim().to_owned())
        .filter(|token| !token.is_empty());
    let knowledge = if backend == "local" {
        match load_mysql_url()? {
            Some(database_url) => Some(KnowledgeStore::connect(&database_url).await?),
            None => None,
        }
    } else {
        None
    };
    let tool_registry = match env::var_os("VESPER_WORKSPACE") {
        Some(workspace) => ToolRegistry::with_workspace_tools(PathBuf::from(workspace))
            .context("Failed to initialize tools with VESPER_WORKSPACE")?,
        None => ToolRegistry::with_builtin_tools(),
    };

    let (worker, responses_proxy, model) = if backend == "local" {
        let worker = WorkerHandle::start(WorkerConfig::from_env()?).await?;
        (Some(worker), None, "vesper-local".to_owned())
    } else {
        let api_key = env::var("OPENAI_API_KEY")
            .context("OPENAI_API_KEY is required when VESPER_BACKEND=openai")?;
        let codex_token = env::var("VESPER_CODEX_TOKEN")
            .context("VESPER_CODEX_TOKEN is required when VESPER_BACKEND=openai")?;
        if api_key.trim().is_empty() || codex_token.trim().is_empty() {
            bail!("OPENAI_API_KEY and VESPER_CODEX_TOKEN must not be empty");
        }
        let base_url = env::var("VESPER_OPENAI_BASE_URL")
            .unwrap_or_else(|_| "https://api.openai.com/v1".to_owned())
            .trim_end_matches('/')
            .to_owned();
        let proxy = ResponsesProxy {
            client: reqwest::Client::builder().build()?,
            api_key,
            codex_token,
            base_url,
        };
        (None, Some(proxy), "openai-responses".to_owned())
    };

    let state = AppState {
        worker,
        responses_proxy,
        knowledge,
        ingest_root,
        ingest_token,
        model,
        tool_registry: Arc::new(tool_registry),
    };
    let app = router(state, Arc::new(access));

    println!("Vesper API listening on http://{bound}");
    if env_flag("VESPER_INGEST_ALLOW_PRIVATE_URLS") {
        println!("Warning: VESPER_INGEST_ALLOW_PRIVATE_URLS is enabled (private/intranet URLs allowed for ingest)");
    }
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
pub mod tests_support {
    use super::*;

    pub fn test_state(base_url: String) -> AppState {
        AppState {
            worker: None,
            responses_proxy: Some(ResponsesProxy {
                client: reqwest::Client::new(),
                api_key: "upstream-secret".to_owned(),
                codex_token: "codex-secret".to_owned(),
                base_url,
            }),
            knowledge: None,
            ingest_root: std::env::temp_dir(),
            ingest_token: None,
            model: "openai-responses".to_owned(),
            tool_registry: Arc::new(ToolRegistry::with_builtin_tools()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::test_state;

    #[tokio::test]
    async fn router_serves_pages_and_health_behind_the_guard() {
        let access = Arc::new(AccessPolicy {
            api_token: Some("secret".to_owned()),
            allowed_hosts: auth::allowed_hosts(None, "127.0.0.1:0".parse().unwrap()),
        });
        let app = router(test_state("http://127.0.0.1:1".to_owned()), access);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = reqwest::Client::new();
        let url = |path: &str| format!("http://{address}{path}");

        let health: Value = client.get(url("/health")).send().await.unwrap().json().await.unwrap();
        assert_eq!(health["status"], "ok");
        assert_eq!(health["model"], "openai-responses");

        let page = client.get(url("/")).send().await.unwrap();
        assert_eq!(page.status(), reqwest::StatusCode::OK);

        let tools = client.get(url("/v1/tools")).send().await.unwrap();
        assert_eq!(tools.status(), reqwest::StatusCode::UNAUTHORIZED);
        let tools: Value = client
            .get(url("/v1/tools"))
            .bearer_auth("secret")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(tools["tools"].as_array().is_some_and(|tools| !tools.is_empty()));

        // Without a worker the local-model endpoints report 503 instead of panicking.
        let chat = client
            .post(url("/v1/chat/completions"))
            .bearer_auth("secret")
            .json(&json!({"messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(chat.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);

        server.abort();
    }
}
