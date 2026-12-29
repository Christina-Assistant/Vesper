//! Local tools (`/v1/tools*`), multi-agent orchestration (`/v1/orchestrate`) and the
//! server-side tool-calling loop (`/v1/agent`).

use std::sync::Arc;

use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use vesper::{orchestrate, tools, tools::ToolRegistry};

use crate::knowledge_api::{inject_context, knowledge_context};
use crate::protocol::{
    api_error, append_tool_answer_hint, messages_bytes, new_id, validate_chat_messages, ApiError,
    ChatMessage, SamplingParams, MAX_PROMPT_BYTES,
};
use crate::tool_parse::{parse_tool_calls, tool_arguments_object};
use crate::worker::WorkerRequest;
use crate::AppState;

/// Tool results are fed back into a small model's context; cap each one.
const MAX_TOOL_RESULT_CHARS: usize = 16_000;
/// Tools the agent only gets when the request names them (or `VESPER_AGENT_DEFAULT_TOOLS`
/// does): they write to disk or spend Anthropic credits.
const AGENT_OPT_IN_TOOLS: &[&str] = &["write_file", "call_agent", "call_agents"];
const DEFAULT_AGENT_MAX_TOKENS: u32 = 512;
const DEFAULT_AGENT_STEPS: u32 = 4;
const MAX_AGENT_STEPS: u32 = 8;

/// GET /v1/tools —— 列出当前注册的本地工具（OpenAI tools 格式）。
pub async fn list_tools(State(state): State<AppState>) -> Json<Value> {
    Json(json!({ "tools": state.tool_registry.definitions() }))
}

#[derive(Debug, Deserialize)]
pub struct ToolCallRequest {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

/// POST /v1/tools/call —— 不经过模型，直接执行一个已注册工具，便于调试与测试。
pub async fn call_tool(
    State(state): State<AppState>,
    Json(request): Json<ToolCallRequest>,
) -> Result<Json<Value>, ApiError> {
    let name = request.name.trim().to_owned();
    if name.is_empty() {
        return Err(api_error(StatusCode::BAD_REQUEST, "name must not be empty"));
    }
    let arguments = match request.arguments {
        Value::Null => json!({}),
        Value::Object(_) => request.arguments,
        _ => {
            return Err(api_error(
                StatusCode::BAD_REQUEST,
                "arguments must be a JSON object",
            ))
        }
    };
    match state.tool_registry.call_async(&name, arguments).await {
        Ok(result) => Ok(Json(json!({ "name": name, "result": result }))),
        Err(error) => Err(api_error(StatusCode::BAD_REQUEST, &format!("{error:#}"))),
    }
}

/// POST /v1/orchestrate —— Agent Router：多 agent 编排（parallel / pipeline / debate / supervisor）。
pub async fn orchestrate_endpoint(
    Json(request): Json<orchestrate::OrchestrateRequest>,
) -> Result<Json<orchestrate::OrchestrateResponse>, ApiError> {
    if let Err(message) = orchestrate::validate_request(&request) {
        return Err(api_error(StatusCode::BAD_REQUEST, &message));
    }
    let max_tokens = request
        .max_tokens
        .unwrap_or_else(tools::default_agent_max_tokens);
    let caller: Arc<orchestrate::AgentFn> = Arc::new(
        move |call: orchestrate::SubAgentCall| -> orchestrate::BoxFuture<anyhow::Result<orchestrate::SubAgentReply>> {
            let model = call.model.unwrap_or_else(tools::default_agent_model);
            let system = call.system;
            let prompt = call.prompt;
            Box::pin(async move {
                let value = tools::ask_claude(model, system, prompt, max_tokens).await?;
                Ok(orchestrate::SubAgentReply {
                    model: value["model"].as_str().unwrap_or_default().to_owned(),
                    stop_reason: value["stop_reason"].as_str().map(str::to_owned),
                    text: value["text"].as_str().unwrap_or_default().to_owned(),
                })
            })
        },
    );
    match orchestrate::orchestrate(request, caller).await {
        Ok(response) => Ok(Json(response)),
        Err(error) => {
            eprintln!("orchestrate failed: {error:#}");
            Err(api_error(
                StatusCode::BAD_GATEWAY,
                &format!("orchestration failed: {error}"),
            ))
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct AgentRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub max_steps: Option<u32>,
    /// 只允许使用这些工具（工具名列表）。不传时使用 `VESPER_AGENT_DEFAULT_TOOLS`，
    /// 再不设则使用除 write_file / call_agent / call_agents 之外的全部工具。
    #[serde(default)]
    pub tools: Option<Vec<String>>,
}

#[derive(Debug, Serialize)]
struct AgentStep {
    tool: String,
    arguments: Value,
    result: Value,
}

/// Picks the tool definitions offered to the model.
///
/// Previously every registered tool was offered by default, so a prompt-injected
/// document could make the agent overwrite workspace files or fan out paid Claude calls.
pub fn select_agent_tools(
    registry: &ToolRegistry,
    requested: Option<&[String]>,
    configured_default: Option<&str>,
) -> Result<Vec<Value>, String> {
    let names: Vec<String> = match requested {
        Some(requested) => {
            let mut names = Vec::new();
            for name in requested.iter().map(|name| name.trim()) {
                if !registry.contains(name) {
                    return Err(format!(
                        "unknown tool: {name} (available: {})",
                        registry.names().join(", ")
                    ));
                }
                if !names.iter().any(|existing| existing == name) {
                    names.push(name.to_owned());
                }
            }
            names
        }
        None => match configured_default.map(str::trim).filter(|value| !value.is_empty()) {
            Some(list) => list
                .split(',')
                .map(str::trim)
                .filter(|name| {
                    let known = registry.contains(name);
                    if !known && !name.is_empty() {
                        eprintln!("VESPER_AGENT_DEFAULT_TOOLS: ignoring unknown tool {name}");
                    }
                    known
                })
                .map(str::to_owned)
                .collect(),
            None => registry
                .names()
                .into_iter()
                .filter(|name| !AGENT_OPT_IN_TOOLS.contains(name))
                .map(str::to_owned)
                .collect(),
        },
    };
    let mut definitions = registry.definitions();
    definitions.retain(|definition| {
        definition["function"]["name"]
            .as_str()
            .is_some_and(|name| names.iter().any(|allowed| allowed == name))
    });
    Ok(definitions)
}

fn tool_name(definition: &Value) -> Option<&str> {
    definition["function"]["name"].as_str()
}

/// Serializes a tool result for the model, cut on a char boundary.
pub fn tool_result_content(result: &Value) -> String {
    let content = result.to_string();
    let total = content.chars().count();
    if total <= MAX_TOOL_RESULT_CHARS {
        return content;
    }
    let mut truncated: String = content.chars().take(MAX_TOOL_RESULT_CHARS).collect();
    truncated.push_str(&format!(
        "\n…[truncated {} of {total} characters]",
        total - MAX_TOOL_RESULT_CHARS
    ));
    truncated
}

/// POST /v1/agent —— 服务端 tool-calling 循环：模型发 tool_call → 本地沙箱执行 →
/// 把结果作为 tool 消息回填 → 继续生成，直到模型给出最终回答或达到 max_steps。
pub async fn agent(
    State(state): State<AppState>,
    Json(request): Json<AgentRequest>,
) -> Result<Json<Value>, ApiError> {
    let Some(worker) = state.worker.as_ref() else {
        return Err(api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Agent endpoint is unavailable when VESPER_BACKEND=openai",
        ));
    };
    validate_chat_messages(&request.messages)
        .map_err(|(status, message)| api_error(status, &message))?;
    let sampling = SamplingParams::resolve(
        request.max_tokens,
        DEFAULT_AGENT_MAX_TOKENS,
        request.temperature,
        request.top_p,
    )
    .map_err(|message| api_error(StatusCode::BAD_REQUEST, &message))?;
    let max_steps = request
        .max_steps
        .unwrap_or(DEFAULT_AGENT_STEPS)
        .clamp(1, MAX_AGENT_STEPS);

    let definitions = select_agent_tools(
        &state.tool_registry,
        request.tools.as_deref(),
        std::env::var("VESPER_AGENT_DEFAULT_TOOLS").ok().as_deref(),
    )
    .map_err(|message| api_error(StatusCode::BAD_REQUEST, &message))?;
    let allowed: Vec<String> = definitions
        .iter()
        .filter_map(tool_name)
        .map(str::to_owned)
        .collect();
    let tools = (!definitions.is_empty()).then_some(definitions);

    let mut messages = request.messages;
    // Retrieval uses the last user message, which does not change between steps: search
    // once and inject the context into every step (it used to be dropped after step 0).
    let context = knowledge_context(
        state.knowledge.as_ref(),
        &messages,
        MAX_PROMPT_BYTES.saturating_sub(messages_bytes(&messages)),
    )
    .await;
    let mut steps: Vec<AgentStep> = Vec::new();
    let mut last_text = String::new();
    let mut stop_reason = "max_steps";

    for _ in 0..max_steps {
        let used = messages_bytes(&messages);
        if used > MAX_PROMPT_BYTES {
            // Tool results pushed the conversation over the limit.
            stop_reason = "prompt_too_large";
            break;
        }
        let mut step_messages = messages.clone();
        if let Some(context) = &context {
            if used + context.len() + 2 <= MAX_PROMPT_BYTES {
                inject_context(&mut step_messages, context);
            }
        }
        append_tool_answer_hint(&mut step_messages);
        let generation = worker
            .generate(WorkerRequest {
                messages: step_messages,
                max_tokens: sampling.max_tokens,
                temperature: sampling.temperature,
                top_p: sampling.top_p,
                tools: tools.clone(),
            })
            .await
            .map_err(|error| {
                eprintln!("Model worker error: {error}");
                api_error(error.status(), &error.to_string())
            })?;
        let (text, calls) = if tools.is_some() {
            parse_tool_calls(&generation.text)
        } else {
            (generation.text, Vec::new())
        };
        last_text = text.clone();

        if calls.is_empty() {
            stop_reason = if generation.completion_tokens >= sampling.max_tokens {
                "max_tokens"
            } else {
                "stop"
            };
            break;
        }

        let mut assistant = ChatMessage::text("assistant", text);
        assistant.tool_calls = Some(calls.clone());
        messages.push(assistant);
        for call in &calls {
            let name = call.function.name.as_str();
            let arguments = tool_arguments_object(&call.function.arguments);
            // Only tools that were offered may run; the model can name any registered tool.
            let result = if allowed.iter().any(|allowed| allowed == name) {
                match state.tool_registry.call_async(name, arguments.clone()).await {
                    Ok(value) => value,
                    Err(error) => json!({ "error": format!("{error:#}") }),
                }
            } else {
                json!({ "error": format!("tool is not available: {name}") })
            };
            let mut tool_message = ChatMessage::text("tool", tool_result_content(&result));
            tool_message.tool_call_id = Some(call.id.clone());
            tool_message.name = Some(name.to_owned());
            messages.push(tool_message);
            steps.push(AgentStep {
                tool: name.to_owned(),
                arguments,
                result,
            });
        }
    }

    Ok(Json(json!({
        "id": new_id("agent"),
        "model": request.model.unwrap_or_else(|| "vesper-local".to_owned()),
        "content": last_text,
        "stop_reason": stop_reason,
        "steps": steps,
        "messages": messages,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::test_state;

    fn names(definitions: &[Value]) -> Vec<&str> {
        definitions.iter().filter_map(tool_name).collect()
    }

    #[test]
    fn agent_tools_default_excludes_opt_in_tools() {
        let registry = ToolRegistry::with_builtin_tools();
        let default = select_agent_tools(&registry, None, None).unwrap();
        assert_eq!(names(&default), ["calc", "now"]);

        let requested = vec!["call_agent".to_owned(), "calc".to_owned(), "calc".to_owned()];
        let chosen = select_agent_tools(&registry, Some(requested.as_slice()), None).unwrap();
        assert_eq!(names(&chosen), ["calc", "call_agent"]);

        let configured = select_agent_tools(&registry, None, Some("now, nope")).unwrap();
        assert_eq!(names(&configured), ["now"]);

        let empty: &[String] = &[];
        assert!(select_agent_tools(&registry, Some(empty), None).unwrap().is_empty());
        let unknown = vec!["nope".to_owned()];
        assert!(select_agent_tools(&registry, Some(unknown.as_slice()), None).is_err());
    }

    #[test]
    fn tool_results_are_truncated_on_char_boundaries() {
        let small = json!({"value": 1});
        assert_eq!(tool_result_content(&small), small.to_string());

        let big = json!("文".repeat(MAX_TOOL_RESULT_CHARS * 2));
        let content = tool_result_content(&big);
        assert!(content.contains("[truncated"));
        assert!(content.chars().count() < MAX_TOOL_RESULT_CHARS + 64);
    }

    #[tokio::test]
    async fn call_tool_runs_registered_tool_and_rejects_bad_requests() {
        let state = test_state("http://127.0.0.1:1".to_owned());
        let call = |name: &str, arguments: Value| {
            call_tool(
                State(state.clone()),
                Json(ToolCallRequest {
                    name: name.to_owned(),
                    arguments,
                }),
            )
        };
        let Json(response) = call("calc", json!({ "expr": "6 * 7" }))
            .await
            .unwrap_or_else(|_| panic!("calc should succeed"));
        assert_eq!(response["name"], "calc");
        assert_eq!(response["result"]["value"], 42.0);

        for (name, arguments) in [
            ("missing_tool", json!({})),
            ("  ", json!({})),
            ("calc", json!([1, 2, 3])),
        ] {
            let error = call(name, arguments).await.err().expect("must fail");
            assert_eq!(error.0, StatusCode::BAD_REQUEST);
        }
    }
}
