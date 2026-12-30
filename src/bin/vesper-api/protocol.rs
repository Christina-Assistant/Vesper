//! Shared message types, request validation, error responses and id generation.

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const MAX_COMPLETION_TOKENS: u32 = 1024;
pub const MAX_PROMPT_BYTES: usize = 100_000;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_message_content")]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn text(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.to_owned(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(rename = "type", default = "default_tool_call_type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_tool_arguments")]
    pub arguments: String,
}

pub fn default_tool_call_type() -> String {
    "function".to_owned()
}

/// OpenAI 的 assistant 消息在只发工具调用时 content 可能是 null，
/// 有些客户端也会传内容块数组；统一压成纯文本。
fn deserialize_message_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    Ok(match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text,
        Some(other) => flatten_content(&other),
    })
}

/// tool_call.function.arguments 在 OpenAI 协议里是 JSON 字符串，
/// 但容忍客户端直接传对象（统一序列化成字符串）。
fn deserialize_tool_arguments<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    Ok(match value {
        None | Some(Value::Null) => "{}".to_owned(),
        Some(Value::String(text)) => text,
        Some(other) => other.to_string(),
    })
}

pub fn flatten_content(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .map(flatten_content)
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Object(block) => match block.get("type").and_then(Value::as_str) {
            Some("text") => block
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            Some("tool_result") => block
                .get("content")
                .map(flatten_content)
                .unwrap_or_default(),
            Some("tool_use") => format!(
                "Tool call context: {} {}",
                block.get("name").and_then(Value::as_str).unwrap_or("tool"),
                block.get("input").map(Value::to_string).unwrap_or_default()
            ),
            Some("image") => "[image input is not supported by this model]".to_owned(),
            _ => String::new(),
        },
        _ => String::new(),
    }
}

/// Prompt size used for the `MAX_PROMPT_BYTES` budget: message text plus tool-call
/// names and arguments (the worker renders both into the prompt).
pub fn messages_bytes(messages: &[ChatMessage]) -> usize {
    messages
        .iter()
        .map(|message| {
            message.content.len()
                + message.tool_calls.as_ref().map_or(0, |calls| {
                    calls
                        .iter()
                        .map(|call| call.function.name.len() + call.function.arguments.len())
                        .sum::<usize>()
                })
        })
        .sum()
}

pub fn prompt_too_large_message() -> String {
    format!("combined message content exceeds {MAX_PROMPT_BYTES} bytes")
}

/// Validated sampling parameters shared by every generation endpoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub max_tokens: u32,
    pub temperature: f64,
    pub top_p: f64,
}

impl SamplingParams {
    /// `max_tokens` above [`MAX_COMPLETION_TOKENS`] is clamped (all protocols behave the
    /// same; Anthropic clients routinely send large values); 0 is rejected.
    pub fn resolve(
        max_tokens: Option<u32>,
        default_max_tokens: u32,
        temperature: Option<f64>,
        top_p: Option<f64>,
    ) -> Result<Self, String> {
        let max_tokens = max_tokens.unwrap_or(default_max_tokens);
        if max_tokens == 0 {
            return Err("max_tokens must be greater than 0".to_owned());
        }
        let temperature = temperature.unwrap_or(0.2);
        if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
            return Err("temperature must be between 0 and 2".to_owned());
        }
        let top_p = top_p.unwrap_or(0.9);
        if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
            return Err("top_p must be greater than 0 and at most 1".to_owned());
        }
        Ok(Self {
            max_tokens: max_tokens.min(MAX_COMPLETION_TOKENS),
            temperature,
            top_p,
        })
    }
}

/// 根据 tool_choice 过滤 OpenAI 格式的 tools；`"none"` 时返回 None（不把工具定义发给模型）。
pub fn effective_tools(
    tools: Option<&Vec<Value>>,
    tool_choice: Option<&Value>,
) -> Option<Vec<Value>> {
    let disabled = match tool_choice {
        Some(Value::String(choice)) => choice == "none",
        Some(Value::Object(map)) => map.get("type").and_then(Value::as_str) == Some("none"),
        _ => false,
    };
    if disabled {
        return None;
    }
    let forced_name = match tool_choice {
        Some(Value::Object(map)) if map.get("type").and_then(Value::as_str) == Some("function") => {
            map.get("function")
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
        }
        _ => None,
    };
    let selected = tools?
        .iter()
        .filter(|tool| {
            let name = tool
                .get("function")
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            !name.is_empty() && forced_name.map_or(true, |forced| forced == name)
        })
        .cloned()
        .collect::<Vec<_>>();
    if selected.is_empty() {
        None
    } else {
        Some(selected)
    }
}

/// 1.5B 小模型在看到 `<tool_response>` 后容易直接输出 EOS 或只吐结果数字；
/// 已经有工具结果时在 system 提示里补一句「根据结果回答用户」。
///
/// training/chat_format.py 的 `TOOL_ANSWER_HINT` 必须与此逐字节一致（有测试检查）。
pub const TOOL_ANSWER_HINT: &str =
    "工具结果已经返回。请根据工具返回的结果，用中文简洁地回答用户的问题；除非确有必要，不要再调用工具。";

pub fn append_tool_answer_hint(messages: &mut Vec<ChatMessage>) {
    if !messages.iter().any(|message| message.role == "tool") {
        return;
    }
    if let Some(system) = messages.iter_mut().find(|message| message.role == "system") {
        if !system.content.contains(TOOL_ANSWER_HINT) {
            if !system.content.is_empty() {
                system.content.push_str("\n\n");
            }
            system.content.push_str(TOOL_ANSWER_HINT);
        }
    } else {
        // 请求里原本没有 system 消息时也要注入这句提示，否则 1.5B 模型拿到工具结果后
        // 容易继续重复调用工具而不是作答。
        messages.insert(0, ChatMessage::text("system", TOOL_ANSWER_HINT));
    }
}

pub fn validate_chat_message(message: &ChatMessage) -> Result<(), String> {
    match message.role.as_str() {
        "system" | "user" => Ok(()),
        "tool" => {
            if message
                .tool_call_id
                .as_deref()
                .unwrap_or("")
                .trim()
                .is_empty()
            {
                return Err("tool message must include tool_call_id".to_owned());
            }
            Ok(())
        }
        "assistant" => {
            let calls = message.tool_calls.as_deref().unwrap_or(&[]);
            if message.content.trim().is_empty() && calls.is_empty() {
                return Err("assistant message must contain content or tool_calls".to_owned());
            }
            for call in calls {
                if call.function.name.trim().is_empty() {
                    return Err("tool call function name must not be empty".to_owned());
                }
                if serde_json::from_str::<Value>(call.function.arguments.trim()).is_err() {
                    return Err(format!(
                        "arguments of tool call '{}' must be valid JSON",
                        call.function.name
                    ));
                }
            }
            Ok(())
        }
        _ => Err("message role must be system, user, assistant, or tool".to_owned()),
    }
}

/// Validates an OpenAI-style message list (shared by chat completions and the agent).
pub fn validate_chat_messages(messages: &[ChatMessage]) -> Result<(), (StatusCode, String)> {
    if messages.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "messages must contain at least one item".to_owned(),
        ));
    }
    messages
        .iter()
        .try_for_each(validate_chat_message)
        .map_err(|message| (StatusCode::BAD_REQUEST, message))?;
    if messages_bytes(messages) > MAX_PROMPT_BYTES {
        return Err((StatusCode::PAYLOAD_TOO_LARGE, prompt_too_large_message()));
    }
    Ok(())
}

pub fn openai_finish_reason(has_tool_calls: bool, completion_tokens: u32, max_tokens: u32) -> &'static str {
    if has_tool_calls {
        "tool_calls"
    } else if completion_tokens >= max_tokens {
        "length"
    } else {
        "stop"
    }
}

pub fn anthropic_stop_reason(has_tool_calls: bool, completion_tokens: u32, max_tokens: u32) -> &'static str {
    if has_tool_calls {
        "tool_use"
    } else if completion_tokens >= max_tokens {
        "max_tokens"
    } else {
        "end_turn"
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Serialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Serialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
}

pub type ApiError = (StatusCode, Json<ErrorResponse>);

pub fn api_error(status: StatusCode, message: &str) -> ApiError {
    let kind = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: message.to_owned(),
                kind,
            },
        }),
    )
}

pub fn openai_error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": "api_error",
                "param": null,
                "code": null
            }
        })),
    )
        .into_response()
}

pub fn anthropic_error(status: StatusCode, message: &str) -> Response {
    (status, Json(anthropic_error_body(status, message))).into_response()
}

pub fn anthropic_error_body(status: StatusCode, message: &str) -> Value {
    let kind = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        status if status.is_client_error() => "invalid_request_error",
        _ => "api_error",
    };
    json!({ "type": "error", "error": { "type": kind, "message": message } })
}

// ---------------------------------------------------------------------------
// Time and ids
// ---------------------------------------------------------------------------

pub fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn unix_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Unique within the process (ids used to be `prefix-<seconds>`, which collided for
/// concurrent requests).
pub fn new_id(prefix: &str) -> String {
    let serial = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{serial}", unix_millis())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_message_deserializes_null_content_tool_calls_and_content_blocks() {
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role": "user", "content": "1+1 等于几"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calc", "arguments": "{\"expr\":\"1+1\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "2"},
            {"role": "assistant", "content": [{"type": "text", "text": "等于 2"}]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_2",
                    "function": {"name": "calc", "arguments": {"expr": "2+2"}}
                }]
            }
        ]))
        .unwrap();
        assert_eq!(messages.len(), 5);
        assert!(messages[1].content.is_empty());
        assert_eq!(
            messages[1].tool_calls.as_ref().unwrap()[0].function.arguments,
            "{\"expr\":\"1+1\"}"
        );
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(messages[3].content, "等于 2");
        assert_eq!(
            messages[4].tool_calls.as_ref().unwrap()[0].function.arguments,
            "{\"expr\":\"2+2\"}"
        );
    }

    #[test]
    fn effective_tools_honors_tool_choice() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "calc", "description": "d", "parameters": {"type": "object"}}}),
            json!({"type": "function", "function": {"name": "now", "description": "d", "parameters": {"type": "object"}}}),
        ];
        let all = effective_tools(Some(&tools), None).unwrap();
        assert_eq!(all.len(), 2);
        assert!(effective_tools(Some(&tools), Some(&json!("none"))).is_none());
        assert!(effective_tools(Some(&tools), Some(&json!({"type": "none"}))).is_none());
        assert!(effective_tools(None, None).is_none());
        let forced = effective_tools(
            Some(&tools),
            Some(&json!({"type": "function", "function": {"name": "now"}})),
        )
        .unwrap();
        assert_eq!(forced.len(), 1);
        assert_eq!(forced[0]["function"]["name"], "now");
    }

    #[test]
    fn validate_chat_message_checks_roles_and_tool_arguments() {
        let call = |arguments: &str| ToolCall {
            id: "call_1".to_owned(),
            kind: "function".to_owned(),
            function: FunctionCall {
                name: "calc".to_owned(),
                arguments: arguments.to_owned(),
            },
        };
        let mut ok = ChatMessage::text("assistant", "");
        ok.tool_calls = Some(vec![call("{\"expr\":\"1+1\"}")]);
        assert!(validate_chat_message(&ok).is_ok());

        let mut bad_json = ChatMessage::text("assistant", "");
        bad_json.tool_calls = Some(vec![call("{oops")]);
        assert!(validate_chat_message(&bad_json).is_err());

        assert!(validate_chat_message(&ChatMessage::text("tool", "2")).is_err());
        assert!(validate_chat_message(&ChatMessage::text("developer", "x")).is_err());
    }

    #[test]
    fn validate_chat_messages_checks_emptiness_and_size() {
        assert_eq!(validate_chat_messages(&[]).unwrap_err().0, StatusCode::BAD_REQUEST);
        let big = ChatMessage::text("user", "x".repeat(MAX_PROMPT_BYTES + 1));
        assert_eq!(
            validate_chat_messages(&[big]).unwrap_err().0,
            StatusCode::PAYLOAD_TOO_LARGE
        );
        assert!(validate_chat_messages(&[ChatMessage::text("user", "hi")]).is_ok());
    }

    #[test]
    fn sampling_params_clamp_and_validate() {
        let params = SamplingParams::resolve(Some(4096), 256, None, None).unwrap();
        assert_eq!(params.max_tokens, MAX_COMPLETION_TOKENS);
        assert_eq!(params.temperature, 0.2);
        assert_eq!(params.top_p, 0.9);
        assert_eq!(SamplingParams::resolve(None, 256, None, None).unwrap().max_tokens, 256);
        assert!(SamplingParams::resolve(Some(0), 256, None, None).is_err());
        assert!(SamplingParams::resolve(None, 256, Some(2.5), None).is_err());
        assert!(SamplingParams::resolve(None, 256, Some(f64::NAN), None).is_err());
        assert!(SamplingParams::resolve(None, 256, None, Some(0.0)).is_err());
        assert!(SamplingParams::resolve(None, 256, None, Some(1.5)).is_err());
    }

    #[test]
    fn tool_answer_hint_is_added_only_after_tool_results() {
        let mut messages = vec![
            ChatMessage::text("system", "你是助手。"),
            ChatMessage::text("user", "1+1"),
        ];
        append_tool_answer_hint(&mut messages);
        assert_eq!(messages[0].content, "你是助手。");

        let mut tool = ChatMessage::text("tool", "2");
        tool.tool_call_id = Some("call_1".to_owned());
        messages.push(tool);
        append_tool_answer_hint(&mut messages);
        assert!(messages[0].content.contains(TOOL_ANSWER_HINT));
        append_tool_answer_hint(&mut messages);
        assert_eq!(
            messages[0].content.matches(TOOL_ANSWER_HINT).count(),
            1,
            "hint must be idempotent"
        );
    }

    #[test]
    fn tool_answer_hint_inserts_system_message_when_missing() {
        let mut tool = ChatMessage::text("tool", "2");
        tool.tool_call_id = Some("call_1".to_owned());
        let mut messages = vec![ChatMessage::text("user", "1+1"), tool];
        append_tool_answer_hint(&mut messages);
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, TOOL_ANSWER_HINT);

        // 幂等：再调用一次不会重复插入
        append_tool_answer_hint(&mut messages);
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].content.matches(TOOL_ANSWER_HINT).count(), 1);
    }

    #[test]
    fn ids_are_unique() {
        let first = new_id("chatcmpl");
        let second = new_id("chatcmpl");
        assert_ne!(first, second);
        assert!(first.starts_with("chatcmpl-"));
    }

    #[test]
    fn finish_reasons() {
        assert_eq!(openai_finish_reason(true, 1, 10), "tool_calls");
        assert_eq!(openai_finish_reason(false, 10, 10), "length");
        assert_eq!(openai_finish_reason(false, 3, 10), "stop");
        assert_eq!(anthropic_stop_reason(true, 1, 10), "tool_use");
        assert_eq!(anthropic_stop_reason(false, 10, 10), "max_tokens");
        assert_eq!(anthropic_stop_reason(false, 3, 10), "end_turn");
    }
}
