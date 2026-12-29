//! `/v1/messages` (Anthropic Messages API), including SSE streaming.

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::knowledge_api::augment_with_knowledge;
use crate::protocol::{
    anthropic_error, anthropic_error_body, anthropic_stop_reason, append_tool_answer_hint,
    default_tool_call_type, flatten_content, messages_bytes, new_id, prompt_too_large_message,
    ChatMessage, FunctionCall, SamplingParams, ToolCall, MAX_PROMPT_BYTES,
};
use crate::streaming::{await_start, drive_generation, sse_channel, GenEvent, SseSender};
use crate::tool_parse::{parse_tool_calls, tool_arguments_object};
use crate::worker::{WorkerError, WorkerRequest};
use crate::AppState;

const DEFAULT_SYSTEM_PROMPT: &str = "You are Vesper, an assistant for Rust and frontend code.";

#[derive(Debug, Deserialize)]
pub struct AnthropicRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<Value>,
    pub max_tokens: u32,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: Value,
}

pub fn anthropic_tools_to_openai(tools: &[AnthropicTool], tool_choice: Option<&Value>) -> Vec<Value> {
    let disabled = matches!(tool_choice, Some(Value::String(choice)) if choice == "none")
        || matches!(
            tool_choice,
            Some(Value::Object(map)) if map.get("type").and_then(Value::as_str) == Some("none")
        );
    if disabled {
        return Vec::new();
    }
    let forced_name = match tool_choice {
        Some(Value::Object(map)) if map.get("type").and_then(Value::as_str) == Some("tool") => {
            map.get("name").and_then(Value::as_str).map(str::to_owned)
        }
        _ => None,
    };
    tools
        .iter()
        .filter(|tool| {
            !tool.name.trim().is_empty()
                && forced_name
                    .as_deref()
                    .map_or(true, |name| name == tool.name)
        })
        .map(|tool| {
            json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description.clone().unwrap_or_default(),
                    "parameters": tool.input_schema.clone().unwrap_or_else(|| {
                        json!({ "type": "object", "properties": {} })
                    })
                }
            })
        })
        .collect()
}

fn block_text(block: &Value) -> Option<String> {
    block
        .get("text")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

/// 把 Anthropic Messages 请求（content 可以是文本/tool_use/tool_result 块数组）
/// 转成 Qwen 聊天模板能吃的消息序列。错误返回 (HTTP 状态, 消息)。
pub fn anthropic_worker_request(
    request: &AnthropicRequest,
) -> Result<WorkerRequest, (StatusCode, String)> {
    let bad_request = |message: &str| (StatusCode::BAD_REQUEST, message.to_owned());
    if request.messages.is_empty() {
        return Err(bad_request("messages must contain at least one item"));
    }
    let mut system_parts = Vec::new();
    if let Some(system) = &request.system {
        let content = flatten_content(system);
        if !content.is_empty() {
            system_parts.push(content);
        }
    }

    let mut messages: Vec<ChatMessage> = Vec::with_capacity(request.messages.len() + 2);
    for message in &request.messages {
        if !matches!(message.role.as_str(), "system" | "user" | "assistant") {
            return Err(bad_request("message role must be system, user, or assistant"));
        }
        if message.role == "system" {
            let content = flatten_content(&message.content);
            if !content.is_empty() {
                system_parts.push(content);
            }
            continue;
        }

        let Value::Array(blocks) = &message.content else {
            messages.push(ChatMessage::text(&message.role, flatten_content(&message.content)));
            continue;
        };

        if message.role == "assistant" {
            let mut text_parts = Vec::new();
            let mut tool_calls = Vec::new();
            for (index, block) in blocks.iter().enumerate() {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => text_parts.extend(block_text(block)),
                    Some("tool_use") => {
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_owned();
                        if name.is_empty() {
                            return Err(bad_request("tool_use block must include a tool name"));
                        }
                        let id = block
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|id| !id.trim().is_empty())
                            .map(str::to_owned)
                            .unwrap_or_else(|| format!("call_{index}"));
                        let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                        tool_calls.push(ToolCall {
                            id,
                            kind: default_tool_call_type(),
                            function: FunctionCall {
                                name,
                                arguments: input.to_string(),
                            },
                        });
                    }
                    // thinking / redacted_thinking 等块不影响对话内容，忽略。
                    _ => {}
                }
            }
            let mut assistant = ChatMessage::text("assistant", text_parts.join("\n"));
            if !tool_calls.is_empty() {
                assistant.tool_calls = Some(tool_calls);
            }
            messages.push(assistant);
            continue;
        }

        // user 消息：tool_result 块 → role=tool；文本块 → role=user。
        let mut tool_messages = Vec::new();
        let mut text_parts = Vec::new();
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("tool_result") => {
                    let tool_call_id = block
                        .get("tool_use_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    if tool_call_id.trim().is_empty() {
                        return Err(bad_request("tool_result block must include tool_use_id"));
                    }
                    let mut content = block
                        .get("content")
                        .map(flatten_content)
                        .unwrap_or_default();
                    if block.get("is_error").and_then(Value::as_bool) == Some(true)
                        && !content.starts_with("Error")
                    {
                        content = format!("Error: {content}");
                    }
                    let mut tool = ChatMessage::text("tool", content);
                    tool.tool_call_id = Some(tool_call_id);
                    tool_messages.push(tool);
                }
                Some("text") => text_parts.extend(block_text(block)),
                Some("image") => {
                    text_parts.push("[image input is not supported by this model]".to_owned())
                }
                _ => {}
            }
        }
        messages.extend(tool_messages);
        if !text_parts.is_empty() {
            messages.push(ChatMessage::text("user", text_parts.join("\n")));
        }
    }
    let system = if system_parts.is_empty() {
        DEFAULT_SYSTEM_PROMPT.to_owned()
    } else {
        system_parts.join("\n\n")
    };
    messages.insert(0, ChatMessage::text("system", system));
    if messages_bytes(&messages) > MAX_PROMPT_BYTES {
        return Err((StatusCode::PAYLOAD_TOO_LARGE, prompt_too_large_message()));
    }

    let sampling = SamplingParams::resolve(
        Some(request.max_tokens),
        request.max_tokens,
        request.temperature,
        request.top_p,
    )
    .map_err(|message| (StatusCode::BAD_REQUEST, message))?;

    let tools = request
        .tools
        .as_deref()
        .filter(|tools| !tools.is_empty())
        .map(|tools| anthropic_tools_to_openai(tools, request.tool_choice.as_ref()))
        .filter(|tools| !tools.is_empty());

    Ok(WorkerRequest {
        messages,
        max_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        tools,
    })
}

/// 把模型输出转成 Anthropic Messages 响应的 content 块与 stop_reason。
pub fn anthropic_response_blocks(
    text: &str,
    tool_calls: &[ToolCall],
    completion_tokens: u32,
    max_tokens: u32,
) -> (Vec<Value>, &'static str) {
    let stop_reason = anthropic_stop_reason(!tool_calls.is_empty(), completion_tokens, max_tokens);
    let mut blocks = Vec::new();
    if !text.is_empty() || tool_calls.is_empty() {
        blocks.push(json!({ "type": "text", "text": text }));
    }
    for call in tool_calls {
        blocks.push(json!({
            "type": "tool_use",
            "id": call.id,
            "name": call.function.name,
            "input": tool_arguments_object(&call.function.arguments)
        }));
    }
    (blocks, stop_reason)
}

fn worker_error(error: &WorkerError) -> Response {
    eprintln!("Model worker error: {error}");
    anthropic_error(error.status(), &error.to_string())
}

pub async fn anthropic_messages(
    State(state): State<AppState>,
    Json(request): Json<AnthropicRequest>,
) -> Response {
    let Some(worker) = state.worker.as_ref() else {
        return anthropic_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Anthropic Messages are unavailable when VESPER_BACKEND=openai",
        );
    };
    let mut worker_request = match anthropic_worker_request(&request) {
        Ok(request) => request,
        Err((status, message)) => return anthropic_error(status, &message),
    };
    augment_with_knowledge(state.knowledge.as_ref(), &mut worker_request.messages).await;
    append_tool_answer_hint(&mut worker_request.messages);
    let model = request.model.unwrap_or_else(|| "vesper".to_owned());
    let tools_enabled = worker_request.tools.is_some();
    let max_tokens = worker_request.max_tokens;

    if request.stream {
        let mut frames = match worker.submit(worker_request) {
            Ok(frames) => frames,
            Err(error) => return worker_error(&error),
        };
        let input_tokens = match await_start(&mut frames).await {
            Ok(tokens) => tokens,
            Err(error) => return worker_error(&error),
        };
        let (client, response) = sse_channel();
        tokio::spawn(async move {
            let mut writer = MessageStream::new(client.clone());
            let start = json!({
                "type": "message_start",
                "message": {
                    "id": new_id("msg"),
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 0}
                }
            });
            if !writer.send("message_start", start) {
                return;
            }
            drive_generation(frames, tools_enabled, &client, |event| match event {
                GenEvent::Text(text) => writer.text(&text),
                GenEvent::Finish {
                    tail,
                    calls,
                    completion_tokens,
                } => writer.finish(&tail, &calls, completion_tokens, max_tokens),
                GenEvent::Error(error) => {
                    writer.send("error", anthropic_error_body(error.status(), &error.to_string()))
                }
            })
            .await;
        });
        return response;
    }

    let generation = match worker.generate(worker_request).await {
        Ok(generation) => generation,
        Err(error) => return worker_error(&error),
    };
    let (text, tool_calls) = if tools_enabled {
        parse_tool_calls(&generation.text)
    } else {
        (generation.text.clone(), Vec::new())
    };
    let (content_blocks, stop_reason) = anthropic_response_blocks(
        &text,
        &tool_calls,
        generation.completion_tokens,
        max_tokens,
    );

    (
        StatusCode::OK,
        Json(json!({
            "id": new_id("msg"),
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": null,
            "usage": {
                "input_tokens": generation.input_tokens,
                "output_tokens": generation.completion_tokens
            }
        })),
    )
        .into_response()
}

/// Writes the content-block events of one streamed message.
///
/// Text streams as it is generated (previously requests with tools were buffered and sent
/// in one burst at the end); tool calls become `tool_use` blocks once complete.
struct MessageStream {
    client: SseSender,
    /// Index of the next content block.
    next_index: u32,
    /// Index of the currently open text block.
    open_text: Option<u32>,
}

impl MessageStream {
    fn new(client: SseSender) -> Self {
        Self {
            client,
            next_index: 0,
            open_text: None,
        }
    }

    fn send(&self, event: &str, payload: Value) -> bool {
        self.client.event(Some(event), &payload)
    }

    fn text(&mut self, text: &str) -> bool {
        if text.is_empty() {
            return true;
        }
        let index = match self.open_text {
            Some(index) => index,
            None => {
                let index = self.next_index;
                self.next_index += 1;
                self.open_text = Some(index);
                if !self.send(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {"type": "text", "text": ""}
                    }),
                ) {
                    return false;
                }
                index
            }
        };
        self.send(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "text_delta", "text": text}
            }),
        )
    }

    fn close_text(&mut self) -> bool {
        match self.open_text.take() {
            Some(index) => self.send(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": index}),
            ),
            None => true,
        }
    }

    fn finish(&mut self, tail: &str, calls: &[ToolCall], completion_tokens: u32, max_tokens: u32) -> bool {
        if !self.text(tail) {
            return false;
        }
        // A message always has at least one content block.
        if self.next_index == 0 && calls.is_empty() {
            let index = self.next_index;
            self.next_index += 1;
            self.open_text = Some(index);
            if !self.send(
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "text", "text": ""}
                }),
            ) {
                return false;
            }
        }
        if !self.close_text() {
            return false;
        }
        for call in calls {
            let index = self.next_index;
            self.next_index += 1;
            let events = [
                (
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.function.name,
                            "input": {}
                        }
                    }),
                ),
                (
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {
                            "type": "input_json_delta",
                            // Always a JSON object, like `input` in non-streaming responses.
                            "partial_json": tool_arguments_object(&call.function.arguments).to_string()
                        }
                    }),
                ),
                (
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": index}),
                ),
            ];
            for (event, payload) in events {
                if !self.send(event, payload) {
                    return false;
                }
            }
        }
        let stop_reason = anthropic_stop_reason(!calls.is_empty(), completion_tokens, max_tokens);
        self.send(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                "usage": {"output_tokens": completion_tokens}
            }),
        ) && self.send("message_stop", json!({"type": "message_stop"}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    fn request_with(messages: Vec<AnthropicMessage>, tools: Option<Vec<AnthropicTool>>, tool_choice: Option<Value>) -> AnthropicRequest {
        AnthropicRequest {
            model: None,
            messages,
            system: None,
            max_tokens: 256,
            temperature: None,
            top_p: None,
            stream: false,
            tools,
            tool_choice,
        }
    }

    #[test]
    fn anthropic_tool_use_and_tool_result_round_trip() {
        let mut request = request_with(
            vec![
                AnthropicMessage {
                    role: "user".to_owned(),
                    content: json!("12*7+5 等于多少？"),
                },
                AnthropicMessage {
                    role: "assistant".to_owned(),
                    content: json!([
                        {"type": "text", "text": "我来算一下。"},
                        {"type": "tool_use", "id": "toolu_1", "name": "calc", "input": {"expr": "12*7+5"}}
                    ]),
                },
                AnthropicMessage {
                    role: "user".to_owned(),
                    content: json!([
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "{\"value\":89}"}]},
                        {"type": "text", "text": "直接告诉我答案"}
                    ]),
                },
            ],
            Some(vec![AnthropicTool {
                name: "calc".to_owned(),
                description: Some("calculate".to_owned()),
                input_schema: Some(json!({
                    "type": "object",
                    "properties": {"expr": {"type": "string"}},
                    "required": ["expr"]
                })),
            }]),
            None,
        );
        request.system = Some(json!("你是助手。"));
        let worker = anthropic_worker_request(&request).unwrap();
        let tools = worker.tools.as_ref().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "calc");
        assert_eq!(tools[0]["function"]["parameters"]["required"][0], "expr");

        // system, user, assistant(tool_calls), tool, user
        assert_eq!(worker.messages.len(), 5);
        assert_eq!(worker.messages[0].role, "system");
        assert_eq!(worker.messages[0].content, "你是助手。");
        assert_eq!(worker.messages[1].role, "user");
        assert_eq!(worker.messages[2].role, "assistant");
        assert_eq!(worker.messages[2].content, "我来算一下。");
        let calls = worker.messages[2].tool_calls.as_ref().unwrap();
        assert_eq!(calls[0].id, "toolu_1");
        assert_eq!(calls[0].function.name, "calc");
        assert_eq!(calls[0].function.arguments, "{\"expr\":\"12*7+5\"}");
        assert_eq!(worker.messages[3].role, "tool");
        assert_eq!(worker.messages[3].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(worker.messages[3].content, "{\"value\":89}");
        assert_eq!(worker.messages[4].role, "user");
        assert_eq!(worker.messages[4].content, "直接告诉我答案");
    }

    #[test]
    fn anthropic_tool_choice_none_and_forced_tool_filtering() {
        let make = |tool_choice: Option<Value>| {
            request_with(
                vec![AnthropicMessage {
                    role: "user".to_owned(),
                    content: json!("hi"),
                }],
                Some(vec![
                    AnthropicTool {
                        name: "calc".to_owned(),
                        description: None,
                        input_schema: None,
                    },
                    AnthropicTool {
                        name: "now".to_owned(),
                        description: None,
                        input_schema: None,
                    },
                ]),
                tool_choice,
            )
        };
        let none = anthropic_worker_request(&make(Some(json!({"type": "none"})))).unwrap();
        assert!(none.tools.is_none());

        let forced =
            anthropic_worker_request(&make(Some(json!({"type": "tool", "name": "now"})))).unwrap();
        let tools = forced.tools.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], "now");
        // 未提供 input_schema 时补一个空 object schema
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
    }

    #[test]
    fn anthropic_max_tokens_is_clamped_and_errors_have_statuses() {
        let mut request = request_with(
            vec![AnthropicMessage {
                role: "user".to_owned(),
                content: json!("hi"),
            }],
            None,
            None,
        );
        request.max_tokens = 64_000;
        let worker = anthropic_worker_request(&request).unwrap();
        assert_eq!(worker.max_tokens, crate::protocol::MAX_COMPLETION_TOKENS);
        assert_eq!(worker.messages[0].content, DEFAULT_SYSTEM_PROMPT);

        request.max_tokens = 0;
        assert_eq!(
            anthropic_worker_request(&request).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        request.max_tokens = 16;
        request.messages[0].content = json!("x".repeat(MAX_PROMPT_BYTES + 1));
        assert_eq!(
            anthropic_worker_request(&request).unwrap_err().0,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }

    #[test]
    fn anthropic_response_blocks_maps_tool_calls_to_tool_use() {
        let calls = vec![ToolCall {
            id: "call_1".to_owned(),
            kind: "function".to_owned(),
            function: FunctionCall {
                name: "calc".to_owned(),
                arguments: "{\"expr\":\"1+1\"}".to_owned(),
            },
        }];
        let (blocks, stop) = anthropic_response_blocks("", &calls, 12, 256);
        assert_eq!(stop, "tool_use");
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "tool_use");
        assert_eq!(blocks[0]["id"], "call_1");
        assert_eq!(blocks[0]["name"], "calc");
        assert_eq!(blocks[0]["input"]["expr"], "1+1");

        let (blocks, stop) = anthropic_response_blocks("等于 2", &[], 10, 256);
        assert_eq!(stop, "end_turn");
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[0]["text"], "等于 2");

        let (_, stop) = anthropic_response_blocks("", &[], 256, 256);
        assert_eq!(stop, "max_tokens");
    }

    /// Parses `event:`/`data:` pairs out of an SSE body.
    fn events(body: &str) -> Vec<(String, Value)> {
        body.split("\n\n")
            .filter(|frame| !frame.trim().is_empty())
            .map(|frame| {
                let mut name = String::new();
                let mut data = Value::Null;
                for line in frame.lines() {
                    if let Some(value) = line.strip_prefix("event: ") {
                        name = value.to_owned();
                    } else if let Some(value) = line.strip_prefix("data: ") {
                        data = serde_json::from_str(value).unwrap();
                    }
                }
                (name, data)
            })
            .collect()
    }

    #[tokio::test]
    async fn message_stream_emits_text_then_tool_use_blocks() {
        let (client, response) = sse_channel();
        let mut writer = MessageStream::new(client.clone());
        assert!(writer.text("先"));
        assert!(writer.text("算。"));
        let calls = vec![ToolCall {
            id: "call_1".to_owned(),
            kind: "function".to_owned(),
            function: FunctionCall {
                name: "calc".to_owned(),
                arguments: "{\"expr\":\"1+1\"}".to_owned(),
            },
        }];
        assert!(writer.finish("", &calls, 5, 256));
        drop(writer);
        drop(client);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let events = events(std::str::from_utf8(&body).unwrap());
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            [
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(events[4].1["index"], 1);
        assert_eq!(events[4].1["content_block"]["type"], "tool_use");
        assert_eq!(events[5].1["delta"]["partial_json"], "{\"expr\":\"1+1\"}");
        assert_eq!(events[7].1["delta"]["stop_reason"], "tool_use");
    }

    #[tokio::test]
    async fn message_stream_always_has_a_content_block() {
        let (client, response) = sse_channel();
        let mut writer = MessageStream::new(client.clone());
        assert!(writer.finish("", &[], 0, 256));
        drop(writer);
        drop(client);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let events = events(std::str::from_utf8(&body).unwrap());
        assert_eq!(events[0].0, "content_block_start");
        assert_eq!(events[1].0, "content_block_stop");
        assert_eq!(events[2].1["delta"]["stop_reason"], "end_turn");
    }
}
