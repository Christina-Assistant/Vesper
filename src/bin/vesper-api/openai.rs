//! `/v1/chat/completions` (OpenAI Chat Completions), including `stream: true`.

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::knowledge_api::augment_with_knowledge;
use crate::protocol::{
    api_error, append_tool_answer_hint, effective_tools, new_id, openai_finish_reason,
    unix_timestamp, validate_chat_messages, ApiError, ChatMessage, SamplingParams, ToolCall,
};
use crate::streaming::{await_start, drive_generation, sse_channel, GenEvent, SseSender};
use crate::tool_parse::parse_tool_calls;
use crate::worker::{WorkerError, WorkerRequest};
use crate::AppState;

const DEFAULT_MAX_TOKENS: u32 = 256;

#[derive(Debug, Deserialize, Serialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Newer OpenAI clients send this instead of `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<Value>,
}

#[derive(Serialize)]
struct ChatCompletion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
}

#[derive(Serialize)]
struct ChatChoice {
    index: u8,
    message: ChatMessage,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

impl Usage {
    fn new(prompt_tokens: u32, completion_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }
}

fn worker_error(error: &WorkerError) -> ApiError {
    eprintln!("Model worker error: {error}");
    api_error(error.status(), &error.to_string())
}

pub async fn chat_completions(
    State(state): State<AppState>,
    Json(request): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let Some(worker) = state.worker.as_ref() else {
        return Err(api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Chat Completions are unavailable when VESPER_BACKEND=openai",
        ));
    };
    validate_chat_messages(&request.messages).map_err(|(status, message)| api_error(status, &message))?;
    let sampling = SamplingParams::resolve(
        request.max_completion_tokens.or(request.max_tokens),
        DEFAULT_MAX_TOKENS,
        request.temperature,
        request.top_p,
    )
    .map_err(|message| api_error(StatusCode::BAD_REQUEST, &message))?;

    let tools = effective_tools(request.tools.as_ref(), request.tool_choice.as_ref());
    let tools_enabled = tools.is_some();
    let mut messages = request.messages;
    augment_with_knowledge(state.knowledge.as_ref(), &mut messages).await;
    append_tool_answer_hint(&mut messages);
    let worker_request = WorkerRequest {
        messages,
        max_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        tools,
    };
    let model = request.model.unwrap_or_else(|| "vesper".to_owned());

    if request.stream {
        let include_usage = request
            .stream_options
            .as_ref()
            .and_then(|options| options.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mut frames = worker.submit(worker_request).map_err(|error| worker_error(&error))?;
        let input_tokens = await_start(&mut frames)
            .await
            .map_err(|error| worker_error(&error))?;
        let (client, response) = sse_channel();
        let stream = ChunkStream {
            client: client.clone(),
            id: new_id("chatcmpl"),
            created: unix_timestamp(),
            model,
        };
        let max_tokens = sampling.max_tokens;
        tokio::spawn(async move {
            if !stream.send(json!({"role": "assistant", "content": ""}), None) {
                return;
            }
            drive_generation(frames, tools_enabled, &client, |event| match event {
                GenEvent::Text(text) => stream.send(json!({ "content": text }), None),
                GenEvent::Finish {
                    tail,
                    calls,
                    completion_tokens,
                } => {
                    if !tail.is_empty() && !stream.send(json!({ "content": tail }), None) {
                        return false;
                    }
                    if !calls.is_empty() && !stream.send(json!({ "tool_calls": tool_call_deltas(&calls) }), None) {
                        return false;
                    }
                    let finish = openai_finish_reason(!calls.is_empty(), completion_tokens, max_tokens);
                    if !stream.send(json!({}), Some(finish)) {
                        return false;
                    }
                    if include_usage {
                        let mut chunk = stream.chunk(Vec::new());
                        chunk["usage"] = json!(Usage::new(input_tokens, completion_tokens));
                        if !stream.client.event(None, &chunk) {
                            return false;
                        }
                    }
                    stream.client.raw("data: [DONE]\n\n".to_owned())
                }
                GenEvent::Error(error) => {
                    stream.client.event(
                        None,
                        &json!({ "error": { "message": error.to_string(), "type": "server_error" } }),
                    );
                    stream.client.raw("data: [DONE]\n\n".to_owned())
                }
            })
            .await;
        });
        return Ok(response);
    }

    let generation = worker
        .generate(worker_request)
        .await
        .map_err(|error| worker_error(&error))?;
    // Tool calls are only parsed when the request offered tools; otherwise JSON-looking
    // answers (e.g. `{"name": ...}` examples) used to be turned into tool calls.
    let (content, tool_calls) = if tools_enabled {
        parse_tool_calls(&generation.text)
    } else {
        (generation.text.clone(), Vec::new())
    };
    let finish_reason = openai_finish_reason(
        !tool_calls.is_empty(),
        generation.completion_tokens,
        sampling.max_tokens,
    );
    let mut message = ChatMessage::text("assistant", content);
    if !tool_calls.is_empty() {
        message.tool_calls = Some(tool_calls);
    }
    Ok(Json(ChatCompletion {
        id: new_id("chatcmpl"),
        object: "chat.completion",
        created: unix_timestamp(),
        model,
        choices: vec![ChatChoice {
            index: 0,
            message,
            finish_reason,
        }],
        usage: Usage::new(generation.input_tokens, generation.completion_tokens),
    })
    .into_response())
}

/// Builds `chat.completion.chunk` frames for one streamed completion.
struct ChunkStream {
    client: SseSender,
    id: String,
    created: u64,
    model: String,
}

impl ChunkStream {
    fn chunk(&self, choices: Vec<Value>) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices,
        })
    }

    fn send(&self, delta: Value, finish_reason: Option<&str>) -> bool {
        let chunk = self.chunk(vec![json!({
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        })]);
        self.client.event(None, &chunk)
    }
}

fn tool_call_deltas(calls: &[ToolCall]) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(index, call)| {
            json!({
                "index": index,
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::FunctionCall;

    #[test]
    fn tool_call_deltas_carry_index_and_arguments() {
        let calls = vec![ToolCall {
            id: "call_1".to_owned(),
            kind: "function".to_owned(),
            function: FunctionCall {
                name: "calc".to_owned(),
                arguments: "{\"expr\":\"1+1\"}".to_owned(),
            },
        }];
        let deltas = tool_call_deltas(&calls);
        assert_eq!(deltas[0]["index"], 0);
        assert_eq!(deltas[0]["id"], "call_1");
        assert_eq!(deltas[0]["function"]["arguments"], "{\"expr\":\"1+1\"}");
    }

    #[test]
    fn chat_request_accepts_max_completion_tokens_and_stream_options() {
        let request: ChatRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 2048,
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .unwrap();
        assert!(request.stream);
        let sampling = SamplingParams::resolve(
            request.max_completion_tokens.or(request.max_tokens),
            DEFAULT_MAX_TOKENS,
            None,
            None,
        )
        .unwrap();
        assert_eq!(sampling.max_tokens, crate::protocol::MAX_COMPLETION_TOKENS);
    }
}
