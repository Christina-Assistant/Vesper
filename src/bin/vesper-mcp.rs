//! Vesper MCP Server —— 把 Vesper API 包装成 Model Context Protocol 服务（stdio 传输）。
//!
//! 客户端（Claude Code、Cursor 等）通过 stdin/stdout 发送逐行 JSON-RPC 2.0 消息；
//! 本进程把请求转发到本机 Vesper API（默认 http://127.0.0.1:8000，可用 VESPER_API 覆盖）：
//!
//! 暴露的能力：
//! - tools：`search_knowledge`（知识库检索）、`ask_vesper`（调用本地 Vesper 模型的工具循环），
//!   以及 Vesper `/v1/tools` 动态列出的全部工具（`call_agent` / `call_agents` / `calc` /
//!   `now` / `list_files` / `read_file` / `write_file`）
//! - resources：`vesper://knowledge/documents/{id}`（知识库文档正文）
//! - prompts：`knowledge_answer`（先检索再作答的提示模板）
//!
//! 注意：stdout 是协议通道，日志只能写 stderr。
//!
//! 传输细节：
//! - 每个请求在独立的 task 中处理，慢请求（如 `ask_vesper`）不会阻塞 `ping` 等其他请求；
//!   所有响应经由同一个 channel 交给唯一的 stdout writer，保证每行一条完整消息；
//! - 支持 `notifications/cancelled`：按 `requestId` 中止仍在处理的请求，且不再发送响应；
//! - 支持 JSON-RPC 批量数组（批量中的请求不能单独取消）；
//! - 带 `id` 但没有 `method` 的消息（客户端发来的响应）直接忽略；
//! - 环境变量：`VESPER_API`（API 地址）、`VESPER_MCP_TIMEOUT_SECS`（HTTP 超时，默认 960 秒，长于编排的 900 秒预算）、
//!   `VESPER_API_TOKEN`（设置后以 `Authorization: Bearer <token>` 访问 API）。

use std::{
    collections::{HashMap, HashSet},
    env,
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Context, Result};
use reqwest::{Method, StatusCode};
use serde_json::{json, Value};
use tokio::{
    io::{AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader},
    sync::mpsc,
    task::JoinHandle,
};

const DEFAULT_API: &str = "http://127.0.0.1:8000";
const SERVER_NAME: &str = "vesper-mcp";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
const SUPPORTED_PROTOCOLS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];
const DEFAULT_PROTOCOL: &str = "2025-06-18";
const DOCUMENT_URI_PREFIX: &str = "vesper://knowledge/documents/";
const PROMPT_NAME: &str = "knowledge_answer";
/// Longer than the default `/v1/orchestrate` budget (`VESPER_ORCHESTRATE_BUDGET_SECS`, 900 s).
const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 960;
const BUILTIN_TOOLS: &[&str] = &["search_knowledge", "ask_vesper"];

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const INTERNAL_ERROR: i64 = -32603;

fn http_timeout_from_env() -> Duration {
    let secs = env::var("VESPER_MCP_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|secs| *secs > 0)
        .unwrap_or(DEFAULT_HTTP_TIMEOUT_SECS);
    Duration::from_secs(secs)
}

fn api_token_from_env() -> Option<String> {
    env::var("VESPER_API_TOKEN")
        .ok()
        .map(|token| token.trim().to_owned())
        .filter(|token| !token.is_empty())
}

fn error_response(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message.into() }
    })
}

/// 一条已分类的 JSON-RPC 消息。
#[derive(Debug)]
enum Incoming {
    Request {
        id: Value,
        method: String,
        params: Value,
    },
    Notification {
        method: String,
        params: Value,
    },
    /// 客户端发来的响应（有 `id` 没有 `method`）等无需处理的消息。
    Ignored,
    /// 非法请求，附带要发回的错误响应。
    Invalid(Value),
}

fn classify(message: Value) -> Incoming {
    let Value::Object(object) = message else {
        return Incoming::Invalid(error_response(
            Value::Null,
            INVALID_REQUEST,
            "Invalid Request: expected a JSON object",
        ));
    };
    let id = object.get("id").cloned();
    let valid_id = id
        .clone()
        .filter(|id| id.is_string() || id.is_number())
        .unwrap_or(Value::Null);
    match object.get("method") {
        Some(Value::String(method)) => match id {
            None => Incoming::Notification {
                method: method.clone(),
                params: object.get("params").cloned().unwrap_or(Value::Null),
            },
            Some(id) if id.is_string() || id.is_number() => Incoming::Request {
                id,
                method: method.clone(),
                params: object.get("params").cloned().unwrap_or_else(|| json!({})),
            },
            Some(_) => Incoming::Invalid(error_response(
                Value::Null,
                INVALID_REQUEST,
                "Invalid Request: id must be a string or a number",
            )),
        },
        Some(_) => Incoming::Invalid(error_response(
            valid_id,
            INVALID_REQUEST,
            "Invalid Request: method must be a string",
        )),
        None if id.is_some() => Incoming::Ignored,
        None => Incoming::Invalid(error_response(
            Value::Null,
            INVALID_REQUEST,
            "Invalid Request: missing method",
        )),
    }
}

/// 取消表的键：id 的 JSON 文本，所以数字 `1` 与字符串 `"1"` 不会混淆。
fn request_key(id: &Value) -> String {
    id.to_string()
}

#[derive(Debug)]
struct RpcError {
    code: i64,
    message: String,
}

impl RpcError {
    fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(INVALID_PARAMS, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(INTERNAL_ERROR, message)
    }
}

struct McpServer {
    api: String,
    client: reqwest::Client,
    token: Option<String>,
    /// 最近一次从 `/v1/tools` 拿到的工具名，用来区分「未知工具」和「工具执行失败」。
    known_tools: Mutex<HashSet<String>>,
}

impl McpServer {
    fn new(api: impl Into<String>) -> Self {
        Self::with_options(api, http_timeout_from_env(), api_token_from_env())
    }

    fn with_options(api: impl Into<String>, timeout: Duration, token: Option<String>) -> Self {
        Self {
            api: api.into().trim_end_matches('/').to_owned(),
            client: reqwest::Client::builder()
                .timeout(timeout)
                .build()
                .expect("failed to build HTTP client"),
            token,
            known_tools: Mutex::new(HashSet::new()),
        }
    }

    /// 处理一条 JSON-RPC 消息；通知与被忽略的消息返回 None。
    #[cfg(test)]
    async fn handle(&self, message: Value) -> Option<Value> {
        self.respond(classify(message)).await
    }

    async fn respond(&self, incoming: Incoming) -> Option<Value> {
        match incoming {
            Incoming::Request { id, method, params } => {
                Some(self.dispatch(id, &method, &params).await)
            }
            Incoming::Invalid(response) => Some(response),
            Incoming::Notification { .. } | Incoming::Ignored => None,
        }
    }

    async fn dispatch(&self, id: Value, method: &str, params: &Value) -> Value {
        let outcome = match method {
            "initialize" => Ok(self.initialize(params)),
            "ping" => Ok(json!({})),
            "tools/list" => self.tools_list().await,
            "tools/call" => self.tools_call(params).await,
            "resources/list" => self.resources_list().await,
            "resources/templates/list" => Ok(self.resource_templates()),
            "resources/read" => self.resources_read(params).await,
            "prompts/list" => Ok(self.prompts_list()),
            "prompts/get" => self.prompts_get(params),
            other => Err(RpcError::new(METHOD_NOT_FOUND, format!("Method not found: {other}"))),
        };
        match outcome {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err(error) => error_response(id, error.code, error.message),
        }
    }

    fn initialize(&self, params: &Value) -> Value {
        let requested = params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or("");
        let protocol = if SUPPORTED_PROTOCOLS.contains(&requested) {
            requested
        } else {
            DEFAULT_PROTOCOL
        };
        json!({
            "protocolVersion": protocol,
            "capabilities": {
                "tools": { "listChanged": false },
                "resources": {},
                "prompts": {}
            },
            "serverInfo": { "name": SERVER_NAME, "version": SERVER_VERSION },
            "instructions": "Vesper MCP Server：可检索本地知识库（search_knowledge）、调用本地 Vesper 模型（ask_vesper），并透传 Vesper 的服务端工具（call_agent / call_agents / calc / now / list_files / read_file / write_file）。"
        })
    }

    async fn api(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
    ) -> std::result::Result<Value, (StatusCode, String)> {
        let url = format!("{}{}", self.api, path);
        let mut request = self.client.request(method, &url);
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        if let Some(body) = body {
            request = request.json(&body);
        }
        let response = request.send().await.map_err(|error| {
            (
                StatusCode::BAD_GATEWAY,
                format!("Vesper API request failed ({url}): {error}"),
            )
        })?;
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        if !status.is_success() {
            let message = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|value| {
                    value["error"]["message"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| value["error"].as_str().map(str::to_owned))
                        .or_else(|| value.get("message").and_then(Value::as_str).map(str::to_owned))
                })
                .unwrap_or_else(|| text.chars().take(300).collect());
            return Err((status, format!("Vesper API HTTP {status}: {message}")));
        }
        serde_json::from_str(&text).map_err(|error| {
            (
                StatusCode::BAD_GATEWAY,
                format!("Vesper API returned invalid JSON: {error}"),
            )
        })
    }

    async fn tools_list(&self) -> std::result::Result<Value, RpcError> {
        let mut tools = vec![
            json!({
                "name": "search_knowledge",
                "description": "Search the local Vesper knowledge base (MySQL keyword/ngram full-text search) and return matching chunks with document title, heading and relevance score.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query, e.g. 'rayon 并行迭代' or 'Vesper 启动方式'" },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Maximum hits to return (default 4)" }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }),
            json!({
                "name": "ask_vesper",
                "description": "Ask the local Vesper model (Qwen2.5-Coder-1.5B + LoRA adapter, running its server-side tool loop) and return its final answer plus the tool steps it took. Slower and less capable than you; useful for local/private attempts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": { "type": "string", "description": "Question or task for the local Vesper model" },
                        "max_steps": { "type": "integer", "minimum": 1, "maximum": 8, "description": "Maximum tool-loop steps (default 4)" }
                    },
                    "required": ["prompt"],
                    "additionalProperties": false
                }
            }),
        ];
        match self.fetch_proxied_tools().await {
            Ok(proxied) => tools.extend(proxied),
            Err(message) => {
                eprintln!("[{SERVER_NAME}] could not list Vesper tools: {message}");
            }
        }
        Ok(json!({ "tools": tools }))
    }

    /// 拉取 Vesper `/v1/tools`，转换成 MCP 工具描述，并刷新已知工具名缓存。
    async fn fetch_proxied_tools(&self) -> std::result::Result<Vec<Value>, String> {
        let value = self
            .api(Method::GET, "/v1/tools", None)
            .await
            .map_err(|(_, message)| message)?;
        let mut tools: Vec<Value> = Vec::new();
        let mut names: HashSet<String> = HashSet::new();
        if let Some(list) = value["tools"].as_array() {
            for tool in list {
                let function = &tool["function"];
                let (Some(name), Some(description), Some(parameters)) = (
                    function["name"].as_str(),
                    function["description"].as_str(),
                    function["parameters"].as_object(),
                ) else {
                    continue;
                };
                if name.is_empty() || BUILTIN_TOOLS.contains(&name) || names.contains(name) {
                    continue;
                }
                names.insert(name.to_owned());
                tools.push(json!({
                    "name": name,
                    "description": description,
                    "inputSchema": parameters
                }));
            }
        }
        *self.known_tools.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = names;
        Ok(tools)
    }

    fn knows_tool(&self, name: &str) -> bool {
        self.known_tools
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains(name)
    }

    /// `Some(false)` 表示 Vesper 明确没有这个工具；API 不可达时返回 `None`（交给调用本身报错）。
    async fn proxied_tool_exists(&self, name: &str) -> Option<bool> {
        if self.knows_tool(name) {
            return Some(true);
        }
        match self.fetch_proxied_tools().await {
            Ok(_) => Some(self.knows_tool(name)),
            Err(_) => None,
        }
    }

    async fn tools_call(&self, params: &Value) -> std::result::Result<Value, RpcError> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| RpcError::invalid_params("tools/call requires a non-empty 'name'"))?;
        let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
        if !arguments.is_object() {
            return Err(RpcError::invalid_params("tools/call 'arguments' must be an object"));
        }
        let outcome = match name {
            "search_knowledge" => self.tool_search_knowledge(&arguments).await,
            "ask_vesper" => self.tool_ask_vesper(&arguments).await,
            other => {
                // MCP 规定未知工具是协议错误（-32602），而工具执行失败用 `isError: true`。
                if self.proxied_tool_exists(other).await == Some(false) {
                    return Err(RpcError::invalid_params(format!("Unknown tool: {other}")));
                }
                self.api(
                    Method::POST,
                    "/v1/tools/call",
                    Some(json!({ "name": other, "arguments": arguments })),
                )
                .await
                .map(|value| pretty(&value["result"]))
                .map_err(|(_, message)| message)
            }
        };
        Ok(match outcome {
            Ok(text) => json!({
                "content": [{ "type": "text", "text": text }],
                "isError": false
            }),
            Err(message) => json!({
                "content": [{ "type": "text", "text": message }],
                "isError": true
            }),
        })
    }

    async fn tool_search_knowledge(&self, arguments: &Value) -> std::result::Result<String, String> {
        let query = arguments
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|query| !query.is_empty())
            .ok_or_else(|| "search_knowledge requires a non-empty 'query' string".to_owned())?;
        let mut body = json!({ "query": query });
        if let Some(limit) = arguments.get("limit") {
            let Some(limit) = limit.as_u64().filter(|limit| (1..=10).contains(limit)) else {
                return Err("search_knowledge 'limit' must be an integer between 1 and 10".to_owned());
            };
            body["limit"] = json!(limit);
        }
        let hits = self
            .api(Method::POST, "/v1/knowledge/search", Some(body))
            .await
            .map_err(|(_, message)| message)?;
        let Some(list) = hits.as_array() else {
            return Err(format!("unexpected knowledge search response: {}", pretty(&hits)));
        };
        if list.is_empty() {
            return Ok(format!("没有在 Vesper 知识库中找到与「{query}」相关的内容。"));
        }
        let mut out = format!("在 Vesper 知识库中找到 {} 条与「{query}」相关的结果：\n", list.len());
        for (index, hit) in list.iter().enumerate() {
            let title = hit["title"].as_str().unwrap_or("(无标题)");
            let heading = hit["heading"].as_str().unwrap_or("");
            let source = hit["source"].as_str().unwrap_or("");
            let score = hit["score"].as_f64().unwrap_or(0.0);
            let content = hit["content"].as_str().unwrap_or("");
            out.push_str(&format!(
                "\n--- [{n}] {title}{heading_part} (score {score:.3}{source_part})\n{content}\n",
                n = index + 1,
                heading_part = if heading.is_empty() {
                    String::new()
                } else {
                    format!(" › {heading}")
                },
                source_part = if source.is_empty() {
                    String::new()
                } else {
                    format!(", source: {source}")
                },
            ));
        }
        Ok(out.trim_end().to_owned())
    }

    async fn tool_ask_vesper(&self, arguments: &Value) -> std::result::Result<String, String> {
        let prompt = arguments
            .get("prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|prompt| !prompt.is_empty())
            .ok_or_else(|| "ask_vesper requires a non-empty 'prompt' string".to_owned())?;
        let max_steps = match arguments.get("max_steps") {
            None | Some(Value::Null) => 4,
            Some(value) => value
                .as_u64()
                .filter(|steps| (1..=8).contains(steps))
                .ok_or_else(|| "ask_vesper 'max_steps' must be an integer between 1 and 8".to_owned())?,
        };
        let response = self
            .api(
                Method::POST,
                "/v1/agent",
                Some(json!({
                    "messages": [{ "role": "user", "content": prompt }],
                    "max_steps": max_steps,
                    "max_tokens": 512,
                    "temperature": 0.2
                })),
            )
            .await
            .map_err(|(_, message)| message)?;
        let content = response["content"].as_str().unwrap_or("").trim();
        let mut out = if content.is_empty() {
            "(本地 Vesper 模型没有给出最终回答)".to_owned()
        } else {
            content.to_owned()
        };
        if let Some(steps) = response["steps"].as_array() {
            if !steps.is_empty() {
                out.push_str("\n\n[工具步骤]");
                for (index, step) in steps.iter().enumerate() {
                    let tool = step["tool"].as_str().unwrap_or("?");
                    let summary = step["result"]["text"]
                        .as_str()
                        .map(|text| text.chars().take(200).collect::<String>())
                        .or_else(|| {
                            step["result"]["error"]
                                .as_str()
                                .map(|error| format!("error: {error}"))
                        })
                        .unwrap_or_else(|| pretty(&step["result"]).chars().take(200).collect());
                    out.push_str(&format!("\n{}. {tool}: {summary}", index + 1));
                }
            }
        }
        Ok(out)
    }

    async fn resources_list(&self) -> std::result::Result<Value, RpcError> {
        let value = self
            .api(Method::GET, "/v1/knowledge/documents", None)
            .await
            .map_err(|(_, message)| RpcError::internal(message))?;
        let mut resources = Vec::new();
        if let Some(documents) = value["documents"].as_array() {
            for document in documents {
                let Some(id) = document["id"].as_u64() else {
                    continue;
                };
                let title = document["title"].as_str().unwrap_or("(无标题)");
                let source = document["source"].as_str().unwrap_or("");
                let chunks = document["chunks"].as_u64().unwrap_or(0);
                let mut description = format!("{chunks} 个知识块");
                if !source.is_empty() {
                    description.push_str(&format!(" · {source}"));
                }
                resources.push(json!({
                    "uri": format!("{DOCUMENT_URI_PREFIX}{id}"),
                    "name": title,
                    "description": description,
                    "mimeType": "text/markdown"
                }));
            }
        }
        Ok(json!({ "resources": resources }))
    }

    fn resource_templates(&self) -> Value {
        json!({
            "resourceTemplates": [{
                "uriTemplate": format!("{DOCUMENT_URI_PREFIX}{{id}}"),
                "name": "knowledge-document",
                "description": "Vesper 知识库中的一篇文档（按 id），以 Markdown 返回全部知识块。",
                "mimeType": "text/markdown"
            }]
        })
    }

    async fn resources_read(&self, params: &Value) -> std::result::Result<Value, RpcError> {
        let uri = params
            .get("uri")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid_params("resources/read requires 'uri'"))?;
        let Some(id) = uri.strip_prefix(DOCUMENT_URI_PREFIX).and_then(|rest| rest.parse::<u64>().ok())
        else {
            return Err(RpcError::new(-32002, format!("Resource not found: {uri}")));
        };
        let value = self
            .api(Method::GET, &format!("/v1/knowledge/documents/{id}"), None)
            .await
            .map_err(|(status, message)| {
                if status == StatusCode::NOT_FOUND {
                    RpcError::new(-32002, format!("Resource not found: {uri}"))
                } else {
                    RpcError::internal(message)
                }
            })?;
        let document = &value["document"];
        let title = document["title"].as_str().unwrap_or("(无标题)");
        let source = document["source"].as_str().unwrap_or("");
        let mut markdown = format!("# {title}\n\n- source: {source}\n");
        if let Some(chunks) = value["chunks"].as_array() {
            markdown.push_str(&format!("- chunks: {}\n", chunks.len()));
            for (index, chunk) in chunks.iter().enumerate() {
                let heading = chunk["heading"].as_str().unwrap_or("").trim();
                if heading.is_empty() {
                    markdown.push_str(&format!("\n## chunk {}\n", index + 1));
                } else {
                    markdown.push_str(&format!("\n## {heading}\n"));
                }
                markdown.push_str(chunk["content"].as_str().unwrap_or("").trim());
                markdown.push('\n');
            }
        }
        Ok(json!({
            "contents": [{ "uri": uri, "mimeType": "text/markdown", "text": markdown }]
        }))
    }

    fn prompts_list(&self) -> Value {
        json!({
            "prompts": [{
                "name": PROMPT_NAME,
                "description": "用 Vesper 知识库回答问题：要求先检索知识库再作答，检索不到时明确说明。",
                "arguments": [
                    { "name": "question", "description": "用户的问题", "required": true }
                ]
            }]
        })
    }

    fn prompts_get(&self, params: &Value) -> std::result::Result<Value, RpcError> {
        let name = params.get("name").and_then(Value::as_str).unwrap_or("");
        if name != PROMPT_NAME {
            return Err(RpcError::invalid_params(format!("Unknown prompt: {name}")));
        }
        let question = params
            .get("arguments")
            .and_then(|arguments| arguments.get("question"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|question| !question.is_empty())
            .ok_or_else(|| RpcError::invalid_params("prompt argument 'question' is required"))?;
        Ok(json!({
            "description": "Vesper 知识库问答",
            "messages": [{
                "role": "user",
                "content": {
                    "type": "text",
                    "text": format!(
                        "请先调用 search_knowledge 工具检索 Vesper 知识库中与下面的问题相关的内容，再基于检索结果作答；如果知识库中没有相关内容，请明确说明，不要编造。\n\n问题：{question}"
                    )
                }
            }]
        }))
    }
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

type InFlight = Arc<Mutex<HashMap<String, (u64, JoinHandle<()>)>>>;

/// 一条 stdio 连接：读循环把每个请求派发到独立 task，响应统一经 `out` 写出。
struct Session {
    server: Arc<McpServer>,
    out: mpsc::UnboundedSender<Value>,
    in_flight: InFlight,
    next_seq: u64,
}

impl Session {
    fn new(server: Arc<McpServer>, out: mpsc::UnboundedSender<Value>) -> Self {
        Self {
            server,
            out,
            in_flight: Arc::default(),
            next_seq: 0,
        }
    }

    fn send(&self, message: Value) {
        // writer 已退出（stdout 关闭）时没有地方可写，丢弃即可。
        let _ = self.out.send(message);
    }

    /// 处理 stdin 上的一行（已去掉首尾空白、非空）。
    fn accept(&mut self, line: &str) {
        let message = match serde_json::from_str::<Value>(line) {
            Ok(message) => message,
            Err(error) => {
                self.send(error_response(
                    Value::Null,
                    PARSE_ERROR,
                    format!("Parse error: {error}"),
                ));
                return;
            }
        };
        match message {
            Value::Array(items) => self.accept_batch(items),
            message => match classify(message) {
                Incoming::Request { id, method, params } => {
                    let key = request_key(&id);
                    self.spawn_tracked(key, Incoming::Request { id, method, params });
                }
                Incoming::Notification { method, params } => self.notify(&method, &params),
                Incoming::Ignored => {}
                Incoming::Invalid(response) => self.send(response),
            },
        }
    }

    fn accept_batch(&mut self, items: Vec<Value>) {
        if items.is_empty() {
            self.send(error_response(
                Value::Null,
                INVALID_REQUEST,
                "Invalid Request: empty batch",
            ));
            return;
        }
        let mut work = Vec::new();
        for item in items {
            match classify(item) {
                Incoming::Notification { method, params } => self.notify(&method, &params),
                Incoming::Ignored => {}
                other => work.push(other),
            }
        }
        if work.is_empty() {
            return; // 全是通知 / 响应：按 JSON-RPC 规定不回任何内容
        }
        let server = Arc::clone(&self.server);
        // 键不是任何 id 的 JSON 文本（字符串 id 序列化后带引号），不会被 cancelled 误中。
        let key = format!("batch#{}", self.next_seq + 1);
        self.spawn_task(key, async move {
            let mut set = tokio::task::JoinSet::new();
            for (index, incoming) in work.into_iter().enumerate() {
                let server = Arc::clone(&server);
                set.spawn(async move { (index, server.respond(incoming).await) });
            }
            let mut responses = Vec::new();
            while let Some(joined) = set.join_next().await {
                if let Ok((index, Some(response))) = joined {
                    responses.push((index, response));
                }
            }
            responses.sort_by_key(|(index, _)| *index);
            if responses.is_empty() {
                None
            } else {
                Some(Value::Array(
                    responses.into_iter().map(|(_, response)| response).collect(),
                ))
            }
        });
    }

    fn spawn_tracked(&mut self, key: String, incoming: Incoming) {
        let server = Arc::clone(&self.server);
        self.spawn_task(key, async move { server.respond(incoming).await });
    }

    /// 启动 task 并登记到取消表。task 完成后先移除自己那一项（id 被复用时不误删新请求），
    /// 再发送响应，所以收到响应时该请求已不在取消表里。
    fn spawn_task(
        &mut self,
        key: String,
        work: impl std::future::Future<Output = Option<Value>> + Send + 'static,
    ) {
        self.next_seq += 1;
        let seq = self.next_seq;
        let in_flight = Arc::clone(&self.in_flight);
        let out = self.out.clone();
        let task_key = key.clone();
        // 先拿锁再 spawn：task 结束时的移除一定发生在登记之后。
        let mut table = lock(&self.in_flight);
        let handle = tokio::spawn(async move {
            let response = work.await;
            {
                let mut table = lock(&in_flight);
                if table.get(&task_key).map_or(false, |(entry_seq, _)| *entry_seq == seq) {
                    table.remove(&task_key);
                }
            }
            if let Some(response) = response {
                let _ = out.send(response);
            }
        });
        table.insert(key, (seq, handle));
    }

    fn notify(&self, method: &str, params: &Value) {
        if method != "notifications/cancelled" {
            return; // notifications/initialized 等无需处理
        }
        let Some(request_id) = params.get("requestId") else {
            return;
        };
        let removed = lock(&self.in_flight).remove(&request_key(request_id));
        if let Some((_, handle)) = removed {
            handle.abort();
            let reason = params.get("reason").and_then(Value::as_str).unwrap_or("");
            eprintln!("[{SERVER_NAME}] cancelled request {request_id} {reason}");
        }
    }

    #[cfg(test)]
    fn in_flight_len(&self) -> usize {
        lock(&self.in_flight).len()
    }

    /// stdin 关闭：中止所有未完成的请求，让 writer 在 channel 关闭后退出。
    fn shutdown(self) {
        for (_, (_, handle)) in lock(&self.in_flight).drain() {
            handle.abort();
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

async fn write_loop(
    mut messages: mpsc::UnboundedReceiver<Value>,
    mut writer: impl AsyncWrite + Unpin,
) -> Result<()> {
    while let Some(message) = messages.recv().await {
        let mut payload = serde_json::to_string(&message)?;
        payload.push('\n');
        writer.write_all(payload.as_bytes()).await?;
        writer.flush().await?;
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let api = env::var("VESPER_API").unwrap_or_else(|_| DEFAULT_API.to_owned());
    eprintln!("[{SERVER_NAME}] proxying Vesper API at {api}");
    let server = Arc::new(McpServer::new(api));

    let (sender, receiver) = mpsc::unbounded_channel();
    let writer = tokio::spawn(write_loop(receiver, tokio::io::stdout()));
    let mut session = Session::new(server, sender);

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Some(line) = lines.next_line().await.context("failed to read stdin")? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        session.accept(trimmed);
    }
    session.shutdown();
    writer.await.context("stdout writer task failed")?
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{extract::Path as AxumPath, routing::get, routing::post, Json, Router};

    async fn start_mock_api() -> String {
        let app = Router::new()
            .route(
                "/v1/tools",
                get(|| async {
                    let simple = |name: &str| {
                        json!({
                            "type": "function",
                            "function": {
                                "name": name,
                                "description": format!("{name} tool"),
                                "parameters": { "type": "object", "properties": {} }
                            }
                        })
                    };
                    Json(json!({
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "calc",
                                "description": "计算算式",
                                "parameters": {
                                    "type": "object",
                                    "properties": { "expr": { "type": "string" } },
                                    "required": ["expr"]
                                }
                            }
                        }, simple("broken"), simple("slow")]
                    }))
                }),
            )
            .route(
                "/v1/tools/call",
                post(|Json(body): Json<Value>| async move {
                    match body["name"].as_str().unwrap_or("") {
                        "calc" => (
                            axum::http::StatusCode::OK,
                            Json(json!({ "name": "calc", "result": { "value": 42.0 } })),
                        ),
                        "broken" => (
                            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({ "error": { "message": "tool exploded" } })),
                        ),
                        "slow" => {
                            tokio::time::sleep(Duration::from_secs(30)).await;
                            (
                                axum::http::StatusCode::OK,
                                Json(json!({ "name": "slow", "result": "late" })),
                            )
                        }
                        other => (
                            axum::http::StatusCode::BAD_REQUEST,
                            Json(json!({ "error": { "message": format!("unknown tool: {other}") } })),
                        ),
                    }
                }),
            )
            .route(
                "/v1/knowledge/search",
                post(|Json(body): Json<Value>| async move {
                    assert_eq!(body["query"], "rayon");
                    Json(json!([{
                        "document_id": 7,
                        "title": "Rayon 笔记",
                        "source": "https://example.com/rayon.md",
                        "chunk_index": 2,
                        "heading": "并行迭代",
                        "content": "rayon 用 par_iter() 并行迭代",
                        "score": 0.831
                    }]))
                }),
            )
            .route(
                "/v1/knowledge/documents",
                get(|| async {
                    Json(json!({
                        "documents": [{
                            "id": 7,
                            "title": "Rayon 笔记",
                            "source": "https://example.com/rayon.md",
                            "chunks": 2,
                            "created_at": 1,
                            "updated_at": 2
                        }],
                        "total_documents": 1,
                        "total_chunks": 2
                    }))
                }),
            )
            .route(
                "/v1/knowledge/documents/{id}",
                get(|AxumPath(id): AxumPath<u64>| async move {
                    if id != 7 {
                        return (
                            axum::http::StatusCode::NOT_FOUND,
                            Json(json!({ "error": { "message": "knowledge document not found" } })),
                        );
                    }
                    (
                        axum::http::StatusCode::OK,
                        Json(json!({
                            "document": { "id": 7, "title": "Rayon 笔记", "source": "https://example.com/rayon.md", "chunks": 2 },
                            "chunks": [
                                { "chunk_index": 0, "heading": "安装", "content": "cargo add rayon" },
                                { "chunk_index": 1, "heading": null, "content": "正文内容" }
                            ]
                        })),
                    )
                }),
            )
            .route(
                "/v1/agent",
                post(|Json(body): Json<Value>| async move {
                    assert_eq!(body["messages"][0]["content"], "1+1 等于几");
                    Json(json!({
                        "content": "本地模型的回答：2",
                        "stop_reason": "stop",
                        "steps": [{
                            "tool": "calc",
                            "arguments": { "expr": "1+1" },
                            "result": { "expr": "1+1", "value": 2.0 }
                        }]
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{address}")
    }

    async fn call(server: &McpServer, message: Value) -> Value {
        server
            .handle(message)
            .await
            .expect("request with id must get a response")
    }

    #[tokio::test]
    async fn initialize_negotiates_protocol_and_advertises_capabilities() {
        let server = McpServer::new("http://127.0.0.1:1");
        let response = call(
            &server,
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}),
        )
        .await;
        assert_eq!(response["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(response["result"]["serverInfo"]["name"], "vesper-mcp");
        assert!(response["result"]["capabilities"]["tools"].is_object());
        assert!(response["result"]["capabilities"]["resources"].is_object());

        let response = call(
            &server,
            json!({"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}),
        )
        .await;
        assert_eq!(response["result"]["protocolVersion"], DEFAULT_PROTOCOL);

        // 通知（没有 id）不产生响应
        assert!(server
            .handle(json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
            .await
            .is_none());
    }

    #[tokio::test]
    async fn unknown_method_returns_method_not_found() {
        let server = McpServer::new("http://127.0.0.1:1");
        let response = call(&server, json!({"jsonrpc":"2.0","id":9,"method":"bogus/method"})).await;
        assert_eq!(response["error"]["code"], -32601);
    }

    #[tokio::test]
    async fn tools_list_includes_builtin_and_proxied_tools() {
        let api = start_mock_api().await;
        let server = McpServer::new(api);
        let response = call(&server, json!({"jsonrpc":"2.0","id":1,"method":"tools/list"})).await;
        let names: Vec<_> = response["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["name"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(names, vec!["search_knowledge", "ask_vesper", "calc", "broken", "slow"]);
        let calc = &response["result"]["tools"][2];
        assert_eq!(calc["description"], "计算算式");
        assert_eq!(calc["inputSchema"]["required"][0], "expr");
    }

    #[tokio::test]
    async fn tools_list_without_api_keeps_local_tools() {
        let server = McpServer::new("http://127.0.0.1:1");
        let response = call(&server, json!({"jsonrpc":"2.0","id":1,"method":"tools/list"})).await;
        let names: Vec<_> = response["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["name"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(names, vec!["search_knowledge", "ask_vesper"]);
    }

    #[tokio::test]
    async fn tools_call_search_knowledge_formats_hits() {
        let api = start_mock_api().await;
        let server = McpServer::new(api);
        let response = call(
            &server,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"search_knowledge","arguments":{"query":"rayon"}}}),
        )
        .await;
        assert_eq!(response["result"]["isError"], false);
        let text = response["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Rayon 笔记 › 并行迭代"));
        assert!(text.contains("par_iter()"));
        assert!(text.contains("0.831"));
    }

    #[tokio::test]
    async fn tools_call_proxies_vesper_tools_and_surfaces_errors() {
        let api = start_mock_api().await;
        let server = McpServer::new(api);

        let response = call(
            &server,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"calc","arguments":{"expr":"6*7"}}}),
        )
        .await;
        assert_eq!(response["result"]["isError"], false);
        assert!(response["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("42.0"));

        // 工具存在但执行失败：工具结果里的 isError。
        let response = call(
            &server,
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"broken","arguments":{}}}),
        )
        .await;
        assert_eq!(response["result"]["isError"], true);
        assert!(response["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("tool exploded"));

        // 未知工具：协议错误 -32602。
        let response = call(
            &server,
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"nope","arguments":{}}}),
        )
        .await;
        assert_eq!(response["error"]["code"], INVALID_PARAMS);
        assert!(response["error"]["message"].as_str().unwrap().contains("nope"));
        assert!(response.get("result").is_none());
    }

    #[tokio::test]
    async fn tools_call_falls_through_when_tool_list_is_unreachable() {
        let server = McpServer::with_options("http://127.0.0.1:1", Duration::from_secs(5), None);
        let response = call(
            &server,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"calc","arguments":{}}}),
        )
        .await;
        // 无法确认工具是否存在时不报 -32602，而是返回调用失败。
        assert_eq!(response["result"]["isError"], true);
    }

    #[test]
    fn messages_are_classified_per_json_rpc() {
        assert!(matches!(
            classify(json!({"jsonrpc":"2.0","id":1,"method":"ping"})),
            Incoming::Request { .. }
        ));
        assert!(matches!(
            classify(json!({"jsonrpc":"2.0","method":"notifications/initialized"})),
            Incoming::Notification { .. }
        ));
        // 客户端发来的响应：忽略。
        assert!(matches!(
            classify(json!({"jsonrpc":"2.0","id":1,"result":{}})),
            Incoming::Ignored
        ));
        for invalid in [
            json!(42),
            json!({"jsonrpc":"2.0"}),
            json!({"jsonrpc":"2.0","id":null,"method":"ping"}),
            json!({"jsonrpc":"2.0","id":{"x":1},"method":"ping"}),
            json!({"jsonrpc":"2.0","id":7,"method":5}),
        ] {
            let Incoming::Invalid(response) = classify(invalid.clone()) else {
                panic!("{invalid} must be invalid");
            };
            assert_eq!(response["error"]["code"], INVALID_REQUEST, "{invalid}");
        }
        let Incoming::Invalid(response) = classify(json!({"jsonrpc":"2.0","id":7,"method":5})) else {
            unreachable!()
        };
        assert_eq!(response["id"], 7);
        assert_eq!(request_key(&json!(1)), "1");
        assert_ne!(request_key(&json!(1)), request_key(&json!("1")));
    }

    async fn next_message(receiver: &mut mpsc::UnboundedReceiver<Value>) -> Value {
        tokio::time::timeout(Duration::from_secs(10), receiver.recv())
            .await
            .expect("timed out waiting for a response")
            .expect("writer channel closed")
    }

    #[tokio::test]
    async fn session_runs_requests_concurrently_and_honors_cancellation() {
        let api = start_mock_api().await;
        let server = Arc::new(McpServer::with_options(api, Duration::from_secs(60), None));
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let mut session = Session::new(server, sender);

        session.accept(r#"{"jsonrpc":"2.0","id":"slow-1","method":"tools/call","params":{"name":"slow","arguments":{}}}"#);
        session.accept(r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#);
        // 慢请求还在跑，ping 先得到响应。
        let pong = next_message(&mut receiver).await;
        assert_eq!(pong["id"], 2);
        assert_eq!(session.in_flight_len(), 1);

        session.accept(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"slow-1","reason":"test"}}"#);
        assert_eq!(session.in_flight_len(), 0);

        // 同步产生的错误响应按顺序写出。
        session.accept("{not json");
        session.accept(r#"{"jsonrpc":"2.0","id":5,"result":{}}"#);
        session.accept("[]");
        session.accept("42");
        let parse_error = next_message(&mut receiver).await;
        assert_eq!(parse_error["error"]["code"], PARSE_ERROR);
        assert!(parse_error["id"].is_null());
        let empty_batch = next_message(&mut receiver).await;
        assert_eq!(empty_batch["error"]["code"], INVALID_REQUEST);
        assert!(empty_batch["id"].is_null());
        let not_object = next_message(&mut receiver).await;
        assert_eq!(not_object["error"]["code"], INVALID_REQUEST);

        // 批量：通知不产生响应，其余按原顺序放进一个数组。
        session.accept(r#"[{"jsonrpc":"2.0","id":3,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/initialized"},{"jsonrpc":"2.0","id":4,"method":"bogus"}]"#);
        let batch = next_message(&mut receiver).await;
        let batch = batch.as_array().expect("batch response must be an array");
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0]["id"], 3);
        assert_eq!(batch[1]["id"], 4);
        assert_eq!(batch[1]["error"]["code"], METHOD_NOT_FOUND);

        // 只有通知的批量不回任何内容；之后的请求照常响应，被取消的慢请求始终没有响应。
        session.accept(r#"[{"jsonrpc":"2.0","method":"notifications/initialized"}]"#);
        session.accept(r#"{"jsonrpc":"2.0","id":6,"method":"ping"}"#);
        assert_eq!(next_message(&mut receiver).await["id"], 6);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(receiver.try_recv().is_err());

        session.shutdown();
    }

    #[tokio::test]
    async fn write_loop_emits_one_line_per_message() {
        let (sender, receiver) = mpsc::unbounded_channel();
        sender.send(json!({"id":1})).unwrap();
        sender.send(json!([{"id":2},{"id":3}])).unwrap();
        drop(sender);
        let mut buffer: Vec<u8> = Vec::new();
        write_loop(receiver, &mut buffer).await.unwrap();
        let text = String::from_utf8(buffer).unwrap();
        assert_eq!(text, "{\"id\":1}\n[{\"id\":2},{\"id\":3}]\n");
    }

    #[tokio::test]
    async fn api_token_is_sent_as_bearer_auth() {
        let app = Router::new().route(
            "/v1/tools",
            get(|headers: axum::http::HeaderMap| async move {
                let authorized = headers
                    .get("authorization")
                    .and_then(|value| value.to_str().ok())
                    == Some("Bearer s3cret");
                if !authorized {
                    return (
                        axum::http::StatusCode::UNAUTHORIZED,
                        Json(json!({ "error": { "message": "missing token" } })),
                    );
                }
                (
                    axum::http::StatusCode::OK,
                    Json(json!({
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "secret_tool",
                                "description": "only with a token",
                                "parameters": { "type": "object" }
                            }
                        }]
                    })),
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let api = format!("http://{address}");

        let tool_names = |response: Value| -> Vec<String> {
            response["result"]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .map(|tool| tool["name"].as_str().unwrap().to_owned())
                .collect()
        };
        let request = json!({"jsonrpc":"2.0","id":1,"method":"tools/list"});

        let with_token =
            McpServer::with_options(api.clone(), Duration::from_secs(5), Some("s3cret".to_owned()));
        let names = tool_names(call(&with_token, request.clone()).await);
        assert_eq!(names, vec!["search_knowledge", "ask_vesper", "secret_tool"]);

        let without_token = McpServer::with_options(api, Duration::from_secs(5), None);
        let names = tool_names(call(&without_token, request).await);
        assert_eq!(names, vec!["search_knowledge", "ask_vesper"]);
    }

    #[tokio::test]
    async fn tools_call_ask_vesper_includes_answer_and_steps() {
        let api = start_mock_api().await;
        let server = McpServer::new(api);
        let response = call(
            &server,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ask_vesper","arguments":{"prompt":"1+1 等于几"}}}),
        )
        .await;
        assert_eq!(response["result"]["isError"], false);
        let text = response["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("本地模型的回答：2"));
        assert!(text.contains("[工具步骤]"));
        assert!(text.contains("calc"));
    }

    #[tokio::test]
    async fn resources_list_and_read_document() {
        let api = start_mock_api().await;
        let server = McpServer::new(api);

        let listed = call(&server, json!({"jsonrpc":"2.0","id":1,"method":"resources/list"})).await;
        assert_eq!(listed["result"]["resources"][0]["uri"], "vesper://knowledge/documents/7");
        assert_eq!(listed["result"]["resources"][0]["name"], "Rayon 笔记");

        let read = call(
            &server,
            json!({"jsonrpc":"2.0","id":2,"method":"resources/read","params":{"uri":"vesper://knowledge/documents/7"}}),
        )
        .await;
        let text = read["result"]["contents"][0]["text"].as_str().unwrap();
        assert!(text.starts_with("# Rayon 笔记"));
        assert!(text.contains("## 安装"));
        assert!(text.contains("cargo add rayon"));
        assert!(text.contains("## chunk 2"));

        let missing = call(
            &server,
            json!({"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"vesper://knowledge/documents/404"}}),
        )
        .await;
        assert_eq!(missing["error"]["code"], -32002);
    }

    #[tokio::test]
    async fn prompts_get_builds_knowledge_question_message() {
        let server = McpServer::new("http://127.0.0.1:1");
        let listed = call(&server, json!({"jsonrpc":"2.0","id":1,"method":"prompts/list"})).await;
        assert_eq!(listed["result"]["prompts"][0]["name"], PROMPT_NAME);

        let fetched = call(
            &server,
            json!({"jsonrpc":"2.0","id":2,"method":"prompts/get","params":{"name":PROMPT_NAME,"arguments":{"question":"Rayon 是什么"}}}),
        )
        .await;
        let text = fetched["result"]["messages"][0]["content"]["text"].as_str().unwrap();
        assert!(text.contains("search_knowledge"));
        assert!(text.contains("Rayon 是什么"));

        let missing = call(
            &server,
            json!({"jsonrpc":"2.0","id":3,"method":"prompts/get","params":{"name":PROMPT_NAME,"arguments":{}}}),
        )
        .await;
        assert_eq!(missing["error"]["code"], -32602);
    }
}
