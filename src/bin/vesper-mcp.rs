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

use std::{env, time::Duration};

use anyhow::{Context, Result};
use reqwest::{Method, StatusCode};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const DEFAULT_API: &str = "http://127.0.0.1:8000";
const SERVER_NAME: &str = "vesper-mcp";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
const SUPPORTED_PROTOCOLS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];
const DEFAULT_PROTOCOL: &str = "2025-06-18";
const DOCUMENT_URI_PREFIX: &str = "vesper://knowledge/documents/";
const PROMPT_NAME: &str = "knowledge_answer";
const HTTP_TIMEOUT: Duration = Duration::from_secs(180);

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
        Self::new(-32602, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(-32603, message)
    }
}

struct McpServer {
    api: String,
    client: reqwest::Client,
}

impl McpServer {
    fn new(api: impl Into<String>) -> Self {
        Self {
            api: api.into().trim_end_matches('/').to_owned(),
            client: reqwest::Client::builder()
                .timeout(HTTP_TIMEOUT)
                .build()
                .expect("failed to build HTTP client"),
        }
    }

    /// 处理一条 JSON-RPC 消息；通知（没有 `id`）返回 None。
    async fn handle(&self, message: Value) -> Option<Value> {
        let Some(id) = message.get("id").cloned() else {
            return None; // notifications/initialized、notifications/cancelled 等无需响应
        };
        let method = message.get("method").and_then(Value::as_str).unwrap_or("");
        let params = message.get("params").cloned().unwrap_or_else(|| json!({}));
        let outcome = match method {
            "initialize" => Ok(self.initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => self.tools_list().await,
            "tools/call" => self.tools_call(&params).await,
            "resources/list" => self.resources_list().await,
            "resources/templates/list" => Ok(self.resource_templates()),
            "resources/read" => self.resources_read(&params).await,
            "prompts/list" => Ok(self.prompts_list()),
            "prompts/get" => self.prompts_get(&params),
            other => Err(RpcError::new(-32601, format!("Method not found: {other}"))),
        };
        Some(match outcome {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err(error) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": error.code, "message": error.message }
            }),
        })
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
        match self.api(Method::GET, "/v1/tools", None).await {
            Ok(value) => {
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
                        if name.is_empty() || tools.iter().any(|item| item["name"] == name) {
                            continue;
                        }
                        tools.push(json!({
                            "name": name,
                            "description": description,
                            "inputSchema": parameters
                        }));
                    }
                }
            }
            Err((_, message)) => {
                eprintln!("[{SERVER_NAME}] could not list Vesper tools: {message}");
            }
        }
        Ok(json!({ "tools": tools }))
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
            other => match self
                .api(
                    Method::POST,
                    "/v1/tools/call",
                    Some(json!({ "name": other, "arguments": arguments })),
                )
                .await
            {
                Ok(value) => Ok(pretty(&value["result"])),
                Err((status, message)) if status == StatusCode::BAD_REQUEST => Err(message),
                Err((_, message)) => Err(message),
            },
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

#[tokio::main]
async fn main() -> Result<()> {
    let api = env::var("VESPER_API").unwrap_or_else(|_| DEFAULT_API.to_owned());
    eprintln!("[{SERVER_NAME}] proxying Vesper API at {api}");
    let server = McpServer::new(api);

    let stdin = tokio::io::stdin();
    let mut lines = BufReader::new(stdin).lines();
    let mut stdout = tokio::io::stdout();
    while let Some(line) = lines.next_line().await.context("failed to read stdin")? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(message) => server.handle(message).await,
            Err(error) => Some(json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": format!("Parse error: {error}") }
            })),
        };
        if let Some(response) = response {
            let mut payload = serde_json::to_string(&response)?;
            payload.push('\n');
            stdout.write_all(payload.as_bytes()).await?;
            stdout.flush().await?;
        }
    }
    Ok(())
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
                        }]
                    }))
                }),
            )
            .route(
                "/v1/tools/call",
                post(|Json(body): Json<Value>| async move {
                    if body["name"] == "calc" {
                        (
                            axum::http::StatusCode::OK,
                            Json(json!({ "name": "calc", "result": { "value": 42.0 } })),
                        )
                    } else {
                        (
                            axum::http::StatusCode::BAD_REQUEST,
                            Json(json!({ "error": { "message": "unknown tool: nope" } })),
                        )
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
        assert_eq!(names, vec!["search_knowledge", "ask_vesper", "calc"]);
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

        let response = call(
            &server,
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"nope","arguments":{}}}),
        )
        .await;
        assert_eq!(response["result"]["isError"], true);
        assert!(response["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("unknown tool: nope"));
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
