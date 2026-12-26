# Vesper

Vesper is a Candle-based Rust inference runtime.

## Run

```powershell
cargo run
```

The current implementation provides CPU/GPU device selection and a Candle smoke test.
Model architecture and weight loading will be added when the target model format is selected.

## Training

Training uses PyTorch, while Rust/Candle remains the inference runtime.

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
py training\train.py --data data\train.csv --target target_column
```

The script trains a configurable MLP and exports weights to `models/vesper.safetensors`
plus architecture metadata to `models/vesper.json`.

## Rust and React/Flutter code generation

Generate a starter code dataset:

```powershell
py training\generate_code_data.py --copies 300
```

Fine-tune a code model with LoRA:

```powershell
# Install the CUDA-enabled PyTorch build for your system first:
# https://pytorch.org/get-started/locally/
py -m pip install -r requirements.txt

# Cache the base model and training outputs on C:
$env:HF_HOME = "C:\Vesper-model\huggingface"
hf download Qwen/Qwen2.5-Coder-1.5B-Instruct

py training\code_train.py --data data\code_train.csv --epochs 3
```

The base model cache is stored under `C:\Vesper-model\huggingface`; adapter weights
and checkpoints are stored under `C:\Vesper-model\vesper-code` by default. Override
`HF_HOME` before launching if you want to use another cache location.

The generated dataset and script cover Rust, React/TypeScript, and Flutter/Dart.

Train on the text currently stored in the MySQL knowledge base:

```powershell
$env:VESPER_MYSQL_URL = "mysql://<user>:<password>@127.0.0.1:3306/vesper_knowledge"
py training\code_train.py --knowledge-base --local-files-only --epochs 1 --learning-rate 5e-5 `
  --output C:\Vesper-model\vesper-code-kb-v1
```

This performs continued language-model training over stored knowledge chunks; it
does not create question-answer labels. Keep retrieval enabled for factual
knowledge, and use curated instruction-answer examples when training response
behavior. URL-encode special characters in the database username or password.

## Rust API

The Axum API listens on `127.0.0.1:8000` by default. Its default `local` backend
starts a PyTorch worker that loads the base model and LoRA adapter from
`C:\Vesper-model`; install the Python dependencies before starting it:

```powershell
py -m pip install -r requirements.txt
cargo run --bin vesper-api
```

Check `GET /health`, or send an OpenAI-compatible request to
`POST /v1/chat/completions`. The listener is localhost-only by default.

### MySQL knowledge base

The local backend can store text, Markdown, and HTML knowledge in MySQL and
retrieve matching excerpts for chat requests. The schema is in
`knowledge_base.sql`; the API can also create the tables automatically. Create a
database first:

```sql
CREATE DATABASE vesper_knowledge
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_0900_ai_ci;
```

To enable MySQL, put the connection URL in `mysql-url.local` in the project root.
This local config file is git-ignored; for example:

```text
mysql://<user>:<password>@127.0.0.1:3306/vesper_knowledge
```

The API creates its tables automatically; the MySQL account needs table create,
read, insert, and delete permissions. Start the API with:

```powershell
$env:VESPER_INGEST_ROOT = "C:\Vesper-model\knowledge_sources"
$env:VESPER_INGEST_TOKEN = "<a long random local token>"
cargo run --bin vesper-api
```

The ingest endpoint accepts one local file/directory path or one webpage URL.
Local paths are relative to `VESPER_INGEST_ROOT` (absolute paths are also
accepted if they remain inside it). Directories are scanned recursively for
`.txt`, `.md`, `.markdown`, `.html`, and `.htm` files; imports are limited to
50 files and 1 MiB per file. Web imports accept public HTTP(S) pages returning
HTML or plain text, with redirect and response-size limits. Calls require the
ingest bearer token:

```powershell
$headers = @{ Authorization = "Bearer $env:VESPER_INGEST_TOKEN" }
$source = @{ path = "docs\setup.md" } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/knowledge/ingest `
  -Headers $headers -ContentType "application/json" -Body $source

$page = @{ url = "https://example.com/guide" } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/knowledge/ingest `
  -Headers $headers -ContentType "application/json" -Body $page
```

Add a text or Markdown document and search the stored knowledge:

```powershell
$document = @{
  title = "Vesper setup notes"
  source = "notes/setup.md"
  content = "Put the knowledge text here."
} | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/knowledge/documents `
  -ContentType "application/json" -Body $document

$query = @{ query = "How do I set up Vesper?" } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/knowledge/search `
  -ContentType "application/json" -Body $query
```

Open `http://127.0.0.1:8000/knowledge` to manage the knowledge base through a browser.
The page has three tabs:

- **URL 导入**：输入公开网页地址，点击「抓取并存入知识库」。后端会抓取网页、自动识别
  编码（UTF-8 / GBK 等）、提取 `<title>`（或 `<h1>`）作为标题、去掉导航/页脚/脚本/样式等
  噪音，再把正文切成带章节路径的知识块。需要填写启动 API 时设置的
  `VESPER_INGEST_TOKEN`。同一个 URL 再次导入会**覆盖更新**原文档，不会重复新增。
- **文本录入**：手动填写标题、来源与 Markdown/纯文本内容。
- **知识库管理**：查看文档列表与统计、按关键词检索（带命中高亮与章节标签）、
  展开查看每个知识块、删除文档。

The page writes the document to MySQL; it does not start model training. To train
on the stored chunks, run the `code_train.py --knowledge-base` command above.

**知识切分与存储（更合理存入知识）**

- 按 Markdown 标题层级（`#` ~ `######`）划分章节，记录章节路径 `heading`（如
  `安装 › Linux`）；每个知识块正文首行会写入 `[安装 › Linux]`，让 FULLTEXT 检索与后续
  训练都带上上下文。
- 段落/列表/引用/代码块作为整体保留；单个知识块最大 800 字符，先按段落合并，超长段落
  按句末标点（。！？；换行等）切分，单句仍超长时按字符硬切并保留 100 字符重叠。
- HTML 导入会保留标题、列表、引用和 `<pre>` 代码围栏（转成 Markdown 风格文本），
  而不是把所有标签压成一行。
- 文档记录 `content_hash`（SHA-256）和 `updated_at`；按 `source`（URL / 本地路径）
  覆盖更新。
- 检索接口：`GET /v1/knowledge/documents`（文档列表与统计）、
  `GET /v1/knowledge/documents/{id}`（文档详情与全部知识块）、
  `POST /v1/knowledge/search`（检索，返回 `heading`；ngram 无命中时回退到 LIKE 子串匹配）。
- 旧库兼容：API 启动时会自动补齐 `content_hash` / `updated_at` / `heading` 列；已有旧文档的
  知识块保持原样，重新导入同一 `source` 即可刷新为新的结构化切块。

Knowledge retrieval is automatically added to local chat requests. Search uses
MySQL's ngram full-text index (including Chinese text); this is keyword-oriented,
not embedding-based semantic search. Keep the API bound to localhost unless
authentication and access controls are added.

### Codex CLI

Codex requires the OpenAI Responses API. Set `VESPER_BACKEND=openai` to run the
Rust API as a streaming proxy to OpenAI; this mode does not load the local model.
Prompts and repository context are sent to OpenAI and are subject to your account's
model access and billing.

In one PowerShell window, start the proxy and keep it open:

```powershell
$env:VESPER_BACKEND = "openai"
$env:VESPER_BIND = "127.0.0.1:8001"
$env:OPENAI_API_KEY = "<your OpenAI API key>"
$env:VESPER_CODEX_TOKEN = "<a random local token>"
cargo run --bin vesper-api
```

Add this provider to `%USERPROFILE%\.codex\config.toml` (merge it with existing
settings, and choose a model ID available to your API account):

```toml
model = "YOUR_OPENAI_MODEL_ID"
model_provider = "vesper"

[model_providers.vesper]
name = "Vesper OpenAI Responses proxy"
base_url = "http://127.0.0.1:8001/v1"
env_key = "VESPER_CODEX_TOKEN"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
```

In a second PowerShell window, set the same local token and launch `codex`:

```powershell
$env:VESPER_CODEX_TOKEN = "<the same random local token>"
codex
```

The Rust server checks that local token and uses `OPENAI_API_KEY` only for the
upstream request. Keep the listener bound to localhost; do not expose this proxy
publicly.

### Claude Code

The server also implements the Anthropic Messages endpoint used by Claude Code.
In PowerShell, start the Rust server first, then configure the same shell and
launch Claude Code:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8000"
$env:ANTHROPIC_AUTH_TOKEN = "vesper-local"
$env:ANTHROPIC_MODEL = "vesper"
claude
```

This is protocol compatibility for text generation. 工具调用（`tools` → `tool_use` /
`tool_result`）已经支持协议转换，但当前 Vesper adapter 是用代码/知识库数据 LoRA 微调的
1.5B 模型，零样本能调用单个简单工具，复杂多轮的文件编辑/终端任务仍可能不稳定，真要用
Claude Code 建议用工具调用数据继续微调，或改用 `VESPER_BACKEND=openai`。The listener is
localhost-only by default; do not bind it publicly without authentication and access controls.

### Tool calling（工具调用）

本地模型现在支持三种用法（协议转换在 Rust API，Qwen `<tools>` / `<tool_call>` 模板在
`training/inference_worker.py`）：

1. **OpenAI `/v1/chat/completions`（客户端执行工具）**
   请求带 `tools: [{"type":"function","function":{"name":"calc","description":"...","parameters":{...}}}]`。
   模型输出会被解析为 `message.tool_calls`（`arguments` 是 JSON 字符串）并返回
   `finish_reason: "tool_calls"`；客户端执行后把 `{"role":"assistant","content":"","tool_calls":[...]}` 和
   `{"role":"tool","tool_call_id":"...","content":"..."}` 放进 `messages` 发起第二轮即可。
   `tool_choice: "none"` 或 `{"type":"none"}` 会关闭工具。

2. **Anthropic `/v1/messages`（Claude Code 协议）**
   `tools` 的 `input_schema` 会转成 Qwen 工具定义；`assistant` 里的 `tool_use` 块与
   `user` 里的 `tool_result` 块会还原成 Qwen 的 `tool_calls` / `tool` 消息；模型输出返回
   `content: [{"type":"tool_use","id":"...","name":"...","input":{...}}]` 和 `stop_reason: "tool_use"`。
   `stream: true` 时，带 `tools` 的请求会发送 `content_block_start(tool_use)` /
   `content_block_delta(input_json_delta)` / `content_block_stop` 事件。

3. **服务端工具执行**
   - `GET /v1/tools`：列出当前注册的本地工具（OpenAI tools 格式）。
   - `POST /v1/tools/call`：不经过模型，直接执行一个已注册工具（`{"name": "call_agent", "arguments": {"prompt": "..."}}`），便于调试与测试。
   - `POST /v1/agent`：服务端循环：模型发 tool_call → 本地执行 → 回填 `tool` 消息 → 继续生成。
     请求字段：`messages`、`tools`（允许的工具名列表，可省略）、`max_steps`（默认 4，上限 8）、
     `max_tokens`、`temperature`、`top_p`。
   - 内置工具：`calc`（安全递归下降算术求值，不使用 eval）、`now`（Unix 时间戳 + UTC 时间）、
     `call_agent`（把一个任务交给 Claude 子 agent，经官方 `anthropic` Rust SDK 调
     Anthropic Messages API，返回 `{agent, model, stop_reason, text}`）、
     `call_agents`（并行派发 1~5 个子 agent 任务，按输入顺序返回各自结果）。
   - `call_agent` 的参数：`prompt`（必填）、`system`（可选系统提示词）。凭证和端点沿用 SDK
     环境变量：`ANTHROPIC_API_KEY`（或 `ANTHROPIC_AUTH_TOKEN`）、`ANTHROPIC_BASE_URL`（可选）；
     模型取 `VESPER_CALL_AGENT_MODEL`，其次 `ANTHROPIC_MODEL`，默认 `claude-opus-5-6`；
     非流式请求的 `max_tokens` 默认 16000，可用 `VESPER_CALL_AGENT_MAX_TOKENS` 覆盖。
   - 工具调用解析同时接受 `<tool_call>...</tool_call>`、裸 JSON 对象，以及包在
     Markdown json 代码围栏里的裸 JSON 对象。
   - 设置 `VESPER_WORKSPACE`（例如 `F:\AI\Vesper`）后会额外注册沙箱文件工具
     `list_files` / `read_file` / `write_file`（仅限该目录内、单文件 1 MiB）。

PowerShell 启动与演示：

```powershell
$env:VESPER_WORKSPACE = "F:\AI\Vesper"   # 可选：启用文件工具
cargo run --bin vesper-api

# 另开一个终端：
py training\tool_demo.py                 # 依次演示 /v1/tools、chat/completions、messages、agent
py training\call_agent_demo.py           # 演示 call_agent：本地 1.5B vs 本地 + Claude 子 agent
py -m unittest training/test_inference_worker.py
```

> 提示：当前 1.5B adapter 零样本下会输出 `{"name":"calc","arguments":{...}}`（有时省略
> `<tool_call>` 标签），解析器两种形式都接受；拿到 `<tool_response>` 后模型容易直接 EOS，
> API 会在有工具结果时自动在 system 提示后追加「根据工具结果回答用户」。如果要做稳定的
> 多工具/多轮调用，建议用 Qwen 工具调用格式的 SFT 数据继续 LoRA 微调。

### Agent Router（多 agent 编排）

`POST /v1/orchestrate` 把任务分发给多个子 agent（沿用 `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` /
`ANTHROPIC_MODEL` 等 SDK 环境变量；子 agent 模型默认同 `call_agent`）：

| strategy | 流程 |
| --- | --- |
| `parallel`（默认） | 多个子 agent 并行独立作答，再由 `moderator` 综合为 `final_answer` |
| `pipeline` | 子 agent 顺序接力，下一阶段拿到上一阶段的输出 |
| `debate` | 正反两方独立论证，再由 `judge` 裁决并给出最终答案 |
| `supervisor` | `planner` 先拆解成并行子任务，worker 并行执行，`supervisor` 汇总 |

```powershell
$body = @{
  task     = "用两句话说明 Rust 和 Go 各自适合什么场景。"
  strategy = "parallel"
  # 可选：自定义 agents（name/system/prompt/model，prompt 支持 {task} / {previous} 占位符）
  # agents = @(@{ name = "architect"; system = "你是架构师" }, @{ name = "reviewer"; system = "你是评审" })
  # synthesize = $false          # 可选：不做最后的综合，只返回各 agent 原始输出
} | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/orchestrate -ContentType "application/json" -Body $body
```

响应：`{ id, strategy, task, final_answer, agents: [{ name, model, output, stop_reason }] }`。
每个请求最多 6 个 agent、task ≤ 32KB；子 agent 失败返回 HTTP 502。

### Vesper MCP Server

`vesper-mcp` 是一个 stdio MCP 服务，把 Vesper API 包装成 Claude Code / Cursor 等 MCP 客户端可直接使用的工具：

```powershell
cargo build --locked --bin vesper-mcp
```

在 `~/.claude.json`（或客户端 MCP 配置）里加入：

```json
{
  "mcpServers": {
    "vesper": {
      "command": "F:\\AI\\Vesper\\target\\debug\\vesper-mcp.exe",
      "env": { "VESPER_API": "http://127.0.0.1:8000" }
    }
  }
}
```

暴露的能力（需要 Vesper API 在 `VESPER_API` 运行）：

- **tools**：`search_knowledge`（MySQL 知识库检索）、`ask_vesper`（调用本地 Vesper 模型的服务端工具循环），
  以及 Vesper `/v1/tools` 动态列出的全部工具（`calc` / `now` / `call_agent` / `call_agents` / `list_files` /
  `read_file` / `write_file`）
- **resources**：`vesper://knowledge/documents/{id}`（知识库文档正文，Markdown）
- **prompts**：`knowledge_answer`（要求先 `search_knowledge` 再回答的提示模板）

协议细节：stdio 逐行 JSON-RPC 2.0，支持 `initialize` / `ping` / `tools/*` / `resources/*` / `prompts/*`；
stdout 只输出协议消息，日志写 stderr。`VESPER_API` 不可达时 `tools/list` 仍返回内置的两个工具。

### 自进化流水线（call_agent 造数据 → LoRA SFT → 评测）

`training/` 下三个脚本形成闭环（`gen` / `eval` 需要 Vesper API 在运行；`train` 需要空闲显存，先停掉 API）：

```powershell
# 1. 教师模型（Anthropic Messages API，默认 claude-opus-5-6）生成工具调用轨迹 JSONL
py training\gen_agent_sft.py --api http://127.0.0.1:8000 --out data\agent_tool_sft.jsonl --allowed-tools calc,now

# 2. 用轨迹做 LoRA 工具调用 SFT（可 --resume-adapter 在已有 adapter 上继续训练）
py training\tool_sft_train.py --data data\agent_tool_sft.jsonl --resume-adapter C:\Vesper-model\vesper-code `
  --output C:\Vesper-model\vesper-code-tool --epochs 2 --local-files-only

# 3. 评测（9 个用例：工具选择 + 最终答案，统计重复调用/空回答/延迟）
py training\eval_agent.py --label baseline --out data\eval_baseline.json
# 换 adapter 重启 API（$env:VESPER_ADAPTER="C:\Vesper-model\vesper-code-tool"）后再测并对比：
py training\eval_agent.py --label tool-sft --out data\eval_tool_sft.json --baseline data\eval_baseline.json
```

选 `--allowed-tools call_agent` 可生成调用 `call_agent` 的轨迹；种子任务可用 `--seed-file` 提供（JSONL 每行 `{"task": "..."}`）。
