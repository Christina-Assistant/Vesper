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

Set `VESPER_MYSQL_URL` to a MySQL connection URL before starting the API. The
API creates its tables automatically; the MySQL account needs table create,
read, insert, and delete permissions:

```powershell
$env:VESPER_MYSQL_URL = "mysql://<user>:<password>@127.0.0.1:3306/vesper_knowledge"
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

Open `http://127.0.0.1:8000/knowledge` to add a text document through a browser.
The page writes the document to MySQL; it does not start model training. To train
on the stored chunks, run the `code_train.py --knowledge-base` command above.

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

This is protocol compatibility for text generation, not full Claude Code agent
support: the current Vesper model was not trained for tool calls, so file editing,
terminal, and other Claude Code tools may not work. The listener is localhost-only
by default; do not bind it publicly without authentication and access controls.
