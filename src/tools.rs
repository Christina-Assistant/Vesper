use std::{
    collections::HashMap,
    fs,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

const MAX_FILE_BYTES: u64 = 1_048_576;

pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn parameters(&self) -> Value;
    fn execute(&self, arguments: Value) -> Result<Value>;
}

#[derive(Default)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn with_file_tools(workspace: impl AsRef<Path>) -> Result<Self> {
        let workspace =
            fs::canonicalize(workspace.as_ref()).context("failed to resolve VESPER_WORKSPACE")?;
        if !workspace.is_dir() {
            bail!("VESPER_WORKSPACE must be a directory");
        }

        let mut registry = Self::default();
        registry.register(ListFiles {
            workspace: workspace.clone(),
        })?;
        registry.register(ReadFile {
            workspace: workspace.clone(),
        })?;
        registry.register(WriteFile { workspace })?;
        Ok(registry)
    }

    /// 内置工具：`calc` / `now` / `call_agent`，不需要配置 workspace。
    pub fn with_builtin_tools() -> Self {
        let mut registry = Self::default();
        registry
            .register(CalcTool)
            .expect("calc tool registration cannot fail");
        registry
            .register(NowTool)
            .expect("now tool registration cannot fail");
        registry
            .register(CallAgentTool)
            .expect("call_agent tool registration cannot fail");
        registry
            .register(CallAgentsTool)
            .expect("call_agents tool registration cannot fail");
        registry
    }

    /// 文件工具（沙箱在 workspace 内）+ 内置工具。
    pub fn with_workspace_tools(workspace: impl AsRef<Path>) -> Result<Self> {
        let mut registry = Self::with_file_tools(workspace)?;
        registry.register(CalcTool)?;
        registry.register(NowTool)?;
        registry.register(CallAgentTool)?;
        registry.register(CallAgentsTool)?;
        Ok(registry)
    }

    pub fn register<T: Tool + 'static>(&mut self, tool: T) -> Result<()> {
        let name = tool.name();
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        {
            bail!("tool name must contain only ASCII letters, numbers, underscores, or hyphens");
        }
        if self.tools.contains_key(name) {
            bail!("tool is already registered: {name}");
        }
        self.tools.insert(name.to_owned(), Arc::new(tool));
        Ok(())
    }

    pub fn definitions(&self) -> Vec<Value> {
        let mut tools: Vec<_> = self
            .tools
            .values()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name(),
                        "description": tool.description(),
                        "parameters": tool.parameters()
                    }
                })
            })
            .collect();
        tools.sort_by(|left, right| {
            left["function"]["name"]
                .as_str()
                .cmp(&right["function"]["name"].as_str())
        });
        tools
    }

    pub fn call(&self, name: &str, arguments: Value) -> Result<Value> {
        let tool = self
            .tools
            .get(name)
            .with_context(|| format!("unknown tool: {name}"))?;
        tool.execute(arguments)
    }
}

struct ListFiles {
    workspace: PathBuf,
}

impl Tool for ListFiles {
    fn name(&self) -> &'static str {
        "list_files"
    }

    fn description(&self) -> &'static str {
        "List entries in a workspace directory (not recursive)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Workspace-relative directory; defaults to ." }
            },
            "additionalProperties": false
        })
    }

    fn execute(&self, arguments: Value) -> Result<Value> {
        let relative = optional_path(&arguments, ".")?;
        let directory = resolve_existing(&self.workspace, &relative)?;
        if !directory.is_dir() {
            bail!("path is not a directory");
        }

        let mut entries = Vec::new();
        for entry in fs::read_dir(&directory).context("failed to read directory")? {
            let entry = entry.context("failed to read directory entry")?;
            let resolved = fs::canonicalize(entry.path()).context("failed to resolve entry")?;
            ensure_in_workspace(&self.workspace, &resolved)?;
            let metadata = fs::metadata(&resolved).context("failed to read entry metadata")?;
            entries.push(json!({
                "name": entry.file_name().to_string_lossy(),
                "kind": if metadata.is_dir() { "directory" } else if metadata.is_file() { "file" } else { "other" }
            }));
        }
        entries.sort_by(|left, right| left["name"].as_str().cmp(&right["name"].as_str()));
        Ok(json!({ "path": relative, "entries": entries }))
    }
}

struct ReadFile {
    workspace: PathBuf,
}

impl Tool for ReadFile {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn description(&self) -> &'static str {
        "Read a UTF-8 text file up to 1 MiB from the workspace."
    }

    fn parameters(&self) -> Value {
        file_path_schema()
    }

    fn execute(&self, arguments: Value) -> Result<Value> {
        let relative = required_path(&arguments)?;
        let path = resolve_existing(&self.workspace, &relative)?;
        if !path.is_file() {
            bail!("path is not a file");
        }
        let metadata = fs::metadata(&path).context("failed to read file metadata")?;
        if metadata.len() > MAX_FILE_BYTES {
            bail!("file exceeds the 1 MiB limit");
        }
        let content = fs::read_to_string(path).context("failed to read UTF-8 text file")?;
        Ok(json!({ "path": relative, "content": content }))
    }
}

struct WriteFile {
    workspace: PathBuf,
}

impl Tool for WriteFile {
    fn name(&self) -> &'static str {
        "write_file"
    }

    fn description(&self) -> &'static str {
        "Create or replace a UTF-8 text file up to 1 MiB in the workspace."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Workspace-relative file path" },
                "content": { "type": "string", "description": "Complete replacement file contents" }
            },
            "required": ["path", "content"],
            "additionalProperties": false
        })
    }

    fn execute(&self, arguments: Value) -> Result<Value> {
        let relative = required_path(&arguments)?;
        let content = arguments
            .get("content")
            .and_then(Value::as_str)
            .context("content must be a string")?;
        if content.len() as u64 > MAX_FILE_BYTES {
            bail!("content exceeds the 1 MiB limit");
        }

        let target = self.workspace.join(&relative);
        let parent = target
            .parent()
            .context("file path has no parent directory")?;
        let resolved_parent =
            fs::canonicalize(parent).context("parent directory does not exist")?;
        ensure_in_workspace(&self.workspace, &resolved_parent)?;

        match fs::symlink_metadata(&target) {
            Ok(_) => {
                let resolved_target =
                    fs::canonicalize(&target).context("failed to resolve target")?;
                ensure_in_workspace(&self.workspace, &resolved_target)?;
                if !resolved_target.is_file() {
                    bail!("target is not a regular file");
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).context("failed to inspect target"),
        }

        fs::write(&target, content).context("failed to write file")?;
        Ok(json!({ "path": relative, "bytes_written": content.len() }))
    }
}

/// `calc(expr)`：只用自写的递归下降解析器计算四则运算/括号/乘方，
/// 不使用 `eval`，也不依赖外部表达式库。
struct CalcTool;

impl Tool for CalcTool {
    fn name(&self) -> &'static str {
        "calc"
    }

    fn description(&self) -> &'static str {
        "Evaluate a basic arithmetic expression (+, -, *, /, %, ^, parentheses)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "expr": { "type": "string", "description": "Arithmetic expression, e.g. (12 * 7) + 5" }
            },
            "required": ["expr"],
            "additionalProperties": false
        })
    }

    fn execute(&self, arguments: Value) -> Result<Value> {
        let expr = arguments
            .get("expr")
            .and_then(Value::as_str)
            .context("expr must be a string")?;
        let value = evaluate_expression(expr)?;
        Ok(json!({ "expr": expr, "value": value }))
    }
}

/// `now()`：返回当前 Unix 时间戳与 UTC 时间（不引入 chrono 依赖）。
struct NowTool;

impl Tool for NowTool {
    fn name(&self) -> &'static str {
        "now"
    }

    fn description(&self) -> &'static str {
        "Return the current Unix timestamp and UTC date-time."
    }

    fn parameters(&self) -> Value {
        json!({ "type": "object", "properties": {}, "additionalProperties": false })
    }

    fn execute(&self, _arguments: Value) -> Result<Value> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .context("system clock is before Unix epoch")?;
        let secs = now.as_secs() as i64;
        Ok(json!({ "unix": secs, "utc": format_utc(secs) }))
    }
}

/// `call_agent(prompt, system?)`：把一段任务交给另一个 agent（Anthropic Messages API，
/// 官方 `anthropic` Rust SDK）并返回它的文字回答。凭证与端点沿用 SDK 的环境变量：
/// `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN`、`ANTHROPIC_BASE_URL`（可选）；
/// 模型取 `VESPER_CALL_AGENT_MODEL`，其次 `ANTHROPIC_MODEL`，默认 `claude-opus-5-6`。
const DEFAULT_CALL_AGENT_MODEL: &str = "claude-opus-5-6";
const DEFAULT_CALL_AGENT_MAX_TOKENS: i64 = 16_000;
const MAX_CALL_AGENT_PROMPT_BYTES: usize = 32_000;

struct CallAgentTool;

impl Tool for CallAgentTool {
    fn name(&self) -> &'static str {
        "call_agent"
    }

    fn description(&self) -> &'static str {
        "Delegate a question or task to a Claude sub-agent (Anthropic Messages API) and return its text answer."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The question or task for the sub-agent. Include all context it needs."
                },
                "system": {
                    "type": "string",
                    "description": "Optional system prompt for the sub-agent."
                }
            },
            "required": ["prompt"],
            "additionalProperties": false
        })
    }

    fn execute(&self, arguments: Value) -> Result<Value> {
        let prompt = arguments
            .get("prompt")
            .and_then(Value::as_str)
            .context("prompt must be a string")?
            .trim();
        if prompt.is_empty() {
            bail!("prompt must not be empty");
        }
        if prompt.len() > MAX_CALL_AGENT_PROMPT_BYTES {
            bail!("prompt exceeds the {MAX_CALL_AGENT_PROMPT_BYTES} byte limit");
        }
        let system = match arguments.get("system") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => {
                let text = text.trim();
                (!text.is_empty()).then(|| text.to_owned())
            }
            Some(_) => bail!("system must be a string"),
        };
        let prompt = prompt.to_owned();
        let model = call_agent_model();
        let max_tokens = call_agent_max_tokens();

        // `Tool::execute` 是同步接口，而 SDK 只有异步 API：在独立线程里起一个
        // current-thread runtime，避免在调用方的 tokio worker 上嵌套 block_on。
        std::thread::Builder::new()
            .name("vesper-call-agent".to_owned())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .context("failed to start call_agent runtime")?;
                runtime.block_on(call_claude(model, system, prompt, max_tokens))
            })
            .context("failed to spawn call_agent thread")?
            .join()
            .map_err(|_| anyhow::anyhow!("call_agent thread panicked"))?
    }
}

/// `call_agents(agents: [{name?, prompt, system?, model?}])`：并行派发多个子 agent 任务，
/// 全部完成后按输入顺序返回结果；单个子 agent 失败时该项返回 `error` 而不影响其他项。
struct CallAgentsTool;
const MAX_PARALLEL_AGENTS: usize = 5;

impl Tool for CallAgentsTool {
    fn name(&self) -> &'static str {
        "call_agents"
    }

    fn description(&self) -> &'static str {
        "Delegate several independent tasks to multiple Claude sub-agents in parallel and return each answer, in order."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "agents": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_PARALLEL_AGENTS,
                    "description": "Sub-agent tasks to run in parallel. Give each one a self-contained prompt.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": { "type": "string", "description": "Short label, e.g. architect or reviewer" },
                            "prompt": { "type": "string", "description": "Question or task for this sub-agent" },
                            "system": { "type": "string", "description": "Optional system prompt" },
                            "model": { "type": "string", "description": "Optional model override" }
                        },
                        "required": ["prompt"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["agents"],
            "additionalProperties": false
        })
    }

    fn execute(&self, arguments: Value) -> Result<Value> {
        let items = arguments
            .get("agents")
            .and_then(Value::as_array)
            .context("agents must be an array")?;
        if items.is_empty() {
            bail!("agents must contain at least one item");
        }
        if items.len() > MAX_PARALLEL_AGENTS {
            bail!("agents must contain at most {MAX_PARALLEL_AGENTS} items");
        }

        struct Task {
            name: String,
            model: String,
            system: Option<String>,
            prompt: String,
        }
        let mut tasks = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            let prompt = item
                .get("prompt")
                .and_then(Value::as_str)
                .with_context(|| format!("agents[{index}].prompt must be a string"))?
                .trim();
            if prompt.is_empty() {
                bail!("agents[{index}].prompt must not be empty");
            }
            if prompt.len() > MAX_CALL_AGENT_PROMPT_BYTES {
                bail!("agents[{index}].prompt exceeds the {MAX_CALL_AGENT_PROMPT_BYTES} byte limit");
            }
            let system = match item.get("system") {
                None | Some(Value::Null) => None,
                Some(Value::String(text)) => {
                    let text = text.trim();
                    (!text.is_empty()).then(|| text.to_owned())
                }
                Some(_) => bail!("agents[{index}].system must be a string"),
            };
            let model = match item.get("model") {
                None | Some(Value::Null) => call_agent_model(),
                Some(Value::String(text)) if !text.trim().is_empty() => text.trim().to_owned(),
                Some(Value::String(_)) => call_agent_model(),
                Some(_) => bail!("agents[{index}].model must be a string"),
            };
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("agent_{}", index + 1));
            tasks.push(Task {
                name,
                model,
                system,
                prompt: prompt.to_owned(),
            });
        }

        let max_tokens = call_agent_max_tokens();
        std::thread::Builder::new()
            .name("vesper-call-agents".to_owned())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .context("failed to start call_agents runtime")?;
                runtime.block_on(async move {
                    let mut set = tokio::task::JoinSet::new();
                    for (index, task) in tasks.into_iter().enumerate() {
                        set.spawn(async move {
                            let result =
                                call_claude(task.model, task.system, task.prompt, max_tokens).await;
                            (index, task.name, result)
                        });
                    }
                    let mut slots: Vec<Option<Value>> = (0..set.len()).map(|_| None).collect();
                    while let Some(joined) = set.join_next().await {
                        let (index, name, result) = joined
                            .map_err(|error| anyhow::anyhow!("call_agents task failed: {error}"))?;
                        slots[index] = Some(match result {
                            Ok(value) => json!({
                                "name": name,
                                "model": value["model"],
                                "stop_reason": value["stop_reason"],
                                "text": value["text"],
                            }),
                            Err(error) => json!({ "name": name, "error": error.to_string() }),
                        });
                    }
                    let results: Vec<Value> = slots.into_iter().flatten().collect();
                    Ok(json!({ "results": results }))
                })
            })
            .context("failed to spawn call_agents thread")?
            .join()
            .map_err(|_| anyhow::anyhow!("call_agents thread panicked"))?
    }
}

fn call_agent_model() -> String {
    ["VESPER_CALL_AGENT_MODEL", "ANTHROPIC_MODEL"]
        .iter()
        .find_map(|name| {
            std::env::var(name)
                .ok()
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        })
        .unwrap_or_else(|| DEFAULT_CALL_AGENT_MODEL.to_owned())
}

fn call_agent_max_tokens() -> i64 {
    std::env::var("VESPER_CALL_AGENT_MAX_TOKENS")
        .ok()
        .and_then(|value| value.trim().parse::<i64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_CALL_AGENT_MAX_TOKENS)
}

/// 解析默认子 agent 模型：`VESPER_CALL_AGENT_MODEL` → `ANTHROPIC_MODEL` → `claude-opus-5-6`。
pub fn default_agent_model() -> String {
    call_agent_model()
}

/// 解析默认子 agent `max_tokens`：`VESPER_CALL_AGENT_MAX_TOKENS`，默认 16000。
pub fn default_agent_max_tokens() -> i64 {
    call_agent_max_tokens()
}

async fn call_claude(
    model: String,
    system: Option<String>,
    prompt: String,
    max_tokens: i64,
) -> Result<Value> {
    use anthropic::{
        types::messages::{MessageCreateParams, MessageParam, Model, StopReason},
        Client,
    };

    let client = Client::from_env()
        .context("call_agent needs ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN) in the API environment")?;
    let mut params = MessageCreateParams::new(
        Model::from(model.clone()),
        [MessageParam::user(prompt)],
        max_tokens,
    );
    if let Some(system) = system {
        params = params.system(system);
    }
    let message = client
        .messages()
        .create(params)
        .await
        .map_err(|error| anyhow::anyhow!("call_agent request failed: {error}"))?;
    if matches!(message.stop_reason, Some(StopReason::Refusal)) {
        bail!(
            "the sub-agent refused the request: {}",
            message
                .stop_details
                .as_ref()
                .map(|details| format!("{details:?}"))
                .unwrap_or_else(|| "no details".to_owned())
        );
    }
    Ok(json!({
        "agent": "claude",
        "model": message.model.to_string(),
        "stop_reason": message
            .stop_reason
            .as_ref()
            .map(|reason| reason.as_str().to_owned()),
        "text": message.text(),
    }))
}

/// 供编排模块（`orchestrate.rs`）复用的子 agent 调用入口。
pub async fn ask_claude(
    model: String,
    system: Option<String>,
    prompt: String,
    max_tokens: i64,
) -> Result<Value> {
    call_claude(model, system, prompt, max_tokens).await
}

/// 公历日期换算（Howard Hinnant 的 civil_from_days 算法）。
fn format_utc(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let rem = unix_secs.rem_euclid(86_400);
    let (hour, minute, second) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn evaluate_expression(input: &str) -> Result<f64> {
    if input.trim().is_empty() {
        bail!("expr must not be empty");
    }
    if input.len() > 256 {
        bail!("expr is too long");
    }
    let mut parser = ExprParser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let value = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        bail!("unexpected character in expr at byte {}", parser.pos);
    }
    if !value.is_finite() {
        bail!("result is not a finite number");
    }
    Ok(value)
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: u32,
}

impl ExprParser<'_> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn enter(&mut self) -> Result<()> {
        self.depth += 1;
        if self.depth > 64 {
            bail!("expr is nested too deeply");
        }
        Ok(())
    }

    fn parse_expr(&mut self) -> Result<f64> {
        self.enter()?;
        let mut value = self.parse_term()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    value += self.parse_term()?;
                }
                Some(b'-') => {
                    self.pos += 1;
                    value -= self.parse_term()?;
                }
                _ => break,
            }
        }
        self.depth -= 1;
        Ok(value)
    }

    fn parse_term(&mut self) -> Result<f64> {
        let mut value = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    value *= self.parse_unary()?;
                }
                Some(b'/') => {
                    self.pos += 1;
                    let divisor = self.parse_unary()?;
                    if divisor == 0.0 {
                        bail!("division by zero");
                    }
                    value /= divisor;
                }
                Some(b'%') => {
                    self.pos += 1;
                    let divisor = self.parse_unary()?;
                    if divisor == 0.0 {
                        bail!("division by zero");
                    }
                    value %= divisor;
                }
                _ => break,
            }
        }
        Ok(value)
    }

    fn parse_unary(&mut self) -> Result<f64> {
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<f64> {
        let base = self.parse_primary()?;
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exponent = self.parse_unary()?;
            Ok(base.powf(exponent))
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<f64> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let value = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    bail!("missing closing parenthesis");
                }
                self.pos += 1;
                Ok(value)
            }
            Some(byte) if byte.is_ascii_digit() || byte == b'.' => {
                let start = self.pos;
                while let Some(byte) = self.bytes.get(self.pos).copied() {
                    if byte.is_ascii_digit() || byte == b'.' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let text = std::str::from_utf8(&self.bytes[start..self.pos])
                    .context("invalid number")?;
                let value: f64 = text.parse().context("invalid number")?;
                Ok(value)
            }
            Some(other) => bail!("unexpected character '{}' in expr", other as char),
            None => bail!("unexpected end of expr"),
        }
    }
}

fn file_path_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "path": { "type": "string", "description": "Workspace-relative file path" }
        },
        "required": ["path"],
        "additionalProperties": false
    })
}

fn required_path(arguments: &Value) -> Result<PathBuf> {
    let path = arguments
        .get("path")
        .and_then(Value::as_str)
        .context("path must be a string")?;
    if path.is_empty() {
        bail!("path must not be empty");
    }
    workspace_relative_path(path)
}

fn optional_path(arguments: &Value, default: &str) -> Result<PathBuf> {
    match arguments.get("path") {
        None => workspace_relative_path(default),
        Some(Value::String(path)) => workspace_relative_path(path),
        _ => bail!("path must be a string"),
    }
}

fn workspace_relative_path(path: &str) -> Result<PathBuf> {
    let path = Path::new(path);
    if path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_) | Component::CurDir))
    {
        bail!("path must be workspace-relative and must not contain parent components");
    }
    Ok(path.to_path_buf())
}

fn resolve_existing(workspace: &Path, relative: &Path) -> Result<PathBuf> {
    let resolved = fs::canonicalize(workspace.join(relative)).context("path does not exist")?;
    ensure_in_workspace(workspace, &resolved)?;
    Ok(resolved)
}

fn ensure_in_workspace(workspace: &Path, path: &Path) -> Result<()> {
    if !path.starts_with(workspace) {
        bail!("path resolves outside the workspace");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, time::SystemTime};

    fn test_workspace() -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!("vesper-tools-{}-{unique}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn file_tools_read_write_and_list_within_workspace() {
        let workspace = test_workspace();
        let registry = ToolRegistry::with_file_tools(&workspace).unwrap();

        registry
            .call(
                "write_file",
                json!({ "path": "notes.txt", "content": "hello" }),
            )
            .unwrap();
        let read = registry
            .call("read_file", json!({ "path": "notes.txt" }))
            .unwrap();
        assert_eq!(read["content"], "hello");

        let listed = registry.call("list_files", json!({})).unwrap();
        assert_eq!(listed["entries"][0]["name"], "notes.txt");

        fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn file_tools_reject_parent_traversal() {
        let workspace = test_workspace();
        let registry = ToolRegistry::with_file_tools(&workspace).unwrap();

        assert!(registry
            .call("read_file", json!({ "path": "../outside.txt" }))
            .is_err());
        assert!(registry
            .call(
                "write_file",
                json!({ "path": "../outside.txt", "content": "no" }),
            )
            .is_err());

        fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn calc_tool_evaluates_expressions_safely() {
        let registry = ToolRegistry::with_builtin_tools();
        let value = registry
            .call("calc", json!({ "expr": "(12 * 7) + 5" }))
            .unwrap();
        assert_eq!(value["value"], 89.0);

        let power = registry
            .call("calc", json!({ "expr": "2 ^ 3 ^ 2" }))
            .unwrap();
        assert_eq!(power["value"], 512.0);

        let negative = registry
            .call("calc", json!({ "expr": "-3 + 10 / 4" }))
            .unwrap();
        assert_eq!(negative["value"], -0.5);

        assert!(registry
            .call("calc", json!({ "expr": "1 / 0" }))
            .is_err());
        assert!(registry
            .call("calc", json!({ "expr": "system('whoami')" }))
            .is_err());
        assert!(registry
            .call("calc", json!({ "expr": "(1 + 2" }))
            .is_err());
    }

    #[test]
    fn now_tool_returns_unix_and_utc_fields() {
        let registry = ToolRegistry::with_builtin_tools();
        let value = registry.call("now", json!({})).unwrap();
        assert!(value["unix"].as_i64().unwrap() > 1_700_000_000);
        let utc = value["utc"].as_str().unwrap();
        assert_eq!(utc.len(), 20);
        assert!(utc.ends_with('Z'));
    }

    #[test]
    fn format_utc_matches_known_timestamps() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_utc(1_798_035_600), "2026-12-23T14:20:00Z");
    }

    #[test]
    fn workspace_registry_contains_file_and_builtin_tools() {
        let workspace = test_workspace();
        let registry = ToolRegistry::with_workspace_tools(&workspace).unwrap();
        let names: Vec<_> = registry
            .definitions()
            .iter()
            .map(|definition| definition["function"]["name"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "calc",
                "call_agent",
                "call_agents",
                "list_files",
                "now",
                "read_file",
                "write_file"
            ]
        );
        fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn call_agents_tool_is_registered_and_validates_arguments() {
        let registry = ToolRegistry::with_builtin_tools();
        let definitions = registry.definitions();
        let call_agents = definitions
            .iter()
            .find(|definition| definition["function"]["name"] == "call_agents")
            .expect("call_agents must be registered");
        assert_eq!(
            call_agents["function"]["parameters"]["required"],
            json!(["agents"])
        );

        assert!(registry.call("call_agents", json!({})).is_err());
        assert!(registry.call("call_agents", json!({ "agents": [] })).is_err());
        assert!(registry
            .call("call_agents", json!({ "agents": "not-an-array" }))
            .is_err());
        assert!(registry
            .call("call_agents", json!({ "agents": [{ "prompt": "   " }] }))
            .is_err());
        assert!(registry
            .call("call_agents", json!({ "agents": [{}] }))
            .is_err());
        assert!(registry
            .call("call_agents", json!({ "agents": [{ "prompt": "hi", "system": 1 }] }))
            .is_err());
        let too_many: Vec<Value> = (0..(MAX_PARALLEL_AGENTS + 1))
            .map(|index| json!({ "prompt": format!("task {index}") }))
            .collect();
        assert!(registry
            .call("call_agents", json!({ "agents": too_many }))
            .is_err());
    }

    #[test]
    fn call_agent_tool_is_registered_and_validates_arguments() {
        let registry = ToolRegistry::with_builtin_tools();
        let definitions = registry.definitions();
        let call_agent = definitions
            .iter()
            .find(|definition| definition["function"]["name"] == "call_agent")
            .expect("call_agent must be registered");
        assert_eq!(
            call_agent["function"]["parameters"]["required"],
            json!(["prompt"])
        );

        assert!(registry.call("call_agent", json!({})).is_err());
        assert!(registry.call("call_agent", json!({ "prompt": "   " })).is_err());
        assert!(registry.call("call_agent", json!({ "prompt": 42 })).is_err());
        assert!(registry
            .call("call_agent", json!({ "prompt": "hi", "system": 7 }))
            .is_err());
    }

    /// 真实调用需要凭证与网络，默认跳过：`cargo test call_agent_live -- --ignored --nocapture`
    #[test]
    #[ignore = "requires ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN) and network access"]
    fn call_agent_live_returns_text_from_sub_agent() {
        let registry = ToolRegistry::with_builtin_tools();
        let reply = registry
            .call(
                "call_agent",
                json!({ "prompt": "Reply with exactly this token and nothing else: VESPER_CALL_AGENT_OK" }),
            )
            .unwrap();
        println!("{reply:#}");
        let text = reply["text"].as_str().unwrap_or_default();
        assert!(
            text.contains("VESPER_CALL_AGENT_OK"),
            "unexpected call_agent reply: {reply:#}"
        );
    }

    #[test]
    fn tool_registration_rejects_duplicate_names() {
        struct Dummy;
        impl Tool for Dummy {
            fn name(&self) -> &'static str {
                "dummy"
            }
            fn description(&self) -> &'static str {
                "test tool"
            }
            fn parameters(&self) -> Value {
                json!({ "type": "object" })
            }
            fn execute(&self, _arguments: Value) -> Result<Value> {
                Ok(json!({ "ok": true }))
            }
        }

        let mut registry = ToolRegistry::default();
        registry.register(Dummy).unwrap();
        assert!(registry.register(Dummy).is_err());
    }
}
