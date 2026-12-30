//! Vesper Agent Router —— 多 agent 编排。
//!
//! 支持四种策略：
//! - `parallel`   ：多个子 agent 并行独立作答，再由 moderator 综合成最终答案
//! - `pipeline`   ：子 agent 顺序接力，下一阶段拿到上一阶段的输出
//! - `debate`     ：正反多方独立论证，再由 judge 裁决并给出最终答案
//! - `supervisor` ：planner 先拆解任务为并行子任务，worker 并行执行，supervisor 汇总
//!
//! 真正的模型调用通过注入的 `AgentFn` 完成（生产环境走 Anthropic SDK，测试里用假实现），
//! 所以编排逻辑可以完全离线单测。
//!
//! 容错：
//! - 每次子 agent 调用都有超时（`VESPER_AGENT_TIMEOUT_SECS`，默认 300 秒），整次编排共享一个
//!   总预算（`VESPER_ORCHESTRATE_BUDGET_SECS`，默认 900 秒）；
//! - 单个子 agent 失败 / 超时不会让整次编排失败：它的 `error` 字段会写明原因，其余结果照常综合；
//!   只有全部子 agent 都失败（或 pipeline 第一阶段就失败）才返回错误；
//! - 综合者（moderator / judge / supervisor）失败时退回到拼接各子 agent 的输出，并在 `warnings` 里说明；
//! - 因 `max_tokens` 截断的输出会标记 `truncated`，并提示给综合者 / 下一阶段。

use std::{
    pin::Pin,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::time::Instant;

pub type BoxFuture<T> = Pin<Box<dyn std::future::Future<Output = T> + Send + 'static>>;
pub type AgentFn =
    dyn Fn(SubAgentCall) -> BoxFuture<Result<SubAgentReply>> + Send + Sync + 'static;

pub const MAX_TASK_BYTES: usize = 32_000;
pub const MAX_AGENTS: usize = 6;
const MAX_TEXT_BYTES: usize = 16_000;
const MAX_MODEL_BYTES: usize = 200;
const MAX_NAME_BYTES: usize = 100;

/// 单次子 agent 调用的默认超时（秒）。
pub const DEFAULT_AGENT_TIMEOUT_SECS: u64 = 300;
/// 整次编排的默认总预算（秒）。
pub const DEFAULT_ORCHESTRATE_BUDGET_SECS: u64 = 900;
const MAX_LIMIT_SECS: u64 = 7 * 24 * 60 * 60;
/// 综合提示词中各子 agent 输出部分的总字符预算（不含原始任务）。
const MAX_SYNTHESIS_OUTPUT_CHARS: usize = 48_000;
/// 预算再紧，每个成功的子 agent 也至少保留这么多字符。
const MIN_SYNTHESIS_SHARE_CHARS: usize = 1_000;
const MAX_ERROR_CHARS: usize = 1_000;
const TRUNCATED_STOP_REASON: &str = "max_tokens";

#[derive(Clone, Debug)]
pub struct SubAgentCall {
    pub name: String,
    pub model: Option<String>,
    pub system: Option<String>,
    pub prompt: String,
}

#[derive(Clone, Debug)]
pub struct SubAgentReply {
    pub model: String,
    pub stop_reason: Option<String>,
    pub text: String,
}

#[derive(Debug, Deserialize)]
pub struct OrchestrateRequest {
    pub task: String,
    #[serde(default)]
    pub strategy: Option<String>,
    #[serde(default)]
    pub agents: Option<Vec<AgentSpec>>,
    #[serde(default)]
    pub synthesize: Option<bool>,
    #[serde(default)]
    pub max_tokens: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AgentSpec {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
    /// 支持 `{task}` / `{previous}` 占位符；省略时按策略自动拼接。
    /// pipeline 中模板没有 `{previous}` 时，上一阶段的输出会追加在末尾。
    #[serde(default)]
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentOutput {
    pub name: String,
    pub model: String,
    /// 失败时为空字符串。
    pub output: String,
    pub stop_reason: Option<String>,
    /// 输出因 `max_tokens` 被截断，结尾可能不完整。
    pub truncated: bool,
    /// 调用失败 / 超时的原因；成功时为 `null`。
    pub error: Option<String>,
}

impl AgentOutput {
    fn from_reply(name: String, reply: SubAgentReply) -> Self {
        let truncated = is_truncated(reply.stop_reason.as_deref());
        Self {
            name,
            model: reply.model,
            output: reply.text,
            stop_reason: reply.stop_reason,
            truncated,
            error: None,
        }
    }

    fn failed(name: String, model: Option<String>, error: &anyhow::Error) -> Self {
        Self {
            name,
            model: model.unwrap_or_default(),
            output: String::new(),
            stop_reason: None,
            truncated: false,
            error: Some(truncate_chars(&format!("{error:#}"), MAX_ERROR_CHARS)),
        }
    }

    fn succeeded(&self) -> bool {
        self.error.is_none()
    }
}

#[derive(Debug, Serialize)]
pub struct OrchestrateResponse {
    pub id: String,
    pub strategy: String,
    pub task: String,
    pub final_answer: String,
    pub agents: Vec<AgentOutput>,
    /// 降级处理的说明（如综合者失败后退回拼接输出）；为空时不序列化。
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// 编排的时间限制。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrchestrateLimits {
    /// 单次子 agent 调用的超时。
    pub per_call: Duration,
    /// 整次编排（所有调用合计）的总预算。
    pub total: Duration,
}

impl Default for OrchestrateLimits {
    fn default() -> Self {
        Self {
            per_call: Duration::from_secs(DEFAULT_AGENT_TIMEOUT_SECS),
            total: Duration::from_secs(DEFAULT_ORCHESTRATE_BUDGET_SECS),
        }
    }
}

impl OrchestrateLimits {
    /// 读取 `VESPER_AGENT_TIMEOUT_SECS` / `VESPER_ORCHESTRATE_BUDGET_SECS`；缺失或非法时用默认值。
    pub fn from_env() -> Self {
        Self {
            per_call: env_secs("VESPER_AGENT_TIMEOUT_SECS", DEFAULT_AGENT_TIMEOUT_SECS),
            total: env_secs("VESPER_ORCHESTRATE_BUDGET_SECS", DEFAULT_ORCHESTRATE_BUDGET_SECS),
        }
    }
}

fn env_secs(name: &str, default: u64) -> Duration {
    let secs = std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|secs| *secs > 0)
        .unwrap_or(default)
        .min(MAX_LIMIT_SECS);
    Duration::from_secs(secs)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    Parallel,
    Pipeline,
    Debate,
    Supervisor,
}

impl Strategy {
    pub fn parse(name: &str) -> std::result::Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "parallel" => Ok(Self::Parallel),
            "pipeline" => Ok(Self::Pipeline),
            "debate" => Ok(Self::Debate),
            "supervisor" => Ok(Self::Supervisor),
            other => Err(format!(
                "unknown strategy {other:?} (expected parallel, pipeline, debate, or supervisor)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Parallel => "parallel",
            Self::Pipeline => "pipeline",
            Self::Debate => "debate",
            Self::Supervisor => "supervisor",
        }
    }
}

pub fn validate_request(request: &OrchestrateRequest) -> std::result::Result<Strategy, String> {
    let task = request.task.trim();
    if task.is_empty() {
        return Err("task must not be empty".to_owned());
    }
    if task.len() > MAX_TASK_BYTES {
        return Err(format!("task exceeds the {MAX_TASK_BYTES} byte limit"));
    }
    let strategy = Strategy::parse(request.strategy.as_deref().unwrap_or("parallel"))?;
    if let Some(agents) = &request.agents {
        if agents.is_empty() {
            return Err("agents must not be empty when provided".to_owned());
        }
        if agents.len() > MAX_AGENTS {
            return Err(format!("agents must contain at most {MAX_AGENTS} items"));
        }
        for (index, agent) in agents.iter().enumerate() {
            if let Some(prompt) = &agent.prompt {
                if prompt.len() > MAX_TEXT_BYTES {
                    return Err(format!(
                        "agents[{index}].prompt exceeds the {MAX_TEXT_BYTES} byte limit"
                    ));
                }
            }
            if let Some(system) = &agent.system {
                if system.len() > MAX_TEXT_BYTES {
                    return Err(format!(
                        "agents[{index}].system exceeds the {MAX_TEXT_BYTES} byte limit"
                    ));
                }
            }
            if let Some(model) = &agent.model {
                if model.trim().is_empty() || model.len() > MAX_MODEL_BYTES {
                    return Err(format!("agents[{index}].model must be 1 to {MAX_MODEL_BYTES} bytes"));
                }
            }
            if let Some(name) = &agent.name {
                if name.len() > MAX_NAME_BYTES {
                    return Err(format!("agents[{index}].name exceeds the {MAX_NAME_BYTES} byte limit"));
                }
            }
        }
    }
    if let Some(max_tokens) = request.max_tokens {
        if !(1..=64_000).contains(&max_tokens) {
            return Err("max_tokens must be between 1 and 64000".to_owned());
        }
    }
    Ok(strategy)
}

fn spec(name: &str, system: &str) -> AgentSpec {
    AgentSpec {
        name: Some(name.to_owned()),
        model: None,
        system: Some(system.to_owned()),
        prompt: None,
    }
}

fn default_agents(strategy: Strategy) -> Vec<AgentSpec> {
    match strategy {
        Strategy::Parallel => vec![
            spec(
                "analyst",
                "你是严谨的分析师，擅长拆解问题、核查事实、步步推理并指出前提与边界条件。",
            ),
            spec(
                "engineer",
                "你是资深软件工程师，擅长给出可落地、可直接使用的技术方案与代码示例。",
            ),
        ],
        Strategy::Debate => vec![
            spec(
                "advocate",
                "你是支持方：尽可能给出有力的支持论据、可行方案与优势，并回应可预见的质疑。",
            ),
            spec(
                "critic",
                "你是反对方：尽可能找出风险、反例、漏洞与更优的替代方案，并给出具体理由。",
            ),
        ],
        Strategy::Pipeline => vec![
            spec(
                "drafter",
                "你是初稿作者：独立完成用户任务，输出完整、准确、可直接使用的初稿。",
            ),
            spec(
                "reviewer",
                "你是审校与修订者：检查上一阶段输出的错误、遗漏与表达问题，输出修订后的最终版本。直接给出最终内容，不要只列修改意见。",
            ),
        ],
        Strategy::Supervisor => Vec::new(),
    }
}

fn default_system(strategy: Strategy, name: &str) -> String {
    match strategy {
        Strategy::Parallel => format!(
            "你是「{name}」。请从你的专业角度独立、完整、高质量地完成用户任务，直接给出最终结果。"
        ),
        Strategy::Debate => format!(
            "你是「{name}」。请从你的立场出发，给出有说服力的论证与具体理由，直接输出你的观点。"
        ),
        Strategy::Pipeline => {
            format!("你是「{name}」。请完成你这一阶段的职责，输出本阶段的完整结果。")
        }
        Strategy::Supervisor => {
            format!("你是「{name}」。请独立完成分配给你的子任务，给出完整结果。")
        }
    }
}

const PARALLEL_MODERATOR_SYSTEM: &str = "你是总协调者（moderator）。下面是多位子 agent 针对同一任务给出的独立回答。请综合它们：纠正错误、去除重复、补全遗漏，输出一份准确、完整、简洁的最终答案。不要提及内部角色名或“子 agent”，直接回答用户任务。使用与用户任务相同的语言。";
const DEBATE_MODERATOR_SYSTEM: &str = "你是公正的裁判（judge）。下面是持不同立场的子 agent 对同一问题的论证。请找出关键分歧，批判性评估各方理由，取舍后给出有依据的最终结论，直接回答用户任务，不要提及内部角色名。使用与用户任务相同的语言。";
const SUPERVISOR_MODERATOR_SYSTEM: &str = "你是总指挥（supervisor）。下面是成员按计划完成的子任务结果。请整合为一份完整、准确的最终答案：补全衔接、纠正不一致之处，直接回答原始任务，不要提及内部角色名。使用与用户任务相同的语言。";
const TRUNCATED_PREVIOUS_NOTE: &str =
    "（注意：上一阶段的输出因长度上限被截断，结尾可能不完整，请酌情补全。）";

fn is_truncated(stop_reason: Option<&str>) -> bool {
    stop_reason == Some(TRUNCATED_STOP_REASON)
}

#[cfg(test)]
fn char_len(text: &str) -> usize {
    text.chars().count()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_owned(),
    }
}

/// 只截取开头 `max_chars` 个字符；返回截取结果与是否发生了截取。
fn clip_chars(text: &str, max_chars: usize) -> (&str, bool) {
    match text.char_indices().nth(max_chars) {
        Some((end, _)) => (&text[..end], true),
        None => (text, false),
    }
}

/// 单遍替换 `{task}` / `{previous}`：替换进来的文本里即使含有占位符也不会被再次替换。
fn render_prompt(template: &str, task: &str, previous: &str) -> String {
    let mut rendered = String::with_capacity(template.len() + task.len() + previous.len());
    let mut rest = template;
    while let Some(position) = rest.find('{') {
        rendered.push_str(&rest[..position]);
        let tail = &rest[position..];
        if let Some(after) = tail.strip_prefix("{task}") {
            rendered.push_str(task);
            rest = after;
        } else if let Some(after) = tail.strip_prefix("{previous}") {
            rendered.push_str(previous);
            rest = after;
        } else {
            rendered.push('{');
            rest = &tail[1..];
        }
    }
    rendered.push_str(rest);
    rendered
}

fn resolve_agent_name(agent: &AgentSpec, index: usize) -> String {
    agent
        .name
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("agent_{}", index + 1))
}

fn build_call(
    agent: &AgentSpec,
    index: usize,
    strategy: Strategy,
    task: &str,
    previous: &str,
) -> SubAgentCall {
    let name = resolve_agent_name(agent, index);
    let system = agent
        .system
        .as_deref()
        .map(str::trim)
        .filter(|system| !system.is_empty())
        .map(str::to_owned)
        .or_else(|| Some(default_system(strategy, &name)));
    let prompt = match agent.prompt.as_deref() {
        Some(template) if !template.trim().is_empty() => {
            let mut prompt = render_prompt(template, task, previous);
            // 自定义模板忘了写 `{previous}` 时，pipeline 的上一阶段输出不能悄悄丢掉。
            if !previous.is_empty() && !template.contains("{previous}") {
                prompt.push_str("\n\n上一阶段的输出：\n");
                prompt.push_str(previous);
            }
            prompt
        }
        _ => match strategy {
            Strategy::Pipeline if !previous.is_empty() => format!(
                "原始任务：\n{task}\n\n上一阶段的输出：\n{previous}\n\n请基于上一阶段的输出完成你这一环节，直接输出最终结果。"
            ),
            _ => task.to_owned(),
        },
    };
    SubAgentCall {
        name,
        model: agent.model.clone().filter(|model| !model.trim().is_empty()),
        system,
        prompt,
    }
}

/// 带超时与总预算地调用子 agent。
#[derive(Clone)]
struct Runner {
    caller: Arc<AgentFn>,
    per_call: Duration,
    deadline: Instant,
}

impl Runner {
    fn new(caller: Arc<AgentFn>, limits: OrchestrateLimits) -> Self {
        let total = limits.total.min(Duration::from_secs(MAX_LIMIT_SECS));
        Self {
            caller,
            per_call: limits.per_call,
            deadline: Instant::now() + total,
        }
    }

    async fn call(&self, call: SubAgentCall) -> Result<SubAgentReply> {
        let name = call.name.clone();
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(anyhow!(
                "sub-agent '{name}' was not run: the orchestration time budget is exhausted"
            ));
        }
        let limit = self.per_call.min(remaining);
        match tokio::time::timeout(limit, (self.caller)(call)).await {
            Ok(Ok(reply)) => Ok(reply),
            Ok(Err(error)) => Err(error.context(format!("sub-agent '{name}' failed"))),
            Err(_) => Err(anyhow!(
                "sub-agent '{name}' timed out after {:.1}s",
                limit.as_secs_f64()
            )),
        }
    }
}

/// 并行调用；单个调用失败只体现在对应条目的 `error` 上，不影响其他调用。
async fn run_parallel(runner: &Runner, calls: Vec<SubAgentCall>) -> Vec<AgentOutput> {
    let meta: Vec<(String, Option<String>)> = calls
        .iter()
        .map(|call| (call.name.clone(), call.model.clone()))
        .collect();
    let mut set = tokio::task::JoinSet::new();
    for (index, call) in calls.into_iter().enumerate() {
        let runner = runner.clone();
        set.spawn(async move { (index, runner.call(call).await) });
    }
    let mut slots: Vec<Option<AgentOutput>> = (0..meta.len()).map(|_| None).collect();
    while let Some(joined) = set.join_next().await {
        // JoinError（panic）拿不到下标，留空后统一补成失败条目。
        let Ok((index, result)) = joined else {
            continue;
        };
        let (name, model) = meta[index].clone();
        slots[index] = Some(match result {
            Ok(reply) => AgentOutput::from_reply(name, reply),
            Err(error) => AgentOutput::failed(name, model, &error),
        });
    }
    slots
        .into_iter()
        .zip(meta)
        .map(|(slot, (name, model))| {
            slot.unwrap_or_else(|| {
                AgentOutput::failed(
                    name.clone(),
                    model,
                    &anyhow!("sub-agent '{name}' task panicked or was cancelled"),
                )
            })
        })
        .collect()
}

/// 所有子 agent 都失败时返回汇总错误。
fn ensure_any_succeeded(outputs: &[AgentOutput]) -> Result<()> {
    if outputs.iter().any(AgentOutput::succeeded) {
        return Ok(());
    }
    let errors = outputs
        .iter()
        .map(|output| {
            output
                .error
                .clone()
                .unwrap_or_else(|| format!("sub-agent '{}' failed", output.name))
        })
        .collect::<Vec<_>>()
        .join("; ");
    Err(anyhow!("all sub-agents failed: {errors}"))
}

/// 综合提示词：失败的子 agent 只列出失败原因；截断的输出带提示；总长度受 `MAX_SYNTHESIS_OUTPUT_CHARS` 约束。
fn build_synthesis_prompt(task: &str, outputs: &[AgentOutput]) -> String {
    let mut prompt = format!("原始任务：\n{task}\n\n各位子 agent 的输出：\n");
    let succeeded = outputs.iter().filter(|output| output.succeeded()).count().max(1);
    let share = (MAX_SYNTHESIS_OUTPUT_CHARS / succeeded).max(MIN_SYNTHESIS_SHARE_CHARS);
    for (index, output) in outputs.iter().enumerate() {
        if let Some(error) = &output.error {
            prompt.push_str(&format!(
                "\n### [{index}] {}（调用失败，没有输出：{}）\n",
                output.name,
                truncate_chars(error, 300)
            ));
            continue;
        }
        let (body, clipped) = clip_chars(&output.output, share);
        prompt.push_str(&format!(
            "\n### [{index}] {} (model: {})\n",
            output.name, output.model
        ));
        let mut notes = Vec::new();
        if output.truncated {
            notes.push("该输出达到长度上限被截断，结尾可能不完整");
        }
        if clipped {
            notes.push("为控制长度，这里只保留了开头部分");
        }
        if !notes.is_empty() {
            prompt.push_str(&format!("（注意：{}）\n", notes.join("；")));
        }
        prompt.push_str(body);
        if clipped {
            prompt.push_str("\n…（已截断）");
        }
        prompt.push('\n');
    }
    prompt
}

async fn synthesize(
    runner: &Runner,
    name: &str,
    system: &str,
    task: &str,
    outputs: &[AgentOutput],
) -> Result<AgentOutput> {
    let reply = runner
        .call(SubAgentCall {
            name: name.to_owned(),
            model: None,
            system: Some(system.to_owned()),
            prompt: build_synthesis_prompt(task, outputs),
        })
        .await?;
    Ok(AgentOutput::from_reply(name.to_owned(), reply))
}

/// 综合各子 agent 的输出；综合者失败时退回拼接输出并记录 warning。
async fn finish(
    runner: &Runner,
    synthesize_output: bool,
    name: &str,
    system: &str,
    task: &str,
    outputs: &[AgentOutput],
    warnings: &mut Vec<String>,
) -> String {
    if !synthesize_output {
        return join_outputs(outputs);
    }
    match synthesize(runner, name, system, task, outputs).await {
        Ok(output) => {
            if output.truncated {
                warnings.push(format!(
                    "{name} output was truncated by max_tokens and may be incomplete"
                ));
            }
            output.output
        }
        Err(error) => {
            warnings.push(format!(
                "{name} failed, returning the joined sub-agent outputs instead: {}",
                truncate_chars(&format!("{error:#}"), MAX_ERROR_CHARS)
            ));
            join_outputs(outputs)
        }
    }
}

fn strip_code_fence(text: &str) -> &str {
    let trimmed = text.trim();
    let without_open = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed);
    without_open
        .strip_suffix("```")
        .unwrap_or(without_open)
        .trim()
}

#[derive(Debug, Deserialize)]
struct PlannedSubtask {
    #[serde(default)]
    name: Option<String>,
    instruction: String,
}

fn parse_plan(text: &str, max_workers: usize) -> Vec<PlannedSubtask> {
    let cleaned = strip_code_fence(text);
    let candidate = match (cleaned.find('['), cleaned.rfind(']')) {
        (Some(start), Some(end)) if end > start => &cleaned[start..=end],
        _ => cleaned,
    };
    let parsed: std::result::Result<Vec<PlannedSubtask>, _> = serde_json::from_str(candidate);
    let mut subtasks: Vec<PlannedSubtask> = parsed
        .unwrap_or_default()
        .into_iter()
        .filter(|task| !task.instruction.trim().is_empty())
        .take(max_workers.max(1))
        .collect();
    if subtasks.is_empty() {
        subtasks.push(PlannedSubtask {
            name: Some("worker".to_owned()),
            instruction: "直接完整地完成用户任务，给出最终答案。".to_owned(),
        });
    }
    subtasks
}

fn planner_system(max_workers: usize) -> String {
    let split = if max_workers <= 1 {
        "把用户任务整理为 1 个完整、可独立执行的子任务".to_owned()
    } else {
        format!("把用户任务拆解为 2 到 {max_workers} 个可并行执行的独立子任务（彼此不依赖）")
    };
    format!(
        "你是任务规划者。{split}。只输出一个 JSON 数组，每个元素形如 {{\"name\":\"简短角色名\",\"instruction\":\"子任务说明\"}}，不要输出任何其他文字或代码围栏。"
    )
}

fn now_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

/// 按环境变量里的时间限制执行编排（见 [`OrchestrateLimits::from_env`]）。
pub async fn orchestrate(
    request: OrchestrateRequest,
    caller: Arc<AgentFn>,
) -> Result<OrchestrateResponse> {
    orchestrate_with_limits(request, caller, OrchestrateLimits::from_env()).await
}

pub async fn orchestrate_with_limits(
    request: OrchestrateRequest,
    caller: Arc<AgentFn>,
    limits: OrchestrateLimits,
) -> Result<OrchestrateResponse> {
    let strategy = validate_request(&request).map_err(|message| anyhow!(message))?;
    let runner = Runner::new(caller, limits);
    let task = request.task.trim().to_owned();
    let synthesize_output = request.synthesize.unwrap_or(true);
    let specs: Vec<AgentSpec> = match &request.agents {
        Some(list) if !list.is_empty() => list.clone(),
        _ => default_agents(strategy),
    };
    let mut warnings = Vec::new();

    let (final_answer, agents) = match strategy {
        Strategy::Parallel | Strategy::Debate => {
            let calls: Vec<SubAgentCall> = specs
                .iter()
                .enumerate()
                .map(|(index, agent)| build_call(agent, index, strategy, &task, ""))
                .collect();
            let outputs = run_parallel(&runner, calls).await;
            ensure_any_succeeded(&outputs)?;
            let (name, system) = if strategy == Strategy::Debate {
                ("judge", DEBATE_MODERATOR_SYSTEM)
            } else {
                ("moderator", PARALLEL_MODERATOR_SYSTEM)
            };
            let final_answer = finish(
                &runner,
                synthesize_output,
                name,
                system,
                &task,
                &outputs,
                &mut warnings,
            )
            .await;
            (final_answer, outputs)
        }
        Strategy::Pipeline => {
            let mut outputs: Vec<AgentOutput> = Vec::new();
            let mut previous = String::new();
            let mut previous_truncated = false;
            for (index, agent) in specs.iter().enumerate() {
                let mut call = build_call(agent, index, strategy, &task, &previous);
                if previous_truncated {
                    call.prompt.push_str("\n\n");
                    call.prompt.push_str(TRUNCATED_PREVIOUS_NOTE);
                }
                let name = call.name.clone();
                let model = call.model.clone();
                match runner.call(call).await {
                    Ok(reply) => {
                        let output = AgentOutput::from_reply(name, reply);
                        previous = output.output.clone();
                        previous_truncated = output.truncated;
                        outputs.push(output);
                    }
                    Err(error) => {
                        if outputs.is_empty() {
                            return Err(error.context(format!("pipeline stage '{name}' failed")));
                        }
                        let skipped = specs.len() - index - 1;
                        warnings.push(format!(
                            "pipeline stopped at stage '{name}' ({skipped} later stage(s) skipped); final_answer is the last successful stage's output"
                        ));
                        outputs.push(AgentOutput::failed(name, model, &error));
                        break;
                    }
                }
            }
            if previous_truncated {
                warnings.push(
                    "the last pipeline stage was truncated by max_tokens and may be incomplete"
                        .to_owned(),
                );
            }
            let final_answer = outputs
                .iter()
                .rev()
                .find(|output| output.succeeded())
                .map(|output| output.output.clone())
                .unwrap_or_default();
            (final_answer, outputs)
        }
        Strategy::Supervisor => {
            let max_workers = if specs.is_empty() {
                3
            } else {
                specs.len().min(MAX_AGENTS)
            };
            let plan_text = match runner
                .call(SubAgentCall {
                    name: "planner".to_owned(),
                    model: None,
                    system: Some(planner_system(max_workers)),
                    prompt: format!("用户任务：\n{task}"),
                })
                .await
            {
                Ok(reply) => reply.text,
                Err(error) => {
                    warnings.push(format!(
                        "planner failed, falling back to a single worker: {}",
                        truncate_chars(&format!("{error:#}"), MAX_ERROR_CHARS)
                    ));
                    String::new()
                }
            };
            let subtasks = parse_plan(&plan_text, max_workers);
            let calls: Vec<SubAgentCall> = subtasks
                .iter()
                .enumerate()
                .map(|(index, subtask)| {
                    let name = subtask
                        .name
                        .as_deref()
                        .map(str::trim)
                        .filter(|name| !name.is_empty())
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("worker_{}", index + 1));
                    let spec = specs.get(index);
                    let system = spec
                        .and_then(|agent| agent.system.clone())
                        .filter(|system| !system.trim().is_empty())
                        .unwrap_or_else(|| default_system(Strategy::Supervisor, &name));
                    SubAgentCall {
                        name,
                        model: spec
                            .and_then(|agent| agent.model.clone())
                            .filter(|model| !model.trim().is_empty()),
                        system: Some(system),
                        prompt: format!(
                            "总任务：\n{task}\n\n你负责的子任务：{}\n\n请独立完成该子任务并给出完整结果。",
                            subtask.instruction.trim()
                        ),
                    }
                })
                .collect();
            let outputs = run_parallel(&runner, calls).await;
            ensure_any_succeeded(&outputs)?;
            let final_answer = finish(
                &runner,
                synthesize_output,
                "supervisor",
                SUPERVISOR_MODERATOR_SYSTEM,
                &task,
                &outputs,
                &mut warnings,
            )
            .await;
            (final_answer, outputs)
        }
    };

    Ok(OrchestrateResponse {
        id: format!("orch-{}", now_millis()),
        strategy: strategy.as_str().to_owned(),
        task,
        final_answer,
        agents,
        warnings,
    })
}

/// 拼接成功的子 agent 输出（失败的条目只在 `agents[].error` 里体现）。
fn join_outputs(outputs: &[AgentOutput]) -> String {
    outputs
        .iter()
        .filter(|output| output.succeeded())
        .map(|output| format!("[{}]\n{}", output.name, output.output))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// 供测试与调用方验证响应结构。
pub fn _response_to_json(response: &OrchestrateResponse) -> Value {
    serde_json::to_value(response).unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    type Recorded = Arc<Mutex<Vec<SubAgentCall>>>;

    fn reply(text: &str, stop_reason: &str) -> Result<SubAgentReply> {
        Ok(SubAgentReply {
            model: "fake-model".to_owned(),
            stop_reason: Some(stop_reason.to_owned()),
            text: text.to_owned(),
        })
    }

    /// 假子 agent：记录所有调用；对 moderator/judge/supervisor/planner 返回固定结果。
    fn fake_caller(recorded: Recorded) -> Arc<AgentFn> {
        Arc::new(move |call: SubAgentCall| {
            recorded.lock().unwrap().push(call.clone());
            let name = call.name.clone();
            Box::pin(async move {
                let text = match name.as_str() {
                    "planner" => "[{\"name\":\"coder\",\"instruction\":\"写代码\"},{\"name\":\"tester\",\"instruction\":\"写测试\"}]".to_owned(),
                    "moderator" | "judge" | "supervisor" => format!("FINAL<{name}>"),
                    other => format!("OUT<{other}>"),
                };
                reply(&text, "end_turn")
            })
        })
    }

    /// 按名字决定行为的假子 agent：返回 `None` 时走 `fake_caller` 的默认结果。
    fn scripted_caller(
        recorded: Recorded,
        script: impl Fn(&str) -> Option<BoxFuture<Result<SubAgentReply>>> + Send + Sync + 'static,
    ) -> Arc<AgentFn> {
        let fallback = fake_caller(Arc::default());
        Arc::new(move |call: SubAgentCall| {
            recorded.lock().unwrap().push(call.clone());
            match script(&call.name) {
                Some(future) => future,
                None => fallback(call),
            }
        })
    }

    fn sleep_then(duration: Duration, text: &'static str) -> BoxFuture<Result<SubAgentReply>> {
        Box::pin(async move {
            tokio::time::sleep(duration).await;
            reply(text, "end_turn")
        })
    }

    fn fail(message: &'static str) -> BoxFuture<Result<SubAgentReply>> {
        Box::pin(async move { Err(anyhow!(message)) })
    }

    fn request(task: &str, strategy: Option<&str>) -> OrchestrateRequest {
        OrchestrateRequest {
            task: task.to_owned(),
            strategy: strategy.map(str::to_owned),
            agents: None,
            synthesize: None,
            max_tokens: None,
        }
    }

    fn limits(per_call_ms: u64, total_ms: u64) -> OrchestrateLimits {
        OrchestrateLimits {
            per_call: Duration::from_millis(per_call_ms),
            total: Duration::from_millis(total_ms),
        }
    }

    fn agent(name: &str, prompt: Option<&str>) -> AgentSpec {
        AgentSpec {
            name: Some(name.to_owned()),
            model: None,
            system: None,
            prompt: prompt.map(str::to_owned),
        }
    }

    #[tokio::test]
    async fn parallel_runs_default_agents_and_synthesizes() {
        let recorded: Recorded = Arc::default();
        let response = orchestrate(request("解释所有权", Some("parallel")), fake_caller(recorded.clone()))
            .await
            .unwrap();
        assert_eq!(response.strategy, "parallel");
        assert_eq!(response.final_answer, "FINAL<moderator>");
        assert!(response.warnings.is_empty());
        let names: Vec<_> = response.agents.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["analyst", "engineer"]);
        assert_eq!(response.agents[0].output, "OUT<analyst>");
        assert_eq!(response.agents[1].output, "OUT<engineer>");
        assert!(response.agents.iter().all(|a| a.error.is_none() && !a.truncated));
        let calls = recorded.lock().unwrap();
        assert_eq!(calls.len(), 3, "2 agents + 1 moderator");
        let analyst = calls
            .iter()
            .find(|call| call.name == "analyst")
            .expect("analyst must be called");
        assert!(analyst.system.as_deref().unwrap().contains("分析师"));
        assert_eq!(calls[2].name, "moderator");
        assert!(calls[2].prompt.contains("OUT<analyst>"));
        assert!(calls[2].prompt.contains("OUT<engineer>"));
    }

    #[tokio::test]
    async fn parallel_without_synthesis_joins_outputs() {
        let recorded: Recorded = Arc::default();
        let mut req = request("任务", Some("parallel"));
        req.agents = Some(vec![
            AgentSpec { name: Some("a".into()), model: Some("m-a".into()), system: None, prompt: None },
            AgentSpec { name: Some("b".into()), model: None, system: Some("自定义系统".into()), prompt: Some("按 {task} 处理".into()) },
        ]);
        req.synthesize = Some(false);
        let response = orchestrate(req, fake_caller(recorded.clone())).await.unwrap();
        assert_eq!(response.final_answer, "[a]\nOUT<a>\n\n[b]\nOUT<b>");
        assert_eq!(response.agents[0].model, "fake-model");
        let calls = recorded.lock().unwrap();
        assert_eq!(calls.len(), 2, "no moderator call");
        assert_eq!(calls[0].model.as_deref(), Some("m-a"));
        assert_eq!(calls[1].prompt, "按 任务 处理");
        assert_eq!(calls[1].system.as_deref(), Some("自定义系统"));
    }

    #[tokio::test]
    async fn pipeline_feeds_previous_output_into_next_stage() {
        let recorded: Recorded = Arc::default();
        let response = orchestrate(request("写一篇博客", Some("pipeline")), fake_caller(recorded.clone()))
            .await
            .unwrap();
        assert_eq!(response.final_answer, "OUT<reviewer>");
        let names: Vec<_> = response.agents.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["drafter", "reviewer"]);
        let calls = recorded.lock().unwrap();
        assert_eq!(calls.len(), 2, "pipeline must stay sequential");
        assert_eq!(calls[0].prompt, "写一篇博客");
        assert!(calls[1].prompt.contains("OUT<drafter>"));
        assert!(calls[1].prompt.contains("写一篇博客"));
    }

    #[tokio::test]
    async fn pipeline_template_without_previous_still_gets_previous_output() {
        let recorded: Recorded = Arc::default();
        let mut req = request("任务 {previous}", Some("pipeline"));
        req.agents = Some(vec![
            agent("first", Some("做：{task}")),
            agent("second", Some("润色：{task}")),
        ]);
        let response = orchestrate(req, fake_caller(recorded.clone())).await.unwrap();
        assert_eq!(response.final_answer, "OUT<second>");
        let calls = recorded.lock().unwrap();
        // 任务里的 `{previous}` 是用户文本，不能被替换。
        assert_eq!(calls[0].prompt, "做：任务 {previous}");
        assert_eq!(
            calls[1].prompt,
            "润色：任务 {previous}\n\n上一阶段的输出：\nOUT<first>"
        );
    }

    #[test]
    fn prompt_placeholders_are_substituted_in_a_single_pass() {
        assert_eq!(
            render_prompt("A {task} B {previous} C {other} {", "x {previous}", "P {task}"),
            "A x {previous} B P {task} C {other} {"
        );
        assert_eq!(render_prompt("{previous}{task}", "t", "p"), "pt");
    }

    #[tokio::test]
    async fn debate_uses_advocate_critic_and_judge() {
        let recorded: Recorded = Arc::default();
        let response = orchestrate(request("远程办公好不好", Some("debate")), fake_caller(recorded.clone()))
            .await
            .unwrap();
        assert_eq!(response.final_answer, "FINAL<judge>");
        let names: Vec<_> = response.agents.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["advocate", "critic"]);
        let calls = recorded.lock().unwrap();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[2].name, "judge");
    }

    #[tokio::test]
    async fn supervisor_plans_then_runs_workers_in_parallel() {
        let recorded: Recorded = Arc::default();
        let response = orchestrate(request("做一个贪吃蛇游戏", Some("supervisor")), fake_caller(recorded.clone()))
            .await
            .unwrap();
        assert_eq!(response.final_answer, "FINAL<supervisor>");
        let names: Vec<_> = response.agents.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["coder", "tester"]);
        let calls = recorded.lock().unwrap();
        assert_eq!(calls.len(), 4, "planner + 2 workers + supervisor");
        assert_eq!(calls[0].name, "planner");
        assert!(calls[0].system.as_deref().unwrap().contains("2 到 3 个"));
        assert!(calls[1].prompt.contains("做一个贪吃蛇游戏"));
        assert!(calls[1].prompt.contains("写代码"));
        assert!(calls[3].prompt.contains("OUT<coder>"));
    }

    #[test]
    fn planner_wording_handles_a_single_worker() {
        let single = planner_system(1);
        assert!(!single.contains("2 到 1"), "{single}");
        assert!(single.contains("1 个"));
        assert!(planner_system(4).contains("2 到 4 个"));
    }

    #[tokio::test]
    async fn supervisor_falls_back_when_planner_output_is_not_json() {
        let recorded: Recorded = Arc::default();
        let caller = scripted_caller(recorded, |name| match name {
            "planner" => Some(Box::pin(async { reply("抱歉，我不想输出 JSON", "end_turn") }) as BoxFuture<_>),
            _ => None,
        });
        let response = orchestrate(request("任务", Some("supervisor")), caller).await.unwrap();
        assert_eq!(response.final_answer, "FINAL<supervisor>");
        assert_eq!(response.agents.len(), 1);
        assert_eq!(response.agents[0].name, "worker");
        assert!(response.agents[0].output.starts_with("OUT<"));
    }

    #[tokio::test]
    async fn supervisor_survives_a_failing_planner() {
        let recorded: Recorded = Arc::default();
        let caller = scripted_caller(recorded, |name| (name == "planner").then(|| fail("planner down")));
        let response = orchestrate(request("任务", Some("supervisor")), caller).await.unwrap();
        assert_eq!(response.final_answer, "FINAL<supervisor>");
        assert_eq!(response.agents[0].name, "worker");
        assert!(response.warnings[0].contains("planner down"));
    }

    #[test]
    fn validation_rejects_bad_requests() {
        assert!(validate_request(&request("", None)).is_err());
        assert!(validate_request(&request("   ", Some("parallel"))).is_err());
        assert!(validate_request(&request("ok", Some("unknown"))).is_err());

        let mut too_many = request("ok", Some("parallel"));
        too_many.agents = Some(
            (0..(MAX_AGENTS + 1))
                .map(|_| AgentSpec { name: None, model: None, system: None, prompt: None })
                .collect(),
        );
        assert!(validate_request(&too_many).is_err());

        let mut empty_agents = request("ok", Some("parallel"));
        empty_agents.agents = Some(Vec::new());
        assert!(validate_request(&empty_agents).is_err());

        let mut bad_tokens = request("ok", None);
        bad_tokens.max_tokens = Some(0);
        assert!(validate_request(&bad_tokens).is_err());

        assert!(validate_request(&request("ok", None)).is_ok());
        assert_eq!(Strategy::parse("DEBATE").unwrap(), Strategy::Debate);
    }

    #[tokio::test]
    async fn one_failing_sub_agent_does_not_fail_the_whole_run() {
        let recorded: Recorded = Arc::default();
        let caller = scripted_caller(recorded.clone(), |name| {
            (name == "analyst").then(|| fail("upstream exploded"))
        });
        let response = orchestrate(request("task", Some("parallel")), caller).await.unwrap();
        assert_eq!(response.final_answer, "FINAL<moderator>");
        let analyst = &response.agents[0];
        assert_eq!(analyst.name, "analyst");
        assert!(analyst.output.is_empty());
        let error = analyst.error.as_deref().unwrap();
        assert!(error.contains("analyst") && error.contains("upstream exploded"), "{error}");
        assert!(response.agents[1].error.is_none());

        let calls = recorded.lock().unwrap();
        let moderator = calls.iter().find(|call| call.name == "moderator").unwrap();
        assert!(moderator.prompt.contains("调用失败"));
        assert!(moderator.prompt.contains("OUT<engineer>"));

        let json = _response_to_json(&response);
        assert!(json["agents"][0]["error"].is_string());
        assert!(json["agents"][1]["error"].is_null());
        assert_eq!(json["agents"][1]["truncated"], false);
        assert!(json.get("warnings").is_none(), "empty warnings are omitted");
    }

    #[tokio::test]
    async fn all_sub_agents_failing_surfaces_error() {
        let caller = scripted_caller(Arc::default(), |name| {
            (name != "moderator").then(|| fail("upstream exploded"))
        });
        let error = orchestrate(request("task", Some("parallel")), caller).await.unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("analyst") && message.contains("engineer"), "{message}");
    }

    #[tokio::test]
    async fn slow_sub_agent_times_out_without_blocking_others() {
        let caller = scripted_caller(Arc::default(), |name| {
            (name == "analyst").then(|| sleep_then(Duration::from_secs(30), "too late"))
        });
        let started = std::time::Instant::now();
        let response = orchestrate_with_limits(request("task", Some("parallel")), caller, limits(100, 10_000))
            .await
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(response.agents[0].error.as_deref().unwrap().contains("timed out"));
        assert_eq!(response.agents[1].output, "OUT<engineer>");
        assert_eq!(response.final_answer, "FINAL<moderator>");
    }

    #[tokio::test]
    async fn total_budget_is_shared_across_stages() {
        let caller = scripted_caller(Arc::default(), |name| {
            (name == "reviewer").then(|| sleep_then(Duration::from_secs(30), "too late"))
        });
        let started = std::time::Instant::now();
        let response = orchestrate_with_limits(request("task", Some("pipeline")), caller, limits(60_000, 200))
            .await
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(response.final_answer, "OUT<drafter>");
        assert!(response.agents[1].error.as_deref().unwrap().contains("timed out"));
        assert!(response.warnings[0].contains("reviewer"));
    }

    #[tokio::test]
    async fn pipeline_failing_on_the_first_stage_is_an_error() {
        let caller = scripted_caller(Arc::default(), |name| (name == "drafter").then(|| fail("boom")));
        let error = orchestrate(request("task", Some("pipeline")), caller).await.unwrap_err();
        assert!(format!("{error:#}").contains("drafter"));
    }

    #[tokio::test]
    async fn failing_moderator_falls_back_to_joined_outputs() {
        let caller = scripted_caller(Arc::default(), |name| (name == "moderator").then(|| fail("overloaded")));
        let response = orchestrate(request("task", Some("parallel")), caller).await.unwrap();
        assert_eq!(response.final_answer, "[analyst]\nOUT<analyst>\n\n[engineer]\nOUT<engineer>");
        assert!(response.warnings[0].contains("overloaded"));
    }

    #[tokio::test]
    async fn truncated_outputs_are_flagged_to_the_synthesizer() {
        let recorded: Recorded = Arc::default();
        let caller = scripted_caller(recorded.clone(), |name| {
            (name == "analyst")
                .then(|| Box::pin(async { reply("半截的回答", TRUNCATED_STOP_REASON) }) as BoxFuture<_>)
        });
        let response = orchestrate(request("task", Some("parallel")), caller).await.unwrap();
        assert!(response.agents[0].truncated);
        assert!(!response.agents[1].truncated);
        let calls = recorded.lock().unwrap();
        let moderator = calls.iter().find(|call| call.name == "moderator").unwrap();
        assert!(moderator.prompt.contains("被截断"));
    }

    #[test]
    fn synthesis_prompt_is_capped() {
        let output = |name: &str| AgentOutput {
            name: name.to_owned(),
            model: "m".to_owned(),
            output: "字".repeat(100_000),
            stop_reason: None,
            truncated: false,
            error: None,
        };
        let outputs = vec![output("a"), output("b"), output("c")];
        let prompt = build_synthesis_prompt("任务", &outputs);
        assert!(char_len(&prompt) < MAX_SYNTHESIS_OUTPUT_CHARS + 1_000, "{}", char_len(&prompt));
        assert_eq!(prompt.matches("（已截断）").count(), 3);

        let short = build_synthesis_prompt("任务", &[AgentOutput { output: "短".into(), ..output("a") }]);
        assert!(!short.contains("已截断"));
    }

    #[test]
    fn plan_parser_handles_code_fence_and_limits() {
        let plan = parse_plan(
            "```json\n[{\"name\":\"a\",\"instruction\":\"do a\"},{\"name\":\"b\",\"instruction\":\"do b\"},{\"name\":\"c\",\"instruction\":\"do c\"}]\n```",
            2,
        );
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].name.as_deref(), Some("a"));

        let plan = parse_plan("not json", 3);
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].name.as_deref(), Some("worker"));
    }
}
