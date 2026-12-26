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

use std::{
    pin::Pin,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub type BoxFuture<T> = Pin<Box<dyn std::future::Future<Output = T> + Send + 'static>>;
pub type AgentFn =
    dyn Fn(SubAgentCall) -> BoxFuture<Result<SubAgentReply>> + Send + Sync + 'static;

pub const MAX_TASK_BYTES: usize = 32_000;
pub const MAX_AGENTS: usize = 6;
const MAX_TEXT_BYTES: usize = 16_000;
const MAX_MODEL_BYTES: usize = 200;
const MAX_NAME_BYTES: usize = 100;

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
    #[serde(default)]
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentOutput {
    pub name: String,
    pub model: String,
    pub output: String,
    pub stop_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct OrchestrateResponse {
    pub id: String,
    pub strategy: String,
    pub task: String,
    pub final_answer: String,
    pub agents: Vec<AgentOutput>,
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

fn render_prompt(template: &str, task: &str, previous: &str) -> String {
    template.replace("{task}", task).replace("{previous}", previous)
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
        Some(template) if !template.trim().is_empty() => render_prompt(template, task, previous),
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

async fn run_parallel(caller: &Arc<AgentFn>, calls: Vec<SubAgentCall>) -> Result<Vec<AgentOutput>> {
    let total = calls.len();
    let mut set = tokio::task::JoinSet::new();
    for (index, call) in calls.into_iter().enumerate() {
        let caller = Arc::clone(caller);
        set.spawn(async move {
            let name = call.name.clone();
            let result = caller(call).await;
            (index, name, result)
        });
    }
    let mut slots: Vec<Option<AgentOutput>> = (0..total).map(|_| None).collect();
    while let Some(joined) = set.join_next().await {
        let (index, name, result) = joined.map_err(|error| anyhow!("sub-agent task failed: {error}"))?;
        let reply = result.with_context(|| format!("sub-agent '{name}' failed"))?;
        slots[index] = Some(AgentOutput {
            name,
            model: reply.model,
            output: reply.text,
            stop_reason: reply.stop_reason,
        });
    }
    Ok(slots.into_iter().flatten().collect())
}

async fn synthesize(
    caller: &Arc<AgentFn>,
    name: &str,
    system: &str,
    task: &str,
    outputs: &[AgentOutput],
) -> Result<AgentOutput> {
    let mut prompt = format!("原始任务：\n{task}\n\n各位子 agent 的输出：\n");
    for (index, output) in outputs.iter().enumerate() {
        prompt.push_str(&format!(
            "\n### [{index}] {} (model: {})\n{}\n",
            output.name, output.model, output.output
        ));
    }
    let reply = caller(SubAgentCall {
        name: name.to_owned(),
        model: None,
        system: Some(system.to_owned()),
        prompt,
    })
    .await
    .with_context(|| format!("{name} call failed"))?;
    Ok(AgentOutput {
        name: name.to_owned(),
        model: reply.model,
        output: reply.text,
        stop_reason: reply.stop_reason,
    })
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

fn now_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

pub async fn orchestrate(
    request: OrchestrateRequest,
    caller: Arc<AgentFn>,
) -> Result<OrchestrateResponse> {
    let strategy = validate_request(&request).map_err(|message| anyhow!(message))?;
    let task = request.task.trim().to_owned();
    let synthesize_output = request.synthesize.unwrap_or(true);
    let specs: Vec<AgentSpec> = match &request.agents {
        Some(list) if !list.is_empty() => list.clone(),
        _ => default_agents(strategy),
    };

    let (final_answer, agents) = match strategy {
        Strategy::Parallel | Strategy::Debate => {
            let calls: Vec<SubAgentCall> = specs
                .iter()
                .enumerate()
                .map(|(index, agent)| build_call(agent, index, strategy, &task, ""))
                .collect();
            let outputs = run_parallel(&caller, calls).await?;
            let final_answer = if synthesize_output {
                let system = if strategy == Strategy::Debate {
                    DEBATE_MODERATOR_SYSTEM
                } else {
                    PARALLEL_MODERATOR_SYSTEM
                };
                let name = if strategy == Strategy::Debate {
                    "judge"
                } else {
                    "moderator"
                };
                synthesize(&caller, name, system, &task, &outputs)
                    .await?
                    .output
            } else {
                join_outputs(&outputs)
            };
            (final_answer, outputs)
        }
        Strategy::Pipeline => {
            let mut outputs = Vec::new();
            let mut previous = String::new();
            for (index, agent) in specs.iter().enumerate() {
                let call = build_call(agent, index, strategy, &task, &previous);
                let name = call.name.clone();
                let reply = caller(call)
                    .await
                    .with_context(|| format!("pipeline stage '{name}' failed"))?;
                previous = reply.text.clone();
                outputs.push(AgentOutput {
                    name,
                    model: reply.model,
                    output: reply.text,
                    stop_reason: reply.stop_reason,
                });
            }
            let final_answer = outputs
                .last()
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
            let planner_system = format!(
                "你是任务规划者。把用户任务拆解为 2 到 {max_workers} 个可并行执行的独立子任务（彼此不依赖）。只输出一个 JSON 数组，每个元素形如 {{\"name\":\"简短角色名\",\"instruction\":\"子任务说明\"}}，不要输出任何其他文字或代码围栏。"
            );
            let plan_reply = caller(SubAgentCall {
                name: "planner".to_owned(),
                model: None,
                system: Some(planner_system),
                prompt: format!("用户任务：\n{task}"),
            })
            .await
            .context("planner call failed")?;
            let subtasks = parse_plan(&plan_reply.text, max_workers);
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
                        model: spec.and_then(|agent| agent.model.clone()),
                        system: Some(system),
                        prompt: format!(
                            "总任务：\n{task}\n\n你负责的子任务：{}\n\n请独立完成该子任务并给出完整结果。",
                            subtask.instruction.trim()
                        ),
                    }
                })
                .collect();
            let outputs = run_parallel(&caller, calls).await?;
            let final_answer = if synthesize_output {
                synthesize(&caller, "supervisor", SUPERVISOR_MODERATOR_SYSTEM, &task, &outputs)
                    .await?
                    .output
            } else {
                join_outputs(&outputs)
            };
            (final_answer, outputs)
        }
    };

    Ok(OrchestrateResponse {
        id: format!("orch-{}", now_millis()),
        strategy: strategy.as_str().to_owned(),
        task,
        final_answer,
        agents,
    })
}

fn join_outputs(outputs: &[AgentOutput]) -> String {
    outputs
        .iter()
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

    /// 假子 agent：记录所有调用；对 moderator/judge/supervisor/planner 返回固定结果。
    fn fake_caller(recorded: Recorded) -> Arc<AgentFn> {
        Arc::new(move |call: SubAgentCall| {
            recorded.lock().unwrap().push(call.clone());
            let name = call.name.clone();
            let prompt = call.prompt.clone();
            Box::pin(async move {
                let text = match name.as_str() {
                    "planner" => "[{\"name\":\"coder\",\"instruction\":\"写代码\"},{\"name\":\"tester\",\"instruction\":\"写测试\"}]".to_owned(),
                    "moderator" | "judge" | "supervisor" => format!("FINAL<{name}>"),
                    other => format!("OUT<{other}>"),
                };
                let _ = prompt;
                Ok(SubAgentReply {
                    model: "fake-model".to_owned(),
                    stop_reason: Some("end_turn".to_owned()),
                    text,
                })
            })
        })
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

    #[tokio::test]
    async fn parallel_runs_default_agents_and_synthesizes() {
        let recorded: Recorded = Arc::default();
        let response = orchestrate(request("解释所有权", Some("parallel")), fake_caller(recorded.clone()))
            .await
            .unwrap();
        assert_eq!(response.strategy, "parallel");
        assert_eq!(response.final_answer, "FINAL<moderator>");
        let names: Vec<_> = response.agents.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["analyst", "engineer"]);
        assert_eq!(response.agents[0].output, "OUT<analyst>");
        assert_eq!(response.agents[1].output, "OUT<engineer>");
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
        assert!(calls[1].prompt.contains("做一个贪吃蛇游戏"));
        assert!(calls[1].prompt.contains("写代码"));
        assert!(calls[3].prompt.contains("OUT<coder>"));
    }

    #[tokio::test]
    async fn supervisor_falls_back_when_planner_output_is_not_json() {
        let recorded: Recorded = Arc::default();
        let caller: Arc<AgentFn> = Arc::new({
            let recorded = recorded.clone();
            move |call: SubAgentCall| {
                recorded.lock().unwrap().push(call.clone());
                let name = call.name.clone();
                Box::pin(async move {
                    let text = match name.as_str() {
                        "planner" => "抱歉，我不想输出 JSON".to_owned(),
                        "supervisor" => "FINAL<supervisor>".to_owned(),
                        _ => format!("OUT<{name}>"),
                    };
                    Ok(SubAgentReply {
                        model: "fake-model".to_owned(),
                        stop_reason: Some("end_turn".to_owned()),
                        text,
                    })
                })
            }
        });
        let response = orchestrate(request("任务", Some("supervisor")), caller).await.unwrap();
        assert_eq!(response.final_answer, "FINAL<supervisor>");
        assert_eq!(response.agents.len(), 1);
        assert_eq!(response.agents[0].name, "worker");
        assert!(response.agents[0].output.starts_with("OUT<"));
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
    async fn failing_sub_agent_surfaces_error() {
        let caller: Arc<AgentFn> = Arc::new(|call: SubAgentCall| {
            let name = call.name.clone();
            Box::pin(async move {
                if name == "analyst" {
                    Err(anyhow!("upstream exploded"))
                } else {
                    Ok(SubAgentReply {
                        model: "m".into(),
                        stop_reason: None,
                        text: "ok".into(),
                    })
                }
            })
        });
        let error = orchestrate(request("task", Some("parallel")), caller).await.unwrap_err();
        assert!(format!("{error:#}").contains("analyst"));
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
