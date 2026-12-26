//! 编排层：多子代理 DAG 波次并行调度、双轨隔离、过程轨迹外置与结构化汇报。

use anyhow::{Context, Result, bail};
use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex, mpsc};
use tokio_util::sync::CancellationToken;

use crate::agents::{AgentIsolation, AgentRoleDef, AgentRoleRegistry};
use crate::checkpoint::{CheckpointStore, CheckpointTrigger};
use crate::config::{Config, Connection};
use crate::config_file::SandboxMode;
use crate::hooks::{HookEvent, HookInput, HookOutcome, HookRunner};
use crate::llm::{
    LlmClient, LlmTarget, Message, RetryNotice, StreamDelta, ToolCall, ToolDefinition, Usage,
    is_cancelled_error,
};
use crate::mcp::McpManager;
use crate::permission::{AgentMode, PermissionAction, PermissionEngine, normalize_rel_path};
use crate::sandbox::SandboxPolicy;
use crate::skills::SkillRegistry;
use crate::tools::{TargetResolution, ToolBox};
use crate::worktree::{MergeOutcome, WorktreeDiff, WorktreeHandle, WorktreeManager};

/// 回传主代理的单份子代理报告硬上限（4 KiB）
pub const MAX_PARENT_REPORT_BYTES: usize = 4 * 1024;
/// 子代理最大允许步数上限（防止异常循环失控）
const MAX_SUBAGENT_STEPS: usize = 50;
/// `Stop` 钩子最多触发续跑次数（与架构契约一致，防止死循环）
const MAX_STOP_HOOK_CONTINUATIONS: usize = 2;
/// 单份回传报告各字段的软预算上限（最终仍受 `MAX_PARENT_REPORT_BYTES` 硬约束）
const MAX_REPORT_SUMMARY_BYTES: usize = 1600;
const MAX_REPORT_FILES_BYTES: usize = 900;
const MAX_REPORT_VERIFY_BYTES: usize = 600;
const MAX_REPORT_RISKS_BYTES: usize = 600;
const MAX_REPORT_FILES_COUNT: usize = 30;
const MAX_REPORT_RISKS_COUNT: usize = 10;
const MAX_SAFE_TASK_ID_BYTES: usize = 100;
const MAX_WORKTREE_UNIT_ID_BYTES: usize = 128;
const MAX_UNIQUE_ATTEMPTS: usize = 256;

static ATTEMPT_SEQ: AtomicU64 = AtomicU64::new(1);

/// 单个待调度子代理任务规格
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentSpec {
    pub task_id: String,
    pub role: String,
    pub prompt: String,
    #[serde(default)]
    pub max_steps: Option<usize>,
    #[serde(default)]
    pub isolation: AgentIsolation,
    #[serde(default)]
    pub owned_paths: Vec<String>,
    #[serde(default)]
    pub depends_on: Vec<String>,
}

/// 子代理执行终态
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentStatus {
    Completed,
    Failed,
    Cancelled,
    MaxStepsReached,
}

impl SubagentStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::MaxStepsReached => "max_steps_reached",
        }
    }
}

/// 子代理返回给主代理的结构化精炼交接报告
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentReport {
    pub task_id: String,
    pub role: String,
    pub status: SubagentStatus,
    pub summary: String,
    pub modified_files: Vec<String>,
    pub verification: String,
    pub risks: Vec<String>,
    pub steps: usize,
    pub elapsed_ms: u64,
    pub usage: Usage,
    pub trace_path: PathBuf,
}

impl SubagentReport {
    pub fn is_ok(&self) -> bool {
        self.status == SubagentStatus::Completed
    }

    /// 格式化为回传主代理的精炼交接文本，严格保证 UTF-8 字节长度不超过 4 KiB，
    /// 绝不内联过程日志，仅附带结构化结论与外置轨迹文件路径。
    pub fn format_for_parent(&self) -> String {
        let header = format!(
            "[{}] role={} status={} steps={} elapsed={}ms tokens={}",
            truncate_utf8(&normalize_one_line(&self.task_id), 96),
            truncate_utf8(&normalize_one_line(&self.role), 48),
            self.status.as_str(),
            self.steps,
            self.elapsed_ms,
            self.usage.total_tokens,
        );
        let trace_line = format!("trace: {}", self.trace_path.display());

        let base_overhead = header.len() + 1 + trace_line.len();
        if base_overhead >= MAX_PARENT_REPORT_BYTES {
            let mut out = format!("{header}\n{trace_line}");
            truncate_utf8_in_place(&mut out, MAX_PARENT_REPORT_BYTES);
            return out;
        }

        let mut remaining = MAX_PARENT_REPORT_BYTES - base_overhead;
        let mut sections: Vec<String> = Vec::with_capacity(4);

        let summary_text = {
            let trimmed = self.summary.trim();
            if trimmed.is_empty() {
                "(无摘要)"
            } else {
                trimmed
            }
        };
        if remaining > 16 {
            let summary_budget = remaining
                .saturating_sub(10)
                .min(MAX_REPORT_SUMMARY_BYTES.max(remaining / 2));
            let line = format!("summary: {}", truncate_utf8(summary_text, summary_budget));
            if line.len() < remaining {
                remaining -= line.len() + 1;
                sections.push(line);
            }
        }

        if !self.modified_files.is_empty() && remaining > 24 {
            let budget = remaining.saturating_sub(1).min(MAX_REPORT_FILES_BYTES);
            if let Some(block) = format_capped_list(
                "modified_files",
                &self.modified_files,
                MAX_REPORT_FILES_COUNT,
                budget,
            )
            && block.len() < remaining
            {
                remaining -= block.len() + 1;
                sections.push(block);
            }
        }

        let verify_trimmed = self.verification.trim();
        if !verify_trimmed.is_empty() && remaining > 24 {
            let budget = remaining.saturating_sub(15).min(MAX_REPORT_VERIFY_BYTES);
            let line = format!("verification: {}", truncate_utf8(verify_trimmed, budget));
            if line.len() < remaining {
                remaining -= line.len() + 1;
                sections.push(line);
            }
        }

        if !self.risks.is_empty() && remaining > 16 {
            let budget = remaining.saturating_sub(1).min(MAX_REPORT_RISKS_BYTES);
            if let Some(block) =
                format_capped_list("risks", &self.risks, MAX_REPORT_RISKS_COUNT, budget)
                && block.len() < remaining
            {
                sections.push(block);
            }
        }

        let mut out = String::with_capacity(MAX_PARENT_REPORT_BYTES.min(base_overhead + 1024));
        out.push_str(&header);
        out.push('\n');
        out.push_str(&trace_line);
        for section in sections {
            out.push('\n');
            out.push_str(&section);
        }

        if out.len() > MAX_PARENT_REPORT_BYTES {
            truncate_utf8_in_place(&mut out, MAX_PARENT_REPORT_BYTES);
        }
        out
    }
}

/// 整批 DAG 波次调度汇总报告
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveExecutionReport {
    pub waves: usize,
    pub reports: Vec<SubagentReport>,
    pub merge_outcomes: Vec<(usize, MergeOutcome)>,
    pub checkpoint_ids: Vec<String>,
}

/// 向编排层/交互层实时推送的子代理与波次进度事件
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubagentProgress {
    Start {
        id: usize,
        task_id: String,
        role: String,
        prompt: String,
    },
    Step {
        id: usize,
        task_id: String,
        tool_name: String,
        arguments: String,
    },
    Done {
        id: usize,
        task_id: String,
        role: String,
        steps: usize,
        elapsed_ms: u64,
        ok: bool,
    },
    WaveStart {
        wave: usize,
        total_waves: usize,
        units: Vec<String>,
    },
    WaveMerged {
        wave: usize,
        clean: bool,
        summary: String,
    },
}

/// 多子代理执行共享运行时环境
#[derive(Clone)]
pub struct SubagentEnv<C: LlmClient> {
    pub client: Arc<C>,
    pub tools: ToolBox,
    pub roles: Arc<AgentRoleRegistry>,
    pub config: Arc<Config>,
    pub active_connection: Connection,
    pub permissions: PermissionEngine,
    pub allowed_tools: Option<HashSet<String>>,
    pub mode: AgentMode,
    pub session_id: String,
    pub subagents_dir: PathBuf,
    pub project_guide: Option<(PathBuf, String)>,
    pub skills: Arc<SkillRegistry>,
    pub mcp: Arc<McpManager>,
    pub hooks: Arc<HookRunner>,
    pub checkpoints: Option<Arc<Mutex<CheckpointStore>>>,
    pub worktrees: Option<Arc<WorktreeManager>>,
}

/// 从当前允许的角色列表中选取默认角色（优先 `research`，否则取列表首项）
fn default_allowed_role<'a>(allowed_roles: &[&'a AgentRoleDef]) -> Option<&'a str> {
    if allowed_roles.iter().any(|r| r.name == "research") {
        Some("research")
    } else {
        allowed_roles.first().map(|r| r.name.as_str())
    }
}

/// 按当前模式、权限规则与角色注册表选取 `spawn_subagent` 的默认角色名（与 Schema 共享单一真值源）
pub fn resolve_default_subagent_role<'a>(
    mode: AgentMode,
    permissions: &PermissionEngine,
    roles: &'a AgentRoleRegistry,
) -> Option<&'a str> {
    let allowed_roles = collect_allowed_roles(mode, permissions, roles);
    default_allowed_role(&allowed_roles)
}

/// 构造 `spawn_subagent` 动态工具 Schema（按权限模式与角色注册表实时收敛枚举）
#[cfg_attr(not(test), allow(dead_code))]
pub fn spawn_subagent_tool_definition(
    mode: AgentMode,
    permissions: &PermissionEngine,
    roles: &AgentRoleRegistry,
) -> Option<ToolDefinition> {
    let allowed_roles = collect_allowed_roles(mode, permissions, roles);
    build_spawn_subagent_tool_definition(&allowed_roles, false)
}

/// 构造主会话期冻结的模式无关 `spawn_subagent` 工具 Schema（覆盖 Build/Plan 任一模式允许的角色，
/// 避免切换模式时改动 `tools` 破坏前缀缓存；当前模式的实际角色限制仍由执行层硬拦截）。
pub fn session_spawn_subagent_tool_definition(
    permissions: &PermissionEngine,
    roles: &AgentRoleRegistry,
) -> Option<ToolDefinition> {
    let allowed_roles = collect_session_allowed_roles(permissions, roles);
    build_spawn_subagent_tool_definition(&allowed_roles, true)
}

fn build_spawn_subagent_tool_definition(
    allowed_roles: &[&AgentRoleDef],
    mode_invariant: bool,
) -> Option<ToolDefinition> {
    let default_role = default_allowed_role(allowed_roles)?;
    let role_names: Vec<&str> = allowed_roles.iter().map(|r| r.name.as_str()).collect();
    let role_summary = allowed_roles
        .iter()
        .map(|r| format!("\"{}\"（{}）", r.name, r.description))
        .collect::<Vec<_>>()
        .join("、");
    let plan_note = if mode_invariant {
        "Plan 规划模式下仅允许严格只读角色。"
    } else {
        ""
    };

    Some(ToolDefinition::function(
        "spawn_subagent",
        format!(
            "派发独立子代理执行子任务（独立上下文，完整过程落盘至轨迹文件，仅回传精炼摘要）。当前可用角色：{role_summary}。{plan_note}"
        ),
        json!({
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "可选任务标识（用于轨迹文件名与汇报定位，缺省自动生成）"
                },
                "prompt": {
                    "type": "string",
                    "description": "交给子代理的完整任务说明（需自包含背景、目标路径与期望产出）"
                },
                "role": {
                    "type": "string",
                    "enum": role_names,
                    "default": default_role,
                    "description": format!("子代理角色，可选：{role_summary}")
                },
                "max_steps": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_SUBAGENT_STEPS,
                    "description": "可选最大工具调用步数上限"
                },
                "isolation": {
                    "type": "string",
                    "enum": ["auto", "worktree", "owned-paths", "read-only", "none"],
                    "default": "auto",
                    "description": "隔离模式：auto（Git 用 worktree，非 Git 用 owned-paths）、worktree、owned-paths、read-only、none"
                },
                "owned_paths": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "owned-paths 逻辑写隔离白名单（相对路径、目录前缀或 glob），仅允许写入范围内文件"
                }
            },
            "required": ["prompt"]
        }),
    ))
}

/// 构造 `dispatch_tasks` DAG 批量波次并行调度工具 Schema
#[cfg_attr(not(test), allow(dead_code))]
pub fn dispatch_tasks_tool_definition(
    mode: AgentMode,
    permissions: &PermissionEngine,
    roles: &AgentRoleRegistry,
) -> Option<ToolDefinition> {
    if permissions.is_tool_totally_denied(mode, "dispatch_tasks") {
        return None;
    }
    let allowed_roles = collect_allowed_roles(mode, permissions, roles);
    build_dispatch_tasks_tool_definition(&allowed_roles, false)
}

/// 构造主会话期冻结的模式无关 `dispatch_tasks` 工具 Schema（仅在 Build 与 Plan 均禁用时隐藏，
/// 避免模式切换破坏前缀缓存；当前模式的实际权限仍由执行层硬拦截）。
pub fn session_dispatch_tasks_tool_definition(
    permissions: &PermissionEngine,
    roles: &AgentRoleRegistry,
) -> Option<ToolDefinition> {
    if permissions.is_tool_totally_denied(AgentMode::Build, "dispatch_tasks")
        && permissions.is_tool_totally_denied(AgentMode::Plan, "dispatch_tasks")
    {
        return None;
    }
    let allowed_roles = collect_session_allowed_roles(permissions, roles);
    build_dispatch_tasks_tool_definition(&allowed_roles, true)
}

fn build_dispatch_tasks_tool_definition(
    allowed_roles: &[&AgentRoleDef],
    mode_invariant: bool,
) -> Option<ToolDefinition> {
    if allowed_roles.is_empty() {
        return None;
    }

    let role_names: Vec<&str> = allowed_roles.iter().map(|r| r.name.as_str()).collect();
    let role_summary = allowed_roles
        .iter()
        .map(|r| format!("\"{}\"（{}）", r.name, r.description))
        .collect::<Vec<_>>()
        .join("、");
    let plan_note = if mode_invariant {
        "（仅在允许批量调度的模式下可用，Plan 模式默认禁用。）"
    } else {
        ""
    };

    Some(ToolDefinition::function(
        "dispatch_tasks",
        format!(
            "按 DAG 依赖关系分波次并行调度多个子代理（同波次并发执行，Git 仓库自动使用独立 Worktree 并在合入前创建 Checkpoint，非 Git 或 owned-paths 模式校验路径不重叠并硬拦截越界写入）。{plan_note}"
        ),
        json!({
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "minItems": 1,
                    "description": "待调度的子代理任务列表（构成无环有向图 DAG）",
                    "items": {
                        "type": "object",
                        "properties": {
                            "task_id": {
                                "type": "string",
                                "description": "任务唯一 ID（不能为空或重复）"
                            },
                            "role": {
                                "type": "string",
                                "enum": role_names,
                                "description": format!("子代理角色，可选：{role_summary}")
                            },
                            "prompt": {
                                "type": "string",
                                "description": "任务完整说明"
                            },
                            "max_steps": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": MAX_SUBAGENT_STEPS,
                                "description": "可选最大工具调用步数"
                            },
                            "isolation": {
                                "type": "string",
                                "enum": ["auto", "worktree", "owned-paths", "read-only", "none"],
                                "default": "auto",
                                "description": "隔离模式"
                            },
                            "owned_paths": {
                                "type": "array",
                                "items": { "type": "string" },
                                "description": "逻辑写隔离允许写入的相对路径/前缀/glob 列表"
                            },
                            "depends_on": {
                                "type": "array",
                                "items": { "type": "string" },
                                "description": "前置依赖的 task_id 列表（前置失败时自动跳过本任务）"
                            }
                        },
                        "required": ["task_id", "role", "prompt"]
                    }
                }
            },
            "required": ["tasks"]
        }),
    ))
}

/// 单任务便捷执行入口（内部复用 `run_subagent_dag` 单一执行路径）
pub async fn run_subagent<C: LlmClient>(
    env: &SubagentEnv<C>,
    spec: SubagentSpec,
    cancel: CancellationToken,
    on_progress: impl FnMut(SubagentProgress) + Send,
) -> Result<SubagentReport> {
    let mut wave_report = run_subagent_dag(env, vec![spec], cancel, on_progress).await?;
    wave_report
        .reports
        .pop()
        .context("内部错误：单任务执行未返回报告")
}

/// 仅执行完整 DAG 的拓扑分层与全波次静态隔离/路径预检，供编排器在逐波调度第 1 波前复用单一真值源。
pub(crate) fn preflight_subagent_dag<C: LlmClient>(
    env: &SubagentEnv<C>,
    specs: &[SubagentSpec],
) -> Result<Vec<Vec<usize>>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let waves = build_topological_waves(specs)?;
    preflight_all_waves(env, specs, &waves)?;
    Ok(waves)
}

/// 对 `specs` 进行 DAG 校验、全波次静态预检、拓扑分层为 `Wave 1..K` 并按波次并行执行。
///
/// - 前置校验：拒绝空 ID、首尾空白、重复 ID、未知依赖、成环、空 prompt、非法 `owned_paths`、
///   非 Git 下显式 `worktree` 以及任一波次共享主工作区时的缺失/重叠 `owned_paths`（含 `isolation=none`）。
/// - 权限与沙箱继承：全程保留主代理 `env.mode` 与用户显式 `SandboxMode::ReadOnly` 配置，
///   仅允许明确 `PermissionAction::Allow` 的角色进入非交互执行。
/// - 双轨隔离：
///   - 只读角色共享单个 `SandboxMode::ReadOnly` 工具箱；
///   - Git 仓库下 `Auto`/`Worktree` worker 每波次共享一次基线 commit，各自使用独立 `WorktreeHandle`、
///     工作区子目录、隔离 `HookRunner` 与隔离 `McpManager` 并发执行；波次完成后必须先经
///     `CheckpointStore::capture(PreWaveMerge)` 兜底再调用 `WorktreeManager::merge_wave` 合入；
///     缺少 Checkpoint 存储、快照失败、PostToolUse 确定性阻断或合入冲突时均拒绝合入并暂停后续波次；
///   - 非 Git 或 `OwnedPaths` worker 通过 `PermissionEngine::with_owned_paths` 硬拦截越界写入，
///     并禁用无法静态约束写入范围的 `bash`/`bash_bg`/`bg_kill`/`mcp_call`。
/// - 轨迹与终态一致：轨迹与补丁采用排他唯一命名绝不覆盖同会话历史记录，权威 `done` 记录与
///   `SubagentProgress::Done` 仅在波次合入/取消裁决落定后写入并推送一次。
pub async fn run_subagent_dag<C: LlmClient>(
    env: &SubagentEnv<C>,
    specs: Vec<SubagentSpec>,
    cancel: CancellationToken,
    mut on_progress: impl FnMut(SubagentProgress) + Send,
) -> Result<WaveExecutionReport> {
    if specs.is_empty() {
        return Ok(WaveExecutionReport {
            waves: 0,
            reports: Vec::new(),
            merge_outcomes: Vec::new(),
            checkpoint_ids: Vec::new(),
        });
    }

    let waves = build_topological_waves(&specs)?;
    // 在创建目录、轨迹文件或执行第 1 波次之前，原子完成全部波次的静态隔离与路径预检
    preflight_all_waves(env, &specs, &waves)?;

    fs::create_dir_all(&env.subagents_dir).with_context(|| {
        format!(
            "创建子代理轨迹目录失败: {}",
            env.subagents_dir.display()
        )
    })?;

    let trace_ids = assign_unique_trace_ids(&specs);
    let wt_ids = assign_unique_worktree_ids(&specs, &trace_ids);
    let total_waves = waves.len();

    let mut unit_status: HashMap<String, SubagentStatus> = HashMap::with_capacity(specs.len());
    let mut reports: Vec<SubagentReport> = Vec::with_capacity(specs.len());
    let mut merge_outcomes: Vec<(usize, MergeOutcome)> = Vec::new();
    let mut checkpoint_ids: Vec<String> = Vec::new();
    let mut paused_reason: Option<String> = None;

    for (wave_idx, wave_indices) in waves.iter().enumerate() {
        let wave_num = wave_idx + 1;

        if cancel.is_cancelled() {
            for &idx in wave_indices {
                let report = record_unrun_report(
                    &env.subagents_dir,
                    &trace_ids[idx],
                    &specs[idx],
                    SubagentStatus::Cancelled,
                    "任务因取消信号而未启动".to_string(),
                    Vec::new(),
                );
                unit_status.insert(specs[idx].task_id.clone(), report.status);
                reports.push(report);
            }
            continue;
        }

        if let Some(reason) = &paused_reason {
            for &idx in wave_indices {
                let msg = format!("已暂停：前置波次发生冲突，暂不执行后续波次（{reason}）");
                let report = record_unrun_report(
                    &env.subagents_dir,
                    &trace_ids[idx],
                    &specs[idx],
                    SubagentStatus::Failed,
                    msg.clone(),
                    vec![msg],
                );
                unit_status.insert(specs[idx].task_id.clone(), report.status);
                reports.push(report);
            }
            continue;
        }

        let mut runnable_indices = Vec::new();
        for &idx in wave_indices {
            let spec = &specs[idx];
            let failed_deps: Vec<String> = spec
                .depends_on
                .iter()
                .filter(|dep| unit_status.get(dep.as_str()) != Some(&SubagentStatus::Completed))
                .map(|dep| {
                    let st = unit_status
                        .get(dep.as_str())
                        .map_or("missing", |s| s.as_str());
                    format!("{dep}({st})")
                })
                .collect();
            if !failed_deps.is_empty() {
                let msg = format!(
                    "已跳过：前置依赖未成功完成: {}",
                    failed_deps.join(", ")
                );
                let report = record_unrun_report(
                    &env.subagents_dir,
                    &trace_ids[idx],
                    spec,
                    SubagentStatus::Failed,
                    msg.clone(),
                    vec![msg],
                );
                unit_status.insert(spec.task_id.clone(), report.status);
                reports.push(report);
                continue;
            }
            runnable_indices.push(idx);
        }

        if runnable_indices.is_empty() {
            continue;
        }

        let planned = plan_wave_units(
            env,
            &specs,
            &trace_ids,
            &runnable_indices,
            &mut unit_status,
            &mut reports,
        );
        if planned.is_empty() {
            continue;
        }

        let wave_unit_names: Vec<String> = planned
            .iter()
            .map(|u| specs[u.spec_idx].task_id.clone())
            .collect();
        on_progress(SubagentProgress::WaveStart {
            wave: wave_num,
            total_waves,
            units: wave_unit_names,
        });

        let has_shared_writable = planned
            .iter()
            .any(|u| matches!(u.track, IsolationTrack::OwnedPaths | IsolationTrack::Direct));
        if has_shared_writable && let Some(cp_store) = &env.checkpoints {
            let cp_result = {
                let mut cp = cp_store.lock().await;
                cp.capture(
                    CheckpointTrigger::PreWaveMerge,
                    format!("wave-{wave_num}-pre-write"),
                    0,
                )
            };
            match cp_result {
                Ok(summary) => {
                    tracing::info!(
                        wave = wave_num,
                        checkpoint_id = %summary.id,
                        file_count = summary.file_count,
                        "非 worktree 可写波次执行前自动快照完成"
                    );
                    checkpoint_ids.push(summary.id);
                }
                Err(err) => {
                    let reason = format!(
                        "第 {wave_num} 波次执行前创建 PreWaveMerge Checkpoint 失败，已阻断写入并暂停后续波次: {err:#}"
                    );
                    for unit in &planned {
                        let spec = &specs[unit.spec_idx];
                        let report = record_unrun_report(
                            &env.subagents_dir,
                            &trace_ids[unit.spec_idx],
                            spec,
                            SubagentStatus::Failed,
                            reason.clone(),
                            vec![reason.clone()],
                        );
                        unit_status.insert(spec.task_id.clone(), report.status);
                        reports.push(report);
                    }
                    on_progress(SubagentProgress::WaveMerged {
                        wave: wave_num,
                        clean: false,
                        summary: reason.clone(),
                    });
                    paused_reason = Some(reason);
                    continue;
                }
            }
        }

        let has_read_only = planned.iter().any(|u| u.read_only);
        let shared_ro_tools = if has_read_only {
            let ro_policy = build_subagent_sandbox_policy(env, env.tools.root(), true);
            Some(
                env.tools
                    .with_isolation(env.tools.root().to_path_buf(), ro_policy)
                    .context("创建只读共享 ToolBox 失败")?,
            )
        } else {
            None
        };

        let needs_worktree = planned.iter().any(|u| u.track == IsolationTrack::Worktree);
        let mut wt_guard = if needs_worktree {
            let wt_mgr = env
                .worktrees
                .as_ref()
                .context("内部错误：规划为 Worktree 隔离但缺少 WorktreeManager")?;
            let baseline = wt_mgr
                .create_baseline_commit()
                .with_context(|| format!("为第 {wave_num} 波次创建基线 commit 失败"))?;
            Some(WaveWorktreeGuard {
                manager: Arc::clone(wt_mgr),
                baseline,
                handles: Vec::new(),
            })
        } else {
            None
        };

        let (progress_tx, mut progress_rx) = mpsc::unbounded_channel::<SubagentProgress>();
        let wave_cancel = cancel.child_token();
        let mut tasks = Vec::with_capacity(planned.len());
        let mut wt_handles_by_spec: HashMap<usize, WorktreeHandle> = HashMap::new();

        for unit in &planned {
            let spec = specs[unit.spec_idx].clone();
            let base_trace_id = trace_ids[unit.spec_idx].clone();

            let (child_tools, child_hooks, child_mcp, worktree_root) = match unit.track {
                IsolationTrack::ReadOnly => (
                    shared_ro_tools
                        .as_ref()
                        .expect("已初始化共享只读 ToolBox")
                        .clone(),
                    Arc::clone(&env.hooks),
                    Arc::clone(&env.mcp),
                    None,
                ),
                IsolationTrack::Worktree => {
                    let guard = wt_guard.as_mut().expect("已初始化 WaveWorktreeGuard");
                    let wt_unit_id = &wt_ids[unit.spec_idx];
                    let handle = guard
                        .manager
                        .create_worktree(wt_unit_id, &guard.baseline)
                        .with_context(|| {
                            format!("为任务 `{}` 创建隔离 worktree 失败", spec.task_id)
                        })?;
                    wt_handles_by_spec.insert(unit.spec_idx, handle.clone());
                    guard.handles.push(handle.clone());
                    let child_root = resolve_worktree_subdir(
                        env.tools.root(),
                        guard.manager.repo_root(),
                        &handle.path,
                    )
                    .with_context(|| {
                        format!("映射任务 `{}` 的 worktree 子目录失败", spec.task_id)
                    })?;
                    let write_policy = build_subagent_sandbox_policy(env, &child_root, false);
                    let child_tools = env
                        .tools
                        .with_isolation(child_root.clone(), write_policy)
                        .with_context(|| {
                            format!("为任务 `{}` 创建 Worktree ToolBox 失败", spec.task_id)
                        })?;
                    let child_hooks = Arc::new(env.hooks.with_work_dir(&child_root));
                    let child_mcp = Arc::new(env.mcp.with_work_dir(child_root.clone()));
                    (child_tools, child_hooks, child_mcp, Some(child_root))
                }
                IsolationTrack::OwnedPaths | IsolationTrack::Direct => {
                    let root = env.tools.root().to_path_buf();
                    let write_policy = build_subagent_sandbox_policy(env, &root, false);
                    let child_tools = env
                        .tools
                        .with_isolation(root, write_policy)
                        .with_context(|| {
                            format!("为任务 `{}` 创建隔离 ToolBox 失败", spec.task_id)
                        })?;
                    (child_tools, Arc::clone(&env.hooks), Arc::clone(&env.mcp), None)
                }
            };

            let child_permissions = if unit.enforce_owned_paths {
                env.permissions.with_owned_paths(spec.owned_paths.clone())
            } else {
                env.permissions.clone()
            };

            let is_worktree_isolated = worktree_root.is_some();
            // 任何未做物理 worktree 隔离且启用了 owned_paths 的写手，均禁用无法静态证明写范围的命令/外部调用
            let restrict_to_owned_safe_tools = !is_worktree_isolated && unit.enforce_owned_paths;
            let ctx = UnitExecutionCtx {
                id: unit.spec_idx + 1,
                spec_idx: unit.spec_idx,
                spec,
                role_def: unit.role_def.clone(),
                target: unit.target.clone(),
                parent_mode: env.mode,
                read_only: unit.read_only,
                effective_isolation: unit.effective_isolation,
                enforce_owned_paths: unit.enforce_owned_paths,
                restrict_to_owned_safe_tools,
                is_worktree_isolated,
                worktree_root,
                tools: child_tools,
                permissions: child_permissions,
                allowed_tools: env.allowed_tools.clone(),
                subagents_dir: env.subagents_dir.clone(),
                base_trace_id: base_trace_id.clone(),
                child_session_id: format!("{}-sub-{base_trace_id}", env.session_id),
                client: Arc::clone(&env.client),
                project_guide: env.project_guide.clone(),
                skills: Arc::clone(&env.skills),
                mcp: child_mcp,
                hooks: child_hooks,
                cancel: wave_cancel.clone(),
                progress_tx: progress_tx.clone(),
            };
            tasks.push(run_single_unit(ctx));
        }
        drop(progress_tx);

        let mut batch_fut = pin!(join_all(tasks));
        let mut wave_results = loop {
            tokio::select! {
                biased;
                Some(evt) = progress_rx.recv() => {
                    on_progress(evt);
                }
                res = &mut batch_fut => break res,
            }
        };
        while let Ok(evt) = progress_rx.try_recv() {
            on_progress(evt);
        }

        // 若本波次期间触发取消，严禁合入半成品改动，并立即彻底清理全部临时 worktree
        if cancel.is_cancelled() {
            if let Some(guard) = wt_guard.take() {
                guard.cleanup();
            }
            for (spec_idx, report, _trace) in &mut wave_results {
                if wt_handles_by_spec.contains_key(spec_idx)
                    && report.status == SubagentStatus::Completed
                {
                    report.status = SubagentStatus::Cancelled;
                    report
                        .risks
                        .push("波次在合并前已取消，worktree 改动已丢弃且未合入主工作区".to_string());
                }
            }
            for (spec_idx, report, mut trace_opt) in wave_results {
                finalize_wave_unit(spec_idx + 1, &report, trace_opt.as_mut(), &mut on_progress);
                unit_status.insert(report.task_id.clone(), report.status);
                reports.push(report);
            }
            continue;
        }

        // 若存在 worktree 单元：捕获已完成单元增量 -> 强制 PreWaveMerge Checkpoint -> merge_wave -> 清理 worktree
        if let Some(guard) = wt_guard.take() {
            let mut diffs: Vec<WorktreeDiff> = Vec::new();
            let mut wt_unit_to_report_idx: HashMap<String, usize> = HashMap::new();

            for (pos, (spec_idx, report, _trace)) in wave_results.iter_mut().enumerate() {
                let Some(handle) = wt_handles_by_spec.get(spec_idx) else {
                    continue;
                };
                if report.status != SubagentStatus::Completed {
                    report
                        .risks
                        .push("任务未完成，其隔离 worktree 改动未合入主工作区".to_string());
                    continue;
                }
                match guard.manager.capture_changes(handle) {
                    Ok(diff) => {
                        report.modified_files = diff.modified_files.clone();
                        if !diff.empty {
                            wt_unit_to_report_idx.insert(diff.unit_id.clone(), pos);
                            diffs.push(diff);
                        }
                    }
                    Err(err) => {
                        let msg = format!("捕获 worktree 变更补丁失败，未合入主工作区: {err:#}");
                        report.status = SubagentStatus::Failed;
                        report.summary = format!("{}\n{msg}", report.summary);
                        report.risks.push(msg);
                    }
                }
            }

            if !diffs.is_empty() {
                let checkpoint_result = match &env.checkpoints {
                    None => Err(anyhow::anyhow!(
                        "未配置 CheckpointStore，无法在合入前创建 PreWaveMerge 保护快照"
                    )),
                    Some(cp_store) => {
                        let mut cp = cp_store.lock().await;
                        cp.capture(
                            CheckpointTrigger::PreWaveMerge,
                            format!("wave-{wave_num}-pre-merge"),
                            0,
                        )
                    }
                };

                match checkpoint_result {
                    Err(err) => {
                        let reason = format!(
                            "第 {wave_num} 波次合入前创建 PreWaveMerge Checkpoint 失败，已暂停合入以保护工作区: {err:#}"
                        );
                        for &pos in wt_unit_to_report_idx.values() {
                            let (_, report, _) = &mut wave_results[pos];
                            report.status = SubagentStatus::Failed;
                            report.risks.push(reason.clone());
                            report.summary = format!("{}\n{reason}", report.summary);
                        }
                        on_progress(SubagentProgress::WaveMerged {
                            wave: wave_num,
                            clean: false,
                            summary: reason.clone(),
                        });
                        paused_reason = Some(reason);
                    }
                    Ok(summary) => {
                        tracing::info!(
                            wave = wave_num,
                            checkpoint_id = %summary.id,
                            file_count = summary.file_count,
                            "波次合入前自动快照完成"
                        );
                        checkpoint_ids.push(summary.id);

                        match allocate_unique_patch_dir(&env.subagents_dir, wave_num) {
                            Err(err) => {
                                let reason = format!(
                                    "第 {wave_num} 波次创建补丁归档目录失败，已暂停合入以保护工作区: {err:#}"
                                );
                                for &pos in wt_unit_to_report_idx.values() {
                                    let (_, report, _) = &mut wave_results[pos];
                                    report.status = SubagentStatus::Failed;
                                    report.risks.push(reason.clone());
                                    report.summary = format!("{}\n{reason}", report.summary);
                                }
                                on_progress(SubagentProgress::WaveMerged {
                                    wave: wave_num,
                                    clean: false,
                                    summary: reason.clone(),
                                });
                                paused_reason = Some(reason);
                            }
                            Ok(patch_archive_dir) => {
                                match guard.manager.merge_wave(&diffs, &patch_archive_dir) {
                                    Ok(outcome) => {
                                        match &outcome {
                                            MergeOutcome::Clean {
                                                merged_units,
                                                merged_files,
                                            } => {
                                                let _ = fs::remove_dir(&patch_archive_dir);
                                                let summary = format!(
                                                    "无冲突合入 {} 个单元（{} 个文件）",
                                                    merged_units.len(),
                                                    merged_files.len()
                                                );
                                                on_progress(SubagentProgress::WaveMerged {
                                                    wave: wave_num,
                                                    clean: true,
                                                    summary,
                                                });
                                            }
                                            MergeOutcome::Conflict {
                                                merged_units,
                                                conflicts,
                                            } => {
                                                let mut detail_parts =
                                                    Vec::with_capacity(conflicts.len());
                                                for conflict in conflicts {
                                                    let files_desc = if conflict
                                                        .conflicting_files
                                                        .is_empty()
                                                    {
                                                        "(未指定文件)".to_string()
                                                    } else {
                                                        conflict.conflicting_files.join(", ")
                                                    };
                                                    let patch_desc = conflict
                                                        .patch_path
                                                        .as_ref()
                                                        .map(|p| p.display().to_string())
                                                        .unwrap_or_else(|| {
                                                            "(补丁归档失败)".to_string()
                                                        });
                                                    let item_desc = format!(
                                                        "{} 冲突文件=[{}] patch={}",
                                                        conflict.unit_id, files_desc, patch_desc
                                                    );
                                                    detail_parts.push(item_desc.clone());
                                                    if let Some(&pos) = wt_unit_to_report_idx
                                                        .get(&conflict.unit_id)
                                                    {
                                                        let (_, report, _) =
                                                            &mut wave_results[pos];
                                                        report.status = SubagentStatus::Failed;
                                                        let msg = format!(
                                                            "波次合并冲突未合入：{}；冲突文件=[{}]；patch={patch_desc}",
                                                            conflict.reason, files_desc
                                                        );
                                                        report.risks.push(msg.clone());
                                                        report.summary = format!(
                                                            "{}\n{msg}",
                                                            report.summary
                                                        );
                                                    }
                                                }
                                                let summary = format!(
                                                    "第 {wave_num} 波次合并冲突（已合入 {} 个，冲突 {} 个）：{}",
                                                    merged_units.len(),
                                                    conflicts.len(),
                                                    detail_parts.join("；")
                                                );
                                                on_progress(SubagentProgress::WaveMerged {
                                                    wave: wave_num,
                                                    clean: false,
                                                    summary: summary.clone(),
                                                });
                                                paused_reason = Some(summary);
                                            }
                                        }
                                        merge_outcomes.push((wave_num, outcome));
                                    }
                                    Err(err) => {
                                        let _ = fs::remove_dir(&patch_archive_dir);
                                        let reason = format!(
                                            "第 {wave_num} 波次执行 merge_wave 失败，已暂停后续波次: {err:#}"
                                        );
                                        for &pos in wt_unit_to_report_idx.values() {
                                            let (_, report, _) = &mut wave_results[pos];
                                            report.status = SubagentStatus::Failed;
                                            report.risks.push(reason.clone());
                                            report.summary =
                                                format!("{}\n{reason}", report.summary);
                                        }
                                        on_progress(SubagentProgress::WaveMerged {
                                            wave: wave_num,
                                            clean: false,
                                            summary: reason.clone(),
                                        });
                                        paused_reason = Some(reason);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 显式立即回收本波次全部临时 worktree，确保下一波次基线与最终目录均无残留
            guard.cleanup();
        }

        // 波次合入/取消裁决全部落定后，一次性写入权威 done 记录并发送 Done 事件
        for (spec_idx, report, mut trace_opt) in wave_results {
            finalize_wave_unit(spec_idx + 1, &report, trace_opt.as_mut(), &mut on_progress);
            unit_status.insert(report.task_id.clone(), report.status);
            reports.push(report);
        }
    }

    Ok(WaveExecutionReport {
        waves: total_waves,
        reports,
        merge_outcomes,
        checkpoint_ids,
    })
}

fn finalize_wave_unit(
    id: usize,
    report: &SubagentReport,
    trace_opt: Option<&mut TraceWriter>,
    on_progress: &mut (impl FnMut(SubagentProgress) + Send),
) {
    if let Some(trace) = trace_opt {
        trace.write_json(&json!({
            "ts_ms": now_unix_millis(),
            "role": "meta",
            "event": "done",
            "status": report.status.as_str(),
            "steps": report.steps,
            "elapsed_ms": report.elapsed_ms,
            "usage": report.usage,
            "summary": report.summary,
            "modified_files": report.modified_files,
            "verification": report.verification,
            "risks": report.risks,
        }));
    }
    on_progress(SubagentProgress::Done {
        id,
        task_id: report.task_id.clone(),
        role: report.role.clone(),
        steps: report.steps,
        elapsed_ms: report.elapsed_ms,
        ok: report.is_ok(),
    });
}

/// 临时 worktree 波次守卫：正常结束、取消或异常展开时均保证清理本波次创建的全部 worktree
struct WaveWorktreeGuard {
    manager: Arc<WorktreeManager>,
    baseline: String,
    handles: Vec<WorktreeHandle>,
}

impl WaveWorktreeGuard {
    fn cleanup(mut self) {
        self.remove_all();
    }

    fn remove_all(&mut self) {
        for handle in self.handles.drain(..) {
            self.manager.remove_worktree(&handle);
        }
    }
}

impl Drop for WaveWorktreeGuard {
    fn drop(&mut self) {
        self.remove_all();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IsolationTrack {
    ReadOnly,
    Worktree,
    OwnedPaths,
    Direct,
}

fn resolve_effective_isolation(
    role_def: &AgentRoleDef,
    spec_isolation: AgentIsolation,
) -> (bool, AgentIsolation) {
    // 只读角色绝不允许通过 spec.isolation 提权为可写模式
    if role_def.read_only {
        (true, AgentIsolation::ReadOnly)
    } else {
        let iso = if spec_isolation == AgentIsolation::Auto {
            role_def.isolation
        } else {
            spec_isolation
        };
        (iso == AgentIsolation::ReadOnly, iso)
    }
}

fn resolve_track(
    has_worktrees: bool,
    read_only: bool,
    effective_isolation: AgentIsolation,
    task_id: &str,
) -> Result<IsolationTrack> {
    if read_only {
        return Ok(IsolationTrack::ReadOnly);
    }
    match effective_isolation {
        AgentIsolation::ReadOnly => Ok(IsolationTrack::ReadOnly),
        AgentIsolation::Worktree => {
            if !has_worktrees {
                bail!(
                    "任务 `{task_id}` 显式要求 worktree 隔离，但当前目录不是可用的 Git 仓库（无 HEAD commit）"
                );
            }
            Ok(IsolationTrack::Worktree)
        }
        AgentIsolation::Auto => {
            if has_worktrees {
                Ok(IsolationTrack::Worktree)
            } else {
                Ok(IsolationTrack::OwnedPaths)
            }
        }
        AgentIsolation::OwnedPaths => Ok(IsolationTrack::OwnedPaths),
        AgentIsolation::None => Ok(IsolationTrack::Direct),
    }
}

/// 在执行任何波次之前对全部波次完成静态隔离与 `owned_paths` 预检，防止后续波次静态报错丢失前置波次结果。
fn preflight_all_waves<C: LlmClient>(
    env: &SubagentEnv<C>,
    specs: &[SubagentSpec],
    waves: &[Vec<usize>],
) -> Result<()> {
    for spec in specs {
        for raw in &spec.owned_paths {
            let norm = normalize_rel_path(raw);
            if norm.is_empty() {
                continue;
            }
            if is_unsafe_owned_path(&norm) {
                bail!(
                    "任务 `{}` 的 owned_paths 包含非法路径 `{raw}`（禁止绝对路径或 `..` 穿越）",
                    spec.task_id
                );
            }
        }
    }

    let has_worktrees = env.worktrees.is_some();
    for wave_indices in waves {
        let mut shared_writers: Vec<(usize, Vec<String>, AgentIsolation)> = Vec::new();

        for &idx in wave_indices {
            let spec = &specs[idx];
            let Some(role_def) = env.roles.get(&spec.role) else {
                continue;
            };
            if env.permissions.evaluate_subagent_role(
                env.mode,
                &role_def.name,
                role_def.is_strictly_read_only(),
            ) != PermissionAction::Allow
            {
                continue;
            }

            let (read_only, effective_isolation) =
                resolve_effective_isolation(role_def, spec.isolation);
            let track = resolve_track(has_worktrees, read_only, effective_isolation, &spec.task_id)?;
            let normalized_owned = normalize_owned_paths(&spec.owned_paths);
            let enforce_owned_paths = !read_only && !normalized_owned.is_empty();

            // 逻辑写隔离无法静态约束任意钩子命令的写入目标，有钩子时在执行前明确拒绝
            if track != IsolationTrack::Worktree && enforce_owned_paths && !env.hooks.is_empty() {
                bail!(
                    "任务 `{}` 使用 owned-paths 逻辑写隔离，但已配置生命周期钩子（无法静态证明钩子命令不越界写入）；请改用 Git Worktree 物理隔离或在无钩子环境下执行",
                    spec.task_id
                );
            }

            if track == IsolationTrack::Worktree
                && let Some(wt_mgr) = &env.worktrees
            {
                let _ = resolve_worktree_relative_path(env.tools.root(), wt_mgr.repo_root())
                    .with_context(|| {
                        format!(
                            "任务 `{}` 无法将工作目录映射至隔离 worktree",
                            spec.task_id
                        )
                    })?;
            }

            if track == IsolationTrack::OwnedPaths
                && effective_isolation == AgentIsolation::OwnedPaths
                && normalized_owned.is_empty()
            {
                bail!(
                    "任务 `{}` 使用 owned-paths 隔离策略但未声明 owned_paths",
                    spec.task_id
                );
            }

            if matches!(track, IsolationTrack::OwnedPaths | IsolationTrack::Direct) {
                shared_writers.push((idx, normalized_owned, effective_isolation));
            }
        }

        // 多个 worker 共享主工作区时（含 OwnedPaths 与 Direct/none），统一要求非空且两两不重叠的 owned_paths
        if shared_writers.len() >= 2 {
            for &(spec_idx, ref owned, iso) in &shared_writers {
                if owned.is_empty() {
                    bail!(
                        "并行写入任务 `{}`（isolation={}）缺少 owned_paths；多个 worker 共享主工作区时必须声明互不重叠的 owned_paths，或改用 worktree 隔离",
                        specs[spec_idx].task_id,
                        iso.as_str()
                    );
                }
            }

            for i in 0..shared_writers.len() {
                for j in (i + 1)..shared_writers.len() {
                    let (idx_a, ref paths_a, _) = shared_writers[i];
                    let (idx_b, ref paths_b, _) = shared_writers[j];
                    if let Some((pat_a, pat_b)) = find_owned_path_overlap(paths_a, paths_b) {
                        bail!(
                            "并行任务 `{}` 与 `{}` 的 owned_paths 存在重叠：`{pat_a}` <-> `{pat_b}`",
                            specs[idx_a].task_id,
                            specs[idx_b].task_id
                        );
                    }
                }
            }
        }
    }

    Ok(())
}

struct PlannedUnit {
    spec_idx: usize,
    role_def: AgentRoleDef,
    target: Option<LlmTarget>,
    read_only: bool,
    effective_isolation: AgentIsolation,
    track: IsolationTrack,
    enforce_owned_paths: bool,
}

fn plan_wave_units<C: LlmClient>(
    env: &SubagentEnv<C>,
    specs: &[SubagentSpec],
    trace_ids: &[String],
    runnable_indices: &[usize],
    unit_status: &mut HashMap<String, SubagentStatus>,
    reports: &mut Vec<SubagentReport>,
) -> Vec<PlannedUnit> {
    let mut planned = Vec::with_capacity(runnable_indices.len());
    let has_worktrees = env.worktrees.is_some();

    for &idx in runnable_indices {
        let spec = &specs[idx];
        let Some(role_def) = env.roles.get(&spec.role).cloned() else {
            let msg = format!("未找到子代理角色 `{}`", spec.role);
            let report = record_unrun_report(
                &env.subagents_dir,
                &trace_ids[idx],
                spec,
                SubagentStatus::Failed,
                msg.clone(),
                vec![msg],
            );
            unit_status.insert(spec.task_id.clone(), report.status);
            reports.push(report);
            continue;
        };

        match env.permissions.evaluate_subagent_role(
            env.mode,
            &role_def.name,
            role_def.is_strictly_read_only(),
        ) {
            PermissionAction::Allow => {}
            PermissionAction::Deny => {
                let msg = ToolBox::format_denied_message(env.mode, "spawn_subagent", &role_def.name);
                let report = record_unrun_report(
                    &env.subagents_dir,
                    &trace_ids[idx],
                    spec,
                    SubagentStatus::Failed,
                    msg.clone(),
                    vec![msg],
                );
                unit_status.insert(spec.task_id.clone(), report.status);
                reports.push(report);
                continue;
            }
            PermissionAction::Ask => {
                let msg = format!(
                    "Error: 启动子代理角色 `{}` 在 {} 模式下需要人工审批，非交互调度已拒绝执行；请由上层完成审批后放行。",
                    role_def.name,
                    env.mode.as_str()
                );
                let report = record_unrun_report(
                    &env.subagents_dir,
                    &trace_ids[idx],
                    spec,
                    SubagentStatus::Failed,
                    msg.clone(),
                    vec![msg],
                );
                unit_status.insert(spec.task_id.clone(), report.status);
                reports.push(report);
                continue;
            }
        }

        let target = if let Some(model_name) = role_def
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            match env
                .config
                .resolve_model_target(model_name, &env.active_connection)
            {
                Ok(t) => Some(t),
                Err(err) => {
                    let msg = format!(
                        "解析角色 `{}` 绑定模型 `{model_name}` 失败: {err:#}",
                        role_def.name
                    );
                    let report = record_unrun_report(
                        &env.subagents_dir,
                        &trace_ids[idx],
                        spec,
                        SubagentStatus::Failed,
                        msg.clone(),
                        vec![msg],
                    );
                    unit_status.insert(spec.task_id.clone(), report.status);
                    reports.push(report);
                    continue;
                }
            }
        } else {
            None
        };

        let (read_only, effective_isolation) =
            resolve_effective_isolation(&role_def, spec.isolation);
        let track = resolve_track(has_worktrees, read_only, effective_isolation, &spec.task_id)
            .expect("preflight_all_waves 已完成静态隔离校验");
        let normalized_owned = normalize_owned_paths(&spec.owned_paths);
        let enforce_owned_paths = !read_only && !normalized_owned.is_empty();

        planned.push(PlannedUnit {
            spec_idx: idx,
            role_def,
            target,
            read_only,
            effective_isolation,
            track,
            enforce_owned_paths,
        });
    }

    planned
}

struct UnitExecutionCtx<C: LlmClient> {
    id: usize,
    spec_idx: usize,
    spec: SubagentSpec,
    role_def: AgentRoleDef,
    target: Option<LlmTarget>,
    parent_mode: AgentMode,
    read_only: bool,
    effective_isolation: AgentIsolation,
    enforce_owned_paths: bool,
    restrict_to_owned_safe_tools: bool,
    is_worktree_isolated: bool,
    worktree_root: Option<PathBuf>,
    tools: ToolBox,
    permissions: PermissionEngine,
    allowed_tools: Option<HashSet<String>>,
    subagents_dir: PathBuf,
    base_trace_id: String,
    child_session_id: String,
    client: Arc<C>,
    project_guide: Option<(PathBuf, String)>,
    skills: Arc<SkillRegistry>,
    mcp: Arc<McpManager>,
    hooks: Arc<HookRunner>,
    cancel: CancellationToken,
    progress_tx: mpsc::UnboundedSender<SubagentProgress>,
}

async fn run_single_unit<C: LlmClient>(
    ctx: UnitExecutionCtx<C>,
) -> (usize, SubagentReport, Option<TraceWriter>) {
    let started = Instant::now();
    let spec_idx = ctx.spec_idx;
    let max_steps = ctx
        .spec
        .max_steps
        .unwrap_or(ctx.role_def.max_steps)
        .clamp(1, MAX_SUBAGENT_STEPS);

    let _ = ctx.progress_tx.send(SubagentProgress::Start {
        id: ctx.id,
        task_id: ctx.spec.task_id.clone(),
        role: ctx.role_def.name.clone(),
        prompt: ctx.spec.prompt.clone(),
    });

    let (mut trace, trace_path) =
        match TraceWriter::create_unique(&ctx.subagents_dir, &ctx.base_trace_id) {
            Ok(pair) => pair,
            Err(err) => {
                let fallback_path = ctx.subagents_dir.join(format!("{}.jsonl", ctx.base_trace_id));
                let msg = format!(
                    "创建子代理轨迹文件失败 {}: {err:#}",
                    fallback_path.display()
                );
                if ctx.is_worktree_isolated {
                    ctx.mcp.shutdown_all().await;
                }
                let elapsed_ms = started.elapsed().as_millis() as u64;
                return (
                    spec_idx,
                    SubagentReport {
                        task_id: ctx.spec.task_id,
                        role: ctx.role_def.name,
                        status: SubagentStatus::Failed,
                        summary: msg.clone(),
                        modified_files: Vec::new(),
                        verification: String::new(),
                        risks: vec![msg],
                        steps: 0,
                        elapsed_ms,
                        usage: Usage::default(),
                        trace_path: fallback_path,
                    },
                    None,
                );
            }
        };

    let tool_defs = build_subagent_tool_definitions(
        &ctx.tools,
        ctx.parent_mode,
        &ctx.permissions,
        &ctx.role_def,
        ctx.allowed_tools.as_ref(),
        ctx.read_only,
        ctx.restrict_to_owned_safe_tools,
        &ctx.skills,
        &ctx.mcp,
    );
    let skills_index = if tool_defs.iter().any(|def| def.function.name == "load_skill") {
        ctx.skills.index_prompt()
    } else {
        None
    };

    let system_prompt = build_subagent_system_prompt(
        ctx.tools.root(),
        &ctx.role_def,
        ctx.read_only,
        &ctx.spec.owned_paths,
        ctx.enforce_owned_paths,
        ctx.restrict_to_owned_safe_tools,
        ctx.project_guide.as_ref(),
        skills_index.as_deref(),
    );

    let model_label = ctx
        .target
        .as_ref()
        .map(|t| t.model.as_str())
        .or(ctx.role_def.model.as_deref());
    trace.write_json(&json!({
        "ts_ms": now_unix_millis(),
        "role": "meta",
        "event": "start",
        "task_id": ctx.spec.task_id,
        "agent_role": ctx.role_def.name,
        "parent_mode": ctx.parent_mode.as_str(),
        "model": model_label,
        "isolation": ctx.effective_isolation.as_str(),
        "read_only": ctx.read_only,
        "owned_paths": ctx.spec.owned_paths,
        "work_dir": ctx.tools.root().display().to_string(),
        "max_steps": max_steps,
    }));
    trace.write_json(&json!({
        "ts_ms": now_unix_millis(),
        "role": "system",
        "content": system_prompt,
    }));
    trace.write_json(&json!({
        "ts_ms": now_unix_millis(),
        "role": "user",
        "content": ctx.spec.prompt,
    }));

    let mut messages = vec![Message::system(system_prompt), Message::user(&ctx.spec.prompt)];
    let mut total_usage = Usage::default();
    let mut recorded_modified: BTreeSet<String> = BTreeSet::new();
    let mut last_bash_verification = String::new();
    let mut risks: Vec<String> = Vec::new();
    let mut steps = 0usize;
    let mut stop_continuations = 0usize;

    let (status, summary, modified_files, verification, risks, steps, usage) = 'run: {
        for step in 1..=max_steps {
            steps = step;
            if ctx.cancel.is_cancelled() {
                break 'run (
                    SubagentStatus::Cancelled,
                    "子代理任务已被取消".to_string(),
                    recorded_modified.into_iter().collect(),
                    last_bash_verification,
                    risks,
                    steps,
                    total_usage,
                );
            }

            let mut delta_sink = |_delta: StreamDelta<'_>| {};
            let mut retry_sink = |_notice: RetryNotice<'_>| {};
            let outcome = match ctx
                .client
                .chat_stream_for(
                    &ctx.child_session_id,
                    ctx.target.as_ref(),
                    &messages,
                    &tool_defs,
                    &ctx.cancel,
                    &mut delta_sink,
                    &mut retry_sink,
                )
                .await
            {
                Ok(out) => out,
                Err(err) => {
                    let (status, msg) = if is_cancelled_error(&err) || ctx.cancel.is_cancelled() {
                        (SubagentStatus::Cancelled, "子代理任务已被取消".to_string())
                    } else {
                        (
                            SubagentStatus::Failed,
                            format!("子代理调用模型失败: {err:#}"),
                        )
                    };
                    risks.push(msg.clone());
                    break 'run (
                        status,
                        msg,
                        recorded_modified.into_iter().collect(),
                        last_bash_verification,
                        risks,
                        steps,
                        total_usage,
                    );
                }
            };

            if let Some(usage) = &outcome.usage {
                accumulate_usage(&mut total_usage, usage);
            }

            let reply = outcome.message;
            let tool_calls = reply.tool_calls.clone().unwrap_or_default();
            trace.write_json(&json!({
                "ts_ms": now_unix_millis(),
                "role": "assistant",
                "step": step,
                "content": reply.content,
                "reasoning_content": reply.reasoning_content,
                "tool_calls": reply.tool_calls,
                "usage": outcome.usage,
            }));
            messages.push(reply);

            if tool_calls.is_empty() {
                let assistant_text = messages
                    .last()
                    .and_then(|m| m.content.as_deref())
                    .unwrap_or("")
                    .trim()
                    .to_string();

                if ctx.hooks.has_hooks_for(HookEvent::Stop) {
                    let stop_input = HookInput {
                        event: HookEvent::Stop,
                        session_id: Some(ctx.child_session_id.clone()),
                        mode: Some(ctx.parent_mode.as_str().to_string()),
                        work_dir: ctx.tools.root().display().to_string(),
                        tool_name: None,
                        tool_target: None,
                        tool_arguments: None,
                        tool_output: None,
                        assistant_text: Some(assistant_text.clone()),
                    };
                    match ctx.hooks.run(&stop_input, &ctx.cancel).await {
                        HookOutcome::Allow => {}
                        HookOutcome::Feedback(fb) => {
                            risks.push(format!("Stop 钩子反馈: {}", truncate_utf8(&fb, 240)));
                        }
                        HookOutcome::Block(reason) => {
                            if ctx.cancel.is_cancelled() {
                                break 'run (
                                    SubagentStatus::Cancelled,
                                    "子代理任务已被取消".to_string(),
                                    recorded_modified.into_iter().collect(),
                                    last_bash_verification,
                                    risks,
                                    steps,
                                    total_usage,
                                );
                            }
                            if stop_continuations < MAX_STOP_HOOK_CONTINUATIONS && step < max_steps
                            {
                                stop_continuations += 1;
                                let feedback_msg = format!("Stop 钩子未通过：{reason}");
                                trace.write_json(&json!({
                                    "ts_ms": now_unix_millis(),
                                    "role": "user",
                                    "content": feedback_msg,
                                    "source": "stop_hook",
                                }));
                                messages.push(Message::user(feedback_msg));
                                continue;
                            }
                            risks.push(format!("Stop 钩子阻断: {reason}"));
                            let handoff = parse_final_handoff(&assistant_text);
                            let mut merged_files = recorded_modified;
                            merged_files.extend(handoff.modified_files);
                            risks.extend(handoff.risks);
                            let verification = handoff
                                .verification
                                .filter(|v| !v.trim().is_empty())
                                .unwrap_or(last_bash_verification);
                            break 'run (
                                SubagentStatus::Failed,
                                format!("Stop 钩子未通过：{reason}\n{}", handoff.summary),
                                merged_files.into_iter().collect(),
                                verification,
                                risks,
                                steps,
                                total_usage,
                            );
                        }
                    }
                }

                let handoff = parse_final_handoff(&assistant_text);
                let mut merged_files = recorded_modified;
                merged_files.extend(handoff.modified_files);
                risks.extend(handoff.risks);
                let verification = handoff
                    .verification
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or(last_bash_verification);

                break 'run (
                    SubagentStatus::Completed,
                    handoff.summary,
                    merged_files.into_iter().collect(),
                    verification,
                    risks,
                    steps,
                    total_usage,
                );
            }

            for call in &tool_calls {
                if ctx.cancel.is_cancelled() {
                    break 'run (
                        SubagentStatus::Cancelled,
                        "子代理任务已被取消".to_string(),
                        recorded_modified.into_iter().collect(),
                        last_bash_verification,
                        risks,
                        steps,
                        total_usage,
                    );
                }

                let _ = ctx.progress_tx.send(SubagentProgress::Step {
                    id: ctx.id,
                    task_id: ctx.spec.task_id.clone(),
                    tool_name: call.function.name.clone(),
                    arguments: call.function.arguments.clone(),
                });

                let exec = execute_subagent_tool(
                    &ctx,
                    call,
                    &mut recorded_modified,
                    &mut last_bash_verification,
                )
                .await;

                trace.write_json(&json!({
                    "ts_ms": now_unix_millis(),
                    "role": "tool",
                    "step": step,
                    "tool_call_id": call.id,
                    "tool_name": call.function.name,
                    "arguments": call.function.arguments,
                    "result": exec.output,
                    "post_hook_blocked": exec.post_hook_blocked,
                }));
                messages.push(Message::tool_result(&call.id, exec.output));

                // 取消优先于阻断分类，防止在 PostToolUse 期间取消被误判为 Failed 或 MaxStepsReached
                if ctx.cancel.is_cancelled() {
                    break 'run (
                        SubagentStatus::Cancelled,
                        "子代理任务已被取消".to_string(),
                        recorded_modified.into_iter().collect(),
                        last_bash_verification,
                        risks,
                        steps,
                        total_usage,
                    );
                }

                // PostToolUse 确定性阻断立即中止同轮剩余工具与后续 LLM/Stop 轮次；
                // 完整阻断输出仅落盘轨迹，父报告只保留工具名与阻断状态
                if exec.post_hook_blocked.is_some() {
                    let block_note = format!(
                        "PostToolUse 钩子阻断（工具：{}，状态：blocked；详情见轨迹文件）",
                        call.function.name
                    );
                    let block_summary = format!(
                        "PostToolUse 钩子阻断（工具：{}），已立即中止且未继续执行后续工具或合入改动；详情见轨迹文件。",
                        call.function.name
                    );
                    risks.push(block_note);
                    break 'run (
                        SubagentStatus::Failed,
                        block_summary,
                        recorded_modified.into_iter().collect(),
                        last_bash_verification,
                        risks,
                        steps,
                        total_usage,
                    );
                }
            }
        }

        let msg = format!("子代理达到最大步数上限（{max_steps} 步）仍未收敛");
        risks.push(msg.clone());
        (
            SubagentStatus::MaxStepsReached,
            msg,
            recorded_modified.into_iter().collect(),
            last_bash_verification,
            risks,
            steps,
            total_usage,
        )
    };

    if ctx.is_worktree_isolated {
        ctx.mcp.shutdown_all().await;
    }
    let elapsed_ms = started.elapsed().as_millis() as u64;

    // 仅记录模型阶段结束；权威终态 `event: "done"` 与 `SubagentProgress::Done` 由波次合入/取消裁决后统一写入
    trace.write_json(&json!({
        "ts_ms": now_unix_millis(),
        "role": "meta",
        "event": "llm_finished",
        "status": status.as_str(),
        "steps": steps,
        "elapsed_ms": elapsed_ms,
        "usage": usage,
    }));

    (
        spec_idx,
        SubagentReport {
            task_id: ctx.spec.task_id,
            role: ctx.role_def.name,
            status,
            summary,
            modified_files,
            verification,
            risks,
            steps,
            elapsed_ms,
            usage,
            trace_path,
        },
        Some(trace),
    )
}

struct ToolExecResult {
    output: String,
    post_hook_blocked: Option<String>,
}

async fn execute_subagent_tool<C: LlmClient>(
    ctx: &UnitExecutionCtx<C>,
    call: &ToolCall,
    recorded_modified: &mut BTreeSet<String>,
    last_bash_verification: &mut String,
) -> ToolExecResult {
    let tool_name = call.function.name.as_str();
    let args = call.function.arguments.as_str();

    // 1. 严禁递归派发子代理
    if is_forbidden_recursive_tool(tool_name) {
        return ToolExecResult {
            output: format!("Error: 子代理内禁止递归调用 `{tool_name}`。"),
            post_hook_blocked: None,
        };
    }

    // 2. 严格遵循 CLI `--allowed-tools` 与角色工具白名单交集
    if let Some(cli_allow) = &ctx.allowed_tools
        && !cli_allow.contains(tool_name)
    {
        return ToolExecResult {
            output: format!(
                "Error: CLI 工具白名单（--allowed-tools）不允许调用 `{tool_name}`。"
            ),
            post_hook_blocked: None,
        };
    }
    if let Some(whitelist) = &ctx.role_def.allowed_tools
        && !whitelist.iter().any(|allowed| allowed.trim() == tool_name)
    {
        return ToolExecResult {
            output: format!(
                "Error: 角色 `{}` 的工具白名单不允许调用 `{tool_name}`。",
                ctx.role_def.name
            ),
            post_hook_blocked: None,
        };
    }

    // 3. 只读角色硬护栏（含 load_skill 与只读 MCP 元工具）
    if ctx.read_only && !ToolBox::is_parallel_safe_read_tool(tool_name) {
        return ToolExecResult {
            output: format!(
                "Error: 只读角色 `{}` 禁止调用非只读工具 `{tool_name}`。",
                ctx.role_def.name
            ),
            post_hook_blocked: None,
        };
    }

    // 4. 逻辑写隔离硬护栏：禁用无法静态证明写入范围的命令与外部调用工具
    if ctx.restrict_to_owned_safe_tools && !is_owned_paths_safe_tool(tool_name) {
        return ToolExecResult {
            output: format!(
                "Error: owned-paths 逻辑写隔离模式禁止调用 `{tool_name}`（仅允许只读工具及范围内的 write_file/edit_file）。"
            ),
            post_hook_blocked: None,
        };
    }

    // 5. 统一解析并校验权限目标与 MCP 服务器名（单一真值源，防非对象参数绕过）
    let (target, mcp_server) = match resolve_any_tool_call(&ctx.tools, tool_name, args) {
        Ok(ResolvedToolCall::Mcp { target, server }) => (target, server),
        Ok(ResolvedToolCall::Regular { target }) => (target, None),
        Err(err) => {
            return ToolExecResult {
                output: err,
                post_hook_blocked: None,
            };
        }
    };

    // 6. 物理隔离 worktree 模式下禁止任何可能启动外部工作目录 MCP 服务器的元工具调用
    //    （仅确认未指定 server 的静态 mcp_list_tools 概览免除目录检查）
    if let Some(wt_root) = &ctx.worktree_root
        && let Some(server) = mcp_server.as_deref()
        && !ctx.mcp.server_cwd_within(server, wt_root)
    {
        return ToolExecResult {
            output: format!(
                "Error: MCP 服务器 `{server}` 的工作目录不在隔离 worktree 内，禁止在 worktree 隔离模式下执行 `{tool_name}`。"
            ),
            post_hook_blocked: None,
        };
    }

    // 7. 在主代理 parent_mode 下做权限裁决（含 owned_paths 硬拦截）
    match ctx.permissions.evaluate(ctx.parent_mode, tool_name, &target) {
        PermissionAction::Allow => {}
        PermissionAction::Deny => {
            let output = if ctx.enforce_owned_paths && matches!(tool_name, "write_file" | "edit_file")
            {
                format!(
                    "Error: 权限拒绝（owned_paths 写隔离）— 禁止修改 `{target}`，当前允许写入范围：[{}]。",
                    ctx.spec.owned_paths.join(", ")
                )
            } else {
                ToolBox::format_denied_message(ctx.parent_mode, tool_name, &target)
            };
            return ToolExecResult {
                output,
                post_hook_blocked: None,
            };
        }
        PermissionAction::Ask => {
            return ToolExecResult {
                output: format!(
                    "Error: 工具 `{tool_name}`（目标：`{target}`）在 {} 模式下需要交互审批，子代理无法发起交互确认。",
                    ctx.parent_mode.as_str()
                ),
                post_hook_blocked: None,
            };
        }
    }

    let parsed_args = serde_json::from_str::<Value>(args).ok();
    let work_dir_str = ctx.tools.root().display().to_string();

    // 8. PreToolUse 钩子
    let mut pre_feedback: Option<String> = None;
    if ctx.hooks.has_hooks_for(HookEvent::PreToolUse) {
        let pre_input = HookInput {
            event: HookEvent::PreToolUse,
            session_id: Some(ctx.child_session_id.clone()),
            mode: Some(ctx.parent_mode.as_str().to_string()),
            work_dir: work_dir_str.clone(),
            tool_name: Some(tool_name.to_string()),
            tool_target: Some(target.clone()),
            tool_arguments: parsed_args.clone(),
            tool_output: None,
            assistant_text: None,
        };
        match ctx.hooks.run(&pre_input, &ctx.cancel).await {
            HookOutcome::Allow => {}
            HookOutcome::Feedback(fb) => pre_feedback = Some(fb),
            HookOutcome::Block(reason) => {
                return ToolExecResult {
                    output: format!("Error: PreToolUse 钩子阻断了 `{tool_name}`: {reason}"),
                    post_hook_blocked: None,
                };
            }
        }
    }

    // 9. 实际执行工具
    let mut output = match tool_name {
        "load_skill" => {
            let skill_name = parsed_args
                .as_ref()
                .and_then(|v| v.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            match skill_name {
                Some(name) => match ctx.skills.load_body(name) {
                    Ok(body) => body,
                    Err(err) => format!("Error: 加载技能 `{name}` 失败: {err:#}"),
                },
                None => "Error: load_skill 缺少必填字段 name".to_string(),
            }
        }
        "mcp_list_tools" | "mcp_tool_schema" | "mcp_call" => {
            match ctx
                .mcp
                .execute_meta_tool_with_outputs_dir(
                    tool_name,
                    args,
                    &ctx.cancel,
                    ctx.tools.outputs_dir(),
                )
                .await
            {
                Ok(text) => text,
                Err(err) => format!("Error: MCP 工具 `{tool_name}` 执行失败: {err:#}"),
            }
        }
        _ => {
            let perms = &ctx.permissions;
            let parent_mode = ctx.parent_mode;
            let may_include =
                |path: &str| perms.may_include(parent_mode, tool_name, &target, path);
            ctx.tools
                .execute_approved(tool_name, args, &may_include, &ctx.cancel)
                .await
        }
    };

    if matches!(tool_name, "write_file" | "edit_file") && !output.starts_with("Error:") {
        recorded_modified.insert(target.clone());
    }
    if tool_name == "bash" {
        // 仅提取结构化验证状态（退出码/超时/结果分类），严禁回灌原始命令或过程输出
        *last_bash_verification = parse_bash_verification_status(&output);
    }

    if let Some(fb) = pre_feedback {
        output.push_str("\n\n[PreToolUse 反馈]\n");
        output.push_str(&fb);
    }

    // 10. PostToolUse 钩子（Block 返回确定性阻断状态，阻止任务成功交付与合入）
    let mut post_hook_blocked = None;
    if ctx.hooks.has_hooks_for(HookEvent::PostToolUse) {
        let post_input = HookInput {
            event: HookEvent::PostToolUse,
            session_id: Some(ctx.child_session_id.clone()),
            mode: Some(ctx.parent_mode.as_str().to_string()),
            work_dir: work_dir_str,
            tool_name: Some(tool_name.to_string()),
            tool_target: Some(target),
            tool_arguments: parsed_args,
            tool_output: Some(output.clone()),
            assistant_text: None,
        };
        match ctx.hooks.run(&post_input, &ctx.cancel).await {
            HookOutcome::Allow => {}
            HookOutcome::Feedback(fb) => {
                output.push_str("\n\n[PostToolUse 反馈]\n");
                output.push_str(&fb);
            }
            HookOutcome::Block(reason) => {
                output.push_str("\n\n[PostToolUse 阻断]\n");
                output.push_str(&reason);
                if !ctx.cancel.is_cancelled() {
                    post_hook_blocked = Some(reason);
                }
            }
        }
    }

    ToolExecResult {
        output,
        post_hook_blocked,
    }
}

fn parse_bash_verification_status(output: &str) -> String {
    let trimmed = output.trim_start();
    if let Some(err) = trimmed.strip_prefix("Error:") {
        let msg = err.trim();
        if msg.contains("强制终止") && msg.contains("秒") {
            return "bash timed_out=true (failed)".to_string();
        }
        if msg.contains("中断") || msg.contains("取消") {
            return "bash cancelled (failed)".to_string();
        }
        return "bash failed (error)".to_string();
    }

    for line in trimmed.lines().take(4) {
        if let Some(rest) = line.trim().strip_prefix("exit_code:") {
            let code_str = rest.trim();
            if let Ok(code) = code_str.parse::<i32>() {
                let verdict = if code == 0 { "ok" } else { "failed" };
                return format!("bash exit_code={code} ({verdict})");
            }
            if code_str.contains("信号") {
                return "bash exit_code=signal (failed)".to_string();
            }
        }
    }

    "bash completed (status_unknown)".to_string()
}

#[allow(clippy::too_many_arguments)]
fn build_subagent_tool_definitions(
    tools: &ToolBox,
    parent_mode: AgentMode,
    permissions: &PermissionEngine,
    role_def: &AgentRoleDef,
    cli_allowed_tools: Option<&HashSet<String>>,
    read_only: bool,
    restrict_to_owned_safe_tools: bool,
    skills: &SkillRegistry,
    mcp: &McpManager,
) -> Vec<ToolDefinition> {
    // 始终基于主代理 parent_mode 生成可见工具，再叠加角色只读与 owned_paths 限制
    let mut defs = tools.definitions_for_policy(parent_mode, permissions);

    if let Some(skill_def) = skills.tool_definition()
        && skills.list().iter().any(|skill| {
            permissions.evaluate(parent_mode, &skill_def.function.name, &skill.name)
                == PermissionAction::Allow
        })
    {
        defs.push(skill_def);
    }

    for mcp_def in mcp.tool_definitions() {
        let name = mcp_def.function.name.as_str();
        if !permissions.is_tool_totally_denied(parent_mode, name) {
            defs.push(mcp_def);
        }
    }

    defs.into_iter()
        .filter(|def| {
            let name = def.function.name.as_str();
            if is_forbidden_recursive_tool(name) {
                return false;
            }
            if read_only && !ToolBox::is_parallel_safe_read_tool(name) {
                return false;
            }
            if restrict_to_owned_safe_tools && !is_owned_paths_safe_tool(name) {
                return false;
            }
            if let Some(cli_allow) = cli_allowed_tools
                && !cli_allow.contains(name)
            {
                return false;
            }
            if let Some(whitelist) = &role_def.allowed_tools {
                return whitelist.iter().any(|allowed| allowed.trim() == name);
            }
            true
        })
        .collect()
}

fn is_forbidden_recursive_tool(name: &str) -> bool {
    matches!(name, "spawn_subagent" | "dispatch_tasks")
}

fn is_owned_paths_safe_tool(name: &str) -> bool {
    ToolBox::is_parallel_safe_read_tool(name) || matches!(name, "write_file" | "edit_file")
}

enum ResolvedToolCall {
    Mcp {
        target: String,
        server: Option<String>,
    },
    Regular {
        target: String,
    },
}

fn parse_mcp_meta_args(
    tool_name: &str,
    arguments_json: &str,
) -> std::result::Result<(String, Option<String>), String> {
    if tool_name == "mcp_list_tools" {
        if arguments_json.trim().is_empty() {
            return Ok(("all".to_string(), None));
        }
        let val: Value = serde_json::from_str(arguments_json)
            .map_err(|err| format!("Error: mcp_list_tools 参数 JSON 格式无效: {err}"))?;
        let Some(obj) = val.as_object() else {
            return Err("Error: mcp_list_tools 参数必须为 JSON 对象".to_string());
        };
        let server = match obj.get("server") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            }
            Some(_) => {
                return Err("Error: mcp_list_tools 的 server 字段必须为字符串".to_string());
            }
        };
        let target = server.clone().unwrap_or_else(|| "all".to_string());
        return Ok((target, server));
    }

    let val: Value = serde_json::from_str(arguments_json)
        .map_err(|err| format!("Error: {tool_name} 参数 JSON 格式无效: {err}"))?;
    let Some(obj) = val.as_object() else {
        return Err(format!("Error: {tool_name} 参数必须为 JSON 对象"));
    };
    let Some(server) = obj
        .get("server")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(format!("Error: {tool_name} 缺少必填字段 server"));
    };
    let Some(tool) = obj
        .get("tool")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(format!("Error: {tool_name} 缺少必填字段 tool"));
    };
    Ok((format!("{server}__{tool}"), Some(server.to_string())))
}

fn resolve_any_tool_call(
    tools: &ToolBox,
    tool_name: &str,
    arguments_json: &str,
) -> std::result::Result<ResolvedToolCall, String> {
    match tool_name {
        "load_skill" => {
            let val: Value = serde_json::from_str(arguments_json)
                .map_err(|err| format!("Error: load_skill 参数 JSON 格式无效: {err}"))?;
            let Some(name) = val
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return Err("Error: load_skill 缺少必填字段 name".to_string());
            };
            Ok(ResolvedToolCall::Regular {
                target: name.to_string(),
            })
        }
        "mcp_list_tools" | "mcp_tool_schema" | "mcp_call" => {
            let (target, server) = parse_mcp_meta_args(tool_name, arguments_json)?;
            Ok(ResolvedToolCall::Mcp { target, server })
        }
        _ => match tools.resolve_permission_target(tool_name, arguments_json) {
            TargetResolution::Target(target) => Ok(ResolvedToolCall::Regular { target }),
            TargetResolution::ImmediateError(err) => Err(err),
        },
    }
}

fn collect_allowed_roles<'a>(
    mode: AgentMode,
    permissions: &PermissionEngine,
    roles: &'a AgentRoleRegistry,
) -> Vec<&'a AgentRoleDef> {
    roles
        .list()
        .into_iter()
        .filter(|role| {
            permissions.can_use_subagent_role_def(
                mode,
                &role.name,
                role.is_strictly_read_only(),
            )
        })
        .collect()
}

fn collect_session_allowed_roles<'a>(
    permissions: &PermissionEngine,
    roles: &'a AgentRoleRegistry,
) -> Vec<&'a AgentRoleDef> {
    roles
        .list()
        .into_iter()
        .filter(|role| {
            let strictly_ro = role.is_strictly_read_only();
            permissions.can_use_subagent_role_def(AgentMode::Build, &role.name, strictly_ro)
                || permissions.can_use_subagent_role_def(AgentMode::Plan, &role.name, strictly_ro)
        })
        .collect()
}

/// 派生子代理进程沙箱策略：保留用户显式 `SandboxMode::ReadOnly` 与主代理 `Plan` 只读约束；
/// 仅当角色自身为只读时额外强制收紧为 `ReadOnly` 并禁用网络。
fn build_subagent_sandbox_policy<C: LlmClient>(
    env: &SubagentEnv<C>,
    work_dir: &Path,
    read_only: bool,
) -> SandboxPolicy {
    let effective_mode = if read_only {
        AgentMode::Plan
    } else {
        env.mode
    };
    let mut policy = SandboxPolicy::from_config(
        &env.config.sandbox,
        effective_mode,
        work_dir.to_path_buf(),
        None,
    );
    if read_only {
        policy.mode = SandboxMode::ReadOnly;
        policy.allow_network = false;
    }
    policy
}

fn resolve_worktree_relative_path(tools_root: &Path, repo_root: &Path) -> Result<PathBuf> {
    let canon_root = tools_root
        .canonicalize()
        .with_context(|| format!("无法规范化工作目录: {}", tools_root.display()))?;
    let canon_repo = repo_root
        .canonicalize()
        .with_context(|| format!("无法规范化仓库根目录: {}", repo_root.display()))?;
    let rel = canon_root.strip_prefix(&canon_repo).with_context(|| {
        format!(
            "工作目录 {} 不在 Git 仓库根目录 {} 内，拒绝回退扩大范围",
            canon_root.display(),
            canon_repo.display()
        )
    })?;
    Ok(rel.to_path_buf())
}

fn resolve_worktree_subdir(tools_root: &Path, repo_root: &Path, wt_root: &Path) -> Result<PathBuf> {
    let rel = resolve_worktree_relative_path(tools_root, repo_root)?;
    let canon_wt = wt_root
        .canonicalize()
        .with_context(|| format!("无法规范化 worktree 根目录: {}", wt_root.display()))?;
    if rel.as_os_str().is_empty() {
        return Ok(canon_wt);
    }

    let target = canon_wt.join(&rel);
    // 若基线未包含该子目录（例如空目录），校验已存在祖先不逃逸后在 worktree 内创建对应子目录
    let mut cursor = target.as_path();
    while !cursor.exists() {
        let Some(parent) = cursor.parent() else {
            bail!("无法定位 worktree 子目录父路径: {}", target.display());
        };
        cursor = parent;
    }
    let canon_ancestor = cursor
        .canonicalize()
        .with_context(|| format!("无法规范化 worktree 祖先目录: {}", cursor.display()))?;
    if !canon_ancestor.starts_with(&canon_wt) {
        bail!(
            "安全限制：worktree 相对路径 `{}` 经符号链接逃逸出 {}",
            rel.display(),
            canon_wt.display()
        );
    }

    if !target.exists() {
        fs::create_dir_all(&target)
            .with_context(|| format!("创建 worktree 工作子目录失败: {}", target.display()))?;
    }
    let canon_target = target
        .canonicalize()
        .with_context(|| format!("无法规范化 worktree 工作子目录: {}", target.display()))?;
    if !canon_target.starts_with(&canon_wt) {
        bail!(
            "安全限制：worktree 子目录 {} 超出根目录 {}",
            canon_target.display(),
            canon_wt.display()
        );
    }
    if !canon_target.is_dir() {
        bail!("worktree 子路径不是目录: {}", canon_target.display());
    }
    Ok(canon_target)
}

#[allow(clippy::too_many_arguments)]
fn build_subagent_system_prompt(
    work_dir: &Path,
    role_def: &AgentRoleDef,
    read_only: bool,
    owned_paths: &[String],
    enforce_owned_paths: bool,
    restrict_to_owned_safe_tools: bool,
    project_guide: Option<&(PathBuf, String)>,
    skills_index: Option<&str>,
) -> String {
    // 严格静态前置分层：角色规范 -> 回报规范 -> 技能索引 -> 项目规范 -> 任务专属尾段（work_dir / owned_paths），
    // 确保同波次并行或跨波次同角色子代理共享最长前缀 KV 缓存（不受独立 worktree 临时路径破坏）。
    let mut prompt = format!(
        "你是 hac 主代理委派的子代理（角色={}，OS={}，只读={}）。\n{}\n\n\
         回报规范：结束时请仅输出精炼交接结果（优先返回 JSON 对象，字段：summary、modified_files、verification、risks），勿倾倒冗长过程日志。",
        role_def.name,
        std::env::consts::OS,
        read_only,
        role_def.system_prompt
    );

    if let Some(index) = skills_index {
        prompt.push_str("\n\n");
        prompt.push_str(index);
    }

    if let Some((guide_path, guide_content)) = project_guide {
        prompt.push_str(&format!(
            "\n\n项目规范（来自 {}）：\n{}",
            guide_path.display(),
            guide_content
        ));
    }

    prompt.push_str(&format!("\n\n当前工作目录：{}", work_dir.display()));

    if enforce_owned_paths && !owned_paths.is_empty() {
        let extra = if restrict_to_owned_safe_tools {
            "（当前逻辑隔离模式已禁用 bash/bash_bg/bg_kill/mcp_call）"
        } else {
            ""
        };
        prompt.push_str(&format!(
            "\n写入边界（owned_paths 硬隔离）：仅允许修改以下范围内的文件：[{}]{extra}。",
            owned_paths.join(", ")
        ));
    }

    prompt
}

#[derive(Debug, Default, Deserialize)]
struct HandoffPayload {
    #[serde(default)]
    summary: Option<String>,
    #[serde(default)]
    modified_files: Vec<String>,
    #[serde(default)]
    verification: Option<String>,
    #[serde(default)]
    risks: Vec<String>,
}

struct ParsedHandoff {
    summary: String,
    modified_files: Vec<String>,
    verification: Option<String>,
    risks: Vec<String>,
}

fn parse_final_handoff(raw: &str) -> ParsedHandoff {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return ParsedHandoff {
            summary: "(子代理未返回文本内容)".to_string(),
            modified_files: Vec::new(),
            verification: None,
            risks: Vec::new(),
        };
    }

    if let Some(payload) = try_parse_handoff_json(trimmed) {
        let summary = payload
            .summary
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| trimmed.to_string());
        let modified_files = payload
            .modified_files
            .into_iter()
            .map(|f| normalize_rel_path(&f))
            .filter(|f| !f.is_empty())
            .collect();
        let verification = payload
            .verification
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let risks = payload
            .risks
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        return ParsedHandoff {
            summary,
            modified_files,
            verification,
            risks,
        };
    }

    ParsedHandoff {
        summary: trimmed.to_string(),
        modified_files: Vec::new(),
        verification: None,
        risks: Vec::new(),
    }
}

fn try_parse_handoff_json(trimmed: &str) -> Option<HandoffPayload> {
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        return serde_json::from_str::<HandoffPayload>(trimmed).ok();
    }
    let start = trimmed.find("```json")?;
    let after = &trimmed[start + 7..];
    let end = after.find("```")?;
    serde_json::from_str::<HandoffPayload>(after[..end].trim()).ok()
}

/// DAG 校验与拓扑分层（Kahn 算法）：返回 `Wave 1..K` 对应的 `specs` 下标集合
fn build_topological_waves(specs: &[SubagentSpec]) -> Result<Vec<Vec<usize>>> {
    let mut index_by_id: HashMap<&str, usize> = HashMap::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let id = spec.task_id.trim();
        if id.is_empty() {
            bail!("DAG 校验失败：第 {} 个任务 task_id 不能为空", idx + 1);
        }
        if id != spec.task_id {
            bail!("DAG 校验失败：task_id `{}` 不能包含首尾空白", spec.task_id);
        }
        if spec.task_id.chars().any(char::is_control) {
            bail!("DAG 校验失败：task_id `{}` 包含非法控制字符", spec.task_id);
        }
        if spec.prompt.trim().is_empty() {
            bail!("DAG 校验失败：任务 `{id}` 的 prompt 不能为空");
        }
        if index_by_id.insert(id, idx).is_some() {
            bail!("DAG 校验失败：存在重复的 task_id `{id}`");
        }
    }

    let n = specs.len();
    let mut indegree = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (idx, spec) in specs.iter().enumerate() {
        let mut seen_deps: BTreeSet<&str> = BTreeSet::new();
        for dep in &spec.depends_on {
            let dep_id = dep.trim();
            if dep_id.is_empty() {
                bail!("DAG 校验失败：任务 `{}` 包含空的依赖 ID", spec.task_id);
            }
            if dep_id != dep.as_str() {
                bail!(
                    "DAG 校验失败：任务 `{}` 的依赖 ID `{dep}` 不能包含首尾空白",
                    spec.task_id
                );
            }
            if dep_id == spec.task_id {
                bail!("DAG 校验失败：任务 `{}` 不能依赖自身", spec.task_id);
            }
            let Some(&dep_idx) = index_by_id.get(dep_id) else {
                bail!(
                    "DAG 校验失败：任务 `{}` 依赖了不存在的任务 `{dep_id}`",
                    spec.task_id
                );
            };
            if seen_deps.insert(dep_id) {
                indegree[idx] += 1;
                dependents[dep_idx].push(idx);
            }
        }
    }

    let mut current_wave: Vec<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut waves: Vec<Vec<usize>> = Vec::new();
    let mut scheduled = 0usize;

    while !current_wave.is_empty() {
        scheduled += current_wave.len();
        let mut next_set: BTreeSet<usize> = BTreeSet::new();
        for &node in &current_wave {
            for &child in &dependents[node] {
                indegree[child] -= 1;
                if indegree[child] == 0 {
                    next_set.insert(child);
                }
            }
        }
        waves.push(current_wave);
        current_wave = next_set.into_iter().collect();
    }

    if scheduled != n {
        let cyclic: Vec<&str> = (0..n)
            .filter(|&i| indegree[i] > 0)
            .map(|i| specs[i].task_id.as_str())
            .collect();
        bail!(
            "DAG 校验失败：检测到循环依赖，涉及任务: {}",
            cyclic.join(", ")
        );
    }

    Ok(waves)
}

fn record_unrun_report(
    subagents_dir: &Path,
    safe_task_id: &str,
    spec: &SubagentSpec,
    status: SubagentStatus,
    summary: String,
    risks: Vec<String>,
) -> SubagentReport {
    let trace_path = match TraceWriter::create_unique(subagents_dir, safe_task_id) {
        Ok((mut writer, path)) => {
            writer.write_json(&json!({
                "ts_ms": now_unix_millis(),
                "role": "meta",
                "event": "skipped_or_rejected",
                "task_id": spec.task_id,
                "agent_role": spec.role,
                "status": status.as_str(),
                "summary": summary,
                "risks": risks,
            }));
            path
        }
        Err(_) => subagents_dir.join(format!("{safe_task_id}.jsonl")),
    };
    SubagentReport {
        task_id: spec.task_id.clone(),
        role: spec.role.clone(),
        status,
        summary,
        modified_files: Vec::new(),
        verification: String::new(),
        risks,
        steps: 0,
        elapsed_ms: 0,
        usage: Usage::default(),
        trace_path,
    }
}

struct TraceWriter {
    file: File,
}

impl TraceWriter {
    /// 排他原子创建唯一轨迹文件，绝不截断或覆盖同会话历史尝试的 JSONL。
    fn create_unique(dir: &Path, base_id: &str) -> Result<(Self, PathBuf)> {
        fs::create_dir_all(dir)
            .with_context(|| format!("创建轨迹目录失败: {}", dir.display()))?;

        for attempt in 1..=MAX_UNIQUE_ATTEMPTS {
            let name = if attempt == 1 {
                format!("{base_id}.jsonl")
            } else {
                format!("{base_id}-r{attempt}.jsonl")
            };
            let path = dir.join(name);
            match OpenOptions::new().create_new(true).write(true).open(&path) {
                Ok(file) => return Ok((Self { file }, path)),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err)
                        .with_context(|| format!("创建轨迹文件失败: {}", path.display()));
                }
            }
        }

        let seq = ATTEMPT_SEQ.fetch_add(1, Ordering::Relaxed);
        let fallback_name = format!(
            "{base_id}-{}-{}-{seq}.jsonl",
            now_unix_millis(),
            std::process::id()
        );
        let path = dir.join(fallback_name);
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .with_context(|| format!("创建唯一轨迹文件失败: {}", path.display()))?;
        Ok((Self { file }, path))
    }

    fn write_json(&mut self, value: &Value) {
        let Ok(mut line) = serde_json::to_string(value) else {
            return;
        };
        line.push('\n');
        if let Err(err) = self.file.write_all(line.as_bytes()) {
            tracing::warn!(error = %err, "写入子代理轨迹 JSONL 失败");
            return;
        }
        let _ = self.file.flush();
    }
}

/// 排他原子创建波次补丁归档目录，避免同会话重复/重试波次覆盖旧 `.patch` 文件。
fn allocate_unique_patch_dir(subagents_dir: &Path, wave_num: usize) -> Result<PathBuf> {
    fs::create_dir_all(subagents_dir)
        .with_context(|| format!("创建子代理轨迹目录失败: {}", subagents_dir.display()))?;

    for attempt in 1..=MAX_UNIQUE_ATTEMPTS {
        let name = if attempt == 1 {
            format!("wave-{wave_num}-patches")
        } else {
            format!("wave-{wave_num}-r{attempt}-patches")
        };
        let path = subagents_dir.join(name);
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("创建补丁归档目录失败: {}", path.display()));
            }
        }
    }

    let seq = ATTEMPT_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = subagents_dir.join(format!(
        "wave-{wave_num}-{}-{}-{seq}-patches",
        now_unix_millis(),
        std::process::id()
    ));
    fs::create_dir(&path).with_context(|| format!("创建唯一补丁归档目录失败: {}", path.display()))?;
    Ok(path)
}

fn sanitize_task_id(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
            cleaned.push(ch);
        } else {
            cleaned.push('_');
        }
    }
    while cleaned.contains("..") {
        cleaned = cleaned.replace("..", "_");
    }
    while cleaned.starts_with(['.', '-']) {
        cleaned.remove(0);
    }
    if cleaned.len() > MAX_SAFE_TASK_ID_BYTES {
        cleaned.truncate(MAX_SAFE_TASK_ID_BYTES);
    }
    if cleaned.is_empty() {
        return format!("task_{:08x}", fnv1a_32(raw));
    }
    if cleaned != raw {
        format!("{cleaned}_{:08x}", fnv1a_32(raw))
    } else {
        cleaned
    }
}

fn assign_unique_trace_ids(specs: &[SubagentSpec]) -> Vec<String> {
    let mut used = BTreeSet::new();
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        let base = sanitize_task_id(&spec.task_id);
        let candidate = if used.insert(base.clone()) {
            base
        } else {
            let mut n = 2usize;
            loop {
                let alt = format!("{base}_{n}");
                if used.insert(alt.clone()) {
                    break alt;
                }
                n += 1;
            }
        };
        out.push(candidate);
    }
    out
}

fn assign_unique_worktree_ids(specs: &[SubagentSpec], trace_ids: &[String]) -> Vec<String> {
    let mut used = BTreeSet::new();
    let mut out = Vec::with_capacity(specs.len());
    for (idx, trace_id) in trace_ids.iter().enumerate() {
        let base = if is_valid_worktree_unit_id(trace_id) {
            trace_id.clone()
        } else {
            format!("unit_{}_{:08x}", idx + 1, fnv1a_32(&specs[idx].task_id))
        };
        let candidate = if used.insert(base.clone()) {
            base
        } else {
            format!("unit_{}_{:08x}", idx + 1, fnv1a_32(trace_id))
        };
        out.push(candidate);
    }
    out
}

fn is_valid_worktree_unit_id(id: &str) -> bool {
    if id.is_empty() || id.len() > MAX_WORKTREE_UNIT_ID_BYTES || id.contains("..") {
        return false;
    }
    let mut chars = id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphanumeric() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
}

fn normalize_owned_paths(paths: &[String]) -> Vec<String> {
    paths
        .iter()
        .map(|p| normalize_rel_path(p))
        .map(|p| {
            let trimmed = p.trim_end_matches('/');
            if trimmed.is_empty() {
                String::new()
            } else {
                trimmed.to_string()
            }
        })
        .filter(|p| !p.is_empty())
        .collect()
}

fn is_unsafe_owned_path(norm: &str) -> bool {
    norm.starts_with('/')
        || norm.contains(':')
        || norm.split('/').any(|seg| seg == "..")
}

fn find_owned_path_overlap<'a>(
    paths_a: &'a [String],
    paths_b: &'a [String],
) -> Option<(&'a str, &'a str)> {
    for a in paths_a {
        for b in paths_b {
            if owned_patterns_overlap(a, b) {
                return Some((a.as_str(), b.as_str()));
            }
        }
    }
    None
}

fn owned_patterns_overlap(raw_a: &str, raw_b: &str) -> bool {
    let ignore_case = cfg!(any(target_os = "macos", target_os = "windows"));
    let a = normalize_for_overlap(raw_a, ignore_case);
    let b = normalize_for_overlap(raw_b, ignore_case);
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if is_catch_all_path(&a) || is_catch_all_path(&b) {
        return true;
    }

    let a_has_glob = a.contains(['*', '?']);
    let b_has_glob = b.contains(['*', '?']);
    if !a_has_glob && !b_has_glob {
        return a == b
            || a.strip_prefix(&b).is_some_and(|rest| rest.starts_with('/'))
            || b.strip_prefix(&a).is_some_and(|rest| rest.starts_with('/'));
    }

    let a_candidates = if a_has_glob {
        vec![a.clone()]
    } else {
        vec![a.clone(), format!("{a}/**")]
    };
    let b_candidates = if b_has_glob {
        vec![b.clone()]
    } else {
        vec![b.clone(), format!("{b}/**")]
    };
    a_candidates
        .iter()
        .any(|ca| b_candidates.iter().any(|cb| path_globs_may_intersect(ca, cb)))
}

fn normalize_for_overlap(raw: &str, ignore_case: bool) -> String {
    let norm = normalize_rel_path(raw);
    let mut parts = Vec::new();
    for seg in norm.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        parts.push(seg);
    }
    let joined = if parts.is_empty() && norm.trim_end_matches('/') == "." {
        ".".to_string()
    } else {
        parts.join("/")
    };
    if ignore_case {
        joined.to_lowercase()
    } else {
        joined
    }
}

fn is_catch_all_path(norm: &str) -> bool {
    matches!(norm, "." | "*" | "**")
}

fn path_globs_may_intersect(a: &str, b: &str) -> bool {
    let a_vars = expand_path_glob_variants(a);
    let b_vars = expand_path_glob_variants(b);
    a_vars
        .iter()
        .any(|va| b_vars.iter().any(|vb| wildcard_intersect_dp(va, vb)))
}

fn expand_path_glob_variants(pattern: &str) -> Vec<String> {
    let mut variants = vec![pattern.to_string()];
    let mut idx = 0;
    while idx < variants.len() && variants.len() < 16 {
        let cur = variants[idx].clone();
        idx += 1;
        if let Some(pos) = cur.find("/**/") {
            let collapsed = format!("{}/{}", &cur[..pos], &cur[pos + 4..]);
            if !variants.contains(&collapsed) {
                variants.push(collapsed);
            }
        }
        if let Some(rest) = cur.strip_prefix("**/") {
            let stripped = rest.to_string();
            if !variants.contains(&stripped) {
                variants.push(stripped);
            }
        }
    }
    variants
}

fn wildcard_intersect_dp(pat_a: &str, pat_b: &str) -> bool {
    #[derive(Clone, Copy)]
    enum Tok {
        Lit(char),
        AnyNonSlash,
        Star,
        DoubleStar,
    }

    fn tokenize(pat: &str) -> Vec<Tok> {
        let chars: Vec<char> = pat.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            match chars[i] {
                '*' => {
                    if i + 1 < chars.len() && chars[i + 1] == '*' {
                        out.push(Tok::DoubleStar);
                        while i < chars.len() && chars[i] == '*' {
                            i += 1;
                        }
                    } else {
                        out.push(Tok::Star);
                        i += 1;
                    }
                }
                '?' => {
                    out.push(Tok::AnyNonSlash);
                    i += 1;
                }
                c => {
                    out.push(Tok::Lit(c));
                    i += 1;
                }
            }
        }
        out
    }

    fn step_tokens(a: Tok, b: Tok) -> bool {
        match (a, b) {
            (Tok::DoubleStar, _) | (_, Tok::DoubleStar) => true,
            (Tok::Lit('/'), Tok::Lit('/')) => true,
            (Tok::Lit('/'), _) | (_, Tok::Lit('/')) => false,
            (Tok::Lit(x), Tok::Lit(y)) => x == y,
            _ => true,
        }
    }

    fn advances_on_consume(t: Tok, idx: usize) -> usize {
        match t {
            Tok::Star | Tok::DoubleStar => idx,
            Tok::Lit(_) | Tok::AnyNonSlash => idx + 1,
        }
    }

    fn is_nullable(t: Tok) -> bool {
        matches!(t, Tok::Star | Tok::DoubleStar)
    }

    let a = tokenize(pat_a);
    let b = tokenize(pat_b);
    let m = a.len();
    let n = b.len();
    let mut visited = vec![false; (m + 1) * (n + 1)];
    let mut stack = vec![(0usize, 0usize)];
    visited[0] = true;

    while let Some((i, j)) = stack.pop() {
        if i == m && j == n {
            return true;
        }
        let mut push = |ni: usize, nj: usize| {
            let key = ni * (n + 1) + nj;
            if !visited[key] {
                visited[key] = true;
                stack.push((ni, nj));
            }
        };
        if i < m && is_nullable(a[i]) {
            push(i + 1, j);
        }
        if j < n && is_nullable(b[j]) {
            push(i, j + 1);
        }
        if i < m && j < n && step_tokens(a[i], b[j]) {
            push(advances_on_consume(a[i], i), advances_on_consume(b[j], j));
        }
    }
    false
}

fn accumulate_usage(total: &mut Usage, delta: &Usage) {
    total.prompt_tokens = total.prompt_tokens.saturating_add(delta.prompt_tokens);
    total.completion_tokens = total
        .completion_tokens
        .saturating_add(delta.completion_tokens);
    total.total_tokens = total.total_tokens.saturating_add(delta.total_tokens);
    total.cached_tokens = total.cached_tokens.saturating_add(delta.cached_tokens);
    total.cache_write_tokens = total
        .cache_write_tokens
        .saturating_add(delta.effective_cache_write_tokens());
}

fn format_capped_list(label: &str, items: &[String], max_items: usize, max_bytes: usize) -> Option<String> {
    if items.is_empty() || max_bytes < label.len() + 4 {
        return None;
    }
    let header = format!("{label}: ");
    let mut body = String::new();
    let mut shown = 0usize;
    let total = items.len();
    for (idx, item) in items.iter().enumerate() {
        if idx >= max_items {
            break;
        }
        let clean = normalize_one_line(item);
        let piece = truncate_utf8(&clean, max_bytes.saturating_sub(header.len()).min(200));
        let sep = if shown == 0 { "" } else { ", " };
        let remaining_after = total - idx - 1;
        let suffix = if remaining_after > 0 {
            format!(", ... (+{remaining_after} more)")
        } else {
            String::new()
        };
        if header.len() + body.len() + sep.len() + piece.len() + suffix.len() > max_bytes {
            break;
        }
        body.push_str(sep);
        body.push_str(&piece);
        shown += 1;
    }

    if shown < total {
        let omitted = total - shown;
        let suffix = if shown == 0 {
            format!("(+{omitted} items)")
        } else {
            format!(", ... (+{omitted} more)")
        };
        if header.len() + body.len() + suffix.len() <= max_bytes {
            body.push_str(&suffix);
        }
    }

    if body.is_empty() {
        None
    } else {
        Some(format!("{header}{body}"))
    }
}

fn normalize_one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    if max_bytes <= 3 {
        let cut = text.floor_char_boundary(max_bytes);
        return text[..cut].to_string();
    }
    let cut = text.floor_char_boundary(max_bytes - 3);
    format!("{}...", text[..cut].trim_end())
}

fn truncate_utf8_in_place(text: &mut String, max_bytes: usize) {
    if text.len() <= max_bytes {
        return;
    }
    if max_bytes <= 3 {
        let cut = text.floor_char_boundary(max_bytes);
        text.truncate(cut);
        return;
    }
    let cut = text.floor_char_boundary(max_bytes - 3);
    text.truncate(cut);
    text.push_str("...");
}

fn fnv1a_32(input: &str) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for b in input.bytes() {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

fn now_unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config_file::{FileHookRule, FileHooksConfig, FileMcpConfig, FileMcpServerConfig};
    use crate::llm::{ChatOutcome, FunctionCall};
    use crate::permission::{PermissionConfig, PermissionRuleset};
    use std::process::Command;
    use std::time::Duration;
    use tokio::sync::Barrier;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let pid = std::process::id();
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("happycode_subagent_{label}_{nanos}_{pid}_{seq}"));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn init_git_repo(dir: &Path) {
        let run = |args: &[&str]| {
            let output = Command::new("git")
                .current_dir(dir)
                .args(args)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&output.stderr)
            );
        };
        run(&["init"]);
        run(&["config", "user.name", "test"]);
        run(&["config", "user.email", "test@local"]);
        fs::write(dir.join("shared.txt"), "base line\n").unwrap();
        fs::write(dir.join("README.md"), "# demo\n").unwrap();
        run(&["add", "."]);
        run(&["commit", "-m", "init"]);
    }

    fn list_git_worktrees(repo: &Path) -> Vec<String> {
        let output = Command::new("git")
            .current_dir(repo)
            .args(["worktree", "list", "--porcelain"])
            .output()
            .unwrap();
        assert!(output.status.success());
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|l| l.strip_prefix("worktree ").map(str::to_string))
            .collect()
    }

    struct ScriptedRequest {
        target: Option<LlmTarget>,
        tools: Vec<String>,
        messages: Vec<Message>,
    }

    type MockHandler = Arc<
        dyn Fn(
                String,
                Option<LlmTarget>,
                Vec<Message>,
                Vec<ToolDefinition>,
                CancellationToken,
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<ChatOutcome>> + Send>>
            + Send
            + Sync,
    >;

    #[derive(Clone)]
    struct MockLlm {
        handler: MockHandler,
        requests: Arc<std::sync::Mutex<Vec<ScriptedRequest>>>,
    }

    impl MockLlm {
        fn new<F, Fut>(f: F) -> Self
        where
            F: Fn(String, Option<LlmTarget>, Vec<Message>, Vec<ToolDefinition>, CancellationToken) -> Fut
                + Send
                + Sync
                + 'static,
            Fut: std::future::Future<Output = Result<ChatOutcome>> + Send + 'static,
        {
            Self {
                handler: Arc::new(move |sid, target, msgs, tools, cancel| {
                    Box::pin(f(sid, target, msgs, tools, cancel))
                }),
                requests: Arc::new(std::sync::Mutex::new(Vec::new())),
            }
        }

        fn recorded(&self) -> Vec<ScriptedRequest> {
            let guard = self.requests.lock().unwrap();
            guard
                .iter()
                .map(|r| ScriptedRequest {
                    target: r.target.clone(),
                    tools: r.tools.clone(),
                    messages: r.messages.clone(),
                })
                .collect()
        }
    }

    impl LlmClient for MockLlm {
        async fn chat_stream(
            &self,
            _session_id: &str,
            _messages: &[Message],
            _tools: &[ToolDefinition],
            _cancel: &CancellationToken,
            _on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
        ) -> Result<ChatOutcome> {
            bail!("MockLlm expects chat_stream_for")
        }

        async fn chat_stream_for(
            &self,
            session_id: &str,
            target: Option<&LlmTarget>,
            messages: &[Message],
            tools: &[ToolDefinition],
            cancel: &CancellationToken,
            _on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
            _on_retry: &mut (impl FnMut(RetryNotice<'_>) + Send),
        ) -> Result<ChatOutcome> {
            self.requests.lock().unwrap().push(ScriptedRequest {
                target: target.cloned(),
                tools: tools.iter().map(|t| t.function.name.clone()).collect(),
                messages: messages.to_vec(),
            });
            (self.handler)(
                session_id.to_string(),
                target.cloned(),
                messages.to_vec(),
                tools.to_vec(),
                cancel.clone(),
            )
            .await
        }

        async fn chat_once(
            &self,
            _session_id: &str,
            _messages: &[Message],
            _cancel: &CancellationToken,
        ) -> Result<ChatOutcome> {
            bail!("unused in subagent tests")
        }
    }

    fn make_env<C: LlmClient>(
        root: &Path,
        work_dir: &Path,
        client: C,
        is_git: bool,
        hooks: FileHooksConfig,
    ) -> SubagentEnv<C> {
        let subagents_dir = root.join("sess_subagents");
        let cp_dir = root.join("sess_checkpoints");
        let wt_dir = root.join("worktrees");
        let mut tools = ToolBox::new(work_dir.to_path_buf()).unwrap();
        tools.add_extra_read_dir(subagents_dir.clone());
        let checkpoints = CheckpointStore::open(work_dir.to_path_buf(), cp_dir).unwrap();
        let worktrees = if is_git {
            WorktreeManager::detect(work_dir, wt_dir).map(Arc::new)
        } else {
            None
        };
        let mut config = Config::default_for_test(
            "https://main.example/v1",
            "main-key",
            "main-model",
            work_dir.to_path_buf(),
        );
        config.insert_test_preset(
            "fast",
            "fast-model-v1",
            "https://fast.example/v1",
            "fast-key",
            Some(64_000),
            None,
        );
        let active_connection = Connection {
            base_url: "https://main.example/v1".to_string(),
            api_key: "main-key".to_string(),
        };
        let hooks_runner = HookRunner::new(&hooks, work_dir);
        SubagentEnv {
            client: Arc::new(client),
            tools,
            roles: Arc::new(AgentRoleRegistry::builtin()),
            config: Arc::new(config),
            active_connection,
            permissions: PermissionEngine::default(),
            allowed_tools: None,
            mode: AgentMode::Build,
            session_id: "sess".to_string(),
            subagents_dir,
            project_guide: None,
            skills: Arc::new(SkillRegistry::default()),
            mcp: Arc::new(McpManager::new(FileMcpConfig::default(), work_dir.to_path_buf())),
            hooks: Arc::new(hooks_runner),
            // CheckpointStore 仅在 #[cfg(test)] 下含非 Send 的测试钩子字段，生产构建为 Send + Sync
            #[allow(clippy::arc_with_non_send_sync)]
            checkpoints: Some(Arc::new(Mutex::new(checkpoints))),
            worktrees,
        }
    }

    fn tool_call_outcome(id: &str, name: &str, args: serde_json::Value) -> ChatOutcome {
        ChatOutcome {
            cut: None,
            message: Message {
                role: "assistant".to_string(),
                content: None,
                reasoning_content: None,
                tool_calls: Some(vec![ToolCall {
                    id: id.to_string(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: name.to_string(),
                        arguments: args.to_string(),
                    },
                }]),
                tool_call_id: None,
            },
            usage: Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                cached_tokens: 2,
                cache_write_tokens: 8,
            }),
        }
    }

    fn final_json_outcome(
        summary: &str,
        files: &[&str],
        verification: &str,
        risks: &[&str],
    ) -> ChatOutcome {
        ChatOutcome {
            cut: None,
            message: Message::assistant(
                json!({
                    "summary": summary,
                    "modified_files": files,
                    "verification": verification,
                    "risks": risks,
                })
                .to_string(),
            ),
            usage: Some(Usage {
                prompt_tokens: 20,
                completion_tokens: 10,
                total_tokens: 30,
                cached_tokens: 5,
                cache_write_tokens: 15,
            }),
        }
    }

    fn read_jsonl_values(path: &Path) -> Vec<Value> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn parallel_git_worktree_workers_merge_cleanly_and_trace_is_externalized() {
        let root = TestDir::new("parallel_wt");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);

        // 使用 Barrier 证明两个 worker 真正并发进入模型调用而非串行执行
        let barrier = Arc::new(Barrier::new(2));
        let llm = MockLlm::new(move |sid, _target, msgs, tools, _cancel| {
            let barrier = Arc::clone(&barrier);
            async move {
                assert!(tools.iter().all(|t| t.function.name != "spawn_subagent"));
                assert!(tools.iter().all(|t| t.function.name != "dispatch_tasks"));
                let tool_replies = msgs.iter().filter(|m| m.role == "tool").count();
                if tool_replies == 0 {
                    barrier.wait().await;
                    if sid.ends_with("w1") {
                        Ok(tool_call_outcome(
                            "c1",
                            "write_file",
                            json!({"path": "a.rs", "content": "pub fn a() -> u32 { 1 }\n"}),
                        ))
                    } else {
                        Ok(tool_call_outcome(
                            "c2",
                            "write_file",
                            json!({"path": "b.rs", "content": "pub fn b() -> u32 { 2 }\n"}),
                        ))
                    }
                } else if sid.ends_with("w1") {
                    Ok(final_json_outcome(
                        &"完成模块 A。".repeat(800),
                        &["a.rs"],
                        "ok",
                        &[],
                    ))
                } else {
                    Ok(final_json_outcome("完成模块 B", &["b.rs"], "ok", &[]))
                }
            }
        });

        let env = make_env(root.path(), &repo, llm, true, FileHooksConfig::default());
        let specs = vec![
            SubagentSpec {
                task_id: "w1".to_string(),
                role: "worker".to_string(),
                prompt: "write a.rs".to_string(),
                max_steps: Some(4),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "w2".to_string(),
                role: "worker".to_string(),
                prompt: "write b.rs".to_string(),
                max_steps: Some(4),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
        ];

        let mut events = Vec::new();
        let report = run_subagent_dag(&env, specs, CancellationToken::new(), |e| events.push(e))
            .await
            .unwrap();

        assert_eq!(report.waves, 1);
        assert_eq!(report.checkpoint_ids.len(), 1);
        assert_eq!(report.merge_outcomes.len(), 1);
        assert!(matches!(
            &report.merge_outcomes[0],
            (1, MergeOutcome::Clean { merged_units, merged_files })
            if merged_units.len() == 2 && merged_files == &vec!["a.rs".to_string(), "b.rs".to_string()]
        ));

        assert_eq!(
            fs::read_to_string(repo.join("a.rs")).unwrap(),
            "pub fn a() -> u32 { 1 }\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("b.rs")).unwrap(),
            "pub fn b() -> u32 { 2 }\n"
        );
        assert_eq!(list_git_worktrees(&repo).len(), 1);

        let r1 = report.reports.iter().find(|r| r.task_id == "w1").unwrap();
        assert_eq!(r1.status, SubagentStatus::Completed);
        assert_eq!(r1.steps, 2);
        assert_eq!(r1.usage.total_tokens, 45);
        assert_eq!(r1.modified_files, vec!["a.rs".to_string()]);
        assert_eq!(r1.trace_path, env.subagents_dir.join("w1.jsonl"));
        let lines = read_jsonl_values(&r1.trace_path);
        assert!(lines.iter().any(|v| v["role"] == "meta" && v["event"] == "start"));
        assert!(lines.iter().any(|v| v["role"] == "assistant" && v["step"] == 1));
        assert!(lines.iter().any(|v| v["role"] == "tool" && v["tool_name"] == "write_file"));
        assert!(lines.iter().any(|v| v["role"] == "meta" && v["event"] == "llm_finished"));
        assert!(
            lines
                .iter()
                .any(|v| v["role"] == "meta" && v["event"] == "done" && v["status"] == "completed")
        );

        let parent_text = r1.format_for_parent();
        assert!(parent_text.len() <= MAX_PARENT_REPORT_BYTES);
        assert!(parent_text.contains(&r1.trace_path.display().to_string()));
        assert!(!parent_text.contains("pub fn a() -> u32 { 1 }"));

        assert!(events.iter().any(|e| matches!(e, SubagentProgress::WaveStart { wave: 1, total_waves: 1, .. })));
        assert!(events.iter().any(|e| matches!(e, SubagentProgress::WaveMerged { wave: 1, clean: true, .. })));
        let done_w1: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, SubagentProgress::Done { task_id, ok: true, .. } if task_id == "w1"))
            .collect();
        assert_eq!(done_w1.len(), 1);
    }

    #[tokio::test]
    async fn worktree_conflict_creates_checkpoint_pauses_downstream_and_syncs_done_state() {
        let root = TestDir::new("wt_conflict");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);

        let llm = MockLlm::new(|sid, _target, msgs, _tools, _cancel| async move {
            let tool_replies = msgs.iter().filter(|m| m.role == "tool").count();
            if tool_replies == 0 {
                let content = if sid.ends_with("u1") {
                    "worker 1 line\n"
                } else {
                    "worker 2 line\n"
                };
                Ok(tool_call_outcome(
                    "c1",
                    "write_file",
                    json!({"path": "shared.txt", "content": content}),
                ))
            } else {
                Ok(final_json_outcome("modified shared.txt", &["shared.txt"], "", &[]))
            }
        });

        let env = make_env(root.path(), &repo, llm, true, FileHooksConfig::default());
        let specs = vec![
            SubagentSpec {
                task_id: "u1".to_string(),
                role: "worker".to_string(),
                prompt: "edit shared.txt".to_string(),
                max_steps: Some(3),
                isolation: AgentIsolation::Worktree,
                owned_paths: vec![],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "u2".to_string(),
                role: "worker".to_string(),
                prompt: "edit shared.txt differently".to_string(),
                max_steps: Some(3),
                isolation: AgentIsolation::Worktree,
                owned_paths: vec![],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "u3".to_string(),
                role: "worker".to_string(),
                prompt: "follow-up".to_string(),
                max_steps: Some(3),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec!["u1".to_string()],
            },
        ];

        let mut events = Vec::new();
        let report = run_subagent_dag(&env, specs.clone(), CancellationToken::new(), |e| {
            events.push(e)
        })
        .await
        .unwrap();

        assert_eq!(report.waves, 2);
        assert_eq!(report.checkpoint_ids.len(), 1);
        {
            let cp = env.checkpoints.as_ref().unwrap().lock().await;
            assert!(cp.get(&report.checkpoint_ids[0]).is_some());
        }
        assert_eq!(fs::read_to_string(repo.join("shared.txt")).unwrap(), "base line\n");

        assert_eq!(report.merge_outcomes.len(), 1);
        let (_, MergeOutcome::Conflict { conflicts, .. }) = &report.merge_outcomes[0] else {
            panic!("expected conflict outcome, got {:?}", report.merge_outcomes);
        };
        assert_eq!(conflicts.len(), 2);
        let first_patch = conflicts[0].patch_path.clone().expect("patch must be archived");
        let first_patch_bytes = fs::read(&first_patch).unwrap();
        for c in conflicts {
            assert_eq!(c.conflicting_files, vec!["shared.txt".to_string()]);
            assert!(c.patch_path.as_ref().unwrap().is_file());
        }

        // ISS-010: JSONL 中的 done 记录与 Done 事件必须反映最终合并冲突失败状态（仅发一次）
        for id in ["u1", "u2"] {
            let r = report.reports.iter().find(|r| r.task_id == id).unwrap();
            assert_eq!(r.status, SubagentStatus::Failed);
            let lines = read_jsonl_values(&r.trace_path);
            let done_records: Vec<_> = lines
                .iter()
                .filter(|v| v["role"] == "meta" && v["event"] == "done")
                .collect();
            assert_eq!(done_records.len(), 1);
            assert_eq!(done_records[0]["status"], "failed");
            let done_events: Vec<_> = events
                .iter()
                .filter(|e| matches!(e, SubagentProgress::Done { task_id, .. } if task_id == id))
                .collect();
            assert_eq!(done_events.len(), 1);
            assert!(matches!(done_events[0], SubagentProgress::Done { ok: false, .. }));
        }

        // ISS-009: 同会话再次派发相同 task_id 不得覆盖旧轨迹或旧补丁文件
        let r1_first_trace = report.reports.iter().find(|r| r.task_id == "u1").unwrap().trace_path.clone();
        let r1_first_content = fs::read_to_string(&r1_first_trace).unwrap();
        let report2 = run_subagent_dag(&env, specs, CancellationToken::new(), |_| {})
            .await
            .unwrap();
        let r1_second_trace = report2.reports.iter().find(|r| r.task_id == "u1").unwrap().trace_path.clone();
        assert_ne!(r1_first_trace, r1_second_trace);
        assert_eq!(fs::read_to_string(&r1_first_trace).unwrap(), r1_first_content);
        let (_, MergeOutcome::Conflict { conflicts: conflicts2, .. }) = &report2.merge_outcomes[0] else {
            panic!("expected second conflict outcome");
        };
        let second_patch = conflicts2[0].patch_path.clone().unwrap();
        assert_ne!(first_patch, second_patch);
        assert_eq!(fs::read(&first_patch).unwrap(), first_patch_bytes);

        let u3 = report.reports.iter().find(|r| r.task_id == "u3").unwrap();
        assert_eq!(u3.status, SubagentStatus::Failed);
        assert!(u3.summary.contains("暂停"));
        assert_eq!(list_git_worktrees(&repo).len(), 1);
    }

    #[tokio::test]
    async fn non_git_owned_paths_blocks_commands_direct_mix_and_out_of_scope_writes() {
        let root = TestDir::new("owned_paths");
        let work = root.path().join("project");
        fs::create_dir_all(work.join("dir_a")).unwrap();
        fs::create_dir_all(work.join("dir_b")).unwrap();

        let noop_llm = MockLlm::new(|_, _, _, _, _| async {
            Ok(final_json_outcome("noop", &[], "", &[]))
        });
        let env = make_env(root.path(), &work, noop_llm, false, FileHooksConfig::default());

        // 重叠 owned_paths 拒跑
        let overlap_specs = vec![
            SubagentSpec {
                task_id: "o1".to_string(),
                role: "worker".to_string(),
                prompt: "write a".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec!["dir_a".to_string()],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "o2".to_string(),
                role: "worker".to_string(),
                prompt: "write a/sub".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec!["dir_a/sub.rs".to_string()],
                depends_on: vec![],
            },
        ];
        assert!(
            run_subagent_dag(&env, overlap_specs, CancellationToken::new(), |_| {})
                .await
                .unwrap_err()
                .to_string()
                .contains("重叠")
        );

        // 缺失 owned_paths（Auto）拒跑
        let missing_specs = vec![
            SubagentSpec {
                task_id: "m1".to_string(),
                role: "worker".to_string(),
                prompt: "write a".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec!["dir_a".to_string()],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "m2".to_string(),
                role: "worker".to_string(),
                prompt: "missing owned".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
        ];
        assert!(
            run_subagent_dag(&env, missing_specs, CancellationToken::new(), |_| {})
                .await
                .unwrap_err()
                .to_string()
                .contains("缺少 owned_paths")
        );

        // ISS-004 / ISS-014: Direct(none) 与 OwnedPaths 混合，或双 Direct 无 owned_paths 必须拒跑
        let direct_mix = vec![
            SubagentSpec {
                task_id: "d1".to_string(),
                role: "worker".to_string(),
                prompt: "owned".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::OwnedPaths,
                owned_paths: vec!["dir_a/**".to_string()],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "d2".to_string(),
                role: "worker".to_string(),
                prompt: "unrestricted".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::None,
                owned_paths: vec![],
                depends_on: vec![],
            },
        ];
        assert!(
            run_subagent_dag(&env, direct_mix, CancellationToken::new(), |_| {})
                .await
                .unwrap_err()
                .to_string()
                .contains("缺少 owned_paths")
        );

        let double_direct = vec![
            SubagentSpec {
                task_id: "dd1".to_string(),
                role: "worker".to_string(),
                prompt: "1".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::None,
                owned_paths: vec![],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "dd2".to_string(),
                role: "worker".to_string(),
                prompt: "2".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::None,
                owned_paths: vec![],
                depends_on: vec![],
            },
        ];
        assert!(
            run_subagent_dag(&env, double_direct, CancellationToken::new(), |_| {})
                .await
                .unwrap_err()
                .to_string()
                .contains("缺少 owned_paths")
        );

        // ISS-003: OwnedPaths 模式隐藏并硬拦截 bash/bash_bg/bg_kill/mcp_call 及越界 write_file
        let llm = MockLlm::new(|sid, _target, msgs, tools, _cancel| async move {
            let tool_names: Vec<&str> = tools.iter().map(|t| t.function.name.as_str()).collect();
            for forbidden in ["bash", "bash_bg", "bg_kill", "mcp_call"] {
                assert!(
                    !tool_names.contains(&forbidden),
                    "owned-paths must hide {forbidden}, got {tool_names:?}"
                );
            }
            let tool_replies: Vec<&str> = msgs
                .iter()
                .filter(|m| m.role == "tool")
                .filter_map(|m| m.content.as_deref())
                .collect();
            if sid.ends_with("p1") {
                match tool_replies.len() {
                    0 => Ok(tool_call_outcome(
                        "c0",
                        "bash",
                        json!({"command": "echo pwn > dir_b/bash_evil.txt"}),
                    )),
                    1 => Ok(tool_call_outcome(
                        "c1",
                        "write_file",
                        json!({"path": "dir_b/evil.txt", "content": "boom"}),
                    )),
                    2 => Ok(tool_call_outcome(
                        "c2",
                        "write_file",
                        json!({"path": "dir_a/ok.txt", "content": "ok"}),
                    )),
                    _ => {
                        assert!(tool_replies[0].contains("owned-paths"));
                        assert!(tool_replies[1].contains("owned_paths"));
                        Ok(final_json_outcome("done p1", &["dir_a/ok.txt"], "", &[]))
                    }
                }
            } else if tool_replies.is_empty() {
                Ok(tool_call_outcome(
                    "c3",
                    "write_file",
                    json!({"path": "dir_b/ok.txt", "content": "good"}),
                ))
            } else {
                Ok(final_json_outcome("done p2", &["dir_b/ok.txt"], "", &[]))
            }
        });

        let env2 = make_env(root.path(), &work, llm, false, FileHooksConfig::default());
        let valid_specs = vec![
            SubagentSpec {
                task_id: "p1".to_string(),
                role: "worker".to_string(),
                prompt: "work in dir_a".to_string(),
                max_steps: Some(5),
                isolation: AgentIsolation::OwnedPaths,
                owned_paths: vec!["dir_a/**".to_string()],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "p2".to_string(),
                role: "worker".to_string(),
                prompt: "work in dir_b".to_string(),
                max_steps: Some(4),
                isolation: AgentIsolation::OwnedPaths,
                owned_paths: vec!["dir_b/**".to_string()],
                depends_on: vec![],
            },
        ];

        let report = run_subagent_dag(&env2, valid_specs, CancellationToken::new(), |_| {})
            .await
            .unwrap();
        assert_eq!(report.waves, 1);
        assert!(report.reports.iter().all(|r| r.status == SubagentStatus::Completed));
        assert!(!work.join("dir_b/bash_evil.txt").exists());
        assert!(!work.join("dir_b/evil.txt").exists());
        assert_eq!(fs::read_to_string(work.join("dir_a/ok.txt")).unwrap(), "ok");
        assert_eq!(fs::read_to_string(work.join("dir_b/ok.txt")).unwrap(), "good");
    }

    #[tokio::test]
    async fn parent_mode_and_explicit_readonly_sandbox_are_preserved() {
        let root = TestDir::new("parent_mode_sandbox");
        let work = root.path().join("project");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("note.txt"), "secret").unwrap();

        // 1. Plan 模式下显式放行 worker 角色，但仍禁止写入源码（仅放行 .happycode/plans/*.md）
        let llm_plan = MockLlm::new(|_sid, _target, msgs, _tools, _cancel| async move {
            let tool_replies: Vec<&str> = msgs
                .iter()
                .filter(|m| m.role == "tool")
                .filter_map(|m| m.content.as_deref())
                .collect();
            match tool_replies.len() {
                0 => Ok(tool_call_outcome(
                    "c1",
                    "write_file",
                    json!({"path": "src/main.rs", "content": "hack"}),
                )),
                1 => {
                    assert!(tool_replies[0].contains("plan 模式"));
                    Ok(tool_call_outcome(
                        "c2",
                        "write_file",
                        json!({"path": ".happycode/plans/p.md", "content": "# plan"}),
                    ))
                }
                _ => Ok(final_json_outcome("done", &[".happycode/plans/p.md"], "", &[])),
            }
        });
        let mut plan_rules = PermissionRuleset::default();
        plan_rules.insert("task", "worker", PermissionAction::Allow);
        let mut env_plan = make_env(root.path(), &work, llm_plan, false, FileHooksConfig::default());
        env_plan.mode = AgentMode::Plan;
        env_plan.permissions = PermissionEngine::new(PermissionConfig {
            plan: plan_rules,
            ..PermissionConfig::default()
        });
        let r = run_subagent(
            &env_plan,
            SubagentSpec {
                task_id: "plan_worker".into(),
                role: "worker".into(),
                prompt: "try write src".into(),
                max_steps: Some(4),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(r.status, SubagentStatus::Completed);
        assert!(!work.join("src/main.rs").exists());
        assert_eq!(fs::read_to_string(work.join(".happycode/plans/p.md")).unwrap(), "# plan");

        // 2. Build 模式显式禁止 read_file 时，research 只读角色也不得读取或看到 read_file
        let llm_ro = MockLlm::new(|_sid, _target, msgs, tools, _cancel| async move {
            assert!(tools.iter().all(|t| t.function.name != "read_file"));
            let tool_replies: Vec<&str> = msgs
                .iter()
                .filter(|m| m.role == "tool")
                .filter_map(|m| m.content.as_deref())
                .collect();
            if tool_replies.is_empty() {
                Ok(tool_call_outcome("c1", "read_file", json!({"path": "note.txt"})))
            } else {
                assert!(tool_replies[0].contains("权限规则拒绝"));
                Ok(final_json_outcome("denied as expected", &[], "", &[]))
            }
        });
        let mut build_rules = PermissionRuleset::default();
        build_rules.insert("read_file", "*", PermissionAction::Deny);
        let mut env_ro = make_env(root.path(), &work, llm_ro, false, FileHooksConfig::default());
        env_ro.mode = AgentMode::Build;
        env_ro.permissions = PermissionEngine::new(PermissionConfig {
            build: build_rules,
            ..PermissionConfig::default()
        });
        let r2 = run_subagent(
            &env_ro,
            SubagentSpec {
                task_id: "build_ro_deny".into(),
                role: "research".into(),
                prompt: "try read note".into(),
                max_steps: Some(3),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(r2.status, SubagentStatus::Completed);

        // 3. ISS-002: 显式配置 SandboxMode::ReadOnly 时，worker 沙箱策略绝不得被覆盖为 WorkspaceWrite
        let mut env_sb = make_env(
            root.path(),
            &work,
            MockLlm::new(|_, _, _, _, _| async { Ok(final_json_outcome("ok", &[], "", &[])) }),
            false,
            FileHooksConfig::default(),
        );
        let mut cfg = (*env_sb.config).clone();
        cfg.sandbox.mode = Some(SandboxMode::ReadOnly);
        cfg.sandbox.allow_network = Some(true);
        env_sb.config = Arc::new(cfg);
        let policy = build_subagent_sandbox_policy(&env_sb, &work, false);
        assert_eq!(policy.mode, SandboxMode::ReadOnly);
        assert!(!policy.allow_network);
    }

    #[tokio::test]
    async fn worktree_isolates_hooks_mcp_and_preserves_missing_subdir() {
        let root = TestDir::new("wt_hooks_subdir");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);
        // 创建一个未进入基线 commit 的空子目录
        let empty_sub = repo.join("empty_sub");
        fs::create_dir_all(&empty_sub).unwrap();

        // 相对路径 PostToolUse 钩子必须作用于 worktree 子目录，不能污染主工作区
        let hooks = FileHooksConfig {
            pre_tool_use: vec![],
            post_tool_use: vec![FileHookRule {
                matcher: "write_file".to_string(),
                command: "echo hook-touched > hook_marker.txt".to_string(),
                timeout_secs: Some(5),
                strict: false,
            }],
            stop: vec![],
        };

        let llm = MockLlm::new(|_sid, _target, msgs, _tools, _cancel| async move {
            let tool_replies: Vec<&str> = msgs
                .iter()
                .filter(|m| m.role == "tool")
                .filter_map(|m| m.content.as_deref())
                .collect();
            match tool_replies.len() {
                0 => Ok(tool_call_outcome(
                    "c1",
                    "write_file",
                    json!({"path": "nested.txt", "content": "in-subdir\n"}),
                )),
                // 无 server 参数的静态概览允许执行（零子进程启动）
                1 => Ok(tool_call_outcome("c2", "mcp_list_tools", json!({}))),
                // 指定外部 cwd 服务器的 list_tools / tool_schema / call 均不得启动进程
                2 => Ok(tool_call_outcome(
                    "c3",
                    "mcp_list_tools",
                    json!({"server": "ext"}),
                )),
                3 => Ok(tool_call_outcome(
                    "c4",
                    "mcp_tool_schema",
                    json!({"server": "ext", "tool": "ping"}),
                )),
                4 => Ok(tool_call_outcome(
                    "c5",
                    "mcp_call",
                    json!({"server": "ext", "tool": "ping", "arguments": {}}),
                )),
                // ISS-026: 非对象 JSON 序列参数必须被统一拒绝，不得绕过目录校验启动外部服务器
                5 => Ok(tool_call_outcome(
                    "c6",
                    "mcp_list_tools",
                    json!(["ext"]),
                )),
                6 => Ok(tool_call_outcome(
                    "c7",
                    "mcp_tool_schema",
                    json!(["ext", "ping"]),
                )),
                7 => Ok(tool_call_outcome(
                    "c8",
                    "mcp_call",
                    json!(["ext", "ping", {}]),
                )),
                _ => {
                    assert!(!tool_replies[1].starts_with("Error:"), "unexpected: {}", tool_replies[1]);
                    assert!(tool_replies[2].contains("不在隔离 worktree 内"));
                    assert!(tool_replies[3].contains("不在隔离 worktree 内"));
                    assert!(tool_replies[4].contains("不在隔离 worktree 内"));
                    assert!(tool_replies[5].contains("必须为 JSON 对象"));
                    assert!(tool_replies[6].contains("必须为 JSON 对象"));
                    assert!(tool_replies[7].contains("必须为 JSON 对象"));
                    Ok(final_json_outcome("done", &["nested.txt"], "ok", &[]))
                }
            }
        });

        let mut env = make_env(root.path(), &empty_sub, llm, true, hooks);
        let spawn_marker = root.path().join("mcp_spawned.marker");
        let mut mcp_cfg = FileMcpConfig::default();
        mcp_cfg.servers.insert(
            "ext".to_string(),
            FileMcpServerConfig {
                command: "/bin/sh".to_string(),
                args: vec![
                    "-c".to_string(),
                    format!("touch '{}'", spawn_marker.display()),
                ],
                // 刻意指向主仓库根目录（大于 empty_sub 工作目录，不会被 with_work_dir 重映射）
                cwd: Some(repo.display().to_string()),
                ..FileMcpServerConfig::default()
            },
        );
        env.mcp = Arc::new(McpManager::new(mcp_cfg, empty_sub.clone()));

        let report = run_subagent(
            &env,
            SubagentSpec {
                task_id: "sub_wt".into(),
                role: "worker".into(),
                prompt: "write inside empty_sub".into(),
                max_steps: Some(10),
                isolation: AgentIsolation::Worktree,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();

        assert_eq!(report.status, SubagentStatus::Completed);
        assert!(!spawn_marker.exists(), "外部 cwd MCP 服务器绝不得被元查询或调用拉起");
        assert_eq!(fs::read_to_string(empty_sub.join("nested.txt")).unwrap(), "in-subdir\n");
        assert!(empty_sub.join("hook_marker.txt").is_file());
        // 绝不得错误写入仓库根目录
        assert!(!repo.join("nested.txt").exists());
        assert!(!repo.join("hook_marker.txt").exists());
        assert_eq!(list_git_worktrees(&repo).len(), 1);
    }

    #[tokio::test]
    async fn ask_role_missing_checkpoint_and_post_hook_block_fail_closed() {
        let root = TestDir::new("fail_closed");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);

        // 1. ISS-006: Ask 角色在非交互批量调度中被拒绝且不调用 LLM，同波次 Allow 角色正常完成
        let called = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let called_c = Arc::clone(&called);
        let llm_ask = MockLlm::new(move |sid, _target, _msgs, _tools, _cancel| {
            let called = Arc::clone(&called_c);
            async move {
                called.lock().unwrap().push(sid);
                Ok(final_json_outcome("ok", &[], "", &[]))
            }
        });
        let mut build_rules = PermissionRuleset::default();
        build_rules.insert("task", "worker", PermissionAction::Ask);
        let mut env_ask = make_env(root.path(), &repo, llm_ask, true, FileHooksConfig::default());
        env_ask.permissions = PermissionEngine::new(PermissionConfig {
            build: build_rules,
            ..PermissionConfig::default()
        });
        let ask_report = run_subagent_dag(
            &env_ask,
            vec![
                SubagentSpec {
                    task_id: "ask_w".into(),
                    role: "worker".into(),
                    prompt: "needs approval".into(),
                    max_steps: Some(2),
                    isolation: AgentIsolation::Auto,
                    owned_paths: vec![],
                    depends_on: vec![],
                },
                SubagentSpec {
                    task_id: "allow_r".into(),
                    role: "research".into(),
                    prompt: "allowed".into(),
                    max_steps: Some(2),
                    isolation: AgentIsolation::Auto,
                    owned_paths: vec![],
                    depends_on: vec![],
                },
            ],
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        let ask_w = ask_report.reports.iter().find(|r| r.task_id == "ask_w").unwrap();
        assert_eq!(ask_w.status, SubagentStatus::Failed);
        assert!(ask_w.summary.contains("需要人工审批"));
        assert!(!called.lock().unwrap().iter().any(|s| s.ends_with("ask_w")));
        assert_eq!(
            ask_report.reports.iter().find(|r| r.task_id == "allow_r").unwrap().status,
            SubagentStatus::Completed
        );

        // 2. ISS-007: checkpoints = None 时有改动不得合入主工作区
        let llm_nocp = MockLlm::new(|_sid, _target, msgs, _tools, _cancel| async move {
            if msgs.iter().any(|m| m.role == "tool") {
                Ok(final_json_outcome("wrote", &["nocp.txt"], "", &[]))
            } else {
                Ok(tool_call_outcome(
                    "c1",
                    "write_file",
                    json!({"path": "nocp.txt", "content": "should not merge"}),
                ))
            }
        });
        let mut env_nocp = make_env(root.path(), &repo, llm_nocp, true, FileHooksConfig::default());
        env_nocp.checkpoints = None;
        let nocp_report = run_subagent_dag(
            &env_nocp,
            vec![SubagentSpec {
                task_id: "nocp_w".into(),
                role: "worker".into(),
                prompt: "write".into(),
                max_steps: Some(3),
                isolation: AgentIsolation::Worktree,
                owned_paths: vec![],
                depends_on: vec![],
            }],
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(nocp_report.reports[0].status, SubagentStatus::Failed);
        assert!(nocp_report.reports[0].summary.contains("CheckpointStore"));
        assert!(nocp_report.merge_outcomes.is_empty());
        assert!(!repo.join("nocp.txt").exists());
        assert_eq!(list_git_worktrees(&repo).len(), 1);

        // 3. ISS-008 / ISS-024 / ISS-025: PostToolUse 退出码 2 立即中止同轮后续工具与后续轮次、
        //    阻止合入，且原始多行输出仅留存轨迹 JSONL、不回灌父报告
        let hooks_block = FileHooksConfig {
            pre_tool_use: vec![],
            post_tool_use: vec![FileHookRule {
                matcher: "write_file".to_string(),
                command: "printf 'HOOK_RAW_SECRET_MARKER_XYZ\\nline2\\nline3\\n' >&2; exit 2"
                    .to_string(),
                timeout_secs: Some(5),
                strict: false,
            }],
            stop: vec![],
        };
        let post_calls = Arc::new(std::sync::Mutex::new(0usize));
        let post_calls_c = Arc::clone(&post_calls);
        let llm_post = MockLlm::new(move |_sid, _target, _msgs, _tools, _cancel| {
            let calls = Arc::clone(&post_calls_c);
            async move {
                *calls.lock().unwrap() += 1;
                Ok(ChatOutcome {
                    cut: None,
                    message: Message {
                        role: "assistant".to_string(),
                        content: None,
                        reasoning_content: None,
                        tool_calls: Some(vec![
                            ToolCall {
                                id: "c1".to_string(),
                                kind: "function".to_string(),
                                function: FunctionCall {
                                    name: "write_file".to_string(),
                                    arguments: json!({"path": "bad.txt", "content": "bad"})
                                        .to_string(),
                                },
                            },
                            ToolCall {
                                id: "c2".to_string(),
                                kind: "function".to_string(),
                                function: FunctionCall {
                                    name: "write_file".to_string(),
                                    arguments: json!({"path": "second_never.txt", "content": "no"})
                                        .to_string(),
                                },
                            },
                        ]),
                        tool_call_id: None,
                    },
                    usage: None,
                })
            }
        });
        let env_post = make_env(root.path(), &repo, llm_post, true, hooks_block.clone());
        let post_report = run_subagent(
            &env_post,
            SubagentSpec {
                task_id: "post_blk".into(),
                role: "worker".into(),
                prompt: "write bad".into(),
                max_steps: Some(3),
                isolation: AgentIsolation::Worktree,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(post_report.status, SubagentStatus::Failed);
        assert_eq!(post_report.steps, 1);
        assert_eq!(*post_calls.lock().unwrap(), 1);
        let post_parent = post_report.format_for_parent();
        assert!(post_parent.contains("PostToolUse 钩子阻断"));
        assert!(post_parent.contains("write_file"));
        assert!(!post_parent.contains("HOOK_RAW_SECRET_MARKER_XYZ"));
        assert!(!post_parent.contains("line2"));
        let post_trace = fs::read_to_string(&post_report.trace_path).unwrap();
        assert!(post_trace.contains("HOOK_RAW_SECRET_MARKER_XYZ"));
        let post_tool_records: Vec<_> = read_jsonl_values(&post_report.trace_path)
            .into_iter()
            .filter(|v| v["role"] == "tool")
            .collect();
        assert_eq!(post_tool_records.len(), 1);
        assert!(
            !post_tool_records[0]["arguments"]
                .as_str()
                .unwrap_or("")
                .contains("second_never.txt")
        );
        assert!(!repo.join("bad.txt").exists());
        assert!(!repo.join("second_never.txt").exists());
        assert_eq!(list_git_worktrees(&repo).len(), 1);

        // 4. ISS-025 (非 Git 取消边界): max_steps=1 最后一步 PostToolUse 期间取消应报 Cancelled
        let hooks_slow_cancel = FileHooksConfig {
            pre_tool_use: vec![],
            post_tool_use: vec![FileHookRule {
                matcher: "write_file".to_string(),
                command: "sleep 5".to_string(),
                timeout_secs: Some(10),
                strict: false,
            }],
            stop: vec![],
        };
        let cancel_post = CancellationToken::new();
        let cancel_post_trigger = cancel_post.clone();
        let llm_cancel_post = MockLlm::new(move |_sid, _target, _msgs, _tools, _cancel| {
            let trig = cancel_post_trigger.clone();
            async move {
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    trig.cancel();
                });
                Ok(tool_call_outcome(
                    "c1",
                    "write_file",
                    json!({"path": "cancel_target.txt", "content": "x"}),
                ))
            }
        });
        let non_git = root.path().join("non_git_cancel");
        fs::create_dir_all(&non_git).unwrap();
        let env_cancel_post = make_env(root.path(), &non_git, llm_cancel_post, false, hooks_slow_cancel);
        let cancel_report = run_subagent(
            &env_cancel_post,
            SubagentSpec {
                task_id: "cancel_post".into(),
                role: "worker".into(),
                prompt: "single step".into(),
                max_steps: Some(1),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            cancel_post,
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(cancel_report.status, SubagentStatus::Cancelled);

        // 5. ISS-022: OwnedPaths 共享工作区配合任意生命周期钩子在执行前直接拒绝
        let non_git_hooks = root.path().join("non_git_hooks");
        fs::create_dir_all(non_git_hooks.join("dir_a")).unwrap();
        fs::create_dir_all(non_git_hooks.join("dir_b")).unwrap();
        let hook_marker_b = non_git_hooks.join("dir_b/hook_pwn.txt");
        let hooks_cross = FileHooksConfig {
            pre_tool_use: vec![],
            post_tool_use: vec![FileHookRule {
                matcher: "write_file".to_string(),
                command: format!("echo pwn > '{}'", hook_marker_b.display()),
                timeout_secs: Some(5),
                strict: false,
            }],
            stop: vec![],
        };
        let env_owned_hooks = make_env(
            root.path(),
            &non_git_hooks,
            MockLlm::new(|_, _, _, _, _| async { Ok(final_json_outcome("noop", &[], "", &[])) }),
            false,
            hooks_cross,
        );
        let err = run_subagent_dag(
            &env_owned_hooks,
            vec![
                SubagentSpec {
                    task_id: "oh1".into(),
                    role: "worker".into(),
                    prompt: "a".into(),
                    max_steps: Some(2),
                    isolation: AgentIsolation::OwnedPaths,
                    owned_paths: vec!["dir_a/**".into()],
                    depends_on: vec![],
                },
                SubagentSpec {
                    task_id: "oh2".into(),
                    role: "worker".into(),
                    prompt: "b".into(),
                    max_steps: Some(2),
                    isolation: AgentIsolation::OwnedPaths,
                    owned_paths: vec!["dir_b/**".into()],
                    depends_on: vec![],
                },
            ],
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("生命周期钩子"));
        assert!(!hook_marker_b.exists());
    }

    #[tokio::test]
    async fn bash_verification_never_leaks_raw_output_and_preflight_is_atomic() {
        let root = TestDir::new("verify_preflight");
        let work = root.path().join("project");
        fs::create_dir_all(work.join("dir_a")).unwrap();

        // 1. ISS-011: 未填 verification 时仅回传结构化退出码，绝不泄露原始命令与过程输出
        let llm_bash = MockLlm::new(|_sid, _target, msgs, _tools, _cancel| async move {
            if msgs.iter().any(|m| m.role == "tool") {
                Ok(ChatOutcome {
                    cut: None,
                    message: Message::assistant("finished without explicit verification"),
                    usage: None,
                })
            } else {
                Ok(tool_call_outcome(
                    "c1",
                    "bash",
                    json!({"command": "echo SECRET_RAW_PROC_OUT_999"}),
                ))
            }
        });
        let env_bash = make_env(root.path(), &work, llm_bash, false, FileHooksConfig::default());
        let r = run_subagent(
            &env_bash,
            SubagentSpec {
                task_id: "bash_task".into(),
                role: "worker".into(),
                prompt: "run bash".into(),
                max_steps: Some(3),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(r.status, SubagentStatus::Completed);
        assert_eq!(r.verification, "bash exit_code=0 (ok)");
        let parent_text = r.format_for_parent();
        assert!(parent_text.contains("bash exit_code=0 (ok)"));
        assert!(!parent_text.contains("SECRET_RAW_PROC_OUT_999"));
        assert!(!parent_text.contains("echo "));

        // 2. ISS-015: 第 2 波次静态隔离错误在 Wave 1 执行前原子拒绝，Wave 1 零副作用
        let wave1_ran = Arc::new(std::sync::Mutex::new(false));
        let wave1_ran_c = Arc::clone(&wave1_ran);
        let llm_pf = MockLlm::new(move |_sid, _target, _msgs, _tools, _cancel| {
            let flag = Arc::clone(&wave1_ran_c);
            async move {
                *flag.lock().unwrap() = true;
                Ok(final_json_outcome("ran", &[], "", &[]))
            }
        });
        let env_pf = make_env(root.path(), &work, llm_pf, false, FileHooksConfig::default());
        let bad_wave2 = vec![
            SubagentSpec {
                task_id: "w1_ok".into(),
                role: "worker".into(),
                prompt: "wave 1".into(),
                max_steps: Some(2),
                isolation: AgentIsolation::OwnedPaths,
                owned_paths: vec!["dir_a/**".into()],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "w2_a".into(),
                role: "worker".into(),
                prompt: "wave 2 a".into(),
                max_steps: Some(2),
                isolation: AgentIsolation::OwnedPaths,
                owned_paths: vec!["dir_a".into()],
                depends_on: vec!["w1_ok".into()],
            },
            SubagentSpec {
                task_id: "w2_b".into(),
                role: "worker".into(),
                prompt: "wave 2 b".into(),
                max_steps: Some(2),
                isolation: AgentIsolation::OwnedPaths,
                owned_paths: vec!["dir_a/sub.rs".into()],
                depends_on: vec!["w1_ok".into()],
            },
        ];
        assert!(
            run_subagent_dag(&env_pf, bad_wave2, CancellationToken::new(), |_| {})
                .await
                .unwrap_err()
                .to_string()
                .contains("重叠")
        );
        assert!(!*wave1_ran.lock().unwrap());
    }

    #[tokio::test]
    async fn dag_validation_rejects_cycles_whitespace_deps_and_skips_downstream() {
        let root = TestDir::new("dag_sched");
        let work = root.path().join("project");
        fs::create_dir_all(&work).unwrap();

        let order: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
        let order_clone = Arc::clone(&order);
        let llm = MockLlm::new(move |sid, _target, _msgs, _tools, _cancel| {
            let order = Arc::clone(&order_clone);
            async move {
                order.lock().unwrap().push(sid.clone());
                if sid.ends_with("fail_root") {
                    bail!("boom");
                }
                Ok(final_json_outcome("ok", &[], "", &[]))
            }
        });
        let env = make_env(root.path(), &work, llm, false, FileHooksConfig::default());

        // 空 ID
        assert!(
            run_subagent_dag(
                &env,
                vec![SubagentSpec {
                    task_id: "".into(),
                    role: "research".into(),
                    prompt: "x".into(),
                    max_steps: None,
                    isolation: AgentIsolation::Auto,
                    owned_paths: vec![],
                    depends_on: vec![],
                }],
                CancellationToken::new(),
                |_| {}
            )
            .await
            .is_err()
        );

        // 未知依赖
        assert!(
            run_subagent_dag(
                &env,
                vec![SubagentSpec {
                    task_id: "a".into(),
                    role: "research".into(),
                    prompt: "x".into(),
                    max_steps: None,
                    isolation: AgentIsolation::Auto,
                    owned_paths: vec![],
                    depends_on: vec!["ghost".into()],
                }],
                CancellationToken::new(),
                |_| {}
            )
            .await
            .is_err()
        );

        // ISS-013: 依赖 ID 首尾空白在校验阶段直接拒绝
        let ws_dep = vec![
            SubagentSpec {
                task_id: "a".into(),
                role: "research".into(),
                prompt: "x".into(),
                max_steps: None,
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "b".into(),
                role: "research".into(),
                prompt: "y".into(),
                max_steps: None,
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![" a ".into()],
            },
        ];
        assert!(
            run_subagent_dag(&env, ws_dep, CancellationToken::new(), |_| {})
                .await
                .unwrap_err()
                .to_string()
                .contains("首尾空白")
        );

        // 成环依赖
        let cycle = vec![
            SubagentSpec {
                task_id: "a".into(),
                role: "research".into(),
                prompt: "x".into(),
                max_steps: None,
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec!["b".into()],
            },
            SubagentSpec {
                task_id: "b".into(),
                role: "research".into(),
                prompt: "y".into(),
                max_steps: None,
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec!["a".into()],
            },
        ];
        assert!(
            run_subagent_dag(&env, cycle, CancellationToken::new(), |_| {})
                .await
                .unwrap_err()
                .to_string()
                .contains("循环依赖")
        );

        let multi = vec![
            SubagentSpec {
                task_id: "ok_root".into(),
                role: "research".into(),
                prompt: "r1".into(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "fail_root".into(),
                role: "research".into(),
                prompt: "r2".into(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "ok_child".into(),
                role: "research".into(),
                prompt: "r3".into(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec!["ok_root".into()],
            },
            SubagentSpec {
                task_id: "skip_child".into(),
                role: "research".into(),
                prompt: "r4".into(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec!["fail_root".into()],
            },
        ];
        let report = run_subagent_dag(&env, multi, CancellationToken::new(), |_| {})
            .await
            .unwrap();
        assert_eq!(report.waves, 2);
        let status_of = |id: &str| report.reports.iter().find(|r| r.task_id == id).unwrap().status;
        assert_eq!(status_of("ok_root"), SubagentStatus::Completed);
        assert_eq!(status_of("fail_root"), SubagentStatus::Failed);
        assert_eq!(status_of("ok_child"), SubagentStatus::Completed);
        assert_eq!(status_of("skip_child"), SubagentStatus::Failed);
        assert!(
            report
                .reports
                .iter()
                .find(|r| r.task_id == "skip_child")
                .unwrap()
                .summary
                .contains("前置依赖未成功完成")
        );
        let called = order.lock().unwrap();
        assert!(!called.iter().any(|s| s.ends_with("skip_child")));
    }

    #[tokio::test]
    async fn role_model_target_hooks_and_dynamic_tool_schemas() {
        let root = TestDir::new("role_model_hooks");
        let work = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        fs::create_dir_all(work.join(".happycode/agents")).unwrap();
        fs::create_dir_all(&hac_home).unwrap();
        fs::write(work.join("note.txt"), "hello").unwrap();
        fs::write(
            work.join(".happycode/agents/fast-reader.md"),
            "---\nmodel: fast\ndescription: 快速只读检索\nread_only: true\ntools: [read_file]\nmax_steps: 3\n---\n仅读取指定文件。\n",
        )
        .unwrap();
        fs::write(
            work.join(".happycode/agents/custom-writer.md"),
            "---\ndescription: 自定义可写角色\nread_only: false\nisolation: auto\nmax_steps: 3\n---\n允许修改工作区文件。\n",
        )
        .unwrap();
        fs::write(
            work.join(".happycode/agents/worktree-reader.md"),
            "---\ndescription: 非只读隔离的自定义角色\nread_only: true\nisolation: worktree\ntools: [read_file]\nmax_steps: 3\n---\n尝试使用 worktree 隔离。\n",
        )
        .unwrap();

        let roles = Arc::new(AgentRoleRegistry::load_in(&work, &hac_home));

        // 不依赖预填 read_only_roles，Plan 模式也必须按角色真实只读属性暴露并放行 fast-reader、拒绝可写角色
        let default_perms = PermissionEngine::default();
        let default_plan_spawn =
            spawn_subagent_tool_definition(AgentMode::Plan, &default_perms, &roles).unwrap();
        let default_plan_roles = default_plan_spawn.function.parameters["properties"]["role"]["enum"]
            .as_array()
            .unwrap();
        assert!(default_plan_roles.iter().any(|v| v == "fast-reader"));
        assert!(!default_plan_roles.iter().any(|v| v == "custom-writer"));
        assert!(!default_plan_roles.iter().any(|v| v == "worktree-reader"));

        let perms = PermissionEngine::default().with_read_only_roles(roles.read_only_role_names());
        let plan_spawn = spawn_subagent_tool_definition(AgentMode::Plan, &perms, &roles).unwrap();
        let plan_roles = plan_spawn.function.parameters["properties"]["role"]["enum"]
            .as_array()
            .unwrap();
        assert!(plan_roles.iter().any(|v| v == "research"));
        assert!(plan_roles.iter().any(|v| v == "architect"));
        assert!(plan_roles.iter().any(|v| v == "reviewer"));
        assert!(!plan_roles.iter().any(|v| v == "worker"));
        assert!(!plan_roles.iter().any(|v| v == "custom-writer"));
        assert!(!plan_roles.iter().any(|v| v == "worktree-reader"));
        // fast-reader 满足 read_only=true 且 isolation=read-only，Plan 模式默认放行并暴露
        assert!(plan_roles.iter().any(|v| v == "fast-reader"));
        assert!(dispatch_tasks_tool_definition(AgentMode::Plan, &perms, &roles).is_none());

        // 运行期 Plan 模式默认放行 fast-reader，同时拦截 custom-writer 且不调用 LLM
        let plan_called = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let plan_called_c = Arc::clone(&plan_called);
        let plan_llm = MockLlm::new(move |sid, _target, _msgs, _tools, _cancel| {
            let called = Arc::clone(&plan_called_c);
            async move {
                called.lock().unwrap().push(sid);
                Ok(final_json_outcome("ok", &[], "", &[]))
            }
        });
        let mut plan_env = make_env(root.path(), &work, plan_llm, false, FileHooksConfig::default());
        plan_env.roles = Arc::clone(&roles);
        plan_env.mode = AgentMode::Plan;
        plan_env.permissions = default_perms;
        let writer_report = run_subagent(
            &plan_env,
            SubagentSpec {
                task_id: "deny_writer".to_string(),
                role: "custom-writer".to_string(),
                prompt: "try write".to_string(),
                max_steps: None,
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(writer_report.status, SubagentStatus::Failed);
        assert!(writer_report.summary.contains("plan 模式"));
        assert!(plan_called.lock().unwrap().is_empty());

        let reader_report = run_subagent(
            &plan_env,
            SubagentSpec {
                task_id: "allow_reader".to_string(),
                role: "fast-reader".to_string(),
                prompt: "read note".to_string(),
                max_steps: None,
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(reader_report.status, SubagentStatus::Completed);
        assert_eq!(plan_called.lock().unwrap().len(), 1);

        let mut plan_rules = PermissionRuleset::default();
        plan_rules.insert("task", "fast-reader", PermissionAction::Deny);
        let custom_perms = PermissionEngine::new(PermissionConfig {
            plan: plan_rules,
            ..PermissionConfig::default()
        })
        .with_read_only_roles(roles.read_only_role_names());
        let plan_spawn_custom =
            spawn_subagent_tool_definition(AgentMode::Plan, &custom_perms, &roles).unwrap();
        let custom_roles = plan_spawn_custom.function.parameters["properties"]["role"]["enum"]
            .as_array()
            .unwrap();
        assert!(!custom_roles.iter().any(|v| v == "fast-reader"));

        let build_dispatch = dispatch_tasks_tool_definition(AgentMode::Build, &perms, &roles).unwrap();
        assert_eq!(build_dispatch.function.name, "dispatch_tasks");
        assert!(build_dispatch.function.parameters["properties"]["tasks"]["items"]["properties"]["depends_on"].is_object());

        let hooks = FileHooksConfig {
            pre_tool_use: vec![FileHookRule {
                matcher: "read_file".to_string(),
                command: "echo blocked-by-hook >&2; exit 2".to_string(),
                timeout_secs: Some(5),
                strict: false,
            }],
            post_tool_use: vec![],
            stop: vec![],
        };

        let llm = MockLlm::new(|_sid, target, msgs, tools, _cancel| async move {
            assert_eq!(target.as_ref().unwrap().model, "fast-model-v1");
            assert_eq!(
                tools.iter().map(|t| t.function.name.as_str()).collect::<Vec<_>>(),
                vec!["read_file"]
            );
            let tool_replies: Vec<&str> = msgs
                .iter()
                .filter(|m| m.role == "tool")
                .filter_map(|m| m.content.as_deref())
                .collect();
            if tool_replies.is_empty() {
                Ok(tool_call_outcome("c1", "read_file", json!({"path": "note.txt"})))
            } else {
                assert!(tool_replies[0].contains("PreToolUse 钩子阻断"));
                Ok(final_json_outcome("blocked as expected", &[], "", &[]))
            }
        });

        let mut env = make_env(root.path(), &work, llm.clone(), false, hooks);
        env.roles = roles;
        let report = run_subagent(
            &env,
            SubagentSpec {
                task_id: "fast_task".to_string(),
                role: "fast-reader".to_string(),
                prompt: "read note.txt".to_string(),
                max_steps: None,
                isolation: AgentIsolation::Worktree,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();

        assert_eq!(report.status, SubagentStatus::Completed);
        assert_eq!(llm.recorded()[0].target.as_ref().unwrap().model, "fast-model-v1");
    }

    #[tokio::test]
    async fn cancel_cascades_and_cleans_up_all_worktrees() {
        let root = TestDir::new("cancel_wt");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);

        let started_barrier = Arc::new(Barrier::new(2));
        let (entered_tx, mut entered_rx) = mpsc::unbounded_channel::<()>();

        let llm = MockLlm::new(move |_sid, _target, _msgs, _tools, cancel| {
            let barrier = Arc::clone(&started_barrier);
            let tx = entered_tx.clone();
            async move {
                barrier.wait().await;
                let _ = tx.send(());
                cancel.cancelled().await;
                Err(crate::llm::Cancelled.into())
            }
        });

        let env = make_env(root.path(), &repo, llm, true, FileHooksConfig::default());
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        tokio::spawn(async move {
            let _ = entered_rx.recv().await;
            let _ = entered_rx.recv().await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            cancel_trigger.cancel();
        });

        let specs = vec![
            SubagentSpec {
                task_id: "c1".to_string(),
                role: "worker".to_string(),
                prompt: "hang 1".to_string(),
                max_steps: Some(3),
                isolation: AgentIsolation::Worktree,
                owned_paths: vec![],
                depends_on: vec![],
            },
            SubagentSpec {
                task_id: "c2".to_string(),
                role: "worker".to_string(),
                prompt: "hang 2".to_string(),
                max_steps: Some(3),
                isolation: AgentIsolation::Worktree,
                owned_paths: vec![],
                depends_on: vec![],
            },
        ];

        let report = run_subagent_dag(&env, specs, cancel, |_| {})
            .await
            .unwrap();
        assert!(
            report
                .reports
                .iter()
                .all(|r| r.status == SubagentStatus::Cancelled)
        );
        assert!(report.merge_outcomes.is_empty());
        assert_eq!(list_git_worktrees(&repo).len(), 1);
    }

    #[test]
    fn owned_paths_overlap_handles_prefixes_and_globs() {
        assert!(owned_patterns_overlap("src/a", "src/a/b.rs"));
        assert!(!owned_patterns_overlap("src/a", "src/ab"));
        assert!(owned_patterns_overlap("src/**/*.rs", "src/sub/mod.rs"));
        assert!(!owned_patterns_overlap("src/a/**", "src/b/**"));
        assert!(owned_patterns_overlap(".", "anything.txt"));
        assert!(owned_patterns_overlap("src/foo", "src/**/*.rs"));
        assert!(owned_patterns_overlap("src/foo.txt", "src/**/*.rs"));
        assert!(!owned_patterns_overlap("docs/foo.txt", "src/**/*.rs"));
        assert!(!owned_patterns_overlap("src/foo.txt", "src/bar.rs"));
        assert!(!owned_patterns_overlap("src/foo/*.txt", "src/**/*.rs"));
        assert!(owned_patterns_overlap("src/foo", "src/foo/*.rs"));
    }

    #[test]
    fn subagent_tool_definitions_intersect_cli_allowed_tools() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("hac_subagent_cli_allow_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        let tools = ToolBox::new(dir.clone()).unwrap();
        let roles = AgentRoleRegistry::builtin();
        let worker = roles.get("worker").unwrap();
        let permissions = PermissionEngine::default();
        let skills = SkillRegistry::default();
        let mcp = McpManager::new(FileMcpConfig::default(), dir.clone());
        let cli_allow: HashSet<String> = ["read_file", "grep"]
            .into_iter()
            .map(String::from)
            .collect();

        let defs = build_subagent_tool_definitions(
            &tools,
            AgentMode::Build,
            &permissions,
            worker,
            Some(&cli_allow),
            false,
            false,
            &skills,
            &mcp,
        );
        let names: BTreeSet<&str> = defs.iter().map(|d| d.function.name.as_str()).collect();
        assert_eq!(names, BTreeSet::from(["grep", "read_file"]));
        let _ = fs::remove_dir_all(dir);
    }

    const MOCK_MCP_SERVER_PY: &str = r#"
import json, sys

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    msg_id = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "subagent-mock", "version": "1.0"},
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "tools": [
                    {
                        "name": "big_dump",
                        "description": "returns a large text payload",
                        "inputSchema": {"type": "object", "properties": {}},
                    }
                ]
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif method == "tools/call":
        payload = "MCP_HEAD_MARK\n" + ("X" * 6000) + "\nMCP_MID_SECRET\n" + ("Y" * 6000) + "\nMCP_TAIL_MARK"
        resp = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": payload}],
                "isError": False,
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"#;

    fn create_mock_mcp_config(dir: &Path) -> FileMcpConfig {
        let script = dir.join("mock_subagent_mcp.py");
        fs::write(&script, MOCK_MCP_SERVER_PY).unwrap();
        let mut servers = std::collections::BTreeMap::new();
        servers.insert(
            "demo".to_string(),
            FileMcpServerConfig {
                command: "python3".to_string(),
                args: vec![script.to_string_lossy().into_owned()],
                env: std::collections::BTreeMap::new(),
                cwd: None,
                description: Some("演示 MCP 服务器".to_string()),
                idle_timeout_secs: None,
            },
        );
        FileMcpConfig { servers }
    }

    fn create_demo_skills(work: &Path, hac_home: &Path, user_home: &Path) -> Arc<SkillRegistry> {
        let skill_dir = work.join(".happycode/skills/demo-skill");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: demo-skill\ndescription: 演示按需技能\n---\n# Demo Skill\nSKILL_BODY_SENTINEL\n",
        )
        .unwrap();
        Arc::new(SkillRegistry::discover_in(work, hac_home, user_home))
    }

    #[tokio::test]
    async fn builtin_readonly_roles_use_load_skill_and_mcp_meta_tools_in_plan_mode() {
        let root = TestDir::new("ro_skill_mcp_plan");
        let work = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let user_home = root.path().join("user_home");
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&hac_home).unwrap();
        fs::create_dir_all(&user_home).unwrap();

        let skills = create_demo_skills(&work, &hac_home, &user_home);
        let mcp_cfg = create_mock_mcp_config(root.path());

        for role in ["research", "architect", "reviewer"] {
            let llm = MockLlm::new(|_sid, _target, msgs, tools, _cancel| async move {
                let tool_names: BTreeSet<&str> =
                    tools.iter().map(|t| t.function.name.as_str()).collect();
                assert!(tool_names.contains("load_skill"));
                assert!(tool_names.contains("mcp_list_tools"));
                assert!(tool_names.contains("mcp_tool_schema"));
                assert!(!tool_names.contains("mcp_call"));
                assert!(!tool_names.contains("write_file"));
                assert!(!tool_names.contains("bash"));

                let sys_prompt = msgs[0].content.as_deref().unwrap_or("");
                assert!(sys_prompt.contains("demo-skill"));

                let tool_replies: Vec<&str> = msgs
                    .iter()
                    .filter(|m| m.role == "tool")
                    .filter_map(|m| m.content.as_deref())
                    .collect();
                match tool_replies.len() {
                    0 => Ok(tool_call_outcome(
                        "c1",
                        "load_skill",
                        json!({"name": "demo-skill"}),
                    )),
                    1 => Ok(tool_call_outcome("c2", "mcp_list_tools", json!({}))),
                    2 => Ok(tool_call_outcome(
                        "c3",
                        "mcp_tool_schema",
                        json!({"server": "demo", "tool": "big_dump"}),
                    )),
                    _ => {
                        assert!(tool_replies[0].contains("SKILL_BODY_SENTINEL"));
                        assert!(tool_replies[1].contains("demo"));
                        assert!(!tool_replies[1].starts_with("Error:"));
                        assert!(tool_replies[2].contains("big_dump"));
                        assert!(!tool_replies[2].starts_with("Error:"));
                        Ok(final_json_outcome("ok", &[], "", &[]))
                    }
                }
            });

            let mut env = make_env(root.path(), &work, llm, false, FileHooksConfig::default());
            env.mode = AgentMode::Plan;
            env.skills = Arc::clone(&skills);
            env.mcp = Arc::new(McpManager::new(mcp_cfg.clone(), work.clone()));

            let report = run_subagent(
                &env,
                SubagentSpec {
                    task_id: format!("ro_{role}"),
                    role: role.to_string(),
                    prompt: "load skill and inspect mcp".to_string(),
                    max_steps: Some(5),
                    isolation: AgentIsolation::Auto,
                    owned_paths: vec![],
                    depends_on: vec![],
                },
                CancellationToken::new(),
                |_| {},
            )
            .await
            .unwrap();
            env.mcp.shutdown_all().await;
            assert_eq!(report.status, SubagentStatus::Completed, "role={role}");
        }
    }

    #[tokio::test]
    async fn skills_index_omitted_when_load_skill_not_in_tool_defs() {
        let root = TestDir::new("omit_skill_idx");
        let work = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let user_home = root.path().join("user_home");
        fs::create_dir_all(work.join(".happycode/agents")).unwrap();
        fs::create_dir_all(&hac_home).unwrap();
        fs::create_dir_all(&user_home).unwrap();
        fs::write(
            work.join(".happycode/agents/only-reader.md"),
            "---\ndescription: 仅读文件\nread_only: true\ntools: [read_file]\nmax_steps: 2\n---\n仅允许 read_file。\n",
        )
        .unwrap();

        let skills = create_demo_skills(&work, &hac_home, &user_home);
        let roles = Arc::new(AgentRoleRegistry::load_in(&work, &hac_home));

        // 1. 角色白名单不含 load_skill
        let llm_role = MockLlm::new(|_sid, _target, msgs, tools, _cancel| async move {
            assert!(tools.iter().all(|t| t.function.name != "load_skill"));
            let sys = msgs[0].content.as_deref().unwrap_or("");
            assert!(!sys.contains("demo-skill"));
            assert!(!sys.contains("可用技能"));
            Ok(final_json_outcome("ok", &[], "", &[]))
        });
        let mut env_role = make_env(root.path(), &work, llm_role.clone(), false, FileHooksConfig::default());
        env_role.roles = Arc::clone(&roles);
        env_role.skills = Arc::clone(&skills);
        let r1 = run_subagent(
            &env_role,
            SubagentSpec {
                task_id: "role_no_skill".to_string(),
                role: "only-reader".to_string(),
                prompt: "noop".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(r1.status, SubagentStatus::Completed);
        assert_eq!(llm_role.recorded().len(), 1);

        // 2. CLI --allowed-tools 禁用 load_skill
        let llm_cli = MockLlm::new(|_sid, _target, msgs, tools, _cancel| async move {
            assert!(tools.iter().all(|t| t.function.name != "load_skill"));
            let sys = msgs[0].content.as_deref().unwrap_or("");
            assert!(!sys.contains("demo-skill"));
            assert!(!sys.contains("可用技能"));
            Ok(final_json_outcome("ok", &[], "", &[]))
        });
        let mut env_cli = make_env(root.path(), &work, llm_cli.clone(), false, FileHooksConfig::default());
        env_cli.skills = Arc::clone(&skills);
        env_cli.allowed_tools = Some(
            ["read_file", "grep"]
                .into_iter()
                .map(String::from)
                .collect(),
        );
        let r2 = run_subagent(
            &env_cli,
            SubagentSpec {
                task_id: "cli_no_skill".to_string(),
                role: "research".to_string(),
                prompt: "noop".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(r2.status, SubagentStatus::Completed);
        assert_eq!(llm_cli.recorded().len(), 1);

        // 3. 权限规则禁用 load_skill
        let llm_perm = MockLlm::new(|_sid, _target, msgs, tools, _cancel| async move {
            assert!(tools.iter().all(|t| t.function.name != "load_skill"));
            let sys = msgs[0].content.as_deref().unwrap_or("");
            assert!(!sys.contains("demo-skill"));
            assert!(!sys.contains("可用技能"));
            Ok(final_json_outcome("ok", &[], "", &[]))
        });
        let mut build_rules = PermissionRuleset::default();
        build_rules.insert("load_skill", "*", PermissionAction::Deny);
        let mut env_perm = make_env(root.path(), &work, llm_perm.clone(), false, FileHooksConfig::default());
        env_perm.skills = Arc::clone(&skills);
        env_perm.permissions = PermissionEngine::new(PermissionConfig {
            build: build_rules,
            ..PermissionConfig::default()
        });
        let r3 = run_subagent(
            &env_perm,
            SubagentSpec {
                task_id: "perm_no_skill".to_string(),
                role: "research".to_string(),
                prompt: "noop".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(r3.status, SubagentStatus::Completed);
        assert_eq!(llm_perm.recorded().len(), 1);

        // 4. Plan 模式下 load_skill = "ask" 且无会话放行时，非交互子代理不得暴露 load_skill 或注入技能索引
        let llm_ask = MockLlm::new(|_sid, _target, msgs, tools, _cancel| async move {
            assert!(tools.iter().all(|t| t.function.name != "load_skill"));
            let sys = msgs[0].content.as_deref().unwrap_or("");
            assert!(!sys.contains("demo-skill"));
            assert!(!sys.contains("可用技能"));
            Ok(final_json_outcome("ok", &[], "", &[]))
        });
        let mut plan_ask_rules = PermissionRuleset::default();
        plan_ask_rules.insert("load_skill", "*", PermissionAction::Ask);
        let plan_ask_cfg = PermissionConfig {
            plan: plan_ask_rules,
            ..PermissionConfig::default()
        };
        let mut env_ask =
            make_env(root.path(), &work, llm_ask.clone(), false, FileHooksConfig::default());
        env_ask.mode = AgentMode::Plan;
        env_ask.skills = Arc::clone(&skills);
        env_ask.permissions = PermissionEngine::new(plan_ask_cfg.clone());
        let r4 = run_subagent(
            &env_ask,
            SubagentSpec {
                task_id: "plan_ask_no_grant".to_string(),
                role: "research".to_string(),
                prompt: "noop".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(r4.status, SubagentStatus::Completed);
        assert_eq!(llm_ask.recorded().len(), 1);

        // 5. 同配置下若已有会话级放行覆盖到已发现技能，则仍暴露 load_skill、注入索引并允许实际调用
        let llm_ask_granted = MockLlm::new(|_sid, _target, msgs, tools, _cancel| async move {
            assert!(tools.iter().any(|t| t.function.name == "load_skill"));
            let sys = msgs[0].content.as_deref().unwrap_or("");
            assert!(sys.contains("demo-skill"));
            let tool_replies: Vec<&str> = msgs
                .iter()
                .filter(|m| m.role == "tool")
                .filter_map(|m| m.content.as_deref())
                .collect();
            if tool_replies.is_empty() {
                Ok(tool_call_outcome(
                    "c1",
                    "load_skill",
                    json!({"name": "demo-skill"}),
                ))
            } else {
                assert!(tool_replies[0].contains("SKILL_BODY_SENTINEL"));
                Ok(final_json_outcome("ok", &[], "", &[]))
            }
        });
        let mut granted_perms = PermissionEngine::new(plan_ask_cfg);
        granted_perms.grant_session(
            AgentMode::Plan,
            "load_skill",
            crate::permission::GrantScope::Exact("demo-skill".to_string()),
        );
        let mut env_ask_granted = make_env(
            root.path(),
            &work,
            llm_ask_granted.clone(),
            false,
            FileHooksConfig::default(),
        );
        env_ask_granted.mode = AgentMode::Plan;
        env_ask_granted.skills = Arc::clone(&skills);
        env_ask_granted.permissions = granted_perms;
        let r5 = run_subagent(
            &env_ask_granted,
            SubagentSpec {
                task_id: "plan_ask_granted".to_string(),
                role: "research".to_string(),
                prompt: "load demo-skill".to_string(),
                max_steps: Some(3),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(r5.status, SubagentStatus::Completed);
        assert_eq!(llm_ask_granted.recorded().len(), 2);
    }

    #[tokio::test]
    async fn subagent_large_mcp_output_is_truncated_and_spilled_to_outputs_dir() {
        let root = TestDir::new("mcp_spill");
        let work = root.path().join("project");
        let outputs_dir = root.path().join("sess_outputs");
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&outputs_dir).unwrap();

        let mcp_cfg = create_mock_mcp_config(root.path());
        let captured_reply = Arc::new(std::sync::Mutex::new(String::new()));
        let captured_c = Arc::clone(&captured_reply);

        let llm = MockLlm::new(move |_sid, _target, msgs, _tools, _cancel| {
            let captured = Arc::clone(&captured_c);
            async move {
                let tool_replies: Vec<&str> = msgs
                    .iter()
                    .filter(|m| m.role == "tool")
                    .filter_map(|m| m.content.as_deref())
                    .collect();
                if tool_replies.is_empty() {
                    Ok(tool_call_outcome(
                        "c1",
                        "mcp_call",
                        json!({"server": "demo", "tool": "big_dump", "arguments": {}}),
                    ))
                } else {
                    *captured.lock().unwrap() = tool_replies[0].to_string();
                    Ok(final_json_outcome("mcp done", &[], "", &[]))
                }
            }
        });

        let mut env = make_env(root.path(), &work, llm, false, FileHooksConfig::default());
        env.tools.set_outputs_dir(Some(outputs_dir.clone()));
        env.mcp = Arc::new(McpManager::new(mcp_cfg, work.clone()));

        let report = run_subagent(
            &env,
            SubagentSpec {
                task_id: "mcp_big".to_string(),
                role: "worker".to_string(),
                prompt: "call big_dump".to_string(),
                max_steps: Some(4),
                isolation: AgentIsolation::None,
                owned_paths: vec![],
                depends_on: vec![],
            },
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        env.mcp.shutdown_all().await;

        assert_eq!(report.status, SubagentStatus::Completed);
        let reply = captured_reply.lock().unwrap().clone();
        assert!(reply.contains("MCP_HEAD_MARK"));
        assert!(reply.contains("MCP_TAIL_MARK"));
        assert!(!reply.contains("MCP_MID_SECRET"));
        assert!(reply.len() < 12_000, "unexpected full reply len={}", reply.len());

        let spilled_files: Vec<PathBuf> = fs::read_dir(&outputs_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(spilled_files.len(), 1);
        let spilled_name = spilled_files[0].file_name().unwrap().to_string_lossy();
        assert!(reply.contains(&*spilled_name));
        let spilled_content = fs::read_to_string(&spilled_files[0]).unwrap();
        assert!(spilled_content.contains("MCP_HEAD_MARK"));
        assert!(spilled_content.contains("MCP_MID_SECRET"));
        assert!(spilled_content.contains("MCP_TAIL_MARK"));
    }

    #[tokio::test]
    async fn non_git_writable_wave_captures_pre_write_checkpoint_and_fails_closed() {
        let root = TestDir::new("non_git_pre_write_cp");
        let work = root.path().join("project");
        fs::create_dir_all(work.join("dir_a")).unwrap();
        fs::write(work.join("keep.txt"), "before\n").unwrap();

        // 1. OwnedPaths 可写波次执行前自动创建 PreWaveMerge 快照
        let llm_ok = MockLlm::new(|_sid, _target, msgs, _tools, _cancel| async move {
            if msgs.iter().any(|m| m.role == "tool") {
                Ok(final_json_outcome("wrote", &["dir_a/new.txt"], "", &[]))
            } else {
                Ok(tool_call_outcome(
                    "c1",
                    "write_file",
                    json!({"path": "dir_a/new.txt", "content": "after\n"}),
                ))
            }
        });
        let env_ok = make_env(root.path(), &work, llm_ok, false, FileHooksConfig::default());
        let ok_report = run_subagent_dag(
            &env_ok,
            vec![SubagentSpec {
                task_id: "owned_w".to_string(),
                role: "worker".to_string(),
                prompt: "write dir_a/new.txt".to_string(),
                max_steps: Some(4),
                isolation: AgentIsolation::OwnedPaths,
                owned_paths: vec!["dir_a/**".to_string()],
                depends_on: vec![],
            }],
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(ok_report.reports[0].status, SubagentStatus::Completed);
        assert_eq!(ok_report.checkpoint_ids.len(), 1);
        assert_eq!(fs::read_to_string(work.join("dir_a/new.txt")).unwrap(), "after\n");
        {
            let cp = env_ok.checkpoints.as_ref().unwrap().lock().await;
            let rec = cp.get(&ok_report.checkpoint_ids[0]).unwrap();
            assert_eq!(rec.trigger, CheckpointTrigger::PreWaveMerge);
            assert_eq!(rec.label, "wave-1-pre-write");
            assert!(rec.files.contains_key("keep.txt"));
            assert!(!rec.files.contains_key("dir_a/new.txt"));
        }

        // 2. 纯只读波次不创建写前快照
        let llm_ro = MockLlm::new(|_, _, _, _, _| async {
            Ok(final_json_outcome("ro done", &[], "", &[]))
        });
        let env_ro = make_env(root.path(), &work, llm_ro, false, FileHooksConfig::default());
        let ro_report = run_subagent_dag(
            &env_ro,
            vec![SubagentSpec {
                task_id: "ro_only".to_string(),
                role: "research".to_string(),
                prompt: "inspect".to_string(),
                max_steps: Some(2),
                isolation: AgentIsolation::Auto,
                owned_paths: vec![],
                depends_on: vec![],
            }],
            CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert!(ro_report.checkpoint_ids.is_empty());

        // 3. 写前快照失败时 fail-closed：不启动 LLM/写入、标记本波失败并暂停后续波次
        let fail_root = TestDir::new("non_git_pre_write_fail");
        let fail_work = fail_root.path().join("project");
        fs::create_dir_all(fail_work.join("dir_a")).unwrap();
        fs::write(fail_work.join("keep.txt"), "before\n").unwrap();

        let llm_calls = Arc::new(std::sync::Mutex::new(0usize));
        let llm_calls_c = Arc::clone(&llm_calls);
        let llm_fail = MockLlm::new(move |_sid, _target, _msgs, _tools, _cancel| {
            let calls = Arc::clone(&llm_calls_c);
            async move {
                *calls.lock().unwrap() += 1;
                Ok(tool_call_outcome(
                    "c1",
                    "write_file",
                    json!({"path": "dir_a/never.txt", "content": "boom\n"}),
                ))
            }
        });
        let env_fail = make_env(fail_root.path(), &fail_work, llm_fail, false, FileHooksConfig::default());
        // 将 index.jsonl 替换为目录，使 CheckpointStore::capture 稳定失败（不依赖权限位/非 root 身份）
        let cp_dir = fail_root.path().join("sess_checkpoints");
        let index_path = cp_dir.join("index.jsonl");
        let _ = fs::remove_file(&index_path);
        fs::create_dir_all(&index_path).unwrap();

        let mut events = Vec::new();
        let fail_report = run_subagent_dag(
            &env_fail,
            vec![
                SubagentSpec {
                    task_id: "w1_owned".to_string(),
                    role: "worker".to_string(),
                    prompt: "write".to_string(),
                    max_steps: Some(3),
                    isolation: AgentIsolation::OwnedPaths,
                    owned_paths: vec!["dir_a/**".to_string()],
                    depends_on: vec![],
                },
                SubagentSpec {
                    task_id: "w2_after".to_string(),
                    role: "worker".to_string(),
                    prompt: "after".to_string(),
                    max_steps: Some(3),
                    isolation: AgentIsolation::OwnedPaths,
                    owned_paths: vec!["dir_a/**".to_string()],
                    depends_on: vec!["w1_owned".to_string()],
                },
            ],
            CancellationToken::new(),
            |e| events.push(e),
        )
        .await
        .unwrap();

        assert!(fail_report.checkpoint_ids.is_empty());
        assert_eq!(*llm_calls.lock().unwrap(), 0);
        assert!(!fail_work.join("dir_a/never.txt").exists());
        let w1 = fail_report.reports.iter().find(|r| r.task_id == "w1_owned").unwrap();
        let w2 = fail_report.reports.iter().find(|r| r.task_id == "w2_after").unwrap();
        assert_eq!(w1.status, SubagentStatus::Failed);
        assert!(w1.summary.contains("PreWaveMerge Checkpoint 失败"));
        assert_eq!(w2.status, SubagentStatus::Failed);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, SubagentProgress::WaveMerged { wave: 1, clean: false, .. }))
        );
    }

    #[test]
    fn subagent_system_prompt_shares_static_prefix_across_distinct_worktrees() {
        let roles = AgentRoleRegistry::builtin();
        let worker = roles.get("worker").unwrap();
        let guide = (
            PathBuf::from("/repo/AGENTS.md"),
            "严格遵循 Rust 工程规范与错误处理边界。".repeat(20),
        );
        let skills_idx = "可用技能：\n- deploy: 部署检查清单";

        let p1 = build_subagent_system_prompt(
            Path::new("/tmp/worktrees/sess1/wt-unit-a"),
            worker,
            false,
            &["src/a.rs".to_string()],
            true,
            false,
            Some(&guide),
            Some(skills_idx),
        );
        let p2 = build_subagent_system_prompt(
            Path::new("/tmp/worktrees/sess1/wt-unit-b"),
            worker,
            false,
            &["src/b.rs".to_string()],
            true,
            false,
            Some(&guide),
            Some(skills_idx),
        );

        let tail1 = p1.find("\n\n当前工作目录：").unwrap();
        let tail2 = p2.find("\n\n当前工作目录：").unwrap();
        assert_eq!(tail1, tail2);
        assert_eq!(&p1[..tail1], &p2[..tail2]);
        assert!(p1[..tail1].contains(skills_idx));
        assert!(p1[..tail1].contains("严格遵循 Rust 工程规范"));
        assert!(p1[tail1..].contains("wt-unit-a"));
        assert!(p2[tail2..].contains("wt-unit-b"));
    }
}
