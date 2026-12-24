//! 编排层：多子代理 DAG 波次并行调度、双轨隔离、过程轨迹外置与结构化汇报。
#![allow(dead_code)]

use anyhow::{Context, Result, bail};
use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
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

/// 构造 `spawn_subagent` 动态工具 Schema（按权限模式与角色注册表实时收敛枚举）
pub fn spawn_subagent_tool_definition(
    mode: AgentMode,
    permissions: &PermissionEngine,
    roles: &AgentRoleRegistry,
) -> Option<ToolDefinition> {
    let allowed_roles = collect_allowed_roles(mode, permissions, roles);
    if allowed_roles.is_empty() {
        return None;
    }

    let role_names: Vec<&str> = allowed_roles.iter().map(|r| r.name.as_str()).collect();
    let default_role = if role_names.contains(&"research") {
        "research"
    } else {
        role_names[0]
    };
    let role_summary = allowed_roles
        .iter()
        .map(|r| format!("\"{}\"（{}）", r.name, r.description))
        .collect::<Vec<_>>()
        .join("、");

    Some(ToolDefinition::function(
        "spawn_subagent",
        format!(
            "派发独立子代理执行子任务（独立上下文，完整过程落盘至轨迹文件，仅回传精炼摘要）。当前可用角色：{role_summary}。"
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
pub fn dispatch_tasks_tool_definition(
    mode: AgentMode,
    permissions: &PermissionEngine,
    roles: &AgentRoleRegistry,
) -> Option<ToolDefinition> {
    if permissions.is_tool_totally_denied(mode, "dispatch_tasks") {
        return None;
    }
    let allowed_roles = collect_allowed_roles(mode, permissions, roles);
    if allowed_roles.is_empty() {
        return None;
    }

    let role_names: Vec<&str> = allowed_roles.iter().map(|r| r.name.as_str()).collect();
    let role_summary = allowed_roles
        .iter()
        .map(|r| format!("\"{}\"（{}）", r.name, r.description))
        .collect::<Vec<_>>()
        .join("、");

    Some(ToolDefinition::function(
        "dispatch_tasks",
        "按 DAG 依赖关系分波次并行调度多个子代理（同波次并发执行，Git 仓库自动使用独立 Worktree 并在合入前创建 Checkpoint，非 Git 或 owned-paths 模式校验路径不重叠并硬拦截越界写入）。",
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

/// 对 `specs` 进行 DAG 校验、拓扑分层为 `Wave 1..K` 并按波次并行执行。
///
/// - 前置校验：拒绝空 ID、重复 ID、未知依赖、成环、空 prompt。
/// - 波次预检：非 Git 目录或 `OwnedPaths` 策略下拒绝缺失或相互重叠的并行 `owned_paths`。
/// - 双轨隔离：
///   - 只读角色共享单个 `SandboxMode::ReadOnly` 工具箱；
///   - Git 仓库下 `Auto`/`Worktree` worker 每波次共享一次基线 commit，各自在独立 worktree 中并发执行，
///     波次完成后先经 `CheckpointStore::capture(PreWaveMerge)` 兜底再调用 `WorktreeManager::merge_wave` 合入；
///     遇冲突归档 `.patch`、标注冲突文件并暂停后续波次；
///   - 非 Git 或 `OwnedPaths` worker 通过 `PermissionEngine::with_owned_paths` 硬拦截越界写入。
/// - 取消清理：`cancel.cancelled()` 触发时级联中止本波次全部子代理并立即回收本波次所有临时 worktree。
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
        )?;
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

        let has_read_only = planned.iter().any(|u| u.read_only);
        let shared_ro_tools = if has_read_only {
            let ro_policy = SandboxPolicy {
                mode: SandboxMode::ReadOnly,
                work_dir: env.tools.root().to_path_buf(),
                memory_write_dir: None,
                extra_writable: Vec::new(),
                allow_network: false,
            };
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
            let trace_path = env
                .subagents_dir
                .join(format!("{}.jsonl", trace_ids[unit.spec_idx]));

            let child_tools = match unit.track {
                IsolationTrack::ReadOnly => shared_ro_tools
                    .as_ref()
                    .expect("已初始化共享只读 ToolBox")
                    .clone(),
                IsolationTrack::Worktree => {
                    let guard = wt_guard.as_mut().expect("已初始化 WaveWorktreeGuard");
                    let wt_unit_id = &wt_ids[unit.spec_idx];
                    let handle = guard
                        .manager
                        .create_worktree(wt_unit_id, &guard.baseline)
                        .with_context(|| {
                            format!("为任务 `{}` 创建隔离 worktree 失败", spec.task_id)
                        })?;
                    let child_root = resolve_worktree_subdir(
                        env.tools.root(),
                        guard.manager.repo_root(),
                        &handle.path,
                    );
                    wt_handles_by_spec.insert(unit.spec_idx, handle.clone());
                    guard.handles.push(handle);
                    let write_policy = build_workspace_write_policy(env, &child_root);
                    env.tools
                        .with_isolation(child_root, write_policy)
                        .with_context(|| {
                            format!("为任务 `{}` 创建 Worktree ToolBox 失败", spec.task_id)
                        })?
                }
                IsolationTrack::OwnedPaths | IsolationTrack::Direct => {
                    let root = env.tools.root().to_path_buf();
                    let write_policy = build_workspace_write_policy(env, &root);
                    env.tools
                        .with_isolation(root, write_policy)
                        .with_context(|| {
                            format!("为任务 `{}` 创建隔离 ToolBox 失败", spec.task_id)
                        })?
                }
            };

            let child_permissions = if unit.enforce_owned_paths {
                env.permissions.with_owned_paths(spec.owned_paths.clone())
            } else {
                env.permissions.clone()
            };

            let ctx = UnitExecutionCtx {
                id: unit.spec_idx + 1,
                spec_idx: unit.spec_idx,
                spec,
                role_def: unit.role_def.clone(),
                target: unit.target.clone(),
                read_only: unit.read_only,
                effective_isolation: unit.effective_isolation,
                enforce_owned_paths: unit.enforce_owned_paths,
                tools: child_tools,
                permissions: child_permissions,
                trace_path,
                child_session_id: format!("{}-sub-{}", env.session_id, trace_ids[unit.spec_idx]),
                client: Arc::clone(&env.client),
                project_guide: env.project_guide.clone(),
                skills: Arc::clone(&env.skills),
                mcp: Arc::clone(&env.mcp),
                hooks: Arc::clone(&env.hooks),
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
            for (spec_idx, report) in &mut wave_results {
                if wt_handles_by_spec.contains_key(spec_idx)
                    && report.status == SubagentStatus::Completed
                {
                    report.status = SubagentStatus::Cancelled;
                    report
                        .risks
                        .push("波次在合并前已取消，worktree 改动已丢弃且未合入主工作区".to_string());
                }
                unit_status.insert(report.task_id.clone(), report.status);
            }
            reports.extend(wave_results.into_iter().map(|(_, r)| r));
            continue;
        }

        // 若存在 worktree 单元：捕获已完成单元增量 -> PreWaveMerge Checkpoint -> merge_wave -> 清理 worktree
        if let Some(guard) = wt_guard.take() {
            let mut diffs: Vec<WorktreeDiff> = Vec::new();
            let mut wt_unit_to_report_idx: HashMap<String, usize> = HashMap::new();

            for (pos, (spec_idx, report)) in wave_results.iter_mut().enumerate() {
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
                let mut checkpoint_ok = true;
                if let Some(cp_store) = &env.checkpoints {
                    let mut cp = cp_store.lock().await;
                    match cp.capture(
                        CheckpointTrigger::PreWaveMerge,
                        format!("wave-{wave_num}-pre-merge"),
                        0,
                    ) {
                        Ok(summary) => {
                            tracing::info!(
                                wave = wave_num,
                                checkpoint_id = %summary.id,
                                file_count = summary.file_count,
                                "波次合入前自动快照完成"
                            );
                            checkpoint_ids.push(summary.id);
                        }
                        Err(err) => {
                            checkpoint_ok = false;
                            let reason = format!(
                                "第 {wave_num} 波次合入前创建 PreWaveMerge Checkpoint 失败，已暂停合入以保护工作区: {err:#}"
                            );
                            for &pos in wt_unit_to_report_idx.values() {
                                let (_, report) = &mut wave_results[pos];
                                report.status = SubagentStatus::Failed;
                                report.risks.push(reason.clone());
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

                if checkpoint_ok {
                    let patch_archive_dir = env
                        .subagents_dir
                        .join(format!("wave-{wave_num}-patches"));
                    match guard.manager.merge_wave(&diffs, &patch_archive_dir) {
                        Ok(outcome) => {
                            match &outcome {
                                MergeOutcome::Clean {
                                    merged_units,
                                    merged_files,
                                } => {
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
                                    let mut detail_parts = Vec::with_capacity(conflicts.len());
                                    for conflict in conflicts {
                                        let files_desc = if conflict.conflicting_files.is_empty() {
                                            "(未指定文件)".to_string()
                                        } else {
                                            conflict.conflicting_files.join(", ")
                                        };
                                        let patch_desc = conflict
                                            .patch_path
                                            .as_ref()
                                            .map(|p| p.display().to_string())
                                            .unwrap_or_else(|| "(补丁归档失败)".to_string());
                                        let item_desc = format!(
                                            "{} 冲突文件=[{}] patch={}",
                                            conflict.unit_id, files_desc, patch_desc
                                        );
                                        detail_parts.push(item_desc.clone());
                                        if let Some(&pos) =
                                            wt_unit_to_report_idx.get(&conflict.unit_id)
                                        {
                                            let (_, report) = &mut wave_results[pos];
                                            report.status = SubagentStatus::Failed;
                                            let msg = format!(
                                                "波次合并冲突未合入：{}；冲突文件=[{}]；patch={patch_desc}",
                                                conflict.reason, files_desc
                                            );
                                            report.risks.push(msg.clone());
                                            report.summary = format!("{}\n{msg}", report.summary);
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
                            let reason = format!(
                                "第 {wave_num} 波次执行 merge_wave 失败，已暂停后续波次: {err:#}"
                            );
                            for &pos in wt_unit_to_report_idx.values() {
                                let (_, report) = &mut wave_results[pos];
                                report.status = SubagentStatus::Failed;
                                report.risks.push(reason.clone());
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

            // 显式立即回收本波次全部临时 worktree，确保下一波次基线与最终目录均无残留
            guard.cleanup();
        }

        for (_, report) in &wave_results {
            unit_status.insert(report.task_id.clone(), report.status);
        }
        reports.extend(wave_results.into_iter().map(|(_, r)| r));
    }

    Ok(WaveExecutionReport {
        waves: total_waves,
        reports,
        merge_outcomes,
        checkpoint_ids,
    })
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
) -> Result<Vec<PlannedUnit>> {
    let mut planned = Vec::with_capacity(runnable_indices.len());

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

        if env
            .permissions
            .evaluate(env.mode, "spawn_subagent", &role_def.name)
            == PermissionAction::Deny
        {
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

        // 只读角色绝不允许通过 spec.isolation 提权为可写模式
        let (read_only, effective_isolation) = if role_def.read_only {
            (true, AgentIsolation::ReadOnly)
        } else {
            let iso = if spec.isolation == AgentIsolation::Auto {
                role_def.isolation
            } else {
                spec.isolation
            };
            (iso == AgentIsolation::ReadOnly, iso)
        };

        let track = if read_only {
            IsolationTrack::ReadOnly
        } else {
            match effective_isolation {
                AgentIsolation::ReadOnly => IsolationTrack::ReadOnly,
                AgentIsolation::Worktree => {
                    if env.worktrees.is_none() {
                        bail!(
                            "任务 `{}` 显式要求 worktree 隔离，但当前目录不是可用的 Git 仓库（无 HEAD commit）",
                            spec.task_id
                        );
                    }
                    IsolationTrack::Worktree
                }
                AgentIsolation::Auto => {
                    if env.worktrees.is_some() {
                        IsolationTrack::Worktree
                    } else {
                        IsolationTrack::OwnedPaths
                    }
                }
                AgentIsolation::OwnedPaths => IsolationTrack::OwnedPaths,
                AgentIsolation::None => IsolationTrack::Direct,
            }
        };

        let normalized_owned = normalize_owned_paths(&spec.owned_paths);
        if track == IsolationTrack::OwnedPaths
            && effective_isolation == AgentIsolation::OwnedPaths
            && normalized_owned.is_empty()
        {
            bail!(
                "任务 `{}` 使用 owned-paths 隔离策略但未声明 owned_paths",
                spec.task_id
            );
        }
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

        let enforce_owned_paths = !read_only
            && (track == IsolationTrack::OwnedPaths
                && !normalized_owned.is_empty()
                || (track != IsolationTrack::OwnedPaths && !normalized_owned.is_empty()));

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

    // 预检同波次共享主工作区（非 worktree）的多个并行写入 worker：owned_paths 必须非空且两两不重叠
    let shared_writers: Vec<(usize, Vec<String>, bool)> = planned
        .iter()
        .filter(|u| matches!(u.track, IsolationTrack::OwnedPaths | IsolationTrack::Direct))
        .map(|u| {
            let owned = normalize_owned_paths(&specs[u.spec_idx].owned_paths);
            let requires_owned = u.track == IsolationTrack::OwnedPaths;
            (u.spec_idx, owned, requires_owned)
        })
        .collect();

    if shared_writers.len() >= 2 {
        for &(spec_idx, ref owned, requires_owned) in &shared_writers {
            if requires_owned && owned.is_empty() {
                bail!(
                    "并行写入任务 `{}` 缺少 owned_paths（非 Git 目录或 owned-paths 策略要求每个并行 worker 声明互不重叠的写入路径）",
                    specs[spec_idx].task_id
                );
            }
        }

        for i in 0..shared_writers.len() {
            for j in (i + 1)..shared_writers.len() {
                let (idx_a, ref paths_a, _) = shared_writers[i];
                let (idx_b, ref paths_b, _) = shared_writers[j];
                if paths_a.is_empty() || paths_b.is_empty() {
                    continue;
                }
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

    Ok(planned)
}

struct UnitExecutionCtx<C: LlmClient> {
    id: usize,
    spec_idx: usize,
    spec: SubagentSpec,
    role_def: AgentRoleDef,
    target: Option<LlmTarget>,
    read_only: bool,
    effective_isolation: AgentIsolation,
    enforce_owned_paths: bool,
    tools: ToolBox,
    permissions: PermissionEngine,
    trace_path: PathBuf,
    child_session_id: String,
    client: Arc<C>,
    project_guide: Option<(PathBuf, String)>,
    skills: Arc<SkillRegistry>,
    mcp: Arc<McpManager>,
    hooks: Arc<HookRunner>,
    cancel: CancellationToken,
    progress_tx: mpsc::UnboundedSender<SubagentProgress>,
}

async fn run_single_unit<C: LlmClient>(ctx: UnitExecutionCtx<C>) -> (usize, SubagentReport) {
    let started = Instant::now();
    let spec_idx = ctx.spec_idx;
    let max_steps = ctx
        .spec
        .max_steps
        .unwrap_or(ctx.role_def.max_steps)
        .clamp(1, MAX_SUBAGENT_STEPS);
    let policy_mode = if ctx.read_only {
        AgentMode::Plan
    } else {
        AgentMode::Build
    };

    let _ = ctx.progress_tx.send(SubagentProgress::Start {
        id: ctx.id,
        task_id: ctx.spec.task_id.clone(),
        role: ctx.role_def.name.clone(),
        prompt: ctx.spec.prompt.clone(),
    });

    let mut trace = match TraceWriter::create(&ctx.trace_path) {
        Ok(w) => w,
        Err(err) => {
            let msg = format!("创建子代理轨迹文件失败 {}: {err:#}", ctx.trace_path.display());
            let elapsed_ms = started.elapsed().as_millis() as u64;
            let _ = ctx.progress_tx.send(SubagentProgress::Done {
                id: ctx.id,
                task_id: ctx.spec.task_id.clone(),
                role: ctx.role_def.name.clone(),
                steps: 0,
                elapsed_ms,
                ok: false,
            });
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
                    trace_path: ctx.trace_path,
                },
            );
        }
    };

    let system_prompt = build_subagent_system_prompt(
        ctx.tools.root(),
        &ctx.role_def,
        ctx.read_only,
        &ctx.spec.owned_paths,
        ctx.enforce_owned_paths,
        ctx.project_guide.as_ref(),
        ctx.skills.index_prompt().as_deref(),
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

    let tool_defs = build_subagent_tool_definitions(
        &ctx.tools,
        policy_mode,
        &ctx.permissions,
        &ctx.role_def,
        ctx.read_only,
        &ctx.skills,
        &ctx.mcp,
    );

    let mut messages = vec![Message::system(system_prompt), Message::user(&ctx.spec.prompt)];
    let mut total_usage = Usage::default();
    let mut recorded_modified: BTreeSet<String> = BTreeSet::new();
    let mut last_bash_verification = String::new();
    let mut risks: Vec<String> = Vec::new();
    let mut steps = 0usize;
    let mut stop_continuations = 0usize;

    let finalize = |trace: &mut TraceWriter,
                    status: SubagentStatus,
                    summary: String,
                    modified_files: Vec<String>,
                    verification: String,
                    risks: Vec<String>,
                    steps: usize,
                    usage: Usage| {
        let elapsed_ms = started.elapsed().as_millis() as u64;
        trace.write_json(&json!({
            "ts_ms": now_unix_millis(),
            "role": "meta",
            "event": "done",
            "status": status.as_str(),
            "steps": steps,
            "elapsed_ms": elapsed_ms,
            "usage": usage,
            "summary": summary,
            "modified_files": modified_files,
            "verification": verification,
            "risks": risks,
        }));
        let _ = ctx.progress_tx.send(SubagentProgress::Done {
            id: ctx.id,
            task_id: ctx.spec.task_id.clone(),
            role: ctx.role_def.name.clone(),
            steps,
            elapsed_ms,
            ok: status == SubagentStatus::Completed,
        });
        (
            spec_idx,
            SubagentReport {
                task_id: ctx.spec.task_id.clone(),
                role: ctx.role_def.name.clone(),
                status,
                summary,
                modified_files,
                verification,
                risks,
                steps,
                elapsed_ms,
                usage,
                trace_path: ctx.trace_path.clone(),
            },
        )
    };

    for step in 1..=max_steps {
        steps = step;
        if ctx.cancel.is_cancelled() {
            return finalize(
                &mut trace,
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
                return finalize(
                    &mut trace,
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
                    mode: Some(policy_mode.as_str().to_string()),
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
                            return finalize(
                                &mut trace,
                                SubagentStatus::Cancelled,
                                "子代理任务已被取消".to_string(),
                                recorded_modified.into_iter().collect(),
                                last_bash_verification,
                                risks,
                                steps,
                                total_usage,
                            );
                        }
                        if stop_continuations < MAX_STOP_HOOK_CONTINUATIONS && step < max_steps {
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
                        return finalize(
                            &mut trace,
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

            return finalize(
                &mut trace,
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
                return finalize(
                    &mut trace,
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

            let result = execute_subagent_tool(
                &ctx,
                policy_mode,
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
                "result": result,
            }));
            messages.push(Message::tool_result(&call.id, result));
        }
    }

    let msg = format!("子代理达到最大步数上限（{max_steps} 步）仍未收敛");
    risks.push(msg.clone());
    finalize(
        &mut trace,
        SubagentStatus::MaxStepsReached,
        msg,
        recorded_modified.into_iter().collect(),
        last_bash_verification,
        risks,
        steps,
        total_usage,
    )
}

async fn execute_subagent_tool<C: LlmClient>(
    ctx: &UnitExecutionCtx<C>,
    policy_mode: AgentMode,
    call: &ToolCall,
    recorded_modified: &mut BTreeSet<String>,
    last_bash_verification: &mut String,
) -> String {
    let tool_name = call.function.name.as_str();
    let args = call.function.arguments.as_str();

    // 1. 严禁递归派发子代理
    if is_forbidden_recursive_tool(tool_name) {
        return format!("Error: 子代理内禁止递归调用 `{tool_name}`。");
    }

    // 2. 严格遵循角色工具白名单
    if let Some(whitelist) = &ctx.role_def.allowed_tools
        && !whitelist.iter().any(|allowed| allowed.trim() == tool_name)
    {
        return format!(
            "Error: 角色 `{}` 的工具白名单不允许调用 `{tool_name}`。",
            ctx.role_def.name
        );
    }

    // 3. 只读角色硬护栏（含 load_skill 与只读 MCP 元工具）
    if ctx.read_only && !ToolBox::is_parallel_safe_read_tool(tool_name) {
        return format!(
            "Error: 只读角色 `{}` 禁止调用非只读工具 `{tool_name}`。",
            ctx.role_def.name
        );
    }

    // 4. 解析权限目标
    let target = match resolve_any_tool_target(&ctx.tools, tool_name, args) {
        TargetResolution::Target(t) => t,
        TargetResolution::ImmediateError(err) => return err,
    };

    // 5. 权限裁决（含 owned_paths 硬拦截：不匹配范围的 write_file/edit_file 直接 Deny）
    match ctx.permissions.evaluate(policy_mode, tool_name, &target) {
        PermissionAction::Allow => {}
        PermissionAction::Deny => {
            if ctx.enforce_owned_paths && matches!(tool_name, "write_file" | "edit_file") {
                return format!(
                    "Error: 权限拒绝（owned_paths 写隔离）— 禁止修改 `{target}`，当前允许写入范围：[{}]。",
                    ctx.spec.owned_paths.join(", ")
                );
            }
            return ToolBox::format_denied_message(policy_mode, tool_name, &target);
        }
        PermissionAction::Ask => {
            return format!(
                "Error: 工具 `{tool_name}`（目标：`{target}`）在 {} 模式下需要交互审批，子代理无法发起交互确认。",
                policy_mode.as_str()
            );
        }
    }

    let parsed_args = serde_json::from_str::<Value>(args).ok();
    let work_dir_str = ctx.tools.root().display().to_string();

    // 6. PreToolUse 钩子
    let mut pre_feedback: Option<String> = None;
    if ctx.hooks.has_hooks_for(HookEvent::PreToolUse) {
        let pre_input = HookInput {
            event: HookEvent::PreToolUse,
            session_id: Some(ctx.child_session_id.clone()),
            mode: Some(policy_mode.as_str().to_string()),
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
                return format!("Error: PreToolUse 钩子阻断了 `{tool_name}`: {reason}");
            }
        }
    }

    // 7. 实际执行工具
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
            match ctx.mcp.execute_meta_tool(tool_name, args, &ctx.cancel).await {
                Ok(text) => text,
                Err(err) => format!("Error: MCP 工具 `{tool_name}` 执行失败: {err:#}"),
            }
        }
        _ => ctx.tools.execute(tool_name, args, &ctx.cancel).await,
    };

    if matches!(tool_name, "write_file" | "edit_file") && !output.starts_with("Error:") {
        recorded_modified.insert(target.clone());
    }
    if tool_name == "bash" {
        let preview = truncate_utf8(&normalize_one_line(&output), 300);
        *last_bash_verification = format!("`{}` -> {preview}", truncate_utf8(&target, 160));
    }

    if let Some(fb) = pre_feedback {
        output.push_str("\n\n[PreToolUse 反馈]\n");
        output.push_str(&fb);
    }

    // 8. PostToolUse 钩子
    if ctx.hooks.has_hooks_for(HookEvent::PostToolUse) {
        let post_input = HookInput {
            event: HookEvent::PostToolUse,
            session_id: Some(ctx.child_session_id.clone()),
            mode: Some(policy_mode.as_str().to_string()),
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
                output.push_str("\n\n[PostToolUse 阻断告警]\n");
                output.push_str(&reason);
            }
        }
    }

    output
}

fn build_subagent_tool_definitions(
    tools: &ToolBox,
    policy_mode: AgentMode,
    permissions: &PermissionEngine,
    role_def: &AgentRoleDef,
    read_only: bool,
    skills: &SkillRegistry,
    mcp: &McpManager,
) -> Vec<ToolDefinition> {
    let mut defs = if read_only {
        tools.read_only_definitions(permissions)
    } else {
        tools.definitions_for_policy(policy_mode, permissions)
    };

    if let Some(skill_def) = skills.tool_definition()
        && !permissions.is_tool_totally_denied(policy_mode, &skill_def.function.name)
    {
        defs.push(skill_def);
    }

    for mcp_def in mcp.tool_definitions() {
        let name = mcp_def.function.name.as_str();
        if read_only && !ToolBox::is_parallel_safe_read_tool(name) {
            continue;
        }
        if !permissions.is_tool_totally_denied(policy_mode, name) {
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

fn resolve_any_tool_target(
    tools: &ToolBox,
    tool_name: &str,
    arguments_json: &str,
) -> TargetResolution {
    match tool_name {
        "load_skill" => {
            let val: Value = match serde_json::from_str(arguments_json) {
                Ok(v) => v,
                Err(err) => {
                    return TargetResolution::ImmediateError(format!(
                        "Error: load_skill 参数 JSON 格式无效: {err}"
                    ));
                }
            };
            let Some(name) = val
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return TargetResolution::ImmediateError(
                    "Error: load_skill 缺少必填字段 name".to_string(),
                );
            };
            TargetResolution::Target(name.to_string())
        }
        "mcp_list_tools" => {
            let server = serde_json::from_str::<Value>(arguments_json)
                .ok()
                .and_then(|v| {
                    v.get("server")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                })
                .unwrap_or_else(|| "all".to_string());
            TargetResolution::Target(server)
        }
        "mcp_tool_schema" | "mcp_call" => {
            let val: Value = match serde_json::from_str(arguments_json) {
                Ok(v) => v,
                Err(err) => {
                    return TargetResolution::ImmediateError(format!(
                        "Error: {tool_name} 参数 JSON 格式无效: {err}"
                    ));
                }
            };
            let Some(server) = val
                .get("server")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return TargetResolution::ImmediateError(format!(
                    "Error: {tool_name} 缺少必填字段 server"
                ));
            };
            let Some(tool) = val
                .get("tool")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return TargetResolution::ImmediateError(format!(
                    "Error: {tool_name} 缺少必填字段 tool"
                ));
            };
            TargetResolution::Target(format!("{server}__{tool}"))
        }
        _ => tools.resolve_permission_target(tool_name, arguments_json),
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
        .filter(|role| permissions.can_use_subagent_role(mode, &role.name))
        .collect()
}

fn build_workspace_write_policy<C: LlmClient>(env: &SubagentEnv<C>, work_dir: &Path) -> SandboxPolicy {
    let mut policy = SandboxPolicy::from_config(
        &env.config.sandbox,
        AgentMode::Build,
        work_dir.to_path_buf(),
        None,
    );
    policy.mode = SandboxMode::WorkspaceWrite;
    policy
}

fn resolve_worktree_subdir(tools_root: &Path, repo_root: &Path, wt_root: &Path) -> PathBuf {
    tools_root
        .canonicalize()
        .ok()
        .and_then(|canon_root| {
            let canon_repo = repo_root.canonicalize().unwrap_or_else(|_| repo_root.to_path_buf());
            canon_root
                .strip_prefix(canon_repo)
                .ok()
                .map(|rel| wt_root.join(rel))
        })
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| wt_root.to_path_buf())
}

fn build_subagent_system_prompt(
    work_dir: &Path,
    role_def: &AgentRoleDef,
    read_only: bool,
    owned_paths: &[String],
    enforce_owned_paths: bool,
    project_guide: Option<&(PathBuf, String)>,
    skills_index: Option<&str>,
) -> String {
    let mut prompt = format!(
        "你是 hac 主代理委派的子代理（角色={}，工作目录={}，OS={}，只读={}）。\n{}",
        role_def.name,
        work_dir.display(),
        std::env::consts::OS,
        read_only,
        role_def.system_prompt
    );

    if enforce_owned_paths && !owned_paths.is_empty() {
        prompt.push_str(&format!(
            "\n\n写入边界（owned_paths 硬隔离）：仅允许修改以下范围内的文件：[{}]。",
            owned_paths.join(", ")
        ));
    }

    prompt.push_str(
        "\n\n回报规范：结束时请仅输出精炼交接结果（优先返回 JSON 对象，字段：summary、modified_files、verification、risks），勿倾倒冗长过程日志。",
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
    let trace_path = subagents_dir.join(format!("{safe_task_id}.jsonl"));
    if let Ok(mut writer) = TraceWriter::create(&trace_path) {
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
    }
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
    fn create(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建轨迹目录失败: {}", parent.display()))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .with_context(|| format!("打开轨迹文件失败: {}", path.display()))?;
        Ok(Self { file })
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
    use crate::config::ModelProfile;
    use crate::config_file::{FileHooksConfig, FileMcpConfig, FileHookRule};
    use crate::llm::{ChatOutcome, FunctionCall};
    use crate::permission::{PermissionConfig, PermissionRuleset};
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};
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
        let mut config = Config {
            api_key: "main-key".to_string(),
            base_url: "https://main.example/v1".to_string(),
            model: "main-model".to_string(),
            work_dir: work_dir.to_path_buf(),
            ..Config::default()
        };
        config.models.insert(
            "fast".to_string(),
            ModelProfile {
                alias: "fast".to_string(),
                model: "fast-model-v1".to_string(),
                base_url: "https://fast.example/v1".to_string(),
                api_key: "fast-key".to_string(),
                context_window: 64_000,
                reasoning_effort: None,
            },
        );
        let active_connection = Connection {
            base_url: config.base_url.clone(),
            api_key: config.api_key.clone(),
            model: config.model.clone(),
            reasoning_effort: None,
        };
        let hooks_runner = HookRunner::new(&hooks, work_dir);
        SubagentEnv {
            client: Arc::new(client),
            tools,
            roles: Arc::new(AgentRoleRegistry::builtin()),
            config: Arc::new(config),
            active_connection,
            permissions: PermissionEngine::default(),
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
            }),
        }
    }

    fn final_json_outcome(summary: &str, files: &[&str], verification: &str, risks: &[&str]) -> ChatOutcome {
        ChatOutcome {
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
            }),
        }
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
                // 子代理绝不能暴露 spawn_subagent / dispatch_tasks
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
                        &"完成模块 A。".repeat(800), // 故意制造超长摘要，验证 4KB 硬截断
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

        // 临时 worktree 必须零残留
        assert_eq!(list_git_worktrees(&repo).len(), 1);

        // 验证轨迹 .jsonl 完整落盘且回传主代理文本严格 <= 4KB
        let r1 = report.reports.iter().find(|r| r.task_id == "w1").unwrap();
        assert_eq!(r1.status, SubagentStatus::Completed);
        assert_eq!(r1.steps, 2);
        assert_eq!(r1.usage.total_tokens, 45);
        assert_eq!(r1.modified_files, vec!["a.rs".to_string()]);
        assert_eq!(r1.trace_path, env.subagents_dir.join("w1.jsonl"));
        let trace_text = fs::read_to_string(&r1.trace_path).unwrap();
        let lines: Vec<Value> = trace_text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(lines.iter().any(|v| v["role"] == "meta" && v["event"] == "start"));
        assert!(lines.iter().any(|v| v["role"] == "assistant" && v["step"] == 1));
        assert!(lines.iter().any(|v| v["role"] == "tool" && v["tool_name"] == "write_file"));
        assert!(lines.iter().any(|v| v["role"] == "meta" && v["event"] == "done"));

        let parent_text = r1.format_for_parent();
        assert!(parent_text.len() <= MAX_PARENT_REPORT_BYTES);
        assert!(parent_text.contains(&r1.trace_path.display().to_string()));
        assert!(!parent_text.contains("pub fn a() -> u32 { 1 }"));

        assert!(events.iter().any(|e| matches!(e, SubagentProgress::WaveStart { wave: 1, total_waves: 1, .. })));
        assert!(events.iter().any(|e| matches!(e, SubagentProgress::WaveMerged { wave: 1, clean: true, .. })));
    }

    #[tokio::test]
    async fn worktree_conflict_creates_checkpoint_pauses_downstream_and_archives_patch() {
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

        let report = run_subagent_dag(&env, specs, CancellationToken::new(), |_| {})
            .await
            .unwrap();

        assert_eq!(report.waves, 2);
        // 冲突前必须已经生成 PreWaveMerge Checkpoint
        assert_eq!(report.checkpoint_ids.len(), 1);
        {
            let cp = env.checkpoints.as_ref().unwrap().lock().await;
            assert!(cp.get(&report.checkpoint_ids[0]).is_some());
        }

        // 原始 shared.txt 未被盲目覆盖
        assert_eq!(fs::read_to_string(repo.join("shared.txt")).unwrap(), "base line\n");

        // 校验 MergeOutcome::Conflict 与归档 .patch 文件存在
        assert_eq!(report.merge_outcomes.len(), 1);
        let (_, MergeOutcome::Conflict { conflicts, .. }) = &report.merge_outcomes[0] else {
            panic!("expected conflict outcome, got {:?}", report.merge_outcomes);
        };
        assert_eq!(conflicts.len(), 2);
        for c in conflicts {
            assert_eq!(c.conflicting_files, vec!["shared.txt".to_string()]);
            let patch_path = c.patch_path.as_ref().expect("patch must be archived");
            assert!(patch_path.is_file());
        }

        // u3 后续波次被暂停，且所有临时 worktree 已清理
        let u3 = report.reports.iter().find(|r| r.task_id == "u3").unwrap();
        assert_eq!(u3.status, SubagentStatus::Failed);
        assert!(u3.summary.contains("暂停"));
        assert_eq!(list_git_worktrees(&repo).len(), 1);
    }

    #[tokio::test]
    async fn non_git_owned_paths_precheck_and_hard_deny_out_of_scope_writes() {
        let root = TestDir::new("owned_paths");
        let work = root.path().join("project");
        fs::create_dir_all(work.join("dir_a")).unwrap();
        fs::create_dir_all(work.join("dir_b")).unwrap();

        // 1. 重叠或缺失 owned_paths 在执行前被拒跑报错
        let noop_llm = MockLlm::new(|_, _, _, _, _| async {
            Ok(final_json_outcome("noop", &[], "", &[]))
        });
        let env = make_env(root.path(), &work, noop_llm.clone(), false, FileHooksConfig::default());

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
        let err = run_subagent_dag(&env, overlap_specs, CancellationToken::new(), |_| {})
            .await
            .unwrap_err();
        assert!(err.to_string().contains("重叠"));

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
        let err = run_subagent_dag(&env, missing_specs, CancellationToken::new(), |_| {})
            .await
            .unwrap_err();
        assert!(err.to_string().contains("缺少 owned_paths"));

        // 2. 互不重叠的 owned_paths：允许写入范围内，硬拦截越界写入 dir_b/evil.txt
        let llm = MockLlm::new(|sid, _target, msgs, _tools, _cancel| async move {
            let tool_replies = msgs.iter().filter(|m| m.role == "tool").count();
            if sid.ends_with("p1") {
                match tool_replies {
                    0 => Ok(tool_call_outcome(
                        "c1",
                        "write_file",
                        json!({"path": "dir_b/evil.txt", "content": "boom"}),
                    )),
                    1 => Ok(tool_call_outcome(
                        "c2",
                        "write_file",
                        json!({"path": "dir_a/ok.txt", "content": "ok"}),
                    )),
                    _ => {
                        let first_err = msgs
                            .iter()
                            .find(|m| m.role == "tool")
                            .and_then(|m| m.content.as_deref())
                            .unwrap_or("");
                        assert!(first_err.contains("owned_paths"), "unexpected: {first_err}");
                        Ok(final_json_outcome("done p1", &["dir_a/ok.txt"], "", &[]))
                    }
                }
            } else if tool_replies == 0 {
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
                max_steps: Some(4),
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
        assert!(!work.join("dir_b/evil.txt").exists());
        assert_eq!(fs::read_to_string(work.join("dir_a/ok.txt")).unwrap(), "ok");
        assert_eq!(fs::read_to_string(work.join("dir_b/ok.txt")).unwrap(), "good");
    }

    #[tokio::test]
    async fn dag_validation_rejects_cycles_missing_deps_and_skips_downstream_on_failure() {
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
        let err = run_subagent_dag(&env, cycle, CancellationToken::new(), |_| {})
            .await
            .unwrap_err();
        assert!(err.to_string().contains("循环依赖"));

        // 多波次：ok_root 与 fail_root 在 wave 1；ok_child 依赖 ok_root 在 wave 2 成功；skip_child 依赖 fail_root 自动跳过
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
        // skip_child 从未调用 LLM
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

        let roles = Arc::new(AgentRoleRegistry::load_in(&work, &hac_home));

        // 验证动态 Schema：Plan 默认只暴露内置只读角色，不暴露 worker / 自定义未授权角色 / dispatch_tasks
        let perms = PermissionEngine::default();
        let plan_spawn = spawn_subagent_tool_definition(AgentMode::Plan, &perms, &roles).unwrap();
        let plan_roles = plan_spawn.function.parameters["properties"]["role"]["enum"]
            .as_array()
            .unwrap();
        assert!(plan_roles.iter().any(|v| v == "research"));
        assert!(plan_roles.iter().any(|v| v == "architect"));
        assert!(plan_roles.iter().any(|v| v == "reviewer"));
        assert!(!plan_roles.iter().any(|v| v == "worker"));
        assert!(!plan_roles.iter().any(|v| v == "fast-reader"));
        assert!(dispatch_tasks_tool_definition(AgentMode::Plan, &perms, &roles).is_none());

        // 若 [permission.plan] 显式放行自定义只读角色，则动态枚举包含它
        let mut plan_rules = PermissionRuleset::default();
        plan_rules.insert("task", "fast-reader", PermissionAction::Allow);
        let custom_perms = PermissionEngine::new(PermissionConfig {
            plan: plan_rules,
            ..PermissionConfig::default()
        });
        let plan_spawn_custom =
            spawn_subagent_tool_definition(AgentMode::Plan, &custom_perms, &roles).unwrap();
        let custom_roles = plan_spawn_custom.function.parameters["properties"]["role"]["enum"]
            .as_array()
            .unwrap();
        assert!(custom_roles.iter().any(|v| v == "fast-reader"));

        let build_dispatch = dispatch_tasks_tool_definition(AgentMode::Build, &perms, &roles).unwrap();
        assert_eq!(build_dispatch.function.name, "dispatch_tasks");
        assert!(build_dispatch.function.parameters["properties"]["tasks"]["items"]["properties"]["depends_on"].is_object());

        // PreToolUse 钩子阻断 read_file（退出码 2）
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
        // Build 模式下允许 custom fast-reader 角色
        let report = run_subagent(
            &env,
            SubagentSpec {
                task_id: "fast_task".to_string(),
                role: "fast-reader".to_string(),
                prompt: "read note.txt".to_string(),
                max_steps: None,
                isolation: AgentIsolation::Worktree, // 只读角色禁止提权为 worktree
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
        // 与 PermissionEngine::is_owned_write_target 的前缀语义严格一致：裸路径既匹配文件也匹配目录前缀
        assert!(owned_patterns_overlap("src/foo.txt", "src/**/*.rs"));
        assert!(!owned_patterns_overlap("docs/foo.txt", "src/**/*.rs"));
        assert!(!owned_patterns_overlap("src/foo.txt", "src/bar.rs"));
        assert!(!owned_patterns_overlap("src/foo/*.txt", "src/**/*.rs"));
        assert!(owned_patterns_overlap("src/foo", "src/foo/*.rs"));
    }
}
