//! 编排层：自适应 Workflow 状态机编排引擎（fast/standard/parallel 与断点续跑）。

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

use crate::agents::AgentIsolation;
use crate::llm::LlmClient;
use crate::subagent::{
    self, SubagentEnv, SubagentProgress, SubagentReport, SubagentSpec, SubagentStatus,
};
use crate::workflow::{
    StageRunState, UnitRunState, UnitStatus, WorkflowDef, WorkflowRunState, WorkflowStageDef,
    WorkflowStageKind, WorkflowStore, WorkflowTier, generate_run_id,
};
use crate::worktree::MergeOutcome;

/// 门禁确认事件中展示的上游产物预览上限（UTF-8 字节）
const MAX_GATE_PREVIEW_BYTES: usize = 2 * 1024;
/// 单阶段上下文注入上游产物的最大字节数（超出部分截断并附完整文件路径）
const MAX_INJECTED_ARTIFACT_BYTES: usize = 16 * 1024;
/// DAG 并行单元上下文中单个上游产物的预览上限（超出部分附路径供按需读取）
const MAX_UNIT_ARTIFACT_PREVIEW_BYTES: usize = 4 * 1024;
/// 写入 `UnitRunState::summary` 的摘要上限
const MAX_UNIT_SUMMARY_BYTES: usize = 2 * 1024;
/// 写入 `UnitRunState::error` 的错误信息上限
const MAX_UNIT_ERROR_BYTES: usize = 1024;
/// 写入 `RunCompleted::summary` 的汇总上限
const MAX_RUN_SUMMARY_BYTES: usize = 1024;
/// 阶段执行已成功但保存输出产物失败时的错误前缀（便于区分副作用已完成状态）
const ARTIFACT_SAVE_ERR_PREFIX: &str = "阶段执行已成功，但写入输出产物";
static INTERNAL_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// 【编排层 -> 交互层】Workflow 运行态实时事件
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkflowEvent<'a> {
    RunStarted {
        run_id: &'a str,
        workflow: &'a str,
        tier: WorkflowTier,
    },
    StageStarted {
        stage_id: &'a str,
        title: &'a str,
        index: usize,
        total: usize,
    },
    StageGatePrompt {
        stage_id: &'a str,
        title: &'a str,
        artifact_preview: &'a str,
    },
    StageCompleted {
        stage_id: &'a str,
        ok: bool,
        artifact_path: Option<&'a Path>,
    },
    UnitProgress {
        stage_id: &'a str,
        summary: &'a str,
    },
    RunCompleted {
        run_id: &'a str,
        ok: bool,
        summary: &'a str,
    },
}

/// 阶段人工确认门禁裁决
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateDecision {
    /// 放行并继续下一阶段
    Proceed,
    /// 停在已持久化检查点，等待后续 `/workflow resume`
    Abort,
    /// 放行并将补充意见写入下一阶段上下文
    Modify(String),
}

/// 自适应复杂度路由：显式指定 `fast` / `standard` / `parallel` 时直接采纳；
/// `Auto` 时结合目标长度、列表结构与语义关键词判档，避免简单任务被重流程拖慢。
pub fn classify_tier(goal: &str, explicit: WorkflowTier) -> WorkflowTier {
    if explicit != WorkflowTier::Auto {
        return explicit;
    }

    let trimmed = goal.trim();
    if trimmed.is_empty() {
        return WorkflowTier::Fast;
    }

    let lower = trimmed.to_ascii_lowercase();
    let char_count = trimmed.chars().count();
    let list_items = count_list_items(trimmed);
    let non_empty_lines = trimmed.lines().filter(|l| !l.trim().is_empty()).count();

    let parallel_cn = [
        "并行",
        "多模块",
        "跨模块",
        "架构重构",
        "全面重构",
        "波次",
        "子代理",
        "全栈",
        "端到端",
        "多个模块",
        "多个文件",
        "拆分",
        "批量重构",
        "批量改造",
        "批量修改",
        "并发执行",
    ];
    let parallel_en = [
        "parallel",
        "multi-module",
        "cross-module",
        "dag",
        "concurrent",
        "wave",
        "subagent",
        "sub-agent",
        "multiple modules",
        "multiple files",
        "end-to-end",
        "fullstack",
        "full-stack",
        "architecture redesign",
        "across modules",
        "batch refactor",
        "batch update",
        "batch migrate",
    ];
    let parallel_hits = parallel_cn.iter().filter(|kw| lower.contains(**kw)).count()
        + parallel_en
            .iter()
            .filter(|kw| contains_ascii_phrase(&lower, kw))
            .count();

    let standard_cn = [
        "重构",
        "设计",
        "架构",
        "契约",
        "接口",
        "方案",
        "迁移",
        "审查",
        "评审",
        "调研",
        "集成",
        "权限",
        "安全",
        "状态机",
        "持久化",
        "兼容",
        "测试覆盖",
        "工作流",
    ];
    let standard_en = [
        "refactor",
        "design",
        "architect",
        "architecture",
        "contract",
        "interface",
        "migration",
        "migrate",
        "review",
        "research",
        "integrate",
        "integration",
        "security",
        "permission",
        "state machine",
        "persistence",
        "workflow",
        "schema",
    ];
    let standard_hits = standard_cn.iter().filter(|kw| lower.contains(**kw)).count()
        + standard_en
            .iter()
            .filter(|kw| contains_ascii_phrase(&lower, kw))
            .count();

    let fast_cn = [
        "错别字", "拼写", "文案", "注释", "重命名", "格式", "微调", "小修", "小改", "一行",
        "单行", "简单", "常量",
    ];
    let fast_en = [
        "typo",
        "rename",
        "comment",
        "format",
        "lint",
        "nit",
        "minor",
        "quick fix",
        "small fix",
        "single line",
        "one line",
        "trivial",
        "docstring",
    ];
    let fast_hits = fast_cn.iter().filter(|kw| lower.contains(**kw)).count()
        + fast_en
            .iter()
            .filter(|kw| contains_ascii_phrase(&lower, kw))
            .count();

    if parallel_hits >= 1 || list_items >= 3 {
        return WorkflowTier::Parallel;
    }
    if list_items >= 2 && (standard_hits >= 1 || char_count >= 120) {
        return WorkflowTier::Parallel;
    }
    if char_count >= 360 && (non_empty_lines >= 3 || standard_hits >= 2) {
        return WorkflowTier::Parallel;
    }

    if standard_hits >= 1 && (fast_hits == 0 || char_count >= 60) {
        return WorkflowTier::Standard;
    }
    if list_items >= 2 || char_count >= 120 || non_empty_lines >= 4 {
        return WorkflowTier::Standard;
    }

    WorkflowTier::Fast
}

/// 声明式 Workflow 通用状态机编排器（完全由 `WorkflowDef` 驱动）
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkflowOrchestrator;

impl WorkflowOrchestrator {
    /// 启动一次新的工作流运行，按自适应或显式档位解析阶段序列并实时持久化状态与产物。
    ///
    /// `on_main_turn` 使用 Rust 2024 `AsyncFnMut`，允许调用方直接借用 `&mut Agent` 完成单步闭环。
    #[allow(clippy::too_many_arguments)]
    pub async fn start_run<C, FEvent, FGate, FMain>(
        def: &WorkflowDef,
        goal: &str,
        tier: WorkflowTier,
        env: &SubagentEnv<C>,
        store: &WorkflowStore,
        cancel: CancellationToken,
        mut on_event: FEvent,
        mut on_gate: FGate,
        mut on_main_turn: FMain,
    ) -> Result<WorkflowRunState>
    where
        C: LlmClient,
        FEvent: FnMut(WorkflowEvent<'_>) + Send,
        FGate: FnMut(&WorkflowStageDef, &str) -> GateDecision + Send,
        FMain: AsyncFnMut(&WorkflowStageDef, &str, CancellationToken) -> Result<String>,
    {
        def.validate()?;
        let effective_tier = resolve_effective_tier(def, goal, tier)?;
        let stage_defs = resolve_stage_sequence(def, effective_tier, tier == WorkflowTier::Auto)?;
        let now = now_unix_secs();

        let stage_states = stage_defs
            .iter()
            .map(|stage| StageRunState {
                stage_id: stage.id.clone(),
                title: stage.title.clone(),
                kind: stage.kind,
                status: UnitStatus::Pending,
                approved: !stage.require_approval,
                output_artifact: stage.output_artifact.clone(),
                units: Vec::new(),
                error: None,
                updated_at_secs: now,
            })
            .collect();

        let run_id = generate_run_id();
        let mut state =
            WorkflowRunState::new(run_id, def.name.clone(), effective_tier, goal, stage_states);
        store.save(&state)?;

        drive_run(
            def,
            &mut state,
            env,
            store,
            cancel,
            &mut on_event,
            &mut on_gate,
            &mut on_main_turn,
        )
        .await
    }

    /// 从已持久化的检查点续跑工作流：跳过已完成且已确认的阶段与已完成 DAG 单元。
    #[allow(clippy::too_many_arguments)]
    pub async fn resume_run<C, FEvent, FGate, FMain>(
        run_id: &str,
        def: &WorkflowDef,
        env: &SubagentEnv<C>,
        store: &WorkflowStore,
        cancel: CancellationToken,
        mut on_event: FEvent,
        mut on_gate: FGate,
        mut on_main_turn: FMain,
    ) -> Result<WorkflowRunState>
    where
        C: LlmClient,
        FEvent: FnMut(WorkflowEvent<'_>) + Send,
        FGate: FnMut(&WorkflowStageDef, &str) -> GateDecision + Send,
        FMain: AsyncFnMut(&WorkflowStageDef, &str, CancellationToken) -> Result<String>,
    {
        def.validate()?;
        let mut state = store.load(run_id)?;
        validate_state_against_def(&state, def)?;

        if state.status == UnitStatus::Completed
            && state.stages.iter().all(|s| {
                matches!(s.status, UnitStatus::Completed | UnitStatus::Skipped) && s.approved
            })
        {
            let summary = "工作流已完成，无需续跑";
            on_event(WorkflowEvent::RunStarted {
                run_id: &state.run_id,
                workflow: &state.workflow_name,
                tier: state.tier,
            });
            on_event(WorkflowEvent::RunCompleted {
                run_id: &state.run_id,
                ok: true,
                summary,
            });
            return Ok(state);
        }

        if let Some(failed) = state.stages.iter().find(|s| s.status == UnitStatus::Failed) {
            bail!(
                "工作流 `{run_id}` 的阶段 `{}` 处于 failed 状态，请使用 retry 入口重试失败阶段或单元",
                failed.stage_id
            );
        }

        drive_run(
            def,
            &mut state,
            env,
            store,
            cancel,
            &mut on_event,
            &mut on_gate,
            &mut on_main_turn,
        )
        .await
    }

    /// 重置指定或全部 `Failed` 阶段/单元（级联恢复依赖已不再受阻的 `Skipped` 下游单元）并重跑，
    /// 保留全部已成功阶段与已成功 DAG 单元的成果。
    ///
    /// 定位优先级：先按完整原始 `unit_id` 精确匹配（保留含 `/` 或 `:` 的合法单元 ID），
    /// 再按 `<stage_id>:<unit_id>` 或 `<stage_id>/<unit_id>` 限定匹配（两种解释冲突时明确报错）；
    /// 无匹配的 failed 单元时回退按 failed 阶段 ID 重置。
    #[allow(clippy::too_many_arguments)]
    pub async fn retry_run<C, FEvent, FGate, FMain>(
        run_id: &str,
        target_unit: Option<&str>,
        def: &WorkflowDef,
        env: &SubagentEnv<C>,
        store: &WorkflowStore,
        cancel: CancellationToken,
        on_event: FEvent,
        on_gate: FGate,
        on_main_turn: FMain,
    ) -> Result<WorkflowRunState>
    where
        C: LlmClient,
        FEvent: FnMut(WorkflowEvent<'_>) + Send,
        FGate: FnMut(&WorkflowStageDef, &str) -> GateDecision + Send,
        FMain: AsyncFnMut(&WorkflowStageDef, &str, CancellationToken) -> Result<String>,
    {
        Self::retry_run_inner(
            run_id,
            target_unit,
            false,
            def,
            env,
            store,
            cancel,
            on_event,
            on_gate,
            on_main_turn,
        )
        .await
    }

    /// 显式强制重跑指定单元或阶段（允许重置 `Completed` 项，例如输出产物与恢复副本均丢失且经用户确认允许重跑时）。
    #[allow(clippy::too_many_arguments)]
    pub async fn retry_run_force<C, FEvent, FGate, FMain>(
        run_id: &str,
        target_unit: &str,
        def: &WorkflowDef,
        env: &SubagentEnv<C>,
        store: &WorkflowStore,
        cancel: CancellationToken,
        on_event: FEvent,
        on_gate: FGate,
        on_main_turn: FMain,
    ) -> Result<WorkflowRunState>
    where
        C: LlmClient,
        FEvent: FnMut(WorkflowEvent<'_>) + Send,
        FGate: FnMut(&WorkflowStageDef, &str) -> GateDecision + Send,
        FMain: AsyncFnMut(&WorkflowStageDef, &str, CancellationToken) -> Result<String>,
    {
        Self::retry_run_inner(
            run_id,
            Some(target_unit),
            true,
            def,
            env,
            store,
            cancel,
            on_event,
            on_gate,
            on_main_turn,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn retry_run_inner<C, FEvent, FGate, FMain>(
        run_id: &str,
        target_unit: Option<&str>,
        allow_completed: bool,
        def: &WorkflowDef,
        env: &SubagentEnv<C>,
        store: &WorkflowStore,
        cancel: CancellationToken,
        mut on_event: FEvent,
        mut on_gate: FGate,
        mut on_main_turn: FMain,
    ) -> Result<WorkflowRunState>
    where
        C: LlmClient,
        FEvent: FnMut(WorkflowEvent<'_>) + Send,
        FGate: FnMut(&WorkflowStageDef, &str) -> GateDecision + Send,
        FMain: AsyncFnMut(&WorkflowStageDef, &str, CancellationToken) -> Result<String>,
    {
        def.validate()?;
        let mut state = store.load(run_id)?;
        validate_state_against_def(&state, def)?;

        // 在清除 stage.error 之前将写产物失败标记持久化到 `.internal/artifact-pending/`，
        // 兼容历史状态文件并确保跨连续 retry、取消与 resume 均持续拒绝残留旧正式产物
        let legacy_pending_stages: Vec<(String, String)> = state
            .stages
            .iter()
            .filter(|s| {
                s.status == UnitStatus::Failed
                    && s.error
                        .as_deref()
                        .is_some_and(|e| e.starts_with(ARTIFACT_SAVE_ERR_PREFIX))
                    && s.units.first().is_some_and(|u| u.status == UnitStatus::Completed)
            })
            .filter_map(|s| {
                s.output_artifact
                    .as_ref()
                    .map(|out| (s.stage_id.clone(), out.clone()))
            })
            .collect();

        let invalidated_from = match target_unit.map(str::trim) {
            None => {
                let before = state.clone();
                let now = now_unix_secs();
                let _ = state.reset_failed_units();
                // 兼容历史冲突检查点：以剩余 Failed 为根计算阻断闭包，恢复所有不再受阻的 Skipped 单元
                let mut unskipped = false;
                for stage in &mut state.stages {
                    if stage.units.is_empty() {
                        continue;
                    }
                    let still_blocked = compute_blocked_unit_ids(&stage.units, false);
                    if unskip_unblocked_units(&mut stage.units, &still_blocked, now) {
                        stage.status = UnitStatus::Pending;
                        stage.error = None;
                        stage.updated_at_secs = now;
                        unskipped = true;
                    }
                }
                if unskipped {
                    mark_state_ready_to_resume(&mut state, now);
                }
                if state == before {
                    bail!("工作流 `{run_id}` 没有可重试的 failed 阶段或单元");
                }
                None
            }
            Some("") => bail!("retry 目标单元或阶段 ID 不能为空"),
            Some(target) => reset_targeted_for_rerun(&mut state, target, allow_completed, def)?,
        };

        // 仅对未被强制重跑失效的阶段落盘持久化 pending 标记，防止清错后丢失不可信状态
        for (stage_id, output_name) in &legacy_pending_stages {
            let was_invalidated = invalidated_from.is_some_and(|from_idx| {
                state.stages[from_idx..]
                    .iter()
                    .any(|s| s.stage_id == *stage_id)
            });
            if !was_invalidated {
                write_internal_file(
                    store,
                    &state.run_id,
                    INTERNAL_KIND_ARTIFACT_PENDING,
                    stage_id,
                    output_name,
                )?;
            }
        }

        // 严格先持久化新状态，再清理被失效阶段的旧产物与内部元数据，避免保存失败时误删有效成果
        store.save(&state)?;
        if let Some(from_idx) = invalidated_from {
            cleanup_invalidated_stage_files(store, &state, from_idx);
        }

        drive_run(
            def,
            &mut state,
            env,
            store,
            cancel,
            &mut on_event,
            &mut on_gate,
            &mut on_main_turn,
        )
        .await
    }
}

#[allow(clippy::too_many_arguments)]
async fn drive_run<C, FEvent, FGate, FMain>(
    def: &WorkflowDef,
    state: &mut WorkflowRunState,
    env: &SubagentEnv<C>,
    store: &WorkflowStore,
    cancel: CancellationToken,
    on_event: &mut FEvent,
    on_gate: &mut FGate,
    on_main_turn: &mut FMain,
) -> Result<WorkflowRunState>
where
    C: LlmClient,
    FEvent: FnMut(WorkflowEvent<'_>) + Send,
    FGate: FnMut(&WorkflowStageDef, &str) -> GateDecision + Send,
    FMain: AsyncFnMut(&WorkflowStageDef, &str, CancellationToken) -> Result<String>,
{
    let stage_def_map: HashMap<&str, &WorkflowStageDef> = def
        .stages
        .iter()
        .map(|stage| (stage.id.as_str(), stage))
        .collect();
    let total_stages = state.stages.len();

    // 以最小权限只读放行当前 run 的 artifacts 目录，确保截断后的完整产物可由子代理按需 read_file 补读
    // （手动组装字段克隆以避免 `#[derive(Clone)]` 对 `C: Clone` 的多余约束）
    let artifacts_dir = store.artifacts_dir(&state.run_id)?;
    let mut run_tools = env.tools.clone();
    run_tools.add_extra_read_dir(artifacts_dir);
    let run_env = SubagentEnv {
        client: Arc::clone(&env.client),
        tools: run_tools,
        roles: Arc::clone(&env.roles),
        config: Arc::clone(&env.config),
        active_connection: env.active_connection.clone(),
        permissions: env.permissions.clone(),
        allowed_tools: env.allowed_tools.clone(),
        mode: env.mode,
        session_id: env.session_id.clone(),
        subagents_dir: env.subagents_dir.clone(),
        project_guide: env.project_guide.clone(),
        skills: Arc::clone(&env.skills),
        mcp: Arc::clone(&env.mcp),
        hooks: Arc::clone(&env.hooks),
        checkpoints: env.checkpoints.as_ref().map(Arc::clone),
        worktrees: env.worktrees.as_ref().map(Arc::clone),
    };

    on_event(WorkflowEvent::RunStarted {
        run_id: &state.run_id,
        workflow: &state.workflow_name,
        tier: state.tier,
    });

    for stage_idx in 0..total_stages {
        let stage_id = state.stages[stage_idx].stage_id.clone();
        let stage_def = *stage_def_map
            .get(stage_id.as_str())
            .with_context(|| format!("工作流 `{}` 缺少阶段定义 `{stage_id}`", def.name))?;

        // 已完成阶段跳过重跑；但若门禁尚未确认（!approved），必须从持久化产物/摘要恢复预览并重新触发门禁
        if state.stages[stage_idx].status == UnitStatus::Completed {
            if !state.stages[stage_idx].approved {
                let preview = match load_stage_artifact_preview(
                    store,
                    &state.run_id,
                    stage_def,
                    &state.stages[stage_idx],
                ) {
                    Ok(p) => p,
                    Err(err) => {
                        let summary = format!(
                            "阶段 `{stage_id}` 待人工确认，但无法恢复门禁预览（保持待审批状态）: {err:#}"
                        );
                        let short = truncate_utf8(&summary, MAX_RUN_SUMMARY_BYTES);
                        on_event(WorkflowEvent::RunCompleted {
                            run_id: &state.run_id,
                            ok: false,
                            summary: &short,
                        });
                        return Err(err.context(summary));
                    }
                };
                let paused = handle_stage_gate(
                    state,
                    stage_idx,
                    stage_def,
                    &preview,
                    store,
                    on_event,
                    on_gate,
                )?;
                if paused {
                    return Ok(state.clone());
                }
            }
            continue;
        }
        if state.stages[stage_idx].status == UnitStatus::Skipped {
            continue;
        }

        if cancel.is_cancelled() {
            state.status = UnitStatus::Pending;
            state.current_stage_index = stage_idx;
            state.updated_at_secs = now_unix_secs();
            store.save(state)?;
            let summary = format!("工作流已在阶段 `{stage_id}` 开始前取消，可稍后 resume");
            on_event(WorkflowEvent::RunCompleted {
                run_id: &state.run_id,
                ok: false,
                summary: &summary,
            });
            return Ok(state.clone());
        }

        state.status = UnitStatus::Running;
        state.current_stage_index = stage_idx;
        state.updated_at_secs = now_unix_secs();
        state.stages[stage_idx].status = UnitStatus::Running;
        state.stages[stage_idx].error = None;
        state.stages[stage_idx].updated_at_secs = state.updated_at_secs;
        store.save(state)?;

        on_event(WorkflowEvent::StageStarted {
            stage_id: &stage_def.id,
            title: &stage_def.title,
            index: stage_idx,
            total: total_stages,
        });

        let prev_gate_note = if stage_idx > 0 {
            let prev_id = &state.stages[stage_idx - 1].stage_id;
            match read_internal_file(store, &state.run_id, INTERNAL_KIND_GATE_NOTE, prev_id) {
                Ok(note) => note,
                Err(err) => {
                    return fail_stage_and_persist(
                        state,
                        stage_idx,
                        &stage_def.id,
                        format!("读取前一阶段门禁意见失败: {err:#}"),
                        None,
                        store,
                        on_event,
                    );
                }
            }
        } else {
            None
        };

        let dag_consumer =
            find_downstream_dag_consumer(stage_idx, stage_def, &state.stages, &stage_def_map);

        let stage_res = match stage_def.kind {
            WorkflowStageKind::Subagent => {
                execute_subagent_stage(
                    state,
                    stage_idx,
                    stage_def,
                    prev_gate_note.as_deref(),
                    dag_consumer.as_ref(),
                    &run_env,
                    store,
                    cancel.clone(),
                    on_event,
                )
                .await
            }
            WorkflowStageKind::MainTurn => {
                execute_main_turn_stage(
                    state,
                    stage_idx,
                    stage_def,
                    prev_gate_note.as_deref(),
                    dag_consumer.as_ref(),
                    store,
                    cancel.clone(),
                    on_main_turn,
                )
                .await
            }
            WorkflowStageKind::DagWave => {
                execute_dag_wave_stage(
                    state,
                    stage_idx,
                    stage_def,
                    prev_gate_note.as_deref(),
                    &run_env,
                    store,
                    cancel.clone(),
                    on_event,
                )
                .await
            }
        };

        let outcome = match stage_res {
            Ok(out) => out,
            Err(StageExecError::SaveStateFailed(err)) => {
                let summary = format!("阶段 `{}` 持久化运行状态失败：{err:#}", stage_def.id);
                let short = truncate_utf8(&summary, MAX_RUN_SUMMARY_BYTES);
                on_event(WorkflowEvent::StageCompleted {
                    stage_id: &stage_def.id,
                    ok: false,
                    artifact_path: None,
                });
                on_event(WorkflowEvent::RunCompleted {
                    run_id: &state.run_id,
                    ok: false,
                    summary: &short,
                });
                return Err(err.context(summary));
            }
            Err(StageExecError::StageFailed(err)) => StageOutcome::Failed {
                error: format!("{err:#}"),
                artifact_path: None,
            },
        };

        match outcome {
            StageOutcome::Completed {
                artifact_path,
                artifact_content,
            } => {
                // 未声明 output_artifact 的审批阶段仍需持久化可恢复的门禁预览（置于独立内部目录，避免冲突）
                if stage_def.require_approval
                    && stage_def.output_artifact.is_none()
                    && let Err(err) = write_internal_file(
                        store,
                        &state.run_id,
                        INTERNAL_KIND_GATE_PREVIEW,
                        &stage_def.id,
                        &build_gate_preview(&artifact_content),
                    )
                {
                    return fail_stage_and_persist(
                        state,
                        stage_idx,
                        &stage_def.id,
                        format!(
                            "{ARTIFACT_SAVE_ERR_PREFIX} `.internal/gate-preview/{}.md` 失败：{err:#}",
                            stage_def.id
                        ),
                        artifact_path,
                        store,
                        on_event,
                    );
                }

                let now = now_unix_secs();
                state.stages[stage_idx].status = UnitStatus::Completed;
                state.stages[stage_idx].approved = !stage_def.require_approval;
                state.stages[stage_idx].error = None;
                state.stages[stage_idx].updated_at_secs = now;
                state.updated_at_secs = now;
                if !stage_def.require_approval {
                    state.current_stage_index = (stage_idx + 1).min(total_stages.saturating_sub(1));
                }
                store.save(state)?;

                on_event(WorkflowEvent::StageCompleted {
                    stage_id: &stage_def.id,
                    ok: true,
                    artifact_path: artifact_path.as_deref(),
                });

                if stage_def.require_approval {
                    let preview = build_gate_preview(&artifact_content);
                    let paused = handle_stage_gate(
                        state,
                        stage_idx,
                        stage_def,
                        &preview,
                        store,
                        on_event,
                        on_gate,
                    )?;
                    if paused {
                        return Ok(state.clone());
                    }
                }
            }
            StageOutcome::Cancelled { summary } => {
                let now = now_unix_secs();
                state.stages[stage_idx].status = UnitStatus::Pending;
                state.stages[stage_idx].error = None;
                state.stages[stage_idx].updated_at_secs = now;
                state.status = UnitStatus::Pending;
                state.current_stage_index = stage_idx;
                state.updated_at_secs = now;
                store.save(state)?;

                on_event(WorkflowEvent::StageCompleted {
                    stage_id: &stage_def.id,
                    ok: false,
                    artifact_path: None,
                });
                let short = truncate_utf8(&summary, MAX_RUN_SUMMARY_BYTES);
                on_event(WorkflowEvent::RunCompleted {
                    run_id: &state.run_id,
                    ok: false,
                    summary: &short,
                });
                return Ok(state.clone());
            }
            StageOutcome::Failed {
                error,
                artifact_path,
            } => {
                return fail_stage_and_persist(
                    state,
                    stage_idx,
                    &stage_def.id,
                    error,
                    artifact_path,
                    store,
                    on_event,
                );
            }
            StageOutcome::ArtifactSaveFailed {
                artifact_name,
                error,
            } => {
                let msg = format!(
                    "{ARTIFACT_SAVE_ERR_PREFIX} `{artifact_name}` 失败（执行单元已完成，避免重复副作用未自动重跑）：{error:#}"
                );
                return fail_stage_and_persist(
                    state,
                    stage_idx,
                    &stage_def.id,
                    msg,
                    None,
                    store,
                    on_event,
                );
            }
        }
    }

    let now = now_unix_secs();
    state.status = UnitStatus::Completed;
    state.current_stage_index = total_stages.saturating_sub(1);
    state.updated_at_secs = now;
    store.save(state)?;

    let summary = format!(
        "工作流 `{}`（{} 档）共 {} 个阶段全部完成",
        state.workflow_name,
        state.tier.as_str(),
        total_stages
    );
    on_event(WorkflowEvent::RunCompleted {
        run_id: &state.run_id,
        ok: true,
        summary: &summary,
    });
    Ok(state.clone())
}

enum StageExecError {
    SaveStateFailed(anyhow::Error),
    StageFailed(anyhow::Error),
}

enum StageOutcome {
    Completed {
        artifact_path: Option<PathBuf>,
        artifact_content: String,
    },
    Cancelled {
        summary: String,
    },
    Failed {
        error: String,
        artifact_path: Option<PathBuf>,
    },
    ArtifactSaveFailed {
        artifact_name: String,
        error: anyhow::Error,
    },
}

fn fail_stage_and_persist<FEvent>(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    stage_id: &str,
    error: String,
    artifact_path: Option<PathBuf>,
    store: &WorkflowStore,
    on_event: &mut FEvent,
) -> Result<WorkflowRunState>
where
    FEvent: FnMut(WorkflowEvent<'_>) + Send,
{
    let now = now_unix_secs();
    let short_err = truncate_utf8(&error, MAX_UNIT_ERROR_BYTES);
    state.stages[stage_idx].status = UnitStatus::Failed;
    state.stages[stage_idx].error = Some(short_err.clone());
    state.stages[stage_idx].updated_at_secs = now;
    state.status = UnitStatus::Failed;
    state.current_stage_index = stage_idx;
    state.updated_at_secs = now;

    let save_res = store.save(state);
    on_event(WorkflowEvent::StageCompleted {
        stage_id,
        ok: false,
        artifact_path: artifact_path.as_deref(),
    });
    let summary = format!("阶段 `{stage_id}` 失败：{short_err}");
    let short_summary = truncate_utf8(&summary, MAX_RUN_SUMMARY_BYTES);
    on_event(WorkflowEvent::RunCompleted {
        run_id: &state.run_id,
        ok: false,
        summary: &short_summary,
    });

    if let Err(save_err) = save_res {
        return Err(save_err.context(format!("保存失败状态时出错（原错误：{short_err}）")));
    }
    Ok(state.clone())
}

fn handle_stage_gate<FEvent, FGate>(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    artifact_preview: &str,
    store: &WorkflowStore,
    on_event: &mut FEvent,
    on_gate: &mut FGate,
) -> Result<bool>
where
    FEvent: FnMut(WorkflowEvent<'_>) + Send,
    FGate: FnMut(&WorkflowStageDef, &str) -> GateDecision + Send,
{
    on_event(WorkflowEvent::StageGatePrompt {
        stage_id: &stage_def.id,
        title: &stage_def.title,
        artifact_preview,
    });

    match on_gate(stage_def, artifact_preview) {
        GateDecision::Proceed => {
            let now = now_unix_secs();
            state.stages[stage_idx].approved = true;
            state.stages[stage_idx].updated_at_secs = now;
            state.current_stage_index = (stage_idx + 1).min(state.stages.len().saturating_sub(1));
            state.updated_at_secs = now;
            store.save(state)?;
            Ok(false)
        }
        GateDecision::Modify(note) => {
            let trimmed = note.trim();
            if !trimmed.is_empty() {
                write_internal_file(
                    store,
                    &state.run_id,
                    INTERNAL_KIND_GATE_NOTE,
                    &stage_def.id,
                    trimmed,
                )?;
            }
            let now = now_unix_secs();
            state.stages[stage_idx].approved = true;
            state.stages[stage_idx].updated_at_secs = now;
            state.current_stage_index = (stage_idx + 1).min(state.stages.len().saturating_sub(1));
            state.updated_at_secs = now;
            store.save(state)?;
            Ok(false)
        }
        GateDecision::Abort => {
            let now = now_unix_secs();
            state.stages[stage_idx].approved = false;
            state.stages[stage_idx].updated_at_secs = now;
            state.status = UnitStatus::Pending;
            state.current_stage_index = stage_idx;
            state.updated_at_secs = now;
            store.save(state)?;

            let summary = format!(
                "已在阶段 `{}` 的人工确认门禁处暂停，可通过 resume 续跑",
                stage_def.id
            );
            on_event(WorkflowEvent::RunCompleted {
                run_id: &state.run_id,
                ok: false,
                summary: &summary,
            });
            Ok(true)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_subagent_stage<C, FEvent>(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    prev_gate_note: Option<&str>,
    dag_consumer: Option<&DagConsumerHint>,
    env: &SubagentEnv<C>,
    store: &WorkflowStore,
    cancel: CancellationToken,
    on_event: &mut FEvent,
) -> std::result::Result<StageOutcome, StageExecError>
where
    C: LlmClient,
    FEvent: FnMut(WorkflowEvent<'_>) + Send,
{
    // 若单元此前已执行成功但仅输出产物保存失败，优先从产物或轨迹恢复，避免重复触发副作用
    if let Some(unit) = state.stages[stage_idx].units.first().cloned()
        && unit.status == UnitStatus::Completed
    {
        return recover_completed_single_stage(state, stage_def, &unit, dag_consumer, store);
    }

    let role = stage_def
        .role
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .with_context(|| format!("subagent 阶段 `{}` 缺少 role 配置", stage_def.id))
        .map_err(StageExecError::StageFailed)?
        .to_string();

    let prompt = render_stage_prompt(
        store,
        &state.run_id,
        &state.task,
        stage_def,
        prev_gate_note,
        dag_consumer,
        MAX_INJECTED_ARTIFACT_BYTES,
    )
    .map_err(StageExecError::StageFailed)?;

    let next_attempt = state.stages[stage_idx]
        .units
        .first()
        .map_or(1, |u| u.attempt.saturating_add(1));
    let now = now_unix_secs();
    state.stages[stage_idx].units = vec![UnitRunState {
        unit_id: stage_def.id.clone(),
        title: stage_def.title.clone(),
        role: Some(role.clone()),
        depends_on: Vec::new(),
        owned_paths: Vec::new(),
        status: UnitStatus::Running,
        attempt: next_attempt,
        trace_path: None,
        summary: None,
        error: None,
        modified_files: Vec::new(),
        updated_at_secs: now,
    }];
    state.updated_at_secs = now;
    store.save(state).map_err(StageExecError::SaveStateFailed)?;

    let spec = SubagentSpec {
        task_id: stage_def.id.clone(),
        role,
        prompt,
        max_steps: None,
        isolation: AgentIsolation::Auto,
        owned_paths: Vec::new(),
        depends_on: Vec::new(),
    };

    let stage_id_ref = stage_def.id.as_str();
    let report = subagent::run_subagent(env, spec, cancel, |prog| {
        if let Some(summary) = format_subagent_progress(&prog, None) {
            on_event(WorkflowEvent::UnitProgress {
                stage_id: stage_id_ref,
                summary: &summary,
            });
        }
    })
    .await;

    let report = match report {
        Ok(r) => r,
        Err(err) => {
            let err_msg = format!("{err:#}");
            update_single_stage_unit_error(state, stage_idx, &err_msg);
            return Ok(StageOutcome::Failed {
                error: err_msg,
                artifact_path: None,
            });
        }
    };

    let now = now_unix_secs();
    let status = match report.status {
        SubagentStatus::Completed => UnitStatus::Completed,
        SubagentStatus::Cancelled => UnitStatus::Pending,
        SubagentStatus::Failed | SubagentStatus::MaxStepsReached => UnitStatus::Failed,
    };
    let error_text = if status == UnitStatus::Failed {
        Some(truncate_utf8(
            &format_report_error(&report),
            MAX_UNIT_ERROR_BYTES,
        ))
    } else {
        None
    };

    if let Some(unit) = state.stages[stage_idx].units.first_mut() {
        unit.status = status;
        unit.trace_path = Some(report.trace_path.clone());
        unit.summary = Some(truncate_utf8(&report.summary, MAX_UNIT_SUMMARY_BYTES));
        unit.error = error_text.clone();
        unit.modified_files = report.modified_files.clone();
        unit.updated_at_secs = now;
    }

    match report.status {
        SubagentStatus::Completed => {
            let artifact_content = if let Some(hint) = dag_consumer {
                match ensure_dag_contract_in_artifact(
                    &report.summary,
                    Some(&report.trace_path),
                    &hint.default_role,
                ) {
                    Ok(content) => content,
                    Err(err) if hint.strict => {
                        let msg = format!(
                            "规划阶段 `{}` 产物缺少可解析的 DAG 执行单元契约：{err:#}",
                            stage_def.id
                        );
                        update_single_stage_unit_error(state, stage_idx, &msg);
                        return Ok(StageOutcome::Failed {
                            error: msg,
                            artifact_path: None,
                        });
                    }
                    // 多输入候选场景下允许非规划阶段保留普通文本，由下游 DagWave 在全部候选中解析
                    Err(_) => report.summary.clone(),
                }
            } else {
                report.summary.clone()
            };

            if let Some(unit) = state.stages[stage_idx].units.first_mut() {
                unit.summary = Some(truncate_utf8(&artifact_content, MAX_UNIT_SUMMARY_BYTES));
            }

            let artifact_path = if let Some(output_name) = &stage_def.output_artifact {
                match store.write_artifact(&state.run_id, output_name, &artifact_content) {
                    Ok(path) => {
                        remove_internal_file(
                            store,
                            &state.run_id,
                            INTERNAL_KIND_ARTIFACT_PENDING,
                            &stage_def.id,
                        );
                        Some(path)
                    }
                    Err(err) => {
                        let _ = write_internal_file(
                            store,
                            &state.run_id,
                            INTERNAL_KIND_ARTIFACT_PENDING,
                            &stage_def.id,
                            output_name,
                        );
                        let _ = write_internal_recover(
                            store,
                            &state.run_id,
                            &stage_def.id,
                            &artifact_content,
                        );
                        return Ok(StageOutcome::ArtifactSaveFailed {
                            artifact_name: output_name.clone(),
                            error: err,
                        });
                    }
                }
            } else {
                None
            };
            Ok(StageOutcome::Completed {
                artifact_path,
                artifact_content,
            })
        }
        SubagentStatus::Cancelled => Ok(StageOutcome::Cancelled {
            summary: format!("阶段 `{}` 已取消，可稍后 resume", stage_def.id),
        }),
        SubagentStatus::Failed | SubagentStatus::MaxStepsReached => Ok(StageOutcome::Failed {
            error: error_text.unwrap_or_else(|| "子代理执行失败".to_string()),
            artifact_path: None,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_main_turn_stage<FMain>(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    prev_gate_note: Option<&str>,
    dag_consumer: Option<&DagConsumerHint>,
    store: &WorkflowStore,
    cancel: CancellationToken,
    on_main_turn: &mut FMain,
) -> std::result::Result<StageOutcome, StageExecError>
where
    FMain: AsyncFnMut(&WorkflowStageDef, &str, CancellationToken) -> Result<String>,
{
    if let Some(unit) = state.stages[stage_idx].units.first().cloned()
        && unit.status == UnitStatus::Completed
    {
        return recover_completed_single_stage(state, stage_def, &unit, dag_consumer, store);
    }

    let prompt = render_stage_prompt(
        store,
        &state.run_id,
        &state.task,
        stage_def,
        prev_gate_note,
        dag_consumer,
        MAX_INJECTED_ARTIFACT_BYTES,
    )
    .map_err(StageExecError::StageFailed)?;

    let next_attempt = state.stages[stage_idx]
        .units
        .first()
        .map_or(1, |u| u.attempt.saturating_add(1));
    let now = now_unix_secs();
    state.stages[stage_idx].units = vec![UnitRunState {
        unit_id: stage_def.id.clone(),
        title: stage_def.title.clone(),
        role: stage_def.role.clone(),
        depends_on: Vec::new(),
        owned_paths: Vec::new(),
        status: UnitStatus::Running,
        attempt: next_attempt,
        trace_path: None,
        summary: None,
        error: None,
        modified_files: Vec::new(),
        updated_at_secs: now,
    }];
    state.updated_at_secs = now;
    store.save(state).map_err(StageExecError::SaveStateFailed)?;

    match on_main_turn(stage_def, &prompt, cancel.clone()).await {
        Ok(output) => {
            if cancel.is_cancelled() {
                if let Some(unit) = state.stages[stage_idx].units.first_mut() {
                    unit.status = UnitStatus::Pending;
                    unit.updated_at_secs = now_unix_secs();
                }
                return Ok(StageOutcome::Cancelled {
                    summary: format!("阶段 `{}` 已取消，可稍后 resume", stage_def.id),
                });
            }

            let artifact_content = if let Some(hint) = dag_consumer {
                match ensure_dag_contract_in_artifact(&output, None, &hint.default_role) {
                    Ok(content) => content,
                    Err(err) if hint.strict => {
                        let msg = format!(
                            "规划阶段 `{}` 产物缺少可解析的 DAG 执行单元契约：{err:#}",
                            stage_def.id
                        );
                        update_single_stage_unit_error(state, stage_idx, &msg);
                        return Ok(StageOutcome::Failed {
                            error: msg,
                            artifact_path: None,
                        });
                    }
                    Err(_) => output,
                }
            } else {
                output
            };

            if let Some(unit) = state.stages[stage_idx].units.first_mut() {
                unit.status = UnitStatus::Completed;
                unit.summary = Some(truncate_utf8(&artifact_content, MAX_UNIT_SUMMARY_BYTES));
                unit.error = None;
                unit.updated_at_secs = now_unix_secs();
            }

            let artifact_path = if let Some(output_name) = &stage_def.output_artifact {
                match store.write_artifact(&state.run_id, output_name, &artifact_content) {
                    Ok(path) => {
                        remove_internal_file(
                            store,
                            &state.run_id,
                            INTERNAL_KIND_ARTIFACT_PENDING,
                            &stage_def.id,
                        );
                        Some(path)
                    }
                    Err(err) => {
                        let _ = write_internal_file(
                            store,
                            &state.run_id,
                            INTERNAL_KIND_ARTIFACT_PENDING,
                            &stage_def.id,
                            output_name,
                        );
                        let _ = write_internal_recover(
                            store,
                            &state.run_id,
                            &stage_def.id,
                            &artifact_content,
                        );
                        return Ok(StageOutcome::ArtifactSaveFailed {
                            artifact_name: output_name.clone(),
                            error: err,
                        });
                    }
                }
            } else {
                None
            };
            Ok(StageOutcome::Completed {
                artifact_path,
                artifact_content,
            })
        }
        Err(err) => {
            if cancel.is_cancelled() || crate::llm::is_cancelled_error(&err) {
                if let Some(unit) = state.stages[stage_idx].units.first_mut() {
                    unit.status = UnitStatus::Pending;
                    unit.updated_at_secs = now_unix_secs();
                }
                return Ok(StageOutcome::Cancelled {
                    summary: format!("阶段 `{}` 已取消，可稍后 resume", stage_def.id),
                });
            }

            let err_msg = format!("{err:#}");
            update_single_stage_unit_error(state, stage_idx, &err_msg);
            Ok(StageOutcome::Failed {
                error: err_msg,
                artifact_path: None,
            })
        }
    }
}

fn recover_completed_single_stage(
    state: &WorkflowRunState,
    stage_def: &WorkflowStageDef,
    unit: &UnitRunState,
    dag_consumer: Option<&DagConsumerHint>,
    store: &WorkflowStore,
) -> std::result::Result<StageOutcome, StageExecError> {
    if let Some(output_name) = &stage_def.output_artifact {
        // 1) 优先刷写独立内部目录中属于当前尝试的未落盘恢复副本，绝不因残留旧正式产物而静默回退到旧结果
        if let Some(recovered) =
            read_internal_file(store, &state.run_id, INTERNAL_KIND_RECOVER, &stage_def.id)
                .map_err(StageExecError::StageFailed)?
        {
            return match store.write_artifact(&state.run_id, output_name, &recovered) {
                Ok(path) => {
                    remove_internal_file(store, &state.run_id, INTERNAL_KIND_RECOVER, &stage_def.id);
                    remove_internal_file(
                        store,
                        &state.run_id,
                        INTERNAL_KIND_ARTIFACT_PENDING,
                        &stage_def.id,
                    );
                    Ok(StageOutcome::Completed {
                        artifact_path: Some(path),
                        artifact_content: recovered,
                    })
                }
                Err(err) => Ok(StageOutcome::ArtifactSaveFailed {
                    artifact_name: output_name.clone(),
                    error: err,
                }),
            };
        }

        // 2) 子代理阶段若有完整轨迹，优先从本轮轨迹重建（避免写产物与恢复副本双失败时误信旧正式文件）
        if stage_def.kind == WorkflowStageKind::Subagent
            && let Some(trace_path) = &unit.trace_path
            && let Some(raw_assistant) = extract_last_assistant_content_from_trace(trace_path)
        {
            let recovered = extract_handoff_summary_or_raw(&raw_assistant);
            let content = if let Some(hint) = dag_consumer {
                match ensure_dag_contract_in_artifact(
                    &recovered,
                    Some(trace_path),
                    &hint.default_role,
                ) {
                    Ok(c) => c,
                    Err(err) if hint.strict => {
                        return Err(StageExecError::StageFailed(err));
                    }
                    Err(_) => recovered,
                }
            } else {
                recovered
            };
            return match store.write_artifact(&state.run_id, output_name, &content) {
                Ok(path) => {
                    remove_internal_file(
                        store,
                        &state.run_id,
                        INTERNAL_KIND_ARTIFACT_PENDING,
                        &stage_def.id,
                    );
                    Ok(StageOutcome::Completed {
                        artifact_path: Some(path),
                        artifact_content: content,
                    })
                }
                Err(err) => Ok(StageOutcome::ArtifactSaveFailed {
                    artifact_name: output_name.clone(),
                    error: err,
                }),
            };
        }

        // 3) 持久化 pending 标记存在时严禁信任磁盘残留的旧正式文件（跨连续 retry、取消与 resume 持续生效）
        let pending_marker = read_internal_file(
            store,
            &state.run_id,
            INTERNAL_KIND_ARTIFACT_PENDING,
            &stage_def.id,
        )
        .map_err(StageExecError::StageFailed)?
        .is_some();
        if pending_marker {
            return Ok(StageOutcome::Failed {
                error: format!(
                    "{ARTIFACT_SAVE_ERR_PREFIX} `{output_name}` 后仍缺少恢复副本，无法证明磁盘现有文件属于当前尝试；为避免复用旧产物未自动完成，请确认后调用 retry_run_force"
                ),
                artifact_path: None,
            });
        }

        match read_optional_artifact(store, &state.run_id, output_name)
            .map_err(StageExecError::StageFailed)?
        {
            Some(existing) => {
                let path = store
                    .artifacts_dir(&state.run_id)
                    .map_err(StageExecError::StageFailed)?
                    .join(output_name);
                return Ok(StageOutcome::Completed {
                    artifact_path: Some(path),
                    artifact_content: existing,
                });
            }
            None => {
                return Ok(StageOutcome::Failed {
                    error: format!(
                        "单元 `{}` 已完成执行，但输出产物 `{output_name}` 与恢复副本均缺失；为避免重复副作用未自动重跑，如确认允许重跑请调用 retry_run_force",
                        unit.unit_id
                    ),
                    artifact_path: None,
                });
            }
        }
    }

    let preview = read_internal_file(
        store,
        &state.run_id,
        INTERNAL_KIND_GATE_PREVIEW,
        &stage_def.id,
    )
    .map_err(StageExecError::StageFailed)?
    .or_else(|| unit.summary.clone())
    .unwrap_or_default();
    Ok(StageOutcome::Completed {
        artifact_path: None,
        artifact_content: preview,
    })
}

#[allow(clippy::too_many_arguments)]
async fn execute_dag_wave_stage<C, FEvent>(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    prev_gate_note: Option<&str>,
    env: &SubagentEnv<C>,
    store: &WorkflowStore,
    cancel: CancellationToken,
    on_event: &mut FEvent,
) -> std::result::Result<StageOutcome, StageExecError>
where
    C: LlmClient,
    FEvent: FnMut(WorkflowEvent<'_>) + Send,
{
    let default_role = stage_def
        .role
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("worker");

    let parsed_units =
        match load_and_parse_dag_units(store, &state.run_id, stage_def, default_role) {
            Ok(units) => units,
            Err(err) => {
                return Ok(StageOutcome::Failed {
                    error: format!("解析 DAG 执行单元失败: {err:#}"),
                    artifact_path: None,
                });
            }
        };

    if state.stages[stage_idx].units.is_empty() {
        let now = now_unix_secs();
        state.stages[stage_idx].units = parsed_units
            .iter()
            .map(|u| UnitRunState {
                unit_id: u.unit_id.clone(),
                title: u.title.clone(),
                role: Some(u.role.clone()),
                depends_on: u.depends_on.clone(),
                owned_paths: u.owned_paths.clone(),
                status: UnitStatus::Pending,
                attempt: 0,
                trace_path: None,
                summary: None,
                error: None,
                modified_files: Vec::new(),
                updated_at_secs: now,
            })
            .collect();
        state.updated_at_secs = now;
        store.save(state).map_err(StageExecError::SaveStateFailed)?;
    }

    if let Some(early_fail) = run_pending_dag_waves(
        state,
        stage_idx,
        stage_def,
        &parsed_units,
        prev_gate_note,
        env,
        store,
        &cancel,
        on_event,
    )
    .await?
    {
        return Ok(early_fail);
    }

    finalize_dag_stage_outcome(state, stage_idx, stage_def, store, &cancel)
}

#[allow(clippy::too_many_arguments)]
async fn run_pending_dag_waves<C, FEvent>(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    parsed_units: &[ParsedDagUnit],
    prev_gate_note: Option<&str>,
    env: &SubagentEnv<C>,
    store: &WorkflowStore,
    cancel: &CancellationToken,
    on_event: &mut FEvent,
) -> std::result::Result<Option<StageOutcome>, StageExecError>
where
    C: LlmClient,
    FEvent: FnMut(WorkflowEvent<'_>) + Send,
{
    let (specs, original_deps_by_id) =
        match prepare_runnable_dag_specs(state, stage_idx, stage_def, parsed_units, prev_gate_note, store)? {
            PreparedDagSpecs::Empty => return Ok(None),
            PreparedDagSpecs::Invalid(error) => {
                return Ok(Some(StageOutcome::Failed {
                    error,
                    artifact_path: None,
                }));
            }
            PreparedDagSpecs::Ready(specs, deps) => (specs, deps),
        };

    // 复用 subagent 单一真值源对完整待执行 DAG 执行拓扑分层与全波次静态预检
    let waves = match subagent::preflight_subagent_dag(env, &specs) {
        Ok(w) => w,
        Err(err) => {
            return Ok(Some(StageOutcome::Failed {
                error: format!("DAG 全图预检失败: {err:#}"),
                artifact_path: None,
            }));
        }
    };
    let total_waves = waves.len();
    let mut paused_by_conflict = false;
    let mut preflight_error: Option<String> = None;

    for (wave_idx, wave_spec_indices) in waves.iter().enumerate() {
        if cancel.is_cancelled() || paused_by_conflict {
            break;
        }
        let wave_num = wave_idx + 1;
        let ready_specs = filter_ready_wave_specs(
            state,
            stage_idx,
            &specs,
            wave_spec_indices,
            &original_deps_by_id,
            store,
        )?;
        if ready_specs.is_empty() {
            continue;
        }

        match execute_single_dag_wave(
            state,
            stage_idx,
            stage_def,
            wave_num,
            total_waves,
            ready_specs,
            env,
            store,
            cancel,
            on_event,
        )
        .await?
        {
            WaveStepResult::Clean => {}
            WaveStepResult::PausedByConflict => paused_by_conflict = true,
            WaveStepResult::DispatchError(err_msg) => {
                preflight_error = Some(err_msg);
                break;
            }
        }
    }

    if let Some(err_msg) = preflight_error {
        let report_text = format_wave_report(stage_def, &state.stages[stage_idx].units);
        let artifact_path = stage_def
            .output_artifact
            .as_deref()
            .and_then(|name| store.write_artifact(&state.run_id, name, &report_text).ok());
        return Ok(Some(StageOutcome::Failed {
            error: err_msg,
            artifact_path,
        }));
    }
    Ok(None)
}

enum PreparedDagSpecs {
    Empty,
    Invalid(String),
    Ready(Vec<SubagentSpec>, HashMap<String, Vec<String>>),
}

fn prepare_runnable_dag_specs(
    state: &WorkflowRunState,
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    parsed_units: &[ParsedDagUnit],
    prev_gate_note: Option<&str>,
    store: &WorkflowStore,
) -> std::result::Result<PreparedDagSpecs, StageExecError> {
    let parsed_by_id: HashMap<&str, &ParsedDagUnit> = parsed_units
        .iter()
        .map(|u| (u.unit_id.as_str(), u))
        .collect();
    let completed_ids: BTreeSet<String> = state.stages[stage_idx]
        .units
        .iter()
        .filter(|u| u.status == UnitStatus::Completed)
        .map(|u| u.unit_id.clone())
        .collect();
    let blocked_ids = compute_blocked_unit_ids(&state.stages[stage_idx].units, true);
    let runnable_indices: Vec<usize> = state.stages[stage_idx]
        .units
        .iter()
        .enumerate()
        .filter_map(|(idx, unit)| {
            if matches!(unit.status, UnitStatus::Pending | UnitStatus::Running)
                && !blocked_ids.contains(&unit.unit_id)
            {
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    if runnable_indices.is_empty() {
        return Ok(PreparedDagSpecs::Empty);
    }

    let artifact_refs = collect_unit_artifact_refs(
        store,
        &state.run_id,
        stage_def,
        MAX_UNIT_ARTIFACT_PREVIEW_BYTES,
    )
    .map_err(StageExecError::StageFailed)?;
    let runnable_id_set: BTreeSet<String> = runnable_indices
        .iter()
        .map(|&i| state.stages[stage_idx].units[i].unit_id.clone())
        .collect();

    let mut specs = Vec::with_capacity(runnable_indices.len());
    let mut original_deps_by_id = HashMap::with_capacity(runnable_indices.len());
    for &unit_idx in &runnable_indices {
        let unit_state = &state.stages[stage_idx].units[unit_idx];
        let Some(parsed) = parsed_by_id.get(unit_state.unit_id.as_str()) else {
            return Ok(PreparedDagSpecs::Invalid(format!(
                "上游产物中找不到待执行 DAG 单元 `{}`",
                unit_state.unit_id
            )));
        };
        let remaining_deps: Vec<String> = unit_state
            .depends_on
            .iter()
            .filter(|dep| !completed_ids.contains(*dep))
            .cloned()
            .collect();
        if let Some(missing_dep) = remaining_deps
            .iter()
            .find(|dep| !runnable_id_set.contains(*dep))
        {
            return Ok(PreparedDagSpecs::Invalid(format!(
                "DAG 单元 `{}` 依赖未就绪或未重置的单元 `{missing_dep}`",
                unit_state.unit_id
            )));
        }

        let prompt = build_dag_unit_prompt(
            &state.task,
            &stage_def.prompt_template,
            &parsed.prompt,
            &artifact_refs,
            prev_gate_note,
        );
        original_deps_by_id.insert(parsed.unit_id.clone(), unit_state.depends_on.clone());
        specs.push(SubagentSpec {
            task_id: parsed.unit_id.clone(),
            role: parsed.role.clone(),
            prompt,
            max_steps: parsed.max_steps,
            isolation: parsed.isolation,
            owned_paths: parsed.owned_paths.clone(),
            depends_on: remaining_deps,
        });
    }

    Ok(PreparedDagSpecs::Ready(specs, original_deps_by_id))
}

fn filter_ready_wave_specs(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    specs: &[SubagentSpec],
    wave_spec_indices: &[usize],
    original_deps_by_id: &HashMap<String, Vec<String>>,
    store: &WorkflowStore,
) -> std::result::Result<Vec<SubagentSpec>, StageExecError> {
    let mut ready_specs = Vec::with_capacity(wave_spec_indices.len());
    let mut dep_skipped = false;
    for &spec_idx in wave_spec_indices {
        let mut spec = specs[spec_idx].clone();
        let orig_deps = original_deps_by_id
            .get(&spec.task_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let failed_deps: Vec<String> = orig_deps
            .iter()
            .filter(|dep| {
                state.stages[stage_idx]
                    .units
                    .iter()
                    .find(|u| u.unit_id == **dep)
                    .is_none_or(|u| u.status != UnitStatus::Completed)
            })
            .cloned()
            .collect();

        if !failed_deps.is_empty() {
            if let Some(unit) = state.stages[stage_idx]
                .units
                .iter_mut()
                .find(|u| u.unit_id == spec.task_id)
            {
                let now_skip = now_unix_secs();
                let msg = format!("已跳过：前置依赖未成功完成: {}", failed_deps.join(", "));
                unit.status = UnitStatus::Skipped;
                unit.summary = Some(msg.clone());
                unit.error = Some(msg);
                unit.updated_at_secs = now_skip;
                dep_skipped = true;
            }
            continue;
        }
        spec.depends_on.clear();
        ready_specs.push(spec);
    }

    if dep_skipped {
        state.updated_at_secs = now_unix_secs();
        store.save(state).map_err(StageExecError::SaveStateFailed)?;
    }
    Ok(ready_specs)
}

enum WaveStepResult {
    Clean,
    PausedByConflict,
    DispatchError(String),
}

#[allow(clippy::too_many_arguments)]
async fn execute_single_dag_wave<C, FEvent>(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    wave_num: usize,
    total_waves: usize,
    ready_specs: Vec<SubagentSpec>,
    env: &SubagentEnv<C>,
    store: &WorkflowStore,
    cancel: &CancellationToken,
    on_event: &mut FEvent,
) -> std::result::Result<WaveStepResult, StageExecError>
where
    C: LlmClient,
    FEvent: FnMut(WorkflowEvent<'_>) + Send,
{
    let prev_attempts: HashMap<String, u32> = ready_specs
        .iter()
        .filter_map(|s| {
            state.stages[stage_idx]
                .units
                .iter()
                .find(|u| u.unit_id == s.task_id)
                .map(|u| (u.unit_id.clone(), u.attempt))
        })
        .collect();

    let stage_id_owned = stage_def.id.clone();
    let wave_cancel = cancel.child_token();
    let cancel_for_cb = wave_cancel.clone();
    let mut save_err: Option<anyhow::Error> = None;
    let mut wave_merge_failed = false;
    let mut pending_post_save_events: Vec<String> = Vec::new();

    let wave_result = subagent::run_subagent_dag(env, ready_specs.clone(), wave_cancel, |prog| {
        let deferred = matches!(
            prog,
            SubagentProgress::Done { .. } | SubagentProgress::WaveMerged { .. }
        );
        if let Some(summary) = format_subagent_progress(&prog, Some((wave_num, total_waves))) {
            if deferred {
                pending_post_save_events.push(summary);
            } else {
                on_event(WorkflowEvent::UnitProgress {
                    stage_id: &stage_id_owned,
                    summary: &summary,
                });
            }
        }
        match prog {
            SubagentProgress::Start { task_id, .. } => {
                if let Some(unit) = state.stages[stage_idx]
                    .units
                    .iter_mut()
                    .find(|u| u.unit_id == task_id)
                {
                    let now_start = now_unix_secs();
                    unit.status = UnitStatus::Running;
                    unit.attempt = unit.attempt.saturating_add(1);
                    unit.error = None;
                    unit.updated_at_secs = now_start;
                    state.updated_at_secs = now_start;
                    if let Err(err) = store.save(state)
                        && save_err.is_none()
                    {
                        save_err = Some(err);
                        cancel_for_cb.cancel();
                    }
                }
            }
            SubagentProgress::WaveMerged { clean: false, .. } => {
                wave_merge_failed = true;
            }
            _ => {}
        }
    })
    .await;

    if let Some(err) = save_err {
        return Err(StageExecError::SaveStateFailed(err));
    }

    match wave_result {
        Ok(wave_report) => {
            if wave_report
                .merge_outcomes
                .iter()
                .any(|(_, outcome)| matches!(outcome, MergeOutcome::Conflict { .. }))
            {
                wave_merge_failed = true;
            }
            let now_after = now_unix_secs();
            for report in &wave_report.reports {
                if let Some(unit) = state.stages[stage_idx]
                    .units
                    .iter_mut()
                    .find(|u| u.unit_id == report.task_id)
                {
                    unit.status = classify_dag_unit_status(report);
                    let not_started = unit.status == UnitStatus::Skipped
                        || (unit.status == UnitStatus::Pending && report.steps == 0);
                    if not_started && let Some(&prev_attempt) = prev_attempts.get(&unit.unit_id) {
                        unit.attempt = prev_attempt;
                    }
                    unit.trace_path = Some(report.trace_path.clone());
                    unit.summary = Some(truncate_utf8(&report.summary, MAX_UNIT_SUMMARY_BYTES));
                    unit.error = if matches!(unit.status, UnitStatus::Completed | UnitStatus::Pending)
                    {
                        None
                    } else {
                        Some(truncate_utf8(
                            &format_report_error(report),
                            MAX_UNIT_ERROR_BYTES,
                        ))
                    };
                    unit.modified_files = report.modified_files.clone();
                    unit.updated_at_secs = now_after;
                }
            }
            state.updated_at_secs = now_after;
            store.save(state).map_err(StageExecError::SaveStateFailed)?;
            for summary in pending_post_save_events {
                on_event(WorkflowEvent::UnitProgress {
                    stage_id: &stage_id_owned,
                    summary: &summary,
                });
            }
            Ok(if wave_merge_failed {
                WaveStepResult::PausedByConflict
            } else {
                WaveStepResult::Clean
            })
        }
        Err(err) => {
            let err_msg = truncate_utf8(&format!("{err:#}"), MAX_UNIT_ERROR_BYTES);
            let now_err = now_unix_secs();
            for spec in &ready_specs {
                if let Some(unit) = state.stages[stage_idx]
                    .units
                    .iter_mut()
                    .find(|u| u.unit_id == spec.task_id)
                    && unit.status == UnitStatus::Running
                {
                    unit.status = UnitStatus::Failed;
                    unit.error = Some(err_msg.clone());
                    unit.updated_at_secs = now_err;
                }
            }
            state.updated_at_secs = now_err;
            store.save(state).map_err(StageExecError::SaveStateFailed)?;
            Ok(WaveStepResult::DispatchError(format!(
                "DAG 波次 {wave_num} 调度失败: {err_msg}"
            )))
        }
    }
}

fn finalize_dag_stage_outcome(
    state: &WorkflowRunState,
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    store: &WorkflowStore,
    cancel: &CancellationToken,
) -> std::result::Result<StageOutcome, StageExecError> {
    let report_text = format_wave_report(stage_def, &state.stages[stage_idx].units);
    let artifact_path = if let Some(output_name) = &stage_def.output_artifact {
        match store.write_artifact(&state.run_id, output_name, &report_text) {
            Ok(path) => Some(path),
            Err(err) => {
                return Ok(StageOutcome::ArtifactSaveFailed {
                    artifact_name: output_name.clone(),
                    error: err,
                });
            }
        }
    } else {
        None
    };

    if cancel.is_cancelled() {
        return Ok(StageOutcome::Cancelled {
            summary: format!("DAG 阶段 `{}` 已取消，已完成单元已保留", stage_def.id),
        });
    }

    let failed_ids: Vec<&str> = state.stages[stage_idx]
        .units
        .iter()
        .filter(|u| u.status == UnitStatus::Failed)
        .map(|u| u.unit_id.as_str())
        .collect();
    if !failed_ids.is_empty() {
        let pending_ids: Vec<&str> = state.stages[stage_idx]
            .units
            .iter()
            .filter(|u| u.status == UnitStatus::Pending)
            .map(|u| u.unit_id.as_str())
            .collect();
        let error = if pending_ids.is_empty() {
            format!("DAG 阶段存在失败单元: {}", failed_ids.join(", "))
        } else {
            format!(
                "DAG 阶段存在失败单元: {}（后续未启动单元保持 pending: {}）",
                failed_ids.join(", "),
                pending_ids.join(", ")
            )
        };
        return Ok(StageOutcome::Failed {
            error,
            artifact_path,
        });
    }

    let incomplete_ids: Vec<&str> = state.stages[stage_idx]
        .units
        .iter()
        .filter(|u| u.status != UnitStatus::Completed)
        .map(|u| u.unit_id.as_str())
        .collect();
    if !incomplete_ids.is_empty() {
        return Ok(StageOutcome::Failed {
            error: format!("DAG 阶段存在未完成单元: {}", incomplete_ids.join(", ")),
            artifact_path,
        });
    }

    Ok(StageOutcome::Completed {
        artifact_path,
        artifact_content: report_text,
    })
}

fn classify_dag_unit_status(report: &SubagentReport) -> UnitStatus {
    match report.status {
        SubagentStatus::Completed => UnitStatus::Completed,
        SubagentStatus::Cancelled => UnitStatus::Pending,
        SubagentStatus::Failed | SubagentStatus::MaxStepsReached => {
            if report.steps == 0 && report.summary.starts_with("已暂停：前置波次发生冲突") {
                // 全局冲突暂停不等于依赖失败，保留 Pending 以便冲突单元重试成功后自动续跑
                UnitStatus::Pending
            } else if report.steps == 0 && report.summary.starts_with("已跳过：前置依赖未成功完成")
            {
                UnitStatus::Skipped
            } else {
                UnitStatus::Failed
            }
        }
    }
}

fn update_single_stage_unit_error(state: &mut WorkflowRunState, stage_idx: usize, err: &str) {
    if let Some(unit) = state.stages[stage_idx].units.first_mut() {
        unit.status = UnitStatus::Failed;
        unit.error = Some(truncate_utf8(err, MAX_UNIT_ERROR_BYTES));
        unit.updated_at_secs = now_unix_secs();
    }
}

fn resolve_effective_tier(
    def: &WorkflowDef,
    goal: &str,
    explicit: WorkflowTier,
) -> Result<WorkflowTier> {
    if explicit != WorkflowTier::Auto {
        let _ = def.stages_for_tier(explicit)?;
        return Ok(explicit);
    }

    if def.default_tier != WorkflowTier::Auto {
        let _ = def.stages_for_tier(def.default_tier)?;
        return Ok(def.default_tier);
    }

    let classified = classify_tier(goal, WorkflowTier::Auto);
    if def.tiers.is_empty() || def.tiers.contains_key(classified.as_str()) {
        return Ok(classified);
    }

    // 自定义工作流未定义判档对应的 tier 时，按相近复杂度优雅回退
    let fallback_order = match classified {
        WorkflowTier::Parallel => [WorkflowTier::Standard, WorkflowTier::Fast],
        WorkflowTier::Standard => [WorkflowTier::Fast, WorkflowTier::Parallel],
        WorkflowTier::Fast => [WorkflowTier::Standard, WorkflowTier::Parallel],
        WorkflowTier::Auto => [WorkflowTier::Standard, WorkflowTier::Fast],
    };
    for candidate in fallback_order {
        if def.tiers.contains_key(candidate.as_str()) {
            return Ok(candidate);
        }
    }

    let _ = def.stages_for_tier(WorkflowTier::Auto)?;
    Ok(WorkflowTier::Auto)
}

fn resolve_stage_sequence(
    def: &WorkflowDef,
    effective_tier: WorkflowTier,
    was_auto: bool,
) -> Result<Vec<&WorkflowStageDef>> {
    if def.tiers.is_empty() && was_auto {
        return def.stages_for_tier(WorkflowTier::Auto);
    }
    def.stages_for_tier(effective_tier)
}

/// 校验历史运行态与当前工作流定义是否兼容，防止定义变更静默跳过未审批门禁或错配阶段产物
fn validate_state_against_def(state: &WorkflowRunState, def: &WorkflowDef) -> Result<()> {
    if state.workflow_name != def.name {
        bail!(
            "工作流定义不匹配：运行记录 `{}` 属于 `{}`，但传入了 `{}`",
            state.run_id,
            state.workflow_name,
            def.name
        );
    }
    if state.stages.is_empty() {
        bail!("工作流运行记录 `{}` 不包含任何阶段", state.run_id);
    }

    let stage_def_map: HashMap<&str, &WorkflowStageDef> = def
        .stages
        .iter()
        .map(|s| (s.id.as_str(), s))
        .collect();

    for stage in &state.stages {
        let Some(stage_def) = stage_def_map.get(stage.stage_id.as_str()) else {
            bail!(
                "工作流 `{}` 中未找到历史运行阶段 `{}`",
                def.name,
                stage.stage_id
            );
        };
        if stage.kind != stage_def.kind {
            bail!(
                "工作流 `{}` 阶段 `{}` 类型已变化（历史 {:?}，当前 {:?}），拒绝不兼容续跑",
                def.name,
                stage.stage_id,
                stage.kind,
                stage_def.kind
            );
        }
        if stage.output_artifact != stage_def.output_artifact {
            bail!(
                "工作流 `{}` 阶段 `{}` 输出产物定义已变化（历史 {:?}，当前 {:?}），拒绝不兼容续跑",
                def.name,
                stage.stage_id,
                stage.output_artifact,
                stage_def.output_artifact
            );
        }
        if !stage.approved && !stage_def.require_approval {
            bail!(
                "工作流 `{}` 阶段 `{}` 存在未确认的人工门禁，但当前定义已移除 require_approval，拒绝跳过门禁续跑",
                def.name,
                stage.stage_id
            );
        }
    }

    let expected_ids: Vec<&str> = if def.tiers.is_empty() {
        def.stages.iter().map(|s| s.id.as_str()).collect()
    } else {
        def.stages_for_tier(state.tier)?
            .into_iter()
            .map(|s| s.id.as_str())
            .collect()
    };
    let actual_ids: Vec<&str> = state.stages.iter().map(|s| s.stage_id.as_str()).collect();
    if actual_ids != expected_ids {
        bail!(
            "工作流 `{}` 的 `{}` 档阶段序列已变化（历史 {:?}，当前 {:?}），拒绝不兼容续跑",
            def.name,
            state.tier.as_str(),
            actual_ids,
            expected_ids
        );
    }

    Ok(())
}

/// 精确重置指定 `target`：
/// 1) 先纯按身份收集完整原始 `unit_id == target` 与 `<stage_id>:<unit_id>` / `<stage_id>/<unit_id>` 匹配；
/// 2) 两种解释指向不同单元身份时，无论当前状态如何一律拒绝歧义；
/// 3) 再按 `allow_completed` 过滤可重置状态；无匹配单元时回退匹配 `stage_id == target`；
/// 4) 当 `allow_completed == true`（强制重跑）时，级联失效受影响的下游 DAG 单元以及所有下游阶段与门禁状态，避免复用过期成果。
fn reset_targeted_for_rerun(
    state: &mut WorkflowRunState,
    target: &str,
    allow_completed: bool,
    def: &WorkflowDef,
) -> Result<Option<usize>> {
    let now = now_unix_secs();
    let is_eligible = |status: UnitStatus| {
        status == UnitStatus::Failed || (allow_completed && status == UnitStatus::Completed)
    };

    let mut raw_matches: Vec<(usize, usize, UnitStatus)> = Vec::new();
    for (s_idx, stage) in state.stages.iter().enumerate() {
        for (u_idx, unit) in stage.units.iter().enumerate() {
            if unit.unit_id == target {
                raw_matches.push((s_idx, u_idx, unit.status));
            }
        }
    }

    let mut qual_matches: Vec<(usize, usize, UnitStatus)> = Vec::new();
    for (s_idx, stage) in state.stages.iter().enumerate() {
        if let Some(rest) = target.strip_prefix(&stage.stage_id)
            && let Some(unit_name) = rest.strip_prefix(':').or_else(|| rest.strip_prefix('/'))
            && let Some(u_idx) = stage.units.iter().position(|u| u.unit_id == unit_name)
        {
            qual_matches.push((s_idx, u_idx, stage.units[u_idx].status));
        }
    }

    // 歧义判定完全基于目标身份（而非当前状态），确保同一目标字符串不随执行状态变化而指向不同单元
    if !raw_matches.is_empty() && !qual_matches.is_empty() {
        let mut distinct: BTreeSet<(usize, usize)> = BTreeSet::new();
        distinct.extend(raw_matches.iter().map(|&(s, u, _)| (s, u)));
        distinct.extend(qual_matches.iter().map(|&(s, u, _)| (s, u)));
        if distinct.len() > 1 {
            let candidates: Vec<String> = distinct
                .into_iter()
                .map(|(s_idx, u_idx)| {
                    format!(
                        "{}:{}",
                        state.stages[s_idx].stage_id, state.stages[s_idx].units[u_idx].unit_id
                    )
                })
                .collect();
            bail!(
                "目标 `{target}` 同时匹配原始单元 ID 与阶段限定语法（{}），存在歧义；请改用 `<stage_id>:<unit_id>` 唯一定位",
                candidates.join(", ")
            );
        }
    }

    let raw_eligible: Vec<(usize, usize)> = raw_matches
        .iter()
        .filter_map(|&(s, u, st)| is_eligible(st).then_some((s, u)))
        .collect();
    if raw_eligible.len() == 1 {
        let (s_idx, u_idx) = raw_eligible[0];
        let invalidated = reset_unit_at_stage(state, s_idx, u_idx, allow_completed, def, now);
        return Ok(invalidated);
    }
    if raw_eligible.len() > 1 {
        let candidates: Vec<String> = raw_eligible
            .iter()
            .map(|&(s_idx, _)| format!("{}:{target}", state.stages[s_idx].stage_id))
            .collect();
        bail!(
            "存在多个同名的可重试单元 `{target}`（{}），请使用 `<stage_id>:<unit_id>` 指定目标",
            candidates.join(", ")
        );
    }

    let qual_eligible: Vec<(usize, usize)> = qual_matches
        .iter()
        .filter_map(|&(s, u, st)| is_eligible(st).then_some((s, u)))
        .collect();
    if qual_eligible.len() == 1 {
        let (s_idx, u_idx) = qual_eligible[0];
        let invalidated = reset_unit_at_stage(state, s_idx, u_idx, allow_completed, def, now);
        return Ok(invalidated);
    }
    if qual_eligible.len() > 1 {
        let candidates: Vec<String> = qual_eligible
            .iter()
            .map(|&(s_idx, u_idx)| {
                format!(
                    "{}:{}",
                    state.stages[s_idx].stage_id, state.stages[s_idx].units[u_idx].unit_id
                )
            })
            .collect();
        bail!(
            "目标 `{target}` 匹配到多个可重试单元（{}），存在歧义",
            candidates.join(", ")
        );
    }

    // 优先允许按 stage_id 重置 failed 阶段（兼容 ArtifactSaveFailed / gate-preview 失败时 unit 仍为 Completed 的场景）
    if let Some(stage_idx) = state
        .stages
        .iter()
        .position(|s| s.stage_id == target && is_eligible(s.status))
    {
        let invalidated = if allow_completed {
            for unit in &mut state.stages[stage_idx].units {
                unit.status = UnitStatus::Pending;
                unit.error = None;
                unit.summary = None;
                unit.updated_at_secs = now;
            }
            if let Some(stage_def) = def
                .stages
                .iter()
                .find(|s| s.id == state.stages[stage_idx].stage_id)
            {
                state.stages[stage_idx].approved = !stage_def.require_approval;
            }
            invalidate_downstream_stages(state, stage_idx, def, now);
            Some(stage_idx)
        } else {
            for unit in &mut state.stages[stage_idx].units {
                if unit.status == UnitStatus::Failed {
                    unit.status = UnitStatus::Pending;
                    unit.error = None;
                    unit.summary = None;
                    unit.updated_at_secs = now;
                }
            }
            let still_blocked = compute_blocked_unit_ids(&state.stages[stage_idx].units, false);
            let _ = unskip_unblocked_units(&mut state.stages[stage_idx].units, &still_blocked, now);
            None
        };

        state.stages[stage_idx].status = UnitStatus::Pending;
        state.stages[stage_idx].error = None;
        state.stages[stage_idx].updated_at_secs = now;
        mark_state_ready_to_resume(state, now);
        return Ok(invalidated);
    }

    if !raw_matches.is_empty() || !qual_matches.is_empty() {
        let summary: Vec<String> = raw_matches
            .iter()
            .chain(qual_matches.iter())
            .map(|&(s_idx, u_idx, st)| {
                format!(
                    "{}:{}({st:?})",
                    state.stages[s_idx].stage_id, state.stages[s_idx].units[u_idx].unit_id
                )
            })
            .collect();
        bail!(
            "单元 `{target}` 当前无可重试记录（{}），仅允许重试 failed 单元（强制重跑已完成单元请使用 retry_run_force）",
            summary.join(", ")
        );
    }

    if let Some(stage) = state.stages.iter().find(|s| s.stage_id == target) {
        bail!(
            "阶段 `{target}` 当前状态为 {:?}，仅允许重试 failed 阶段（强制重跑已完成阶段请使用 retry_run_force）",
            stage.status
        );
    }

    bail!("工作流 `{}` 中未找到单元或阶段 `{target}`", state.run_id)
}

fn reset_unit_at_stage(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    unit_idx: usize,
    allow_completed: bool,
    def: &WorkflowDef,
    now: u64,
) -> Option<usize> {
    let target_unit_id = state.stages[stage_idx].units[unit_idx].unit_id.clone();
    let was_completed = state.stages[stage_idx].units[unit_idx].status == UnitStatus::Completed;
    state.stages[stage_idx].units[unit_idx].status = UnitStatus::Pending;
    state.stages[stage_idx].units[unit_idx].error = None;
    state.stages[stage_idx].units[unit_idx].summary = None;
    state.stages[stage_idx].units[unit_idx].updated_at_secs = now;

    let invalidated = if allow_completed && was_completed {
        // 强制重跑已完成上游单元时，必须同步失效同阶段依赖它的传递下游单元（含已完成项）及全部后续阶段与审批状态
        let mut affected = BTreeSet::new();
        affected.insert(target_unit_id);
        loop {
            let mut changed = false;
            for unit in &state.stages[stage_idx].units {
                if !affected.contains(&unit.unit_id)
                    && unit.depends_on.iter().any(|dep| affected.contains(dep))
                {
                    affected.insert(unit.unit_id.clone());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for unit in &mut state.stages[stage_idx].units {
            if affected.contains(&unit.unit_id) {
                unit.status = UnitStatus::Pending;
                unit.error = None;
                unit.summary = None;
                unit.updated_at_secs = now;
            }
        }
        if let Some(stage_def) = def
            .stages
            .iter()
            .find(|s| s.id == state.stages[stage_idx].stage_id)
        {
            state.stages[stage_idx].approved = !stage_def.require_approval;
        }
        invalidate_downstream_stages(state, stage_idx, def, now);
        Some(stage_idx)
    } else {
        // 以剩余 Failed 为阻断根计算传递闭包，同时恢复受目标影响与历史波次暂停遗留的未受阻 Skipped 节点
        let still_blocked = compute_blocked_unit_ids(&state.stages[stage_idx].units, false);
        let _ = unskip_unblocked_units(&mut state.stages[stage_idx].units, &still_blocked, now);
        None
    };

    state.stages[stage_idx].status = UnitStatus::Pending;
    state.stages[stage_idx].error = None;
    state.stages[stage_idx].updated_at_secs = now;
    mark_state_ready_to_resume(state, now);
    invalidated
}

fn invalidate_downstream_stages(
    state: &mut WorkflowRunState,
    from_stage_idx: usize,
    def: &WorkflowDef,
    now: u64,
) {
    let stage_def_map: HashMap<&str, &WorkflowStageDef> = def
        .stages
        .iter()
        .map(|s| (s.id.as_str(), s))
        .collect();
    for stage in state.stages.iter_mut().skip(from_stage_idx + 1) {
        let require_approval = stage_def_map
            .get(stage.stage_id.as_str())
            .is_some_and(|d| d.require_approval);
        stage.status = UnitStatus::Pending;
        stage.approved = !require_approval;
        stage.error = None;
        stage.units.clear();
        stage.updated_at_secs = now;
    }
}

/// 仅在 `store.save(&state)` 成功后清理被失效阶段专属的旧正式产物与全部 `.internal/` 状态文件
fn cleanup_invalidated_stage_files(
    store: &WorkflowStore,
    state: &WorkflowRunState,
    from_stage_idx: usize,
) {
    let preserved_outputs: BTreeSet<String> = state.stages[..from_stage_idx]
        .iter()
        .filter_map(|s| s.output_artifact.clone())
        .collect();
    let artifacts_dir = store.artifacts_dir(&state.run_id).ok();

    for stage in &state.stages[from_stage_idx..] {
        remove_internal_file(store, &state.run_id, INTERNAL_KIND_RECOVER, &stage.stage_id);
        remove_internal_file(
            store,
            &state.run_id,
            INTERNAL_KIND_ARTIFACT_PENDING,
            &stage.stage_id,
        );
        remove_internal_file(
            store,
            &state.run_id,
            INTERNAL_KIND_GATE_NOTE,
            &stage.stage_id,
        );
        remove_internal_file(
            store,
            &state.run_id,
            INTERNAL_KIND_GATE_PREVIEW,
            &stage.stage_id,
        );
        if let Some(dir) = &artifacts_dir
            && let Some(output_name) = &stage.output_artifact
            && !preserved_outputs.contains(output_name)
        {
            let path = dir.join(output_name);
            if let Err(err) = fs::remove_file(&path)
                && err.kind() != io::ErrorKind::NotFound
            {
                tracing::warn!(
                    run_id = %state.run_id,
                    stage_id = %stage.stage_id,
                    path = %path.display(),
                    error = %err,
                    "清理失效阶段旧产物失败"
                );
            }
        }
    }
}

fn mark_state_ready_to_resume(state: &mut WorkflowRunState, now: u64) {
    if matches!(state.status, UnitStatus::Failed | UnitStatus::Completed) {
        state.status = UnitStatus::Pending;
    }
    if let Some(idx) = state
        .stages
        .iter()
        .position(|s| !matches!(s.status, UnitStatus::Completed | UnitStatus::Skipped))
    {
        state.current_stage_index = idx;
    }
    state.updated_at_secs = now;
}

/// 计算仍受 `Failed`（以及可选 `Skipped`）节点传递阻断的单元 ID 集合
fn compute_blocked_unit_ids(units: &[UnitRunState], include_skipped: bool) -> BTreeSet<String> {
    let mut blocked: BTreeSet<String> = units
        .iter()
        .filter(|u| {
            u.status == UnitStatus::Failed || (include_skipped && u.status == UnitStatus::Skipped)
        })
        .map(|u| u.unit_id.clone())
        .collect();
    if blocked.is_empty() {
        return blocked;
    }

    loop {
        let mut changed = false;
        for unit in units {
            if !blocked.contains(&unit.unit_id)
                && unit.depends_on.iter().any(|dep| blocked.contains(dep))
            {
                blocked.insert(unit.unit_id.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    blocked
}

/// 将所有依赖已不再受 `still_blocked` 阻断的 `Skipped` 单元恢复为 `Pending`（不动点迭代）
fn unskip_unblocked_units(
    units: &mut [UnitRunState],
    still_blocked: &BTreeSet<String>,
    now: u64,
) -> bool {
    let mut any = false;
    loop {
        let mut changed = false;
        for unit in units.iter_mut() {
            if unit.status == UnitStatus::Skipped && !still_blocked.contains(&unit.unit_id) {
                unit.status = UnitStatus::Pending;
                unit.error = None;
                unit.summary = None;
                unit.updated_at_secs = now;
                any = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    any
}

const INTERNAL_KIND_RECOVER: &str = "recover";
const INTERNAL_KIND_ARTIFACT_PENDING: &str = "artifact-pending";
const INTERNAL_KIND_GATE_NOTE: &str = "gate-note";
const INTERNAL_KIND_GATE_PREVIEW: &str = "gate-preview";

fn internal_file_path(
    store: &WorkflowStore,
    run_id: &str,
    kind: &str,
    stage_id: &str,
) -> Result<PathBuf> {
    Ok(store
        .run_dir(run_id)?
        .join(".internal")
        .join(kind)
        .join(format!("{stage_id}.md")))
}

fn write_internal_file(
    store: &WorkflowStore,
    run_id: &str,
    kind: &str,
    stage_id: &str,
    content: &str,
) -> Result<PathBuf> {
    let target = internal_file_path(store, run_id, kind, stage_id)?;
    let parent = target
        .parent()
        .with_context(|| format!("无效的内部文件路径: {}", target.display()))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("创建内部目录失败: {}", parent.display()))?;
    let seq = INTERNAL_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp = parent.join(format!(".{stage_id}.{}.{seq}.tmp", std::process::id()));
    let write_res = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temp)?;
        file.write_all(content.as_bytes())?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, &target)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&temp);
    }
    write_res?;
    Ok(target)
}

fn read_internal_file(
    store: &WorkflowStore,
    run_id: &str,
    kind: &str,
    stage_id: &str,
) -> Result<Option<String>> {
    let path = internal_file_path(store, run_id, kind, stage_id)?;
    match fs::read_to_string(&path) {
        Ok(content) => Ok(Some(content)),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("读取内部文件失败: {}", path.display())),
    }
}

fn remove_internal_file(store: &WorkflowStore, run_id: &str, kind: &str, stage_id: &str) {
    if let Ok(path) = internal_file_path(store, run_id, kind, stage_id) {
        let _ = fs::remove_file(path);
    }
}

fn write_internal_recover(
    store: &WorkflowStore,
    run_id: &str,
    stage_id: &str,
    content: &str,
) -> Result<PathBuf> {
    write_internal_file(store, run_id, INTERNAL_KIND_RECOVER, stage_id, content)
}

fn read_optional_artifact(
    store: &WorkflowStore,
    run_id: &str,
    artifact_name: &str,
) -> Result<Option<String>> {
    match store.read_artifact(run_id, artifact_name) {
        Ok(content) => Ok(Some(content)),
        Err(err) => {
            if err
                .downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::NotFound)
            {
                Ok(None)
            } else {
                Err(err)
            }
        }
    }
}

/// 恢复审批门禁预览：已声明 `output_artifact` 丢失时明确报错；未声明输出文件时依次从持久化预览、波次报告或单元摘要恢复
fn load_stage_artifact_preview(
    store: &WorkflowStore,
    run_id: &str,
    stage_def: &WorkflowStageDef,
    stage_state: &StageRunState,
) -> Result<String> {
    if let Some(output_name) = &stage_def.output_artifact {
        let content = store
            .read_artifact(run_id, output_name)
            .with_context(|| format!("读取待审批阶段 `{}` 的产物 `{output_name}` 失败", stage_def.id))?;
        return Ok(build_gate_preview(&content));
    }

    if let Some(saved_preview) = read_internal_file(
        store,
        run_id,
        INTERNAL_KIND_GATE_PREVIEW,
        &stage_def.id,
    )? {
        return Ok(build_gate_preview(&saved_preview));
    }

    if stage_def.kind == WorkflowStageKind::DagWave && !stage_state.units.is_empty() {
        return Ok(build_gate_preview(&format_wave_report(
            stage_def,
            &stage_state.units,
        )));
    }

    if let Some(summary) = stage_state.units.first().and_then(|u| u.summary.as_deref()) {
        return Ok(build_gate_preview(summary));
    }

    Ok(String::new())
}

struct DagConsumerHint {
    default_role: String,
    /// 仅当下级 `DagWave` 仅存在唯一前序候选输入产物时，才强制要求本阶段输出合法 `<dag-units>`；
    /// 存在多个前序候选输入时允许普通文本通过，交由下游 `DagWave` 从全部候选中解析。
    strict: bool,
}

/// 检测当前阶段是否被下游 `DagWave` 作为输入候选消费，避免仅凭声明顺序将非规划阶段强制校验为 DAG。
fn find_downstream_dag_consumer(
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    state_stages: &[StageRunState],
    stage_def_map: &HashMap<&str, &WorkflowStageDef>,
) -> Option<DagConsumerHint> {
    let output_name = stage_def.output_artifact.as_deref()?;
    for (later_idx, later) in state_stages.iter().enumerate().skip(stage_idx + 1) {
        let later_def = stage_def_map.get(later.stage_id.as_str())?;
        if later_def.kind != WorkflowStageKind::DagWave {
            continue;
        }
        let prior_stages = &state_stages[..later_idx];
        // 与 load_and_parse_dag_units 保持一致：合并 input_artifacts 与 optional_input_artifacts 并去重，
        // 避免混合必需与可选输入时把普通调研产物误判为唯一 DAG 规划者
        let mut produced_candidates: BTreeSet<&str> = BTreeSet::new();
        for name in later_def
            .input_artifacts
            .iter()
            .chain(later_def.optional_input_artifacts.iter())
        {
            if prior_stages
                .iter()
                .any(|s| s.output_artifact.as_deref() == Some(name.as_str()))
            {
                produced_candidates.insert(name.as_str());
            }
        }
        if produced_candidates.contains(output_name) {
            let role = later_def
                .role
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("worker");
            return Some(DagConsumerHint {
                default_role: role.to_string(),
                strict: produced_candidates.len() == 1,
            });
        }
    }
    None
}

fn render_template_body(template: &str, goal: &str) -> String {
    let trimmed = template.trim();
    if trimmed.is_empty() {
        goal.to_string()
    } else if trimmed.contains("{{task}}") {
        trimmed.replace("{{task}}", goal)
    } else {
        format!("{trimmed}\n\n任务：{goal}")
    }
}

fn dag_output_contract_instructions(default_role: &str) -> String {
    format!(
        "## DAG 输出契约（下游 DagWave 阶段自动解析）\n\
        必须在最终输出内容中包含一段 `<dag-units>...</dag-units>` JSON（否则下游无法派发并行单元）：\n\
        ```xml\n\
        <dag-units>\n\
        {{\n\
          \"units\": [\n\
            {{\n\
              \"unit_id\": \"u1\",\n\
              \"title\": \"简短标题\",\n\
              \"role\": \"{default_role}\",\n\
              \"prompt\": \"自包含的执行指令\",\n\
              \"depends_on\": [],\n\
              \"owned_paths\": [\"path/to/file.rs\"],\n\
              \"isolation\": \"auto\"\n\
            }}\n\
          ]\n\
        }}\n\
        </dag-units>\n\
        ```\n\
        要求：\n\
        1. `units` 非空，`unit_id` 唯一且无控制字符，`prompt` 非空，`depends_on` 构成无环有向图（DAG）。\n\
        2. 同波次并行写入多个单元时，必须给出互不重叠的 `owned_paths`（或依赖 Git worktree 自动隔离）。\n\
        3. 若按子代理回报规范返回包含 `summary` 字段的 JSON 对象，**必须将完整的 `<dag-units>...</dag-units>` 文本嵌入 `summary` 字符串内部**，不要仅把 `units` 放在顶层同级字段。"
    )
}

fn render_stage_prompt(
    store: &WorkflowStore,
    run_id: &str,
    goal: &str,
    stage_def: &WorkflowStageDef,
    prev_gate_note: Option<&str>,
    dag_consumer: Option<&DagConsumerHint>,
    max_artifact_bytes: usize,
) -> Result<String> {
    let mut prompt = render_template_body(&stage_def.prompt_template, goal);

    let artifacts_dir = store.artifacts_dir(run_id)?;
    let mut sections: Vec<String> = Vec::new();

    for name in &stage_def.input_artifacts {
        let content = store
            .read_artifact(run_id, name)
            .with_context(|| format!("阶段 `{}` 缺少必需输入产物 `{name}`", stage_def.id))?;
        let path = artifacts_dir.join(name);
        sections.push(format_artifact_section(
            name,
            &path,
            &content,
            max_artifact_bytes,
        ));
    }
    for name in &stage_def.optional_input_artifacts {
        if let Some(content) = read_optional_artifact(store, run_id, name)? {
            let path = artifacts_dir.join(name);
            sections.push(format_artifact_section(
                name,
                &path,
                &content,
                max_artifact_bytes,
            ));
        }
    }

    if !sections.is_empty() {
        prompt.push_str("\n\n## 上游阶段产物\n");
        prompt.push_str(&sections.join("\n\n"));
    }

    if let Some(note) = prev_gate_note.map(str::trim).filter(|s| !s.is_empty()) {
        prompt.push_str("\n\n## 门禁补充意见（来自人工确认）\n");
        prompt.push_str(note);
    }

    if let Some(hint) = dag_consumer {
        prompt.push_str("\n\n");
        if hint.strict {
            prompt.push_str(&dag_output_contract_instructions(&hint.default_role));
        } else {
            prompt.push_str(&format!(
                "注：下游 DagWave 将从多个输入候选中解析 `<dag-units>`；若本阶段负责规划可执行单元，请按以下格式输出，否则正常输出本阶段内容即可。\n{}",
                dag_output_contract_instructions(&hint.default_role)
            ));
        }
    }

    Ok(prompt)
}

fn collect_unit_artifact_refs(
    store: &WorkflowStore,
    run_id: &str,
    stage_def: &WorkflowStageDef,
    max_artifact_bytes: usize,
) -> Result<Vec<String>> {
    let artifacts_dir = store.artifacts_dir(run_id)?;
    let mut sections = Vec::new();
    for name in &stage_def.input_artifacts {
        let content = store
            .read_artifact(run_id, name)
            .with_context(|| format!("DAG 阶段 `{}` 缺少必需输入产物 `{name}`", stage_def.id))?;
        let path = artifacts_dir.join(name);
        sections.push(format_artifact_section(
            name,
            &path,
            &content,
            max_artifact_bytes,
        ));
    }
    for name in &stage_def.optional_input_artifacts {
        if let Some(content) = read_optional_artifact(store, run_id, name)? {
            let path = artifacts_dir.join(name);
            sections.push(format_artifact_section(
                name,
                &path,
                &content,
                max_artifact_bytes,
            ));
        }
    }
    Ok(sections)
}

fn build_dag_unit_prompt(
    goal: &str,
    stage_template: &str,
    unit_prompt: &str,
    artifact_refs: &[String],
    prev_gate_note: Option<&str>,
) -> String {
    let mut out = String::new();
    out.push_str(unit_prompt.trim());
    if !stage_template.trim().is_empty() {
        out.push_str("\n\n## 阶段执行约束\n");
        out.push_str(&render_template_body(stage_template, goal));
    } else {
        out.push_str("\n\n## 所属工作流任务\n");
        out.push_str(goal.trim());
    }
    if !artifact_refs.is_empty() {
        out.push_str("\n\n## 上游产物参考\n");
        out.push_str(&artifact_refs.join("\n\n"));
    }
    if let Some(note) = prev_gate_note.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("\n\n## 门禁补充意见（来自人工确认）\n");
        out.push_str(note);
    }
    out
}

fn format_artifact_section(name: &str, path: &Path, content: &str, max_bytes: usize) -> String {
    let body = if content.len() > max_bytes {
        format!(
            "{}\n…（内容超过 {} 字节已截断，完整文件见 {}）",
            truncate_utf8(content, max_bytes),
            max_bytes,
            path.display()
        )
    } else {
        content.to_string()
    };
    format!("### {name}（路径：{}）\n{body}", path.display())
}

fn build_gate_preview(content: &str) -> String {
    let trimmed = content.trim();
    if trimmed.len() <= MAX_GATE_PREVIEW_BYTES {
        trimmed.to_string()
    } else {
        format!(
            "{}\n…（已截断，完整内容见产物文件）",
            truncate_utf8(trimmed, MAX_GATE_PREVIEW_BYTES)
        )
    }
}

/// 确保喂给下游 `DagWave` 的规划产物实际含有合法可解析的 DAG JSON。
/// 若标准子代理回报 JSON 把 `units` 放在顶层同级字段（被 `parse_final_handoff` 剥离），
/// 自动从原始轨迹最后一条 assistant 消息中提取并补回 `<dag-units>` 标签。
fn ensure_dag_contract_in_artifact(
    summary: &str,
    trace_path: Option<&Path>,
    default_role: &str,
) -> Result<String> {
    if parse_dag_units(summary, default_role).is_ok() {
        return Ok(summary.to_string());
    }

    if let Some(path) = trace_path
        && let Some(raw_assistant) = extract_last_assistant_content_from_trace(path)
        && let Ok(dag_json) = extract_dag_json(&raw_assistant)
        && parse_dag_units(dag_json, default_role).is_ok()
    {
        let merged = if summary.trim().is_empty() {
            format!("<dag-units>\n{}\n</dag-units>", dag_json.trim())
        } else {
            format!(
                "{}\n\n<dag-units>\n{}\n</dag-units>",
                summary.trim(),
                dag_json.trim()
            )
        };
        return Ok(merged);
    }

    parse_dag_units(summary, default_role)?;
    unreachable!()
}

fn extract_last_assistant_content_from_trace(trace_path: &Path) -> Option<String> {
    let raw = fs::read_to_string(trace_path).ok()?;
    let mut last = None;
    for line in raw.lines() {
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if value.get("role").and_then(Value::as_str) == Some("assistant")
            && let Some(content) = value.get("content").and_then(Value::as_str)
            && !content.trim().is_empty()
        {
            last = Some(content.trim().to_string());
        }
    }
    last
}

fn extract_handoff_summary_or_raw(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('{')
        && trimmed.ends_with('}')
        && let Ok(value) = serde_json::from_str::<Value>(trimmed)
        && let Some(summary) = value.get("summary").and_then(Value::as_str)
        && !summary.trim().is_empty()
    {
        return summary.trim().to_string();
    }
    trimmed.to_string()
}

#[derive(Debug, Clone, Deserialize)]
struct RawDagEnvelope {
    units: Vec<RawDagUnit>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDagUnit {
    #[serde(alias = "id", alias = "task_id")]
    unit_id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    depends_on: Vec<String>,
    #[serde(default)]
    owned_paths: Vec<String>,
    #[serde(default)]
    isolation: AgentIsolation,
    #[serde(default)]
    max_steps: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedDagUnit {
    unit_id: String,
    title: String,
    role: String,
    prompt: String,
    depends_on: Vec<String>,
    owned_paths: Vec<String>,
    isolation: AgentIsolation,
    max_steps: Option<usize>,
}

fn load_and_parse_dag_units(
    store: &WorkflowStore,
    run_id: &str,
    stage_def: &WorkflowStageDef,
    default_role: &str,
) -> Result<Vec<ParsedDagUnit>> {
    let mut candidates: Vec<(String, String)> = Vec::new();
    for name in stage_def.input_artifacts.iter().rev() {
        let content = store
            .read_artifact(run_id, name)
            .with_context(|| format!("DAG 阶段 `{}` 缺少必需输入产物 `{name}`", stage_def.id))?;
        candidates.push((name.clone(), content));
    }
    for name in stage_def.optional_input_artifacts.iter().rev() {
        if let Some(content) = read_optional_artifact(store, run_id, name)? {
            candidates.push((name.clone(), content));
        }
    }

    if candidates.is_empty() {
        bail!("DAG 阶段 `{}` 未配置任何上游输入产物", stage_def.id);
    }

    let mut last_err = None;
    for (name, content) in candidates {
        match parse_dag_units(&content, default_role) {
            Ok(units) => return Ok(units),
            Err(err) => last_err = Some(err.context(format!("产物 `{name}` 解析 DAG 失败"))),
        }
    }

    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("未在上游产物中找到合法 DAG 执行单元 JSON")))
}

fn parse_dag_units(raw: &str, default_role: &str) -> Result<Vec<ParsedDagUnit>> {
    let json_text = extract_dag_json(raw)?;
    let trimmed = json_text.trim();
    let raw_units = if trimmed.starts_with('[') {
        serde_json::from_str::<Vec<RawDagUnit>>(trimmed)
            .context("解析 DAG 执行单元 JSON 数组失败")?
    } else {
        let envelope: RawDagEnvelope = serde_json::from_str(trimmed)
            .context("解析 DAG 执行单元 JSON 对象失败（期望 `{ \"units\": [...] }`）")?;
        envelope.units
    };

    if raw_units.is_empty() {
        bail!("DAG 执行单元列表不能为空");
    }

    let mut units = Vec::with_capacity(raw_units.len());
    let mut index_by_id: HashMap<String, usize> = HashMap::with_capacity(raw_units.len());

    for (idx, raw_unit) in raw_units.into_iter().enumerate() {
        let unit_id = raw_unit.unit_id.trim().to_string();
        if unit_id.is_empty() {
            bail!("第 {} 个 DAG 单元缺少 unit_id", idx + 1);
        }
        if unit_id != raw_unit.unit_id {
            bail!("DAG 单元 unit_id `{}` 不能包含首尾空白", raw_unit.unit_id);
        }
        if unit_id.chars().any(char::is_control) {
            bail!("DAG 单元 unit_id `{unit_id}` 包含非法控制字符");
        }
        let prompt = raw_unit.prompt.trim().to_string();
        if prompt.is_empty() {
            bail!("DAG 单元 `{unit_id}` 的 prompt 不能为空");
        }
        if index_by_id.insert(unit_id.clone(), idx).is_some() {
            bail!("DAG 单元存在重复 ID `{unit_id}`");
        }

        let title = {
            let t = raw_unit.title.trim();
            if t.is_empty() {
                unit_id.clone()
            } else {
                t.to_string()
            }
        };
        let role = raw_unit
            .role
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(default_role)
            .to_string();

        let mut seen_deps = BTreeSet::new();
        let mut depends_on = Vec::new();
        for dep in raw_unit.depends_on {
            let dep_trimmed = dep.trim();
            if dep_trimmed.is_empty() {
                bail!("DAG 单元 `{unit_id}` 包含空依赖 ID");
            }
            if dep_trimmed != dep {
                bail!("DAG 单元 `{unit_id}` 的依赖 ID `{dep}` 不能包含首尾空白");
            }
            if seen_deps.insert(dep_trimmed.to_string()) {
                depends_on.push(dep_trimmed.to_string());
            }
        }

        units.push(ParsedDagUnit {
            unit_id,
            title,
            role,
            prompt,
            depends_on,
            owned_paths: raw_unit.owned_paths,
            isolation: raw_unit.isolation,
            max_steps: raw_unit.max_steps,
        });
    }

    validate_dag_acyclic(&units, &index_by_id)?;
    Ok(units)
}

fn extract_dag_json(raw: &str) -> Result<&str> {
    if let Some(open_idx) = raw.find("<dag-units>") {
        let after_open = &raw[open_idx + "<dag-units>".len()..];
        let Some(close_idx) = after_open.find("</dag-units>") else {
            bail!("检测到 `<dag-units>` 标签但缺少闭合 `</dag-units>`");
        };
        let inner = after_open[..close_idx].trim();
        return Ok(strip_json_code_fence(inner).unwrap_or(inner));
    }

    let trimmed = raw.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        return Ok(trimmed);
    }

    // 兼容 Markdown 产物中的 ```json { "units": [...] } ``` 代码块
    let mut rest = trimmed;
    while let Some(fence_start) = rest.find("```json") {
        let after_lang = &rest[fence_start + "```json".len()..];
        let Some(fence_end) = after_lang.find("```") else {
            break;
        };
        let candidate = after_lang[..fence_end].trim();
        if candidate.starts_with('{') && candidate.contains("\"units\"") {
            return Ok(candidate);
        }
        rest = &after_lang[fence_end + "```".len()..];
    }

    bail!("未在上游产物中找到 `<dag-units>...</dag-units>` 或 `{{ \"units\": [...] }}` JSON")
}

fn strip_json_code_fence(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    let after = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))?;
    let after = after.trim_start_matches([' ', '\t']);
    let after = after
        .strip_prefix("\r\n")
        .or_else(|| after.strip_prefix('\n'))?;
    let body = after.strip_suffix("```")?;
    Some(body.trim())
}

fn validate_dag_acyclic(
    units: &[ParsedDagUnit],
    index_by_id: &HashMap<String, usize>,
) -> Result<()> {
    let n = units.len();
    let mut indegree = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (idx, unit) in units.iter().enumerate() {
        for dep in &unit.depends_on {
            if dep == &unit.unit_id {
                bail!("DAG 单元 `{}` 不能依赖自身", unit.unit_id);
            }
            let Some(&dep_idx) = index_by_id.get(dep) else {
                bail!("DAG 单元 `{}` 依赖了不存在的单元 `{dep}`", unit.unit_id);
            };
            indegree[idx] += 1;
            dependents[dep_idx].push(idx);
        }
    }

    let mut queue: Vec<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut visited = 0usize;
    while let Some(node) = queue.pop() {
        visited += 1;
        for &next in &dependents[node] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                queue.push(next);
            }
        }
    }

    if visited != n {
        let cyclic: Vec<&str> = (0..n)
            .filter(|&i| indegree[i] > 0)
            .map(|i| units[i].unit_id.as_str())
            .collect();
        bail!("DAG 检测到循环依赖，涉及单元: {}", cyclic.join(", "));
    }

    Ok(())
}

fn format_wave_report(stage_def: &WorkflowStageDef, units: &[UnitRunState]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for unit in units {
        *counts.entry(unit_status_label(unit.status)).or_insert(0) += 1;
    }

    let mut out = format!(
        "# {}（`{}`）波次报告\n\n单元统计：总数 {}（completed={}，failed={}，skipped={}，pending={}）\n",
        stage_def.title,
        stage_def.id,
        units.len(),
        counts.get("completed").copied().unwrap_or(0),
        counts.get("failed").copied().unwrap_or(0),
        counts.get("skipped").copied().unwrap_or(0),
        counts.get("pending").copied().unwrap_or(0),
    );

    for unit in units {
        out.push_str(&format!(
            "\n## {}（`{}`）\n- 状态：{}\n- 尝试次数：{}\n",
            unit.title,
            unit.unit_id,
            unit_status_label(unit.status),
            unit.attempt,
        ));
        if let Some(role) = &unit.role {
            out.push_str(&format!("- 角色：{role}\n"));
        }
        if !unit.depends_on.is_empty() {
            out.push_str(&format!("- 依赖：{}\n", unit.depends_on.join(", ")));
        }
        if !unit.modified_files.is_empty() {
            out.push_str(&format!("- 修改文件：{}\n", unit.modified_files.join(", ")));
        }
        if let Some(trace) = &unit.trace_path {
            out.push_str(&format!("- 轨迹文件：{}\n", trace.display()));
        }
        if let Some(summary) = &unit.summary {
            out.push_str(&format!("- 摘要：{summary}\n"));
        }
        if let Some(err) = &unit.error {
            out.push_str(&format!("- 错误：{err}\n"));
        }
    }

    out
}

fn unit_status_label(status: UnitStatus) -> &'static str {
    match status {
        UnitStatus::Pending => "pending",
        UnitStatus::Running => "running",
        UnitStatus::Completed => "completed",
        UnitStatus::Failed => "failed",
        UnitStatus::Skipped => "skipped",
    }
}

fn format_subagent_progress(
    prog: &SubagentProgress,
    outer_wave: Option<(usize, usize)>,
) -> Option<String> {
    match prog {
        SubagentProgress::Start { task_id, role, .. } => {
            Some(format!("单元 {task_id}（{role}）启动"))
        }
        SubagentProgress::Step {
            task_id, tool_name, ..
        } => Some(format!("单元 {task_id} 调用 {tool_name}")),
        SubagentProgress::Done {
            task_id,
            role,
            steps,
            elapsed_ms,
            ok,
            ..
        } => Some(format!(
            "单元 {task_id}（{role}）{}（{steps} 步，{elapsed_ms}ms）",
            if *ok { "完成" } else { "失败" }
        )),
        SubagentProgress::WaveStart {
            wave,
            total_waves,
            units,
        } => {
            let (w, total) = outer_wave.unwrap_or((*wave, *total_waves));
            Some(format!("波次 {w}/{total} 启动：{}", units.join(", ")))
        }
        SubagentProgress::WaveMerged {
            wave,
            clean,
            summary,
        } => {
            let w = outer_wave.map_or(*wave, |(cur, _)| cur);
            Some(format!(
                "波次 {w} {}：{summary}",
                if *clean { "已合入" } else { "合入异常" }
            ))
        }
    }
}

fn format_report_error(report: &SubagentReport) -> String {
    if !report.summary.trim().is_empty() {
        report.summary.trim().to_string()
    } else if !report.risks.is_empty() {
        report.risks.join("；")
    } else {
        format!("子代理终态: {}", report.status.as_str())
    }
}

fn count_list_items(text: &str) -> usize {
    text.lines()
        .filter(|line| {
            let t = line.trim_start();
            if t.starts_with("- ") || t.starts_with("* ") || t.starts_with("+ ") {
                return true;
            }
            if t.starts_with(['①', '②', '③', '④', '⑤', '⑥', '⑦', '⑧', '⑨', '⑩']) {
                return true;
            }
            let digits = t.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits > 0 && digits <= 3 {
                let rest = &t[digits..];
                return rest.starts_with(". ")
                    || rest.starts_with(") ")
                    || rest.starts_with("、");
            }
            false
        })
        .count()
}

fn contains_ascii_phrase(haystack: &str, phrase: &str) -> bool {
    let mut offset = 0;
    while let Some(rel) = haystack[offset..].find(phrase) {
        let start = offset + rel;
        let end = start + phrase.len();
        let left_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
        let right_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
        if left_ok && right_ok {
            return true;
        }
        offset = start + phrase.len();
    }
    false
}

fn truncate_utf8(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input[..end].to_string()
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::AgentRoleRegistry;
    use crate::checkpoint::CheckpointStore;
    use crate::config::{Config, Connection};
    use crate::config_file::{FileHooksConfig, FileMcpConfig};
    use crate::hooks::HookRunner;
    use crate::llm::{
        ChatOutcome, FunctionCall, LlmTarget, Message, RetryNotice, StreamDelta, ToolCall,
        ToolDefinition,
    };
    use crate::mcp::McpManager;
    use crate::permission::{AgentMode, PermissionEngine};
    use crate::skills::SkillRegistry;
    use crate::tools::ToolBox;
    use crate::workflow::WorkflowRegistry;
    use crate::worktree::WorktreeManager;
    use serde_json::json;
    use std::future::Future;
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex as StdMutex};
    use tokio::sync::Mutex;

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
                .join(format!("happycode_orchestrator_{label}_{nanos}_{pid}_{seq}"));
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

    type MockHandler = Arc<
        dyn Fn(
                String,
                Option<LlmTarget>,
                Vec<Message>,
                Vec<ToolDefinition>,
                CancellationToken,
            ) -> std::pin::Pin<Box<dyn Future<Output = Result<ChatOutcome>> + Send>>
            + Send
            + Sync,
    >;
    type RecordedCall = (String, Vec<Message>);

    #[derive(Clone)]
    struct MockLlm {
        handler: MockHandler,
        calls: Arc<StdMutex<Vec<RecordedCall>>>,
    }

    impl MockLlm {
        fn new<F, Fut>(f: F) -> Self
        where
            F: Fn(
                    String,
                    Option<LlmTarget>,
                    Vec<Message>,
                    Vec<ToolDefinition>,
                    CancellationToken,
                ) -> Fut
                + Send
                + Sync
                + 'static,
            Fut: Future<Output = Result<ChatOutcome>> + Send + 'static,
        {
            Self {
                handler: Arc::new(move |sid, target, msgs, tools, cancel| {
                    Box::pin(f(sid, target, msgs, tools, cancel))
                }),
                calls: Arc::new(StdMutex::new(Vec::new())),
            }
        }

        fn recorded_calls(&self) -> Vec<RecordedCall> {
            self.calls.lock().unwrap().clone()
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
            self.calls
                .lock()
                .unwrap()
                .push((session_id.to_string(), messages.to_vec()));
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
            bail!("unused in orchestrator tests")
        }
    }

    fn make_env<C: LlmClient>(root: &Path, work_dir: &Path, client: C) -> SubagentEnv<C> {
        make_env_inner(root, work_dir, client, false)
    }

    fn make_env_inner<C: LlmClient>(
        root: &Path,
        work_dir: &Path,
        client: C,
        is_git: bool,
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
        let config = Config::default_for_test(
            "https://test.example/v1",
            "test-key",
            "test-model",
            work_dir.to_path_buf(),
        );
        let active_connection = Connection {
            base_url: "https://test.example/v1".to_string(),
            api_key: "test-key".to_string(),
            protocol: crate::protocol::ApiProtocol::OpenAi,
        };
        let hooks = HookRunner::new(&FileHooksConfig::default(), work_dir);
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
            mcp: Arc::new(McpManager::new(
                FileMcpConfig::default(),
                work_dir.to_path_buf(),
            )),
            hooks: Arc::new(hooks),
            checkpoints: Some(Arc::new(Mutex::new(checkpoints))),
            worktrees,
        }
    }

    fn init_git_repo(repo: &Path) {
        let run = |args: &[&str]| {
            let status = Command::new("git")
                .current_dir(repo)
                .args(args)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        };
        run(&["init"]);
        run(&["config", "user.email", "test@example.com"]);
        run(&["config", "user.name", "Test"]);
        fs::write(repo.join("shared.txt"), "base\n").unwrap();
        run(&["add", "."]);
        run(&["commit", "-m", "init"]);
    }

    fn assistant_outcome(text: &str) -> ChatOutcome {
        ChatOutcome {
            cut: None,
            message: Message::assistant(text),
            usage: None,
        }
    }

    fn tool_call_outcome(id: &str, name: &str, args: Value) -> ChatOutcome {
        ChatOutcome {
            cut: None,
            message: Message {
                role: "assistant".to_string(),
                content: None,
                reasoning_content: None,
                thinking_blocks: Vec::new(),
                tool_calls: Some(vec![ToolCall {
                    id: id.to_string(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: name.to_string(),
                        arguments: args.to_string(),
                    },
                }]),
                tool_call_id: None,
                images: Vec::new(),
            },
            usage: None,
        }
    }

    #[test]
    fn classify_tier_routes_explicit_and_adaptive_goals() {
        assert_eq!(
            classify_tier("并行拆分多个模块并实现 DAG", WorkflowTier::Fast),
            WorkflowTier::Fast
        );
        assert_eq!(
            classify_tier("修个错别字", WorkflowTier::Standard),
            WorkflowTier::Standard
        );
        assert_eq!(
            classify_tier("修个错别字", WorkflowTier::Parallel),
            WorkflowTier::Parallel
        );

        assert_eq!(classify_tier("", WorkflowTier::Auto), WorkflowTier::Fast);
        assert_eq!(
            classify_tier("修复 README 错别字", WorkflowTier::Auto),
            WorkflowTier::Fast
        );
        assert_eq!(
            classify_tier("fix typo in workflow.rs", WorkflowTier::Auto),
            WorkflowTier::Fast
        );
        assert_eq!(
            classify_tier("调整 badge 文案和 wavelet 注释", WorkflowTier::Auto),
            WorkflowTier::Fast
        );
        assert_eq!(
            classify_tier("修复 batch.rs 错别字", WorkflowTier::Auto),
            WorkflowTier::Fast
        );

        assert_eq!(
            classify_tier("重构 config 加载逻辑", WorkflowTier::Auto),
            WorkflowTier::Standard
        );
        assert_eq!(
            classify_tier(
                "设计并实现用户会话过期清理机制，需要补充接口契约与审查测试",
                WorkflowTier::Auto
            ),
            WorkflowTier::Standard
        );

        assert_eq!(
            classify_tier(
                "并行实现以下模块：\n1. src/a.rs 解析器\n2. src/b.rs 缓存\n3. src/c.rs 入口",
                WorkflowTier::Auto
            ),
            WorkflowTier::Parallel
        );
        assert_eq!(
            classify_tier(
                "- 更新编排引擎\n- 更新命令路由\n- 补充回归测试",
                WorkflowTier::Auto
            ),
            WorkflowTier::Parallel
        );
        assert_eq!(
            classify_tier("跨模块拆分认证与计费并迁移配置", WorkflowTier::Auto),
            WorkflowTier::Parallel
        );
    }

    #[test]
    fn dag_parser_supports_tags_fences_and_pure_json_and_rejects_invalid() {
        let tagged = r#"
# 架构方案
<dag-units>
{
  "units": [
    { "id": "u1", "title": "模块一", "prompt": "写 u1", "owned_paths": ["u1.rs"] },
    { "unit_id": "u2", "role": "worker", "prompt": "写 u2", "depends_on": ["u1"], "owned_paths": ["u2.rs"] }
  ]
}
</dag-units>
"#;
        let units = parse_dag_units(tagged, "worker").unwrap();
        assert_eq!(units.len(), 2);
        assert_eq!(units[0].unit_id, "u1");
        assert_eq!(units[0].title, "模块一");
        assert_eq!(units[0].role, "worker");
        assert_eq!(units[1].depends_on, vec!["u1"]);

        let tagged_fenced =
            "<dag-units>\n```json\n[{\"task_id\":\"a\",\"prompt\":\"do a\"}]\n```\n</dag-units>";
        let units = parse_dag_units(tagged_fenced, "research").unwrap();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].unit_id, "a");
        assert_eq!(units[0].title, "a");
        assert_eq!(units[0].role, "research");

        let pure_json = r#"{"units":[{"unit_id":"x","prompt":"run x"}]}"#;
        assert_eq!(parse_dag_units(pure_json, "worker").unwrap().len(), 1);

        let markdown_fenced =
            "计划如下：\n```json\n{\"units\":[{\"unit_id\":\"m\",\"prompt\":\"run m\"}]}\n```";
        assert_eq!(parse_dag_units(markdown_fenced, "worker").unwrap().len(), 1);

        assert!(parse_dag_units("<dag-units>{\"units\":[]}", "worker").is_err());
        assert!(parse_dag_units("{\"units\":[]}", "worker").is_err());
        assert!(
            parse_dag_units(
                r#"{"units":[{"unit_id":"a","prompt":"1"},{"unit_id":"a","prompt":"2"}]}"#,
                "worker"
            )
            .is_err()
        );
        assert!(
            parse_dag_units(
                r#"{"units":[{"unit_id":"a","prompt":"1","depends_on":["missing"]}]}"#,
                "worker"
            )
            .is_err()
        );
        assert!(
            parse_dag_units(
                r#"{"units":[{"unit_id":"a","prompt":"1","depends_on":["b"]},{"unit_id":"b","prompt":"2","depends_on":["a"]}]}"#,
                "worker"
            )
            .is_err()
        );
        assert!(
            parse_dag_units(
                r#"{"units":[{"unit_id":"a","prompt":"1","depends_on":["a"]}]}"#,
                "worker"
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn fast_tier_runs_main_turn_borrowing_mutable_agent_and_persists_artifact() {
        struct FakeAgent {
            turns: usize,
        }
        impl FakeAgent {
            async fn run_turn(&mut self, stage_id: &str, prompt: &str) -> Result<String> {
                self.turns += 1;
                tokio::task::yield_now().await;
                Ok(format!("{stage_id}#{}: {prompt}", self.turns))
            }
        }

        let root = TestDir::new("fast");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def = WorkflowRegistry::builtin().get("dev").unwrap().clone();
        let llm = MockLlm::new(|_, _, _, _, _| async move {
            panic!("fast 档位不应调用子代理 LLM")
        });
        let env = make_env(root.path(), &work_dir, llm);

        let mut fake_agent = FakeAgent { turns: 0 };
        let mut events = Vec::new();
        let state = WorkflowOrchestrator::start_run(
            &def,
            "修复 README 错别字",
            WorkflowTier::Auto,
            &env,
            &store,
            CancellationToken::new(),
            |evt| match evt {
                WorkflowEvent::RunStarted { tier, .. } => {
                    events.push(format!("run_start:{tier:?}"))
                }
                WorkflowEvent::StageStarted {
                    stage_id,
                    index,
                    total,
                    ..
                } => {
                    events.push(format!("stage_start:{stage_id}:{index}/{total}"));
                }
                WorkflowEvent::StageCompleted {
                    stage_id,
                    ok,
                    artifact_path,
                } => {
                    events.push(format!(
                        "stage_done:{stage_id}:{ok}:{}",
                        artifact_path.is_some()
                    ));
                }
                WorkflowEvent::RunCompleted { ok, .. } => events.push(format!("run_done:{ok}")),
                _ => {}
            },
            |_, _| panic!("fast 档位无门禁"),
            async |stage, prompt, _cancel| fake_agent.run_turn(&stage.id, prompt).await,
        )
        .await
        .unwrap();

        assert_eq!(fake_agent.turns, 1);
        assert_eq!(state.tier, WorkflowTier::Fast);
        assert_eq!(state.status, UnitStatus::Completed);
        assert_eq!(state.stages.len(), 1);
        assert_eq!(state.stages[0].stage_id, "implement");
        assert_eq!(state.stages[0].status, UnitStatus::Completed);
        assert!(
            store
                .read_artifact(&state.run_id, "implementation.md")
                .unwrap()
                .contains("修复 README 错别字")
        );
        assert_eq!(
            events,
            vec![
                "run_start:Fast",
                "stage_start:implement:0/1",
                "stage_done:implement:true:true",
                "run_done:true",
            ]
        );
        assert_eq!(store.load(&state.run_id).unwrap(), state);
    }

    #[tokio::test]
    async fn standard_tier_gate_abort_resume_and_modify_note_injection() {
        let root = TestDir::new("standard_gate");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def = WorkflowRegistry::builtin().get("dev").unwrap().clone();

        let llm = MockLlm::new(|sid, _, msgs, _, _| async move {
            let user_text = msgs
                .iter()
                .find(|m| m.role == "user")
                .and_then(|m| m.content.as_deref())
                .unwrap_or("");
            if sid.contains("architect") {
                // standard 档位无 DagWave，不应强行注入 DAG 输出契约
                assert!(!user_text.contains("<dag-units>"));
                Ok(assistant_outcome("# 设计方案\n\n实现会话过期清理策略"))
            } else if sid.contains("verify") {
                assert!(user_text.contains("设计方案"));
                assert!(user_text.contains("已补充边界日志"));
                Ok(assistant_outcome("审查通过：0 P0 / 0 P1"))
            } else {
                bail!("unexpected subagent sid: {sid}")
            }
        });
        let env = make_env(root.path(), &work_dir, llm.clone());

        let mut saw_gate_preview = String::new();
        let paused = WorkflowOrchestrator::start_run(
            &def,
            "设计并实现用户会话过期清理机制",
            WorkflowTier::Standard,
            &env,
            &store,
            CancellationToken::new(),
            |evt| {
                if let WorkflowEvent::StageGatePrompt {
                    artifact_preview, ..
                } = evt
                {
                    saw_gate_preview = artifact_preview.to_string();
                }
            },
            |stage, _preview| {
                assert_eq!(stage.id, "architect");
                GateDecision::Abort
            },
            async |_, _, _| panic!("Abort 后不应进入 implement"),
        )
        .await
        .unwrap();

        assert!(saw_gate_preview.contains("设计方案"));
        assert_eq!(paused.status, UnitStatus::Pending);
        assert_eq!(paused.current_stage_index, 0);
        assert_eq!(paused.stages[0].status, UnitStatus::Completed);
        assert!(!paused.stages[0].approved);
        assert_eq!(paused.stages[1].status, UnitStatus::Pending);
        assert_eq!(paused.stages[2].status, UnitStatus::Pending);
        assert_eq!(
            store.read_artifact(&paused.run_id, "plan.md").unwrap(),
            "# 设计方案\n\n实现会话过期清理策略"
        );
        assert_eq!(llm.recorded_calls().len(), 1);

        let mut impl_prompt = String::new();
        let finished = WorkflowOrchestrator::resume_run(
            &paused.run_id,
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |stage, preview| {
                assert_eq!(stage.id, "architect");
                assert!(preview.contains("设计方案"));
                GateDecision::Modify("补充边界校验并记录清理日志".to_string())
            },
            async |stage, prompt, _cancel| {
                assert_eq!(stage.id, "implement");
                impl_prompt = prompt.to_string();
                Ok("已按方案实现并已补充边界日志".to_string())
            },
        )
        .await
        .unwrap();

        assert_eq!(finished.status, UnitStatus::Completed);
        assert!(finished.stages[0].approved);
        assert!(impl_prompt.contains("实现会话过期清理策略"));
        assert!(impl_prompt.contains("补充边界校验并记录清理日志"));
        assert!(impl_prompt.contains("plan.md"));
        assert_eq!(llm.recorded_calls().len(), 2);
        assert_eq!(
            store.read_artifact(&paused.run_id, "review.md").unwrap(),
            "审查通过：0 P0 / 0 P1"
        );
    }

    #[tokio::test]
    async fn parallel_tier_dag_contract_handoff_wave_checkpoint_and_retry() {
        let root = TestDir::new("parallel_retry");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def = WorkflowRegistry::builtin().get("dev").unwrap().clone();

        let u1_calls = Arc::new(AtomicUsize::new(0));
        let u2_calls = Arc::new(AtomicUsize::new(0));
        let u3_calls = Arc::new(AtomicUsize::new(0));
        let u4_calls = Arc::new(AtomicUsize::new(0));
        let research_calls = Arc::new(AtomicUsize::new(0));
        let architect_calls = Arc::new(AtomicUsize::new(0));
        let verify_calls = Arc::new(AtomicUsize::new(0));
        let u2_should_fail = Arc::new(AtomicBool::new(true));

        let (u1_c, u2_c, u3_c, u4_c, r_c, a_c, v_c, u2_fail) = (
            Arc::clone(&u1_calls),
            Arc::clone(&u2_calls),
            Arc::clone(&u3_calls),
            Arc::clone(&u4_calls),
            Arc::clone(&research_calls),
            Arc::clone(&architect_calls),
            Arc::clone(&verify_calls),
            Arc::clone(&u2_should_fail),
        );
        let store_check = store.clone();
        let seen_mid_wave_run_id = Arc::new(StdMutex::new(String::new()));
        let seen_mid_wave_clone = Arc::clone(&seen_mid_wave_run_id);
        let u1_mid_state_ok = Arc::new(AtomicBool::new(false));
        let u1_mid_ok_clone = Arc::clone(&u1_mid_state_ok);
        let u4_mid_state_ok = Arc::new(AtomicBool::new(false));
        let u4_mid_ok_clone = Arc::clone(&u4_mid_state_ok);

        let llm = MockLlm::new(move |sid, _, msgs, _, _| {
            let (u1_c, u2_c, u3_c, u4_c, r_c, a_c, v_c, u2_fail) = (
                Arc::clone(&u1_c),
                Arc::clone(&u2_c),
                Arc::clone(&u3_c),
                Arc::clone(&u4_c),
                Arc::clone(&r_c),
                Arc::clone(&a_c),
                Arc::clone(&v_c),
                Arc::clone(&u2_fail),
            );
            let store_check = store_check.clone();
            let seen_mid = Arc::clone(&seen_mid_wave_clone);
            let u1_mid = Arc::clone(&u1_mid_ok_clone);
            let u4_mid = Arc::clone(&u4_mid_ok_clone);
            async move {
                let user_text = msgs
                    .iter()
                    .find(|m| m.role == "user")
                    .and_then(|m| m.content.as_deref())
                    .unwrap_or("");
                if sid.contains("-research") {
                    r_c.fetch_add(1, Ordering::SeqCst);
                    assert!(!user_text.contains("<dag-units>"));
                    Ok(assistant_outcome("调研完成：定位 4 个独立文件"))
                } else if sid.contains("-architect") {
                    a_c.fetch_add(1, Ordering::SeqCst);
                    assert!(user_text.contains("调研完成"));
                    // 断言 orchestrator 已为喂给 DagWave 的规划阶段注入 DAG 输出契约（ISS-003/ISS-017）
                    assert!(user_text.contains("DAG 输出契约"));
                    assert!(user_text.contains("<dag-units>"));
                    // 模拟真实子代理返回标准回报 JSON 且把 units 放在顶层同级字段（会被 parse_final_handoff 剥离）
                    Ok(assistant_outcome(
                        &json!({
                            "summary": "# 规划方案\n按两波次并行执行",
                            "modified_files": [],
                            "verification": "",
                            "risks": [],
                            "units": [
                                { "unit_id": "u1", "title": "单元一", "prompt": "实现 u1", "owned_paths": ["u1.txt"] },
                                { "unit_id": "u2", "title": "单元二", "prompt": "实现 u2", "owned_paths": ["u2.txt"] },
                                { "unit_id": "u3", "title": "单元三", "prompt": "实现 u3", "depends_on": ["u2"], "owned_paths": ["u3.txt"] },
                                { "unit_id": "u4", "title": "单元四", "prompt": "实现 u4", "depends_on": ["u1"], "owned_paths": ["u4.txt"] }
                            ]
                        })
                        .to_string(),
                    ))
                } else if sid.contains("-u1") {
                    u1_c.fetch_add(1, Ordering::SeqCst);
                    // 断言 DagWave 展开并传入了阶段 prompt_template 内容（ISS-005）
                    assert!(user_text.contains("按已批准的 DAG 波次并行派发独立单元实现"));
                    // 断言第一波运行期间，第二波单元 u3/u4 仍为 Pending 且 attempt=0（ISS-004）
                    let run_id = seen_mid.lock().unwrap().clone();
                    if !run_id.is_empty() {
                        let snap = store_check.load(&run_id).unwrap();
                        let by_id: HashMap<&str, &UnitRunState> = snap.stages[2]
                            .units
                            .iter()
                            .map(|u| (u.unit_id.as_str(), u))
                            .collect();
                        if by_id["u3"].status == UnitStatus::Pending
                            && by_id["u3"].attempt == 0
                            && by_id["u4"].status == UnitStatus::Pending
                            && by_id["u4"].attempt == 0
                        {
                            u1_mid.store(true, Ordering::SeqCst);
                        }
                    }
                    Ok(assistant_outcome("u1 已完成"))
                } else if sid.contains("-u2") {
                    u2_c.fetch_add(1, Ordering::SeqCst);
                    if u2_fail.load(Ordering::SeqCst) {
                        bail!("模拟 u2 瞬态失败")
                    }
                    Ok(assistant_outcome("u2 重试完成"))
                } else if sid.contains("-u3") {
                    u3_c.fetch_add(1, Ordering::SeqCst);
                    Ok(assistant_outcome("u3 完成"))
                } else if sid.contains("-u4") {
                    u4_c.fetch_add(1, Ordering::SeqCst);
                    // 第二波运行时，第一波 u1 必须已完整持久化 Completed + trace_path + summary（ISS-001）
                    let run_id = seen_mid.lock().unwrap().clone();
                    if !run_id.is_empty() {
                        let snap = store_check.load(&run_id).unwrap();
                        let u1 = snap.stages[2]
                            .units
                            .iter()
                            .find(|u| u.unit_id == "u1")
                            .unwrap();
                        if u1.status == UnitStatus::Completed
                            && u1.trace_path.is_some()
                            && u1.summary.as_deref().is_some_and(|s| s.contains("u1 已完成"))
                        {
                            u4_mid.store(true, Ordering::SeqCst);
                        }
                    }
                    Ok(assistant_outcome("u4 完成"))
                } else if sid.contains("-verify") {
                    v_c.fetch_add(1, Ordering::SeqCst);
                    assert!(user_text.contains("u1 已完成"));
                    assert!(user_text.contains("u2 重试完成"));
                    assert!(user_text.contains("u3 完成"));
                    assert!(user_text.contains("u4 完成"));
                    Ok(assistant_outcome("全波次审查全绿"))
                } else {
                    bail!("unexpected sid: {sid}")
                }
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let mut progress_msgs = Vec::new();
        let failed = WorkflowOrchestrator::start_run(
            &def,
            "并行拆分三个独立模块实现并验证",
            WorkflowTier::Auto,
            &env,
            &store,
            CancellationToken::new(),
            |evt| match evt {
                WorkflowEvent::RunStarted { run_id, .. } => {
                    *seen_mid_wave_run_id.lock().unwrap() = run_id.to_string();
                }
                WorkflowEvent::UnitProgress { summary, .. } => {
                    progress_msgs.push(summary.to_string());
                }
                _ => {}
            },
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("parallel 档位不应调用 main_turn"),
        )
        .await
        .unwrap();

        assert!(u1_mid_state_ok.load(Ordering::SeqCst));
        assert!(u4_mid_state_ok.load(Ordering::SeqCst));
        assert_eq!(failed.tier, WorkflowTier::Parallel);
        assert_eq!(failed.status, UnitStatus::Failed);
        assert!(progress_msgs.iter().any(|m| m.contains("波次 1/2 启动")));
        assert!(progress_msgs.iter().any(|m| m.contains("波次 2/2 启动")));

        let wave_units: HashMap<&str, &UnitRunState> = failed.stages[2]
            .units
            .iter()
            .map(|u| (u.unit_id.as_str(), u))
            .collect();
        assert_eq!(wave_units["u1"].status, UnitStatus::Completed);
        assert_eq!(wave_units["u1"].attempt, 1);
        assert_eq!(wave_units["u2"].status, UnitStatus::Failed);
        assert_eq!(wave_units["u2"].attempt, 1);
        assert_eq!(wave_units["u3"].status, UnitStatus::Skipped);
        assert_eq!(wave_units["u3"].attempt, 0);
        assert_eq!(wave_units["u4"].status, UnitStatus::Completed);
        assert_eq!(wave_units["u4"].attempt, 1);

        // 恢复 u2 后仅重试 u2（级联执行 u3），u1/u4/research/architect 均不重跑
        u2_should_fail.store(false, Ordering::SeqCst);
        let recovered = WorkflowOrchestrator::retry_run(
            &failed.run_id,
            Some("u2"),
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| panic!("已批准的 architect 门禁不应重复触发"),
            async |_, _, _| panic!("parallel 档位不应调用 main_turn"),
        )
        .await
        .unwrap();

        assert_eq!(recovered.status, UnitStatus::Completed);
        assert_eq!(research_calls.load(Ordering::SeqCst), 1);
        assert_eq!(architect_calls.load(Ordering::SeqCst), 1);
        assert_eq!(u1_calls.load(Ordering::SeqCst), 1);
        assert_eq!(u2_calls.load(Ordering::SeqCst), 2);
        assert_eq!(u3_calls.load(Ordering::SeqCst), 1);
        assert_eq!(u4_calls.load(Ordering::SeqCst), 1);
        assert_eq!(verify_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            store.read_artifact(&failed.run_id, "review.md").unwrap(),
            "全波次审查全绿"
        );
    }

    #[tokio::test]
    async fn worktree_merge_conflict_pauses_wave2_as_pending_and_retry_recovers_all() {
        let root = TestDir::new("conflict_resume");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_git_repo(&repo);

        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "wt_conflict"
[tiers]
fast = ["plan", "wave"]
[[stages]]
id = "plan"
title = "规划"
kind = "main_turn"
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
output_artifact = "wave_report.md"
prompt_template = "请严格按模板执行：{{task}}"
"#,
        )
        .unwrap();

        let conflict_round = Arc::new(AtomicBool::new(true));
        let cr = Arc::clone(&conflict_round);
        let c_calls = Arc::new(AtomicUsize::new(0));
        let cc = Arc::clone(&c_calls);
        let d_calls = Arc::new(AtomicUsize::new(0));
        let dc = Arc::clone(&d_calls);

        let llm = MockLlm::new(move |sid, _, msgs, _, _| {
            let cr = Arc::clone(&cr);
            let cc = Arc::clone(&cc);
            let dc = Arc::clone(&dc);
            async move {
                let tool_replies = msgs.iter().filter(|m| m.role == "tool").count();
                if sid.contains("-a") && tool_replies == 0 {
                    Ok(tool_call_outcome(
                        "ca",
                        "write_file",
                        json!({"path": "shared.txt", "content": "from a\n"}),
                    ))
                } else if sid.contains("-b") && tool_replies == 0 {
                    let target = if cr.load(Ordering::SeqCst) {
                        "shared.txt"
                    } else {
                        "b.txt"
                    };
                    Ok(tool_call_outcome(
                        "cb",
                        "write_file",
                        json!({"path": target, "content": "from b\n"}),
                    ))
                } else if sid.contains("-c") && tool_replies == 0 {
                    cc.fetch_add(1, Ordering::SeqCst);
                    Ok(tool_call_outcome(
                        "cc",
                        "write_file",
                        json!({"path": "c.txt", "content": "from c\n"}),
                    ))
                } else if sid.contains("-d") && tool_replies == 0 {
                    dc.fetch_add(1, Ordering::SeqCst);
                    Ok(tool_call_outcome(
                        "cd",
                        "write_file",
                        json!({"path": "d.txt", "content": "from d\n"}),
                    ))
                } else {
                    Ok(assistant_outcome(&format!("{sid} done")))
                }
            }
        });
        let env = make_env_inner(root.path(), &repo, llm, true);

        let plan_json = r#"{
  "units": [
    { "unit_id": "a", "prompt": "write a" },
    { "unit_id": "b", "prompt": "write b" },
    { "unit_id": "c", "prompt": "write c" },
    { "unit_id": "d", "prompt": "write d", "depends_on": ["c"] }
  ]
}"#;

        let first = WorkflowOrchestrator::start_run(
            &def,
            "验证波次冲突暂停",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok(plan_json.to_string()),
        )
        .await
        .unwrap();

        assert_eq!(first.status, UnitStatus::Failed);
        let by_id: HashMap<&str, &UnitRunState> = first.stages[1]
            .units
            .iter()
            .map(|u| (u.unit_id.as_str(), u))
            .collect();
        // Wave 2 的独立下游 d（仅依赖已成功的 c）必须保持 Pending（而非 Skipped）且 attempt=0
        assert_eq!(by_id["c"].status, UnitStatus::Completed);
        assert_eq!(by_id["d"].status, UnitStatus::Pending);
        assert_eq!(by_id["d"].attempt, 0);
        assert_eq!(d_calls.load(Ordering::SeqCst), 0);

        // 消除冲突后重试全部失败单元：c 不重跑，d 正常执行并全绿完成（ISS-002 / ISS-012）
        conflict_round.store(false, Ordering::SeqCst);
        let recovered = WorkflowOrchestrator::retry_run(
            &first.run_id,
            None,
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 已完成不应重跑"),
        )
        .await
        .unwrap();
        assert_eq!(recovered.status, UnitStatus::Completed);
        assert_eq!(c_calls.load(Ordering::SeqCst), 1);
        assert_eq!(d_calls.load(Ordering::SeqCst), 1);
        assert!(repo.join("d.txt").is_file());
    }

    #[tokio::test]
    async fn subagent_can_read_truncated_artifact_tail_but_not_other_run_artifacts() {
        let root = TestDir::new("artifact_read");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let other_secret = store
            .write_artifact("other-run", "secret.md", "OTHER-SECRET")
            .unwrap();

        let def: WorkflowDef = toml::from_str(
            r#"
name = "long_artifact"
[tiers]
fast = ["produce", "consume"]
[[stages]]
id = "produce"
title = "生成超长产物"
kind = "main_turn"
output_artifact = "big.md"
[[stages]]
id = "consume"
title = "读取尾部"
kind = "subagent"
role = "research"
input_artifacts = ["big.md"]
output_artifact = "out.md"
"#,
        )
        .unwrap();

        let other_secret_clone = other_secret.clone();
        let llm = MockLlm::new(move |_, _, msgs, _, _| {
            let other_secret_clone = other_secret_clone.clone();
            async move {
                let tool_msgs: Vec<&str> = msgs
                    .iter()
                    .filter(|m| m.role == "tool")
                    .filter_map(|m| m.content.as_deref())
                    .collect();
                if tool_msgs.is_empty() {
                    let user_text = msgs
                        .iter()
                        .find(|m| m.role == "user")
                        .and_then(|m| m.content.as_deref())
                        .unwrap_or("");
                    assert!(user_text.contains("已截断，完整文件见"));
                    let marker = "### big.md（路径：";
                    let start = user_text.find(marker).unwrap() + marker.len();
                    let end = user_text[start..].find('）').unwrap() + start;
                    let big_path = &user_text[start..end];
                    // 先读本 run 的超长 big.md 尾部（应成功），再尝试读 other-run 的产物（应被拒绝）
                    Ok(ChatOutcome {
                        cut: None,
                        message: Message {
                            role: "assistant".to_string(),
                            content: None,
                            reasoning_content: None,
                            thinking_blocks: Vec::new(),
                            tool_calls: Some(vec![
                                ToolCall {
                                    id: "r1".to_string(),
                                    kind: "function".to_string(),
                                    function: FunctionCall {
                                        name: "read_file".to_string(),
                                        arguments: json!({"path": big_path, "start_line": 695, "end_line": 710}).to_string(),
                                    },
                                },
                                ToolCall {
                                    id: "r2".to_string(),
                                    kind: "function".to_string(),
                                    function: FunctionCall {
                                        name: "read_file".to_string(),
                                        arguments: json!({"path": other_secret_clone.display().to_string()}).to_string(),
                                    },
                                },
                            ]),
                            tool_call_id: None,
                            images: Vec::new(),
                        },
                        usage: None,
                    })
                } else {
                    assert!(tool_msgs[0].contains("TAIL-SENTINEL-9942"));
                    assert!(tool_msgs[1].contains("禁止访问工作目录之外的路径"));
                    Ok(assistant_outcome("已读取 TAIL-SENTINEL-9942 且越界被拦截"))
                }
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let big_content = format!(
            "{}TAIL-SENTINEL-9942\n",
            "line padding content 123456789\n".repeat(700)
        );
        let done = WorkflowOrchestrator::start_run(
            &def,
            "读取超长产物尾部",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok(big_content.clone()),
        )
        .await
        .unwrap();

        assert_eq!(done.status, UnitStatus::Completed);
        assert!(
            store
                .read_artifact(&done.run_id, "out.md")
                .unwrap()
                .contains("TAIL-SENTINEL-9942")
        );
    }

    #[tokio::test]
    async fn gate_preview_recovers_without_output_artifact_and_errors_when_declared_artifact_missing()
    {
        let root = TestDir::new("gate_preview");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let llm = MockLlm::new(|_, _, _, _, _| async move { Ok(assistant_outcome("ok")) });
        let env = make_env(root.path(), &work_dir, llm);

        // 1) 未声明 output_artifact 的审批阶段在 Abort 后 resume 必须仍保留完整门禁预览（ISS-007）
        let no_artifact_def: WorkflowDef = toml::from_str(
            r#"
name = "no_out_gate"
[tiers]
fast = ["draft", "finish"]
[[stages]]
id = "draft"
title = "草案"
kind = "main_turn"
require_approval = true
[[stages]]
id = "finish"
title = "收尾"
kind = "main_turn"
"#,
        )
        .unwrap();

        let paused = WorkflowOrchestrator::start_run(
            &no_artifact_def,
            "无输出文件门禁",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Abort,
            async |stage, _, _| {
                assert_eq!(stage.id, "draft");
                Ok("重要审批预览内容-XYZ".to_string())
            },
        )
        .await
        .unwrap();
        assert!(!paused.stages[0].approved);

        let mut resumed_preview = String::new();
        let finished = WorkflowOrchestrator::resume_run(
            &paused.run_id,
            &no_artifact_def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, preview| {
                resumed_preview = preview.to_string();
                GateDecision::Proceed
            },
            async |stage, _, _| {
                assert_eq!(stage.id, "finish");
                Ok("done".to_string())
            },
        )
        .await
        .unwrap();
        assert_eq!(finished.status, UnitStatus::Completed);
        assert!(resumed_preview.contains("重要审批预览内容-XYZ"));

        // 2) 已声明 output_artifact 但在 resume 前被删除时，必须报错并保持待审批状态
        let with_artifact_def: WorkflowDef = toml::from_str(
            r#"
name = "with_out_gate"
[tiers]
fast = ["draft", "finish"]
[[stages]]
id = "draft"
title = "草案"
kind = "main_turn"
require_approval = true
output_artifact = "draft.md"
[[stages]]
id = "finish"
title = "收尾"
kind = "main_turn"
"#,
        )
        .unwrap();

        let paused2 = WorkflowOrchestrator::start_run(
            &with_artifact_def,
            "声明产物门禁",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Abort,
            async |_, _, _| Ok("draft content".to_string()),
        )
        .await
        .unwrap();
        fs::remove_file(store.artifacts_dir(&paused2.run_id).unwrap().join("draft.md")).unwrap();

        let err = WorkflowOrchestrator::resume_run(
            &paused2.run_id,
            &with_artifact_def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| panic!("缺失声明产物时不应静默触发空预览审批"),
            async |_, _, _| panic!("不应执行后续阶段"),
        )
        .await;
        assert!(err.is_err());
        let still_paused = store.load(&paused2.run_id).unwrap();
        assert!(!still_paused.stages[0].approved);
        assert_eq!(still_paused.stages[0].status, UnitStatus::Completed);
    }

    #[tokio::test]
    async fn artifact_write_error_transitions_to_failed_and_retry_recovers_without_rerunning_subagent()
    {
        let root = TestDir::new("artifact_err");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "save_fail"
[tiers]
fast = ["plan"]
[[stages]]
id = "plan"
title = "规划"
kind = "subagent"
role = "architect"
output_artifact = "plan.md"
"#,
        )
        .unwrap();

        let arch_calls = Arc::new(AtomicUsize::new(0));
        let ac = Arc::clone(&arch_calls);
        let store_block = store.clone();
        let run_id_box = Arc::new(StdMutex::new(String::new()));
        let rb = Arc::clone(&run_id_box);
        let llm = MockLlm::new(move |_, _, _, _, _| {
            let ac = Arc::clone(&ac);
            let store_block = store_block.clone();
            let rb = Arc::clone(&rb);
            async move {
                ac.fetch_add(1, Ordering::SeqCst);
                let run_id = rb.lock().unwrap().clone();
                // 在写入产物前放置同名目录制造 write_artifact 失败（ISS-008）
                fs::create_dir_all(store_block.artifacts_dir(&run_id).unwrap().join("plan.md"))
                    .unwrap();
                Ok(assistant_outcome("完整方案文本-FROM-TRACE"))
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let mut events = Vec::new();
        let failed = WorkflowOrchestrator::start_run(
            &def,
            "触发产物写入失败",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |evt| match evt {
                WorkflowEvent::RunStarted { run_id, .. } => {
                    *run_id_box.lock().unwrap() = run_id.to_string();
                }
                WorkflowEvent::StageCompleted { ok, .. } => events.push(format!("stage:{ok}")),
                WorkflowEvent::RunCompleted { ok, .. } => events.push(format!("run:{ok}")),
                _ => {}
            },
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok("unused".to_string()),
        )
        .await
        .unwrap();

        assert_eq!(failed.status, UnitStatus::Failed);
        assert_eq!(failed.stages[0].status, UnitStatus::Failed);
        assert_eq!(failed.stages[0].units[0].status, UnitStatus::Completed);
        assert!(failed.stages[0].error.as_deref().unwrap().contains(ARTIFACT_SAVE_ERR_PREFIX));
        assert_eq!(events, vec!["stage:false", "run:false"]);

        // 清理阻塞目录后 retry：从 trace 恢复 plan.md，architect 不重复执行
        fs::remove_dir(store.artifacts_dir(&failed.run_id).unwrap().join("plan.md")).unwrap();
        let recovered = WorkflowOrchestrator::retry_run(
            &failed.run_id,
            None,
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok("unused".to_string()),
        )
        .await
        .unwrap();

        assert_eq!(recovered.status, UnitStatus::Completed);
        assert_eq!(arch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            store.read_artifact(&failed.run_id, "plan.md").unwrap(),
            "完整方案文本-FROM-TRACE"
        );
    }

    #[tokio::test]
    async fn cross_stage_duplicate_unit_ids_and_validation_before_mutation() {
        let root = TestDir::new("dup_unit_id");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "two_waves"
[tiers]
fast = ["plan", "wave_a", "wave_b"]
[[stages]]
id = "plan"
title = "规划"
kind = "main_turn"
output_artifact = "plan.md"
[[stages]]
id = "wave_a"
title = "波次 A"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
[[stages]]
id = "wave_b"
title = "波次 B"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
"#,
        )
        .unwrap();

        let fail_wave_b_u1 = Arc::new(AtomicBool::new(true));
        let fb = Arc::clone(&fail_wave_b_u1);
        let wave_a_calls = Arc::new(AtomicUsize::new(0));
        let wac = Arc::clone(&wave_a_calls);
        let seen_wave_b = Arc::new(AtomicBool::new(false));
        let swb = Arc::clone(&seen_wave_b);

        let llm = MockLlm::new(move |sid, _, msgs, _, _| {
            let fb = Arc::clone(&fb);
            let wac = Arc::clone(&wac);
            let swb = Arc::clone(&swb);
            async move {
                let user_text = msgs
                    .iter()
                    .find(|m| m.role == "user")
                    .and_then(|m| m.content.as_deref())
                    .unwrap_or("");
                if user_text.contains("WAVE-B-MARKER") {
                    swb.store(true, Ordering::SeqCst);
                    if fb.load(Ordering::SeqCst) {
                        bail!("wave_b u1 failed")
                    }
                    return Ok(assistant_outcome("wave_b u1 ok"));
                }
                wac.fetch_add(1, Ordering::SeqCst);
                Ok(assistant_outcome(&format!("{sid} wave_a ok")))
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let plan_json = r#"{
  "units": [
    { "unit_id": "u1", "prompt": "run u1", "owned_paths": ["u1.txt"] }
  ]
}"#;
        let first = WorkflowOrchestrator::start_run(
            &def,
            "跨阶段同名单元",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok(plan_json.to_string()),
        )
        .await
        .unwrap();
        // wave_a 与 wave_b 使用同一份 plan.md：第一次把 wave_a 跑成功，然后人为构造 wave_b 的失败记录验证消歧（ISS-009）
        assert_eq!(first.status, UnitStatus::Completed);
        assert_eq!(wave_a_calls.load(Ordering::SeqCst), 2);
        let _ = seen_wave_b;

        let mut modified = first.clone();
        modified.status = UnitStatus::Failed;
        modified.stages[2].status = UnitStatus::Failed;
        modified.stages[2].units[0].status = UnitStatus::Failed;
        modified.stages[2].units[0].error = Some("模拟 wave_b 失败".to_string());
        store.save(&modified).unwrap();

        // 覆盖 plan.md 让 wave_b 的 u1 先走 WAVE-B-MARKER（已恢复为成功）
        let plan_b = r#"{
  "units": [
    { "unit_id": "u1", "prompt": "WAVE-B-MARKER", "owned_paths": ["u1.txt"] }
  ]
}"#;
        store.write_artifact(&first.run_id, "plan.md", plan_b).unwrap();
        fail_wave_b_u1.store(false, Ordering::SeqCst);

        // 未限定阶段名时仍应精准定位唯一的 failed 单元 wave_b:u1，不重跑已成功的 wave_a:u1
        let retried = WorkflowOrchestrator::retry_run(
            &first.run_id,
            Some("u1"),
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 已完成"),
        )
        .await
        .unwrap();
        assert_eq!(retried.status, UnitStatus::Completed);
        assert_eq!(retried.stages[1].units[0].attempt, 1);
        assert_eq!(retried.stages[2].units[0].attempt, 2);

        // 验证预校验失败时不原地修改前面单元为 Running / attempt+1（ISS-013）
        let mut partial = retried.clone();
        partial.status = UnitStatus::Failed;
        partial.stages[2].status = UnitStatus::Pending;
        partial.stages[2].units = vec![
            UnitRunState {
                unit_id: "u1".to_string(),
                title: "u1".to_string(),
                role: Some("worker".to_string()),
                depends_on: Vec::new(),
                owned_paths: vec!["u1.txt".to_string()],
                status: UnitStatus::Pending,
                attempt: 0,
                trace_path: None,
                summary: None,
                error: None,
                modified_files: Vec::new(),
                updated_at_secs: 1,
            },
            UnitRunState {
                unit_id: "ghost".to_string(),
                title: "ghost".to_string(),
                role: Some("worker".to_string()),
                depends_on: Vec::new(),
                owned_paths: vec!["ghost.txt".to_string()],
                status: UnitStatus::Pending,
                attempt: 0,
                trace_path: None,
                summary: None,
                error: None,
                modified_files: Vec::new(),
                updated_at_secs: 1,
            },
        ];
        store.save(&partial).unwrap();

        let bad_run = WorkflowOrchestrator::resume_run(
            &first.run_id,
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 已完成"),
        )
        .await
        .unwrap();
        assert_eq!(bad_run.status, UnitStatus::Failed);
        assert_eq!(bad_run.stages[2].units[0].status, UnitStatus::Pending);
        assert_eq!(bad_run.stages[2].units[0].attempt, 0);
    }

    #[tokio::test]
    async fn resume_rejects_incompatible_definition_changes() {
        let root = TestDir::new("def_compat");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def = WorkflowRegistry::builtin().get("dev").unwrap().clone();
        let llm = MockLlm::new(|_, _, _, _, _| async move { Ok(assistant_outcome("方案内容")) });
        let env = make_env(root.path(), &work_dir, llm);

        let paused = WorkflowOrchestrator::start_run(
            &def,
            "重构模块接口契约",
            WorkflowTier::Standard,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Abort,
            async |_, _, _| panic!("Abort 后不应执行"),
        )
        .await
        .unwrap();
        assert!(!paused.stages[0].approved);

        // 移除 require_approval 后必须拒绝续跑，防止静默跳过待审批门禁（ISS-010）
        let mut no_gate_def = def.clone();
        no_gate_def.stages[1].require_approval = false;
        assert!(
            WorkflowOrchestrator::resume_run(
                &paused.run_id,
                &no_gate_def,
                &env,
                &store,
                CancellationToken::new(),
                |_| {},
                |_, _| GateDecision::Proceed,
                async |_, _, _| Ok("x".to_string()),
            )
            .await
            .is_err()
        );

        // 修改阶段 output_artifact 或重排顺序也必须拒绝续跑
        let mut bad_artifact_def = def.clone();
        bad_artifact_def.stages[1].output_artifact = Some("other.md".to_string());
        assert!(
            WorkflowOrchestrator::resume_run(
                &paused.run_id,
                &bad_artifact_def,
                &env,
                &store,
                CancellationToken::new(),
                |_| {},
                |_, _| GateDecision::Proceed,
                async |_, _, _| Ok("x".to_string()),
            )
            .await
            .is_err()
        );

        let mut reordered_def = def.clone();
        reordered_def.tiers.insert(
            "standard".to_string(),
            vec!["implement".to_string(), "architect".to_string(), "verify".to_string()],
        );
        assert!(
            WorkflowOrchestrator::resume_run(
                &paused.run_id,
                &reordered_def,
                &env,
                &store,
                CancellationToken::new(),
                |_| {},
                |_, _| GateDecision::Proceed,
                async |_, _, _| Ok("x".to_string()),
            )
            .await
            .is_err()
        );
    }

    #[tokio::test]
    async fn targeted_retry_does_not_reset_unrelated_failed_unit_or_blocked_dependent() {
        let root = TestDir::new("partial_retry");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));

        let def: WorkflowDef = toml::from_str(
            r#"
name = "custom"
[tiers]
fast = ["plan", "wave"]
[[stages]]
id = "plan"
title = "规划"
kind = "main_turn"
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
output_artifact = "wave_report.md"
"#,
        )
        .unwrap();

        let fail_u2 = Arc::new(AtomicBool::new(true));
        let fail_u4 = Arc::new(AtomicBool::new(true));
        let f2 = Arc::clone(&fail_u2);
        let f4 = Arc::clone(&fail_u4);
        let llm = MockLlm::new(move |sid, _, _, _, _| {
            let (f2, f4) = (Arc::clone(&f2), Arc::clone(&f4));
            async move {
                if sid.contains("-u2") && f2.load(Ordering::SeqCst) {
                    bail!("u2 失败");
                }
                if sid.contains("-u4") && f4.load(Ordering::SeqCst) {
                    bail!("u4 失败");
                }
                Ok(assistant_outcome(&format!("{sid} ok")))
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let plan_json = r#"{
  "units": [
    { "unit_id": "u1", "prompt": "p1", "owned_paths": ["u1.txt"] },
    { "unit_id": "u2", "prompt": "p2", "owned_paths": ["u2.txt"] },
    { "unit_id": "u3", "prompt": "p3", "depends_on": ["u2"], "owned_paths": ["u3.txt"] },
    { "unit_id": "u4", "prompt": "p4", "owned_paths": ["u4.txt"] },
    { "unit_id": "u5", "prompt": "p5", "depends_on": ["u2", "u4"], "owned_paths": ["u5.txt"] }
  ]
}"#;

        let first = WorkflowOrchestrator::start_run(
            &def,
            "简单任务",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok(plan_json.to_string()),
        )
        .await
        .unwrap();
        assert_eq!(first.status, UnitStatus::Failed);

        fail_u2.store(false, Ordering::SeqCst);
        let second = WorkflowOrchestrator::retry_run(
            &first.run_id,
            Some("u2"),
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 已完成不应重跑"),
        )
        .await
        .unwrap();
        assert_eq!(second.status, UnitStatus::Failed);
        let by_id: HashMap<&str, &UnitRunState> = second.stages[1]
            .units
            .iter()
            .map(|u| (u.unit_id.as_str(), u))
            .collect();
        assert_eq!(by_id["u1"].status, UnitStatus::Completed);
        assert_eq!(by_id["u1"].attempt, 1);
        assert_eq!(by_id["u2"].status, UnitStatus::Completed);
        assert_eq!(by_id["u2"].attempt, 2);
        assert_eq!(by_id["u3"].status, UnitStatus::Completed);
        assert_eq!(by_id["u3"].attempt, 1);
        assert_eq!(by_id["u4"].status, UnitStatus::Failed);
        assert_eq!(by_id["u4"].attempt, 1);
        assert_eq!(by_id["u5"].status, UnitStatus::Skipped);
        assert_eq!(by_id["u5"].attempt, 0);

        fail_u4.store(false, Ordering::SeqCst);
        let final_state = WorkflowOrchestrator::retry_run(
            &first.run_id,
            None,
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 已完成不应重跑"),
        )
        .await
        .unwrap();
        assert_eq!(final_state.status, UnitStatus::Completed);
        let final_by_id: HashMap<&str, &UnitRunState> = final_state.stages[1]
            .units
            .iter()
            .map(|u| (u.unit_id.as_str(), u))
            .collect();
        assert_eq!(final_by_id["u1"].attempt, 1);
        assert_eq!(final_by_id["u2"].attempt, 2);
        assert_eq!(final_by_id["u3"].attempt, 1);
        assert_eq!(final_by_id["u4"].attempt, 2);
        assert_eq!(final_by_id["u5"].attempt, 1);
        assert!(
            final_by_id
                .values()
                .all(|u| u.status == UnitStatus::Completed)
        );
    }

    #[tokio::test]
    async fn cancellation_pauses_cleanly_and_custom_workflow_falls_back_for_auto_tier() {
        let root = TestDir::new("cancel_and_fallback");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let llm = MockLlm::new(|_, _, _, _, _| async move { Ok(assistant_outcome("ok")) });
        let env = make_env(root.path(), &work_dir, llm);

        let custom_def: WorkflowDef = toml::from_str(
            r#"
name = "lite"
[tiers]
fast = ["step1", "step2"]
[[stages]]
id = "step1"
title = "第一步"
kind = "main_turn"
output_artifact = "s1.md"
[[stages]]
id = "step2"
title = "第二步"
kind = "main_turn"
input_artifacts = ["s1.md"]
"#,
        )
        .unwrap();

        assert!(
            WorkflowOrchestrator::start_run(
                &custom_def,
                "并行改造多个模块",
                WorkflowTier::Parallel,
                &env,
                &store,
                CancellationToken::new(),
                |_| {},
                |_, _| GateDecision::Proceed,
                async |_, _, _| Ok("ok".to_string()),
            )
            .await
            .is_err()
        );

        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        let paused = WorkflowOrchestrator::start_run(
            &custom_def,
            "并行拆分多个模块并重构架构",
            WorkflowTier::Auto,
            &env,
            &store,
            cancel,
            |_| {},
            |_, _| GateDecision::Proceed,
            async |stage, _, _| {
                if stage.id == "step1" {
                    cancel_trigger.cancel();
                    Ok("step1 输出".to_string())
                } else {
                    panic!("step1 已取消不应执行 step2")
                }
            },
        )
        .await
        .unwrap();

        assert_eq!(paused.tier, WorkflowTier::Fast);
        assert_eq!(paused.status, UnitStatus::Pending);
        assert_eq!(paused.stages[0].status, UnitStatus::Pending);
        assert_eq!(paused.stages[1].status, UnitStatus::Pending);

        let resumed = WorkflowOrchestrator::resume_run(
            &paused.run_id,
            &custom_def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |stage, prompt, _| {
                if stage.id == "step2" {
                    assert!(prompt.contains("step1 done"));
                }
                Ok(format!("{} done", stage.id))
            },
        )
        .await
        .unwrap();
        assert_eq!(resumed.status, UnitStatus::Completed);
        assert_eq!(resumed.stages[0].status, UnitStatus::Completed);
        assert_eq!(resumed.stages[1].status, UnitStatus::Completed);
    }

    #[tokio::test]
    async fn dag_preflight_failure_leaves_unstarted_units_pending_with_zero_attempts() {
        let root = TestDir::new("dag_preflight");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "preflight"
[tiers]
fast = ["plan", "wave"]
[[stages]]
id = "plan"
title = "规划"
kind = "main_turn"
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
"#,
        )
        .unwrap();
        let llm = MockLlm::new(|_, _, _, _, _| async move { panic!("预检失败不应调用 LLM") });
        let env = make_env(root.path(), &work_dir, llm);

        // 非 Git 目录下两个并行写手重叠 owned_paths，应在 run_subagent_dag 预检阶段被拒绝
        let overlapping_plan = r#"{
  "units": [
    { "unit_id": "u1", "prompt": "p1", "owned_paths": ["src/a.rs"] },
    { "unit_id": "u2", "prompt": "p2", "owned_paths": ["src/"] }
  ]
}"#;
        let failed = WorkflowOrchestrator::start_run(
            &def,
            "触发预检失败",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok(overlapping_plan.to_string()),
        )
        .await
        .unwrap();

        assert_eq!(failed.status, UnitStatus::Failed);
        assert_eq!(failed.stages[1].status, UnitStatus::Failed);
        assert_eq!(failed.stages[1].units[0].status, UnitStatus::Pending);
        assert_eq!(failed.stages[1].units[0].attempt, 0);
        assert_eq!(failed.stages[1].units[1].status, UnitStatus::Pending);
        assert_eq!(failed.stages[1].units[1].attempt, 0);
    }

    #[tokio::test]
    async fn done_event_sees_persisted_unit_trace_and_summary() {
        let root = TestDir::new("done_persisted");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "done_persist"
[tiers]
fast = ["plan", "wave"]
[[stages]]
id = "plan"
title = "规划"
kind = "main_turn"
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
"#,
        )
        .unwrap();
        let llm = MockLlm::new(|sid, _, _, _, _| async move {
            Ok(assistant_outcome(&format!("{sid}-SUMMARY-OK")))
        });
        let env = make_env(root.path(), &work_dir, llm);
        let plan_json = r#"{
  "units": [
    { "unit_id": "u1", "prompt": "p1", "owned_paths": ["u1.txt"] },
    { "unit_id": "u2", "prompt": "p2", "owned_paths": ["u2.txt"] }
  ]
}"#;

        let mut run_id = String::new();
        let mut verified_done_count = 0usize;
        let done = WorkflowOrchestrator::start_run(
            &def,
            "验证完成通知先持久化",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |evt| match evt {
                WorkflowEvent::RunStarted { run_id: rid, .. } => {
                    run_id = rid.to_string();
                }
                WorkflowEvent::UnitProgress { summary, .. } if summary.contains("完成") => {
                    // 收到 Done 通知时读取磁盘状态，同波全部单元必须已含 Completed + trace_path + summary（ISS-021）
                    let snap = store.load(&run_id).unwrap();
                    let target_id = if summary.contains("u1") { "u1" } else { "u2" };
                    let unit = snap.stages[1]
                        .units
                        .iter()
                        .find(|u| u.unit_id == target_id)
                        .unwrap();
                    assert_eq!(unit.status, UnitStatus::Completed);
                    assert!(unit.trace_path.is_some());
                    assert!(
                        unit.summary
                            .as_deref()
                            .is_some_and(|s| s.contains("SUMMARY-OK"))
                    );
                    verified_done_count += 1;
                }
                _ => {}
            },
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok(plan_json.to_string()),
        )
        .await
        .unwrap();

        assert_eq!(done.status, UnitStatus::Completed);
        assert_eq!(verified_done_count, 2);
    }

    #[tokio::test]
    async fn legacy_conflict_skipped_unit_recovers_on_full_and_targeted_retry() {
        let root = TestDir::new("legacy_skipped");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "legacy_wave"
[tiers]
fast = ["plan", "wave"]
[[stages]]
id = "plan"
title = "规划"
kind = "main_turn"
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
"#,
        )
        .unwrap();
        let plan_json = r#"{
  "units": [
    { "unit_id": "a", "prompt": "pa", "owned_paths": ["a.txt"] },
    { "unit_id": "b", "prompt": "pb", "owned_paths": ["b.txt"] },
    { "unit_id": "c", "prompt": "pc", "owned_paths": ["c.txt"] },
    { "unit_id": "d", "prompt": "pd", "depends_on": ["c"], "owned_paths": ["d.txt"] },
    { "unit_id": "e", "prompt": "pe", "depends_on": ["b"], "owned_paths": ["e.txt"] }
  ]
}"#;
        let c_calls = Arc::new(AtomicUsize::new(0));
        let cc = Arc::clone(&c_calls);
        let llm = MockLlm::new(move |sid, _, _, _, _| {
            let cc = Arc::clone(&cc);
            async move {
                if sid.ends_with("-c") {
                    cc.fetch_add(1, Ordering::SeqCst);
                }
                Ok(assistant_outcome(&format!("{sid} ok")))
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let unit = |id: &str, status: UnitStatus, deps: &[&str], attempt: u32| UnitRunState {
            unit_id: id.to_string(),
            title: id.to_string(),
            role: Some("worker".to_string()),
            depends_on: deps.iter().map(|s| (*s).to_string()).collect(),
            owned_paths: vec![format!("{id}.txt")],
            status,
            attempt,
            trace_path: None,
            summary: None,
            error: None,
            modified_files: Vec::new(),
            updated_at_secs: 1,
        };
        let make_legacy_state = |run_id: &str| {
            let mut st = WorkflowRunState::new(
                run_id,
                "legacy_wave",
                WorkflowTier::Fast,
                "遗留冲突检查点恢复",
                vec![
                    StageRunState {
                        stage_id: "plan".to_string(),
                        title: "规划".to_string(),
                        kind: WorkflowStageKind::MainTurn,
                        status: UnitStatus::Completed,
                        approved: true,
                        output_artifact: Some("plan.md".to_string()),
                        units: Vec::new(),
                        error: None,
                        updated_at_secs: 1,
                    },
                    StageRunState {
                        stage_id: "wave".to_string(),
                        title: "波次".to_string(),
                        kind: WorkflowStageKind::DagWave,
                        status: UnitStatus::Failed,
                        approved: true,
                        output_artifact: None,
                        units: vec![
                            unit("a", UnitStatus::Failed, &[], 1),
                            unit("b", UnitStatus::Failed, &[], 1),
                            unit("c", UnitStatus::Completed, &[], 1),
                            // 历史检查点误把仅依赖已成功 c 的独立下游 d 标为 Skipped
                            unit("d", UnitStatus::Skipped, &["c"], 0),
                            // 依赖仍失败 b 的 e 必须保持阻断
                            unit("e", UnitStatus::Skipped, &["b"], 0),
                        ],
                        error: Some("旧冲突".to_string()),
                        updated_at_secs: 1,
                    },
                ],
            );
            st.status = UnitStatus::Failed;
            store.write_artifact(run_id, "plan.md", plan_json).unwrap();
            store.save(&st).unwrap();
        };

        // 1) 定向重试 a：a 与未受阻的 d 恢复完成，b 维持 Failed，受 b 阻断的 e 维持 Skipped（ISS-022）
        make_legacy_state("legacy-targeted");
        let after_a = WorkflowOrchestrator::retry_run(
            "legacy-targeted",
            Some("a"),
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 已完成"),
        )
        .await
        .unwrap();
        assert_eq!(after_a.status, UnitStatus::Failed);
        let by_id: HashMap<&str, &UnitRunState> = after_a.stages[1]
            .units
            .iter()
            .map(|u| (u.unit_id.as_str(), u))
            .collect();
        assert_eq!(by_id["a"].status, UnitStatus::Completed);
        assert_eq!(by_id["b"].status, UnitStatus::Failed);
        assert_eq!(by_id["c"].status, UnitStatus::Completed);
        assert_eq!(by_id["d"].status, UnitStatus::Completed);
        assert_eq!(by_id["e"].status, UnitStatus::Skipped);
        assert_eq!(c_calls.load(Ordering::SeqCst), 0);

        // 2) 全量重试 None：a/b/d/e 全部恢复完成，c 不重跑（ISS-022）
        make_legacy_state("legacy-full");
        let after_full = WorkflowOrchestrator::retry_run(
            "legacy-full",
            None,
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 已完成"),
        )
        .await
        .unwrap();
        assert_eq!(after_full.status, UnitStatus::Completed);
        assert!(
            after_full.stages[1]
                .units
                .iter()
                .all(|u| u.status == UnitStatus::Completed)
        );
        assert_eq!(c_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn wave2_preflight_overlap_blocks_before_wave1_writes_workspace() {
        let root = TestDir::new("wave2_preflight");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "w2_preflight"
[tiers]
fast = ["plan", "wave"]
[[stages]]
id = "plan"
title = "规划"
kind = "main_turn"
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
"#,
        )
        .unwrap();

        let w1_calls = Arc::new(AtomicUsize::new(0));
        let wc = Arc::clone(&w1_calls);
        let llm = MockLlm::new(move |_sid, _, _, _, _| {
            let wc = Arc::clone(&wc);
            async move {
                wc.fetch_add(1, Ordering::SeqCst);
                Ok(tool_call_outcome(
                    "cw1",
                    "write_file",
                    json!({"path": "w1.txt", "content": "should not exist\n"}),
                ))
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        // 第 1 波合法，第 2 波两个 worker 在非 Git 工作区重叠 owned_paths；必须在第 1 波启动前整图拒绝（ISS-023）
        let plan_json = r#"{
  "units": [
    { "unit_id": "w1", "prompt": "write w1", "owned_paths": ["w1.txt"] },
    { "unit_id": "w2a", "prompt": "write a", "depends_on": ["w1"], "owned_paths": ["src/a.rs"] },
    { "unit_id": "w2b", "prompt": "write b", "depends_on": ["w1"], "owned_paths": ["src/"] }
  ]
}"#;
        let failed = WorkflowOrchestrator::start_run(
            &def,
            "验证第 2 波预检阻断",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok(plan_json.to_string()),
        )
        .await
        .unwrap();

        assert_eq!(failed.status, UnitStatus::Failed);
        assert_eq!(w1_calls.load(Ordering::SeqCst), 0);
        assert!(!work_dir.join("w1.txt").exists());
        assert!(
            failed.stages[1]
                .units
                .iter()
                .all(|u| u.status == UnitStatus::Pending && u.attempt == 0)
        );
    }

    #[tokio::test]
    async fn multiple_required_inputs_only_primary_planner_requires_dag() {
        let root = TestDir::new("multi_inputs");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "multi_req"
[tiers]
fast = ["research", "plan", "wave"]
[[stages]]
id = "research"
title = "调研"
kind = "subagent"
role = "research"
output_artifact = "research.md"
[[stages]]
id = "plan"
title = "规划"
kind = "subagent"
role = "architect"
input_artifacts = ["research.md"]
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["research.md", "plan.md"]
"#,
        )
        .unwrap();

        let llm = MockLlm::new(|sid, _, msgs, _, _| async move {
            let user_text = msgs
                .iter()
                .find(|m| m.role == "user")
                .and_then(|m| m.content.as_deref())
                .unwrap_or("");
            if sid.contains("-research") {
                // 多候选必需输入场景下允许 research 输出普通文本（不强制要求 DAG）（ISS-024 / ISS-028）
                assert!(user_text.contains("若本阶段负责规划可执行单元"));
                Ok(assistant_outcome("普通调研文本，不包含 DAG"))
            } else if sid.contains("-plan") {
                assert!(user_text.contains("DAG 输出契约"));
                assert!(user_text.contains("普通调研文本"));
                Ok(assistant_outcome(
                    r#"<dag-units>{"units":[{"unit_id":"u1","prompt":"do u1","owned_paths":["u1.txt"]}]}</dag-units>"#,
                ))
            } else {
                assert!(user_text.contains("普通调研文本"));
                Ok(assistant_outcome("u1 done"))
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let done = WorkflowOrchestrator::start_run(
            &def,
            "多输入产物工作流",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("无 main_turn"),
        )
        .await
        .unwrap();

        assert_eq!(done.status, UnitStatus::Completed);
        assert_eq!(
            store.read_artifact(&done.run_id, "research.md").unwrap(),
            "普通调研文本，不包含 DAG"
        );

        // 反向声明 input_artifacts = ["plan.md", "research.md"] 时同样不能把 research 误拒（ISS-028）
        let mut rev_def = def.clone();
        rev_def.stages[2].input_artifacts = vec!["plan.md".to_string(), "research.md".to_string()];
        let done_rev = WorkflowOrchestrator::start_run(
            &rev_def,
            "反向多输入产物工作流",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("无 main_turn"),
        )
        .await
        .unwrap();
        assert_eq!(done_rev.status, UnitStatus::Completed);
        assert_eq!(
            store.read_artifact(&done_rev.run_id, "research.md").unwrap(),
            "普通调研文本，不包含 DAG"
        );
    }

    #[tokio::test]
    async fn targeted_retry_handles_slash_colon_ids_ambiguity_and_failed_stage_with_completed_unit()
    {
        let root = TestDir::new("special_ids");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "special"
[tiers]
fast = ["plan", "wave"]
[[stages]]
id = "plan"
title = "规划"
kind = "main_turn"
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
"#,
        )
        .unwrap();
        let llm = MockLlm::new(|sid, _, _, _, _| async move {
            Ok(assistant_outcome(&format!("{sid} ok")))
        });
        let env = make_env(root.path(), &work_dir, llm);

        let unit = |id: &str, status: UnitStatus| UnitRunState {
            unit_id: id.to_string(),
            title: id.to_string(),
            role: Some("worker".to_string()),
            depends_on: Vec::new(),
            owned_paths: vec![format!("{}.txt", id.replace(['/', ':'], "_"))],
            status,
            attempt: 1,
            trace_path: None,
            summary: None,
            error: (status == UnitStatus::Failed).then(|| "failed".to_string()),
            modified_files: Vec::new(),
            updated_at_secs: 1,
        };

        // 1) 合法含 `/` 的 unit_id `parser/json` 可直接通过原始 ID 重试（ISS-025 / ISS-026）
        let plan_slash = r#"{
  "units": [
    { "unit_id": "parser/json", "prompt": "p", "owned_paths": ["parser_json.txt"] }
  ]
}"#;
        store.write_artifact("r-slash", "plan.md", plan_slash).unwrap();
        let mut st_slash = WorkflowRunState::new(
            "r-slash",
            "special",
            WorkflowTier::Fast,
            "斜杠 ID",
            vec![
                StageRunState {
                    stage_id: "plan".to_string(),
                    title: "规划".to_string(),
                    kind: WorkflowStageKind::MainTurn,
                    status: UnitStatus::Completed,
                    approved: true,
                    output_artifact: Some("plan.md".to_string()),
                    units: Vec::new(),
                    error: None,
                    updated_at_secs: 1,
                },
                StageRunState {
                    stage_id: "wave".to_string(),
                    title: "波次".to_string(),
                    kind: WorkflowStageKind::DagWave,
                    status: UnitStatus::Failed,
                    approved: true,
                    output_artifact: None,
                    units: vec![unit("parser/json", UnitStatus::Failed)],
                    error: Some("err".to_string()),
                    updated_at_secs: 1,
                },
            ],
        );
        st_slash.status = UnitStatus::Failed;
        store.save(&st_slash).unwrap();
        let res_slash = WorkflowOrchestrator::retry_run(
            "r-slash",
            Some("parser/json"),
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 已完成"),
        )
        .await
        .unwrap();
        assert_eq!(res_slash.status, UnitStatus::Completed);
        assert_eq!(res_slash.stages[1].units[0].attempt, 2);

        // 2) 同时存在 `wave:u1` 与 `u1` 时，传入 `wave:u1` 必须报歧义；传入 `wave:wave:u1` 唯一定位 `wave:u1`（ISS-025）
        let plan_amb = r#"{
  "units": [
    { "unit_id": "wave:u1", "prompt": "p1", "owned_paths": ["a.txt"] },
    { "unit_id": "u1", "prompt": "p2", "owned_paths": ["b.txt"] }
  ]
}"#;
        store.write_artifact("r-amb", "plan.md", plan_amb).unwrap();
        let mut st_amb = st_slash.clone();
        st_amb.run_id = "r-amb".to_string();
        st_amb.stages[1].status = UnitStatus::Failed;
        st_amb.stages[1].units = vec![
            unit("wave:u1", UnitStatus::Failed),
            unit("u1", UnitStatus::Failed),
        ];
        store.save(&st_amb).unwrap();
        assert!(
            WorkflowOrchestrator::retry_run(
                "r-amb",
                Some("wave:u1"),
                &def,
                &env,
                &store,
                CancellationToken::new(),
                |_| {},
                |_, _| GateDecision::Proceed,
                async |_, _, _| panic!("plan 已完成"),
            )
            .await
            .is_err()
        );
        let res_disamb = WorkflowOrchestrator::retry_run(
            "r-amb",
            Some("wave:wave:u1"),
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 已完成"),
        )
        .await
        .unwrap();
        assert_eq!(res_disamb.status, UnitStatus::Failed);
        assert_eq!(res_disamb.stages[1].units[0].status, UnitStatus::Completed);
        assert_eq!(res_disamb.stages[1].units[0].attempt, 2);
        assert_eq!(res_disamb.stages[1].units[1].status, UnitStatus::Failed);
        assert_eq!(res_disamb.stages[1].units[1].attempt, 1);

        // 当 `wave:u1` 已 Completed 而 `u1` 仍 Failed 时，传入 `wave:u1` 仍必须拒绝歧义，不得误跑 `u1`（ISS-029）
        assert!(
            WorkflowOrchestrator::retry_run(
                "r-amb",
                Some("wave:u1"),
                &def,
                &env,
                &store,
                CancellationToken::new(),
                |_| {},
                |_, _| GateDecision::Proceed,
                async |_, _, _| panic!("plan 已完成"),
            )
            .await
            .is_err()
        );
        let unchanged = store.load("r-amb").unwrap();
        assert_eq!(unchanged.stages[1].units[1].status, UnitStatus::Failed);
        assert_eq!(unchanged.stages[1].units[1].attempt, 1);
    }

    #[tokio::test]
    async fn main_turn_artifact_write_error_recovers_full_content_and_force_rerun() {
        let root = TestDir::new("main_save_fail");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def = WorkflowRegistry::builtin().get("dev").unwrap().clone();
        let llm = MockLlm::new(|_, _, _, _, _| async move { panic!("fast 档位不应调用 LLM") });
        let env = make_env(root.path(), &work_dir, llm);

        let full_output = format!("{}\nMAIN-TAIL-SENTINEL-7788\n", "M".repeat(4 * 1024));
        let full_clone = full_output.clone();
        let store_block = store.clone();
        let run_id_box = Arc::new(StdMutex::new(String::new()));
        let rb = Arc::clone(&run_id_box);
        let main_calls = Arc::new(AtomicUsize::new(0));
        let mc = Arc::clone(&main_calls);

        let failed = WorkflowOrchestrator::start_run(
            &def,
            "修复 README 错别字",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |evt| {
                if let WorkflowEvent::RunStarted { run_id, .. } = evt {
                    *run_id_box.lock().unwrap() = run_id.to_string();
                }
            },
            |_, _| GateDecision::Proceed,
            async |_, _, _| {
                mc.fetch_add(1, Ordering::SeqCst);
                let run_id = rb.lock().unwrap().clone();
                fs::create_dir_all(
                    store_block
                        .artifacts_dir(&run_id)
                        .unwrap()
                        .join("implementation.md"),
                )
                .unwrap();
                Ok(full_clone.clone())
            },
        )
        .await
        .unwrap();

        assert_eq!(failed.status, UnitStatus::Failed);
        assert_eq!(failed.stages[0].status, UnitStatus::Failed);
        assert_eq!(failed.stages[0].units[0].status, UnitStatus::Completed);
        assert!(
            read_internal_file(&store, &failed.run_id, INTERNAL_KIND_RECOVER, "implement")
                .unwrap()
                .as_deref()
                .is_some_and(|s| s.contains("MAIN-TAIL-SENTINEL-7788"))
        );
        // 内部恢复副本与用户 artifacts 目录完全隔离（ISS-031）
        assert!(
            !store
                .artifacts_dir(&failed.run_id)
                .unwrap()
                .join("recover-implement.md")
                .exists()
        );

        // 清理阻塞目录后按 stage_id `implement` 定向重试（同时验证 ISS-026 与 ISS-027）：
        // 零重复调用 on_main_turn，完整恢复 >2KB 输出并清理内部 recover 副本
        fs::remove_dir(
            store
                .artifacts_dir(&failed.run_id)
                .unwrap()
                .join("implementation.md"),
        )
        .unwrap();
        let recovered = WorkflowOrchestrator::retry_run(
            &failed.run_id,
            Some("implement"),
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("恢复副本存在时不应重复调用 on_main_turn"),
        )
        .await
        .unwrap();
        assert_eq!(recovered.status, UnitStatus::Completed);
        assert_eq!(main_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            store
                .read_artifact(&failed.run_id, "implementation.md")
                .unwrap(),
            full_output
        );
        assert!(
            read_internal_file(&store, &failed.run_id, INTERNAL_KIND_RECOVER, "implement")
                .unwrap()
                .is_none()
        );

        // 若输出产物与恢复副本同时缺失，普通 retry 拒绝盲目重跑；显式 retry_run_force 才重跑
        fs::remove_file(
            store
                .artifacts_dir(&failed.run_id)
                .unwrap()
                .join("implementation.md"),
        )
        .unwrap();
        let mut lost = recovered.clone();
        lost.status = UnitStatus::Failed;
        lost.stages[0].status = UnitStatus::Failed;
        store.save(&lost).unwrap();

        let refused = WorkflowOrchestrator::retry_run(
            &failed.run_id,
            Some("implement"),
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("无恢复副本时普通 retry 不应重跑"),
        )
        .await
        .unwrap();
        assert_eq!(refused.status, UnitStatus::Failed);
        assert_eq!(main_calls.load(Ordering::SeqCst), 1);

        let forced = WorkflowOrchestrator::retry_run_force(
            &failed.run_id,
            "implement",
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| {
                mc.fetch_add(1, Ordering::SeqCst);
                Ok("强制重跑完成".to_string())
            },
        )
        .await
        .unwrap();
        assert_eq!(forced.status, UnitStatus::Completed);
        assert_eq!(main_calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            store
                .read_artifact(&failed.run_id, "implementation.md")
                .unwrap(),
            "强制重跑完成"
        );
    }

    #[tokio::test]
    async fn recover_copy_does_not_overwrite_user_artifact_with_same_name() {
        let root = TestDir::new("recover_collision");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "collision"
[tiers]
fast = ["upstream", "implement"]
[[stages]]
id = "upstream"
title = "上游"
kind = "main_turn"
output_artifact = "recover-implement.md"
[[stages]]
id = "implement"
title = "实现"
kind = "main_turn"
input_artifacts = ["recover-implement.md"]
output_artifact = "implementation.md"
"#,
        )
        .unwrap();
        let llm = MockLlm::new(|_, _, _, _, _| async move { panic!("无子代理调用") });
        let env = make_env(root.path(), &work_dir, llm);
        let store_block = store.clone();
        let run_id_box = Arc::new(StdMutex::new(String::new()));
        let rb = Arc::clone(&run_id_box);

        let failed = WorkflowOrchestrator::start_run(
            &def,
            "隔离内部恢复文件名空间",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |evt| {
                if let WorkflowEvent::RunStarted { run_id, .. } = evt {
                    *run_id_box.lock().unwrap() = run_id.to_string();
                }
            },
            |_, _| GateDecision::Proceed,
            async |stage, _, _| {
                if stage.id == "upstream" {
                    Ok("UPSTREAM-KEEP-ME".to_string())
                } else {
                    let run_id = rb.lock().unwrap().clone();
                    fs::create_dir_all(
                        store_block
                            .artifacts_dir(&run_id)
                            .unwrap()
                            .join("implementation.md"),
                    )
                    .unwrap();
                    Ok("IMPL-FULL-CONTENT".to_string())
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(failed.status, UnitStatus::Failed);
        assert_eq!(
            store
                .read_artifact(&failed.run_id, "recover-implement.md")
                .unwrap(),
            "UPSTREAM-KEEP-ME"
        );

        fs::remove_dir(
            store
                .artifacts_dir(&failed.run_id)
                .unwrap()
                .join("implementation.md"),
        )
        .unwrap();
        let recovered = WorkflowOrchestrator::retry_run(
            &failed.run_id,
            Some("implement"),
            &def,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("不应重复执行"),
        )
        .await
        .unwrap();
        assert_eq!(recovered.status, UnitStatus::Completed);
        assert_eq!(
            store
                .read_artifact(&failed.run_id, "implementation.md")
                .unwrap(),
            "IMPL-FULL-CONTENT"
        );
        // 上游声明的 `recover-implement.md` 既未被覆盖也未被删除（ISS-031）
        assert_eq!(
            store
                .read_artifact(&failed.run_id, "recover-implement.md")
                .unwrap(),
            "UPSTREAM-KEEP-ME"
        );
    }

    #[tokio::test]
    async fn force_rerun_invalidates_downstream_stages_and_dependent_dag_units() {
        // 1) standard 档强制重跑 implement 后必须连带重跑 verify，且不重跑 architect（ISS-030）
        let root = TestDir::new("force_invalidate");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let dev = WorkflowRegistry::builtin().get("dev").unwrap().clone();

        let arch_calls = Arc::new(AtomicUsize::new(0));
        let verify_calls = Arc::new(AtomicUsize::new(0));
        let ac = Arc::clone(&arch_calls);
        let vc = Arc::clone(&verify_calls);
        let llm = MockLlm::new(move |sid, _, msgs, _, _| {
            let ac = Arc::clone(&ac);
            let vc = Arc::clone(&vc);
            async move {
                let user_text = msgs
                    .iter()
                    .find(|m| m.role == "user")
                    .and_then(|m| m.content.as_deref())
                    .unwrap_or("");
                if sid.contains("architect") {
                    ac.fetch_add(1, Ordering::SeqCst);
                    Ok(assistant_outcome("# 方案"))
                } else {
                    let n = vc.fetch_add(1, Ordering::SeqCst) + 1;
                    if n == 2 {
                        assert!(user_text.contains("IMPL-V2"));
                    }
                    Ok(assistant_outcome(&format!("verify-{n}")))
                }
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let first = WorkflowOrchestrator::start_run(
            &dev,
            "重构接口",
            WorkflowTier::Standard,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok("IMPL-V1".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(first.status, UnitStatus::Completed);
        assert_eq!(arch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(verify_calls.load(Ordering::SeqCst), 1);

        let rerun = WorkflowOrchestrator::retry_run_force(
            &first.run_id,
            "implement",
            &dev,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| panic!("未重置的 architect 门禁不应重问"),
            async |_, _, _| Ok("IMPL-V2".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(rerun.status, UnitStatus::Completed);
        assert_eq!(arch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(verify_calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            store.read_artifact(&first.run_id, "review.md").unwrap(),
            "verify-2"
        );

        // 2) DAG 单元强制重跑 u1 后必须连带重跑依赖它的 u2 与下游 verify，而保留独立 u3（ISS-030）
        let dag_def: WorkflowDef = toml::from_str(
            r#"
name = "force_dag"
[tiers]
fast = ["plan", "wave", "verify"]
[[stages]]
id = "plan"
title = "规划"
kind = "main_turn"
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["plan.md"]
output_artifact = "wave_report.md"
[[stages]]
id = "verify"
title = "审查"
kind = "subagent"
role = "reviewer"
input_artifacts = ["wave_report.md"]
output_artifact = "review.md"
"#,
        )
        .unwrap();
        let u1_c = Arc::new(AtomicUsize::new(0));
        let u2_c = Arc::new(AtomicUsize::new(0));
        let u3_c = Arc::new(AtomicUsize::new(0));
        let v_c = Arc::new(AtomicUsize::new(0));
        let (u1m, u2m, u3m, vm) = (
            Arc::clone(&u1_c),
            Arc::clone(&u2_c),
            Arc::clone(&u3_c),
            Arc::clone(&v_c),
        );
        let llm2 = MockLlm::new(move |sid, _, _, _, _| {
            let (u1m, u2m, u3m, vm) = (
                Arc::clone(&u1m),
                Arc::clone(&u2m),
                Arc::clone(&u3m),
                Arc::clone(&vm),
            );
            async move {
                if sid.ends_with("-u1") {
                    let n = u1m.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(assistant_outcome(&format!("u1-v{n}")))
                } else if sid.ends_with("-u2") {
                    let n = u2m.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(assistant_outcome(&format!("u2-v{n}")))
                } else if sid.ends_with("-u3") {
                    let n = u3m.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(assistant_outcome(&format!("u3-v{n}")))
                } else {
                    let n = vm.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(assistant_outcome(&format!("dag-verify-{n}")))
                }
            }
        });
        let env2 = make_env(root.path(), &work_dir, llm2);
        let plan_json = r#"{
  "units": [
    { "unit_id": "u1", "prompt": "p1", "owned_paths": ["u1.txt"] },
    { "unit_id": "u2", "prompt": "p2", "depends_on": ["u1"], "owned_paths": ["u2.txt"] },
    { "unit_id": "u3", "prompt": "p3", "owned_paths": ["u3.txt"] }
  ]
}"#;
        let d1 = WorkflowOrchestrator::start_run(
            &dag_def,
            "DAG 强制重跑",
            WorkflowTier::Fast,
            &env2,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok(plan_json.to_string()),
        )
        .await
        .unwrap();
        assert_eq!(d1.status, UnitStatus::Completed);

        let d2 = WorkflowOrchestrator::retry_run_force(
            &d1.run_id,
            "u1",
            &dag_def,
            &env2,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("plan 不应重跑"),
        )
        .await
        .unwrap();
        assert_eq!(d2.status, UnitStatus::Completed);
        assert_eq!(u1_c.load(Ordering::SeqCst), 2);
        assert_eq!(u2_c.load(Ordering::SeqCst), 2);
        assert_eq!(u3_c.load(Ordering::SeqCst), 1);
        assert_eq!(v_c.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn recover_prefers_internal_copy_over_stale_artifact_and_invalidation_removes_stale_outputs()
    {
        let root = TestDir::new("recover_priority");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let dev = WorkflowRegistry::builtin().get("dev").unwrap().clone();
        let llm = MockLlm::new(|sid, _, _, _, _| async move {
            if sid.contains("architect") {
                Ok(assistant_outcome("# 方案 V1"))
            } else {
                Ok(assistant_outcome("verify-v1"))
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let completed = WorkflowOrchestrator::start_run(
            &dev,
            "重构接口",
            WorkflowTier::Standard,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok("IMPL-V1".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(completed.status, UnitStatus::Completed);

        // 模拟强制重跑 implement 时旧正式产物在 save 之后被清理，前序 plan.md 保留（ISS-034）
        let mut invalidated = completed.clone();
        let from_idx = reset_targeted_for_rerun(&mut invalidated, "implement", true, &dev)
            .unwrap()
            .unwrap();
        cleanup_invalidated_stage_files(&store, &invalidated, from_idx);
        assert_eq!(
            store.read_artifact(&completed.run_id, "plan.md").unwrap(),
            "# 方案 V1"
        );
        assert!(
            !store
                .artifacts_dir(&completed.run_id)
                .unwrap()
                .join("implementation.md")
                .exists()
        );
        assert!(
            !store
                .artifacts_dir(&completed.run_id)
                .unwrap()
                .join("review.md")
                .exists()
        );

        // 模拟残留旧正式产物 `STALE-OLD-REVIEW` 与属于当前尝试的新内部恢复副本 `FRESH-VERIFY-V2` 并存：
        // recover 必须优先刷写内部恢复副本，绝不静默返回旧产物（ISS-032 / ISS-034）
        store
            .write_artifact(&completed.run_id, "review.md", "STALE-OLD-REVIEW")
            .unwrap();
        write_internal_recover(&store, &completed.run_id, "verify", "FRESH-VERIFY-V2").unwrap();
        let mut stale_case = completed.clone();
        stale_case.status = UnitStatus::Failed;
        stale_case.stages[2].status = UnitStatus::Failed;
        stale_case.stages[2].units[0].status = UnitStatus::Completed;
        stale_case.stages[2].error = Some(format!("{ARTIFACT_SAVE_ERR_PREFIX} `review.md` 失败"));
        store.save(&stale_case).unwrap();

        let recovered = WorkflowOrchestrator::retry_run(
            &completed.run_id,
            Some("verify"),
            &dev,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("不应重复执行"),
        )
        .await
        .unwrap();
        assert_eq!(recovered.status, UnitStatus::Completed);
        assert_eq!(
            store.read_artifact(&completed.run_id, "review.md").unwrap(),
            "FRESH-VERIFY-V2"
        );
        assert!(
            read_internal_file(&store, &completed.run_id, INTERNAL_KIND_RECOVER, "verify")
                .unwrap()
                .is_none()
        );

        // 模拟 MainTurn 写产物失败且内部恢复副本也缺失，但磁盘仍残留旧正式产物：
        // 连续两次普通 retry 以及重置后取消再 resume 都必须持续拒绝旧文件；仅显式 retry_run_force 可解除（ISS-032 / ISS-035）
        store
            .write_artifact(&completed.run_id, "implementation.md", "STALE-IMPL-V1")
            .unwrap();
        let mut untrusted_case = completed.clone();
        untrusted_case.status = UnitStatus::Failed;
        untrusted_case.stages[1].status = UnitStatus::Failed;
        untrusted_case.stages[1].units[0].status = UnitStatus::Completed;
        untrusted_case.stages[1].error =
            Some(format!("{ARTIFACT_SAVE_ERR_PREFIX} `implementation.md` 失败"));
        store.save(&untrusted_case).unwrap();

        let refused1 = WorkflowOrchestrator::retry_run(
            &completed.run_id,
            Some("implement"),
            &dev,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("不应自动重跑"),
        )
        .await
        .unwrap();
        assert_eq!(refused1.status, UnitStatus::Failed);
        assert_eq!(refused1.stages[1].status, UnitStatus::Failed);

        // 第二次连续普通 retry 仍必须拒绝旧文件
        let refused2 = WorkflowOrchestrator::retry_run(
            &completed.run_id,
            Some("implement"),
            &dev,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("第二次 retry 也不应自动重跑"),
        )
        .await
        .unwrap();
        assert_eq!(refused2.status, UnitStatus::Failed);
        assert_eq!(refused2.stages[1].status, UnitStatus::Failed);

        // 模拟 retry 重置为 Pending 后取消，再调用 resume_run：持久化 pending 标记仍必须拦截旧文件
        let mut cancelled_after_reset = refused2.clone();
        cancelled_after_reset.status = UnitStatus::Pending;
        cancelled_after_reset.stages[1].status = UnitStatus::Pending;
        cancelled_after_reset.stages[1].error = None;
        store.save(&cancelled_after_reset).unwrap();

        let refused_resume = WorkflowOrchestrator::resume_run(
            &completed.run_id,
            &dev,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("resume 不应自动重跑"),
        )
        .await
        .unwrap();
        assert_eq!(refused_resume.status, UnitStatus::Failed);
        assert_eq!(refused_resume.stages[1].status, UnitStatus::Failed);

        // 显式强制重跑清除 pending 标记并正常完成
        let forced = WorkflowOrchestrator::retry_run_force(
            &completed.run_id,
            "implement",
            &dev,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok("FRESH-IMPL-V2".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(forced.status, UnitStatus::Completed);
        assert_eq!(
            store
                .read_artifact(&completed.run_id, "implementation.md")
                .unwrap(),
            "FRESH-IMPL-V2"
        );
        assert!(
            read_internal_file(
                &store,
                &completed.run_id,
                INTERNAL_KIND_ARTIFACT_PENDING,
                "implement"
            )
            .unwrap()
            .is_none()
        );
    }

    #[tokio::test]
    async fn mixed_required_and_optional_dag_inputs_do_not_force_research_dag() {
        let root = TestDir::new("mixed_inputs");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "mixed_req_opt"
[tiers]
fast = ["research", "plan", "wave"]
[[stages]]
id = "research"
title = "调研"
kind = "subagent"
role = "research"
output_artifact = "research.md"
[[stages]]
id = "plan"
title = "规划"
kind = "subagent"
role = "architect"
output_artifact = "plan.md"
[[stages]]
id = "wave"
title = "波次"
kind = "dag_wave"
role = "worker"
input_artifacts = ["research.md"]
optional_input_artifacts = ["plan.md"]
"#,
        )
        .unwrap();

        let llm = MockLlm::new(|sid, _, _, _, _| async move {
            if sid.contains("-research") {
                Ok(assistant_outcome("普通调研文本（无 DAG）"))
            } else if sid.contains("-plan") {
                Ok(assistant_outcome(
                    r#"<dag-units>{"units":[{"unit_id":"u1","prompt":"do u1","owned_paths":["u1.txt"]}]}</dag-units>"#,
                ))
            } else {
                Ok(assistant_outcome("u1 done"))
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let done = WorkflowOrchestrator::start_run(
            &def,
            "混合必需与可选 DAG 输入",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("无 main_turn"),
        )
        .await
        .unwrap();
        assert_eq!(done.status, UnitStatus::Completed);
        assert_eq!(
            store.read_artifact(&done.run_id, "research.md").unwrap(),
            "普通调研文本（无 DAG）"
        );
    }

    #[tokio::test]
    async fn auto_tier_prefers_custom_default_tier_over_classifier() {
        let root = TestDir::new("custom_default_tier");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "prefer_fast"
default_tier = "fast"
[tiers]
fast = ["quick"]
standard = ["plan", "quick"]
parallel = ["plan", "quick"]
[[stages]]
id = "plan"
title = "规划"
kind = "subagent"
role = "architect"
output_artifact = "plan.md"
[[stages]]
id = "quick"
title = "快修"
kind = "main_turn"
output_artifact = "quick.md"
"#,
        )
        .unwrap();

        let parallel_goal = "并行跨模块拆分多个文件：\n1. src/a.rs\n2. src/b.rs\n3. src/c.rs";
        assert_eq!(
            classify_tier(parallel_goal, WorkflowTier::Auto),
            WorkflowTier::Parallel
        );
        assert_eq!(
            resolve_effective_tier(&def, parallel_goal, WorkflowTier::Auto).unwrap(),
            WorkflowTier::Fast
        );
        assert_eq!(
            resolve_effective_tier(&def, parallel_goal, WorkflowTier::Standard).unwrap(),
            WorkflowTier::Standard
        );

        let llm = MockLlm::new(|_, _, _, _, _| async move {
            panic!("default_tier=fast 在 Auto 模式下不应调用 architect")
        });
        let env = make_env(root.path(), &work_dir, llm);
        let done = WorkflowOrchestrator::start_run(
            &def,
            parallel_goal,
            WorkflowTier::Auto,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |stage, _, _| Ok(format!("ran:{}", stage.id)),
        )
        .await
        .unwrap();
        assert_eq!(done.tier, WorkflowTier::Fast);
        assert_eq!(done.status, UnitStatus::Completed);
        assert_eq!(done.stages.len(), 1);
        assert_eq!(done.stages[0].stage_id, "quick");

        // default_tier = Auto 时仍继续走 classify_tier
        let mut auto_def = def;
        auto_def.default_tier = WorkflowTier::Auto;
        assert_eq!(
            resolve_effective_tier(&auto_def, parallel_goal, WorkflowTier::Auto).unwrap(),
            WorkflowTier::Parallel
        );
    }

    #[tokio::test]
    async fn retry_run_force_on_completed_workflow_resets_state_status_to_pending() {
        let root = TestDir::new("force_completed_pending");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let dev = WorkflowRegistry::builtin().get("dev").unwrap().clone();
        let llm = MockLlm::new(|sid, _, _, _, _| async move {
            if sid.contains("architect") {
                Ok(assistant_outcome("# 方案 V1"))
            } else {
                Ok(assistant_outcome("verify-v1"))
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let completed = WorkflowOrchestrator::start_run(
            &dev,
            "重构模块接口",
            WorkflowTier::Standard,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| Ok("IMPL-V1".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(completed.status, UnitStatus::Completed);
        assert_eq!(completed.current_stage_index, 2);

        // 直接验证 mark_state_ready_to_resume（经 reset_targeted_for_rerun 触发）将 Completed 改回 Pending
        let mut reset_state = completed.clone();
        let _ = reset_targeted_for_rerun(&mut reset_state, "architect", true, &dev).unwrap();
        assert_eq!(reset_state.status, UnitStatus::Pending);
        assert_eq!(reset_state.current_stage_index, 0);

        // 端到端验证：对 Completed 工作流执行 retry_run_force 并中途立即取消时，持久化状态必须为 Pending 而非 Completed
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let paused = WorkflowOrchestrator::retry_run_force(
            &completed.run_id,
            "implement",
            &dev,
            &env,
            &store,
            cancelled,
            |_| {},
            |_, _| panic!("未重置的 architect 门禁不应重问"),
            async |_, _, _| panic!("已取消不应执行 on_main_turn"),
        )
        .await
        .unwrap();
        assert_eq!(paused.status, UnitStatus::Pending);
        assert_eq!(paused.current_stage_index, 1);
        let persisted = store.load(&completed.run_id).unwrap();
        assert_eq!(persisted.status, UnitStatus::Pending);
        assert_eq!(persisted.current_stage_index, 1);
    }

    #[tokio::test]
    async fn non_git_workflow_writable_subagent_and_dag_wave_capture_pre_write_checkpoint() {
        let root = TestDir::new("non_git_wf_cp");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        fs::write(work_dir.join("orig.txt"), "v0\n").unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def: WorkflowDef = toml::from_str(
            r#"
name = "non_git_write"
[tiers]
fast = ["edit_one", "edit_wave"]
[[stages]]
id = "edit_one"
title = "单写"
kind = "subagent"
role = "worker"
output_artifact = "one.md"
[[stages]]
id = "edit_wave"
title = "波次写"
kind = "dag_wave"
role = "worker"
input_artifacts = ["one.md"]
output_artifact = "wave.md"
"#,
        )
        .unwrap();

        let llm = MockLlm::new(|sid, _, msgs, _, _| async move {
            let tool_replies = msgs.iter().filter(|m| m.role == "tool").count();
            if sid.ends_with("-edit_one") {
                if tool_replies == 0 {
                    Ok(tool_call_outcome(
                        "c1",
                        "write_file",
                        json!({"path": "sub.txt", "content": "from-subagent\n"}),
                    ))
                } else {
                    Ok(assistant_outcome(
                        r#"<dag-units>{"units":[{"unit_id":"u1","prompt":"write wave_a.txt","owned_paths":["wave_a.txt"]}]}</dag-units>"#,
                    ))
                }
            } else if sid.ends_with("-u1") {
                if tool_replies == 0 {
                    Ok(tool_call_outcome(
                        "c2",
                        "write_file",
                        json!({"path": "wave_a.txt", "content": "from-wave\n"}),
                    ))
                } else {
                    Ok(assistant_outcome("u1 done"))
                }
            } else {
                bail!("unexpected sid: {sid}")
            }
        });
        let env = make_env(root.path(), &work_dir, llm);

        let done = WorkflowOrchestrator::start_run(
            &def,
            "非 Git 可写阶段自动快照",
            WorkflowTier::Fast,
            &env,
            &store,
            CancellationToken::new(),
            |_| {},
            |_, _| GateDecision::Proceed,
            async |_, _, _| panic!("无 main_turn"),
        )
        .await
        .unwrap();
        assert_eq!(done.status, UnitStatus::Completed);
        assert_eq!(
            fs::read_to_string(work_dir.join("sub.txt")).unwrap(),
            "from-subagent\n"
        );
        assert_eq!(
            fs::read_to_string(work_dir.join("wave_a.txt")).unwrap(),
            "from-wave\n"
        );

        let cp = env.checkpoints.as_ref().unwrap().lock().await;
        let summaries = cp.list();
        assert_eq!(summaries.len(), 2);
        for s in &summaries {
            assert_eq!(s.trigger, crate::checkpoint::CheckpointTrigger::PreWaveMerge);
            assert_eq!(s.label, "wave-1-pre-write");
        }
        let rec_one = cp.get(&summaries[0].id).unwrap();
        assert!(rec_one.files.contains_key("orig.txt"));
        assert!(!rec_one.files.contains_key("sub.txt"));
        assert!(!rec_one.files.contains_key("wave_a.txt"));

        let rec_wave = cp.get(&summaries[1].id).unwrap();
        assert!(rec_wave.files.contains_key("orig.txt"));
        assert!(rec_wave.files.contains_key("sub.txt"));
        assert!(!rec_wave.files.contains_key("wave_a.txt"));
    }
}
