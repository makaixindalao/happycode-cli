//! 编排层：自适应 Workflow 状态机编排引擎（fast/standard/parallel 与断点续跑）。
#![allow(dead_code)]

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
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
        "batch",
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
    #[allow(clippy::too_many_arguments)]
    pub async fn start_run<C, FEvent, FGate, FMain, FutMain>(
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
        FMain: FnMut(&WorkflowStageDef, &str, CancellationToken) -> FutMain + Send,
        FutMain: Future<Output = Result<String>> + Send,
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
        let mut state = WorkflowRunState::new(run_id, def.name.clone(), effective_tier, goal, stage_states);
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
    pub async fn resume_run<C, FEvent, FGate, FMain, FutMain>(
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
        FMain: FnMut(&WorkflowStageDef, &str, CancellationToken) -> FutMain + Send,
        FutMain: Future<Output = Result<String>> + Send,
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

    /// 重置指定或全部 `Failed` 阶段/单元（级联重置受其影响但未被其他失败项阻断的 `Skipped` 下游单元）并重跑，
    /// 保留全部已成功阶段与已成功 DAG 单元的成果。
    #[allow(clippy::too_many_arguments)]
    pub async fn retry_run<C, FEvent, FGate, FMain, FutMain>(
        run_id: &str,
        target_unit: Option<&str>,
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
        FMain: FnMut(&WorkflowStageDef, &str, CancellationToken) -> FutMain + Send,
        FutMain: Future<Output = Result<String>> + Send,
    {
        def.validate()?;
        let mut state = store.load(run_id)?;
        validate_state_against_def(&state, def)?;

        match target_unit.map(str::trim) {
            None => {
                let before = state.clone();
                let _ = state.reset_failed_units();
                if state == before {
                    bail!("工作流 `{run_id}` 没有可重试的 failed 阶段或单元");
                }
            }
            Some("") => bail!("retry 目标单元或阶段 ID 不能为空"),
            Some(target) => {
                reset_targeted_failed(&mut state, target)?;
            }
        }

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
}

#[allow(clippy::too_many_arguments)]
async fn drive_run<C, FEvent, FGate, FMain, FutMain>(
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
    FMain: FnMut(&WorkflowStageDef, &str, CancellationToken) -> FutMain + Send,
    FutMain: Future<Output = Result<String>> + Send,
{
    let stage_def_map: HashMap<&str, &WorkflowStageDef> = def
        .stages
        .iter()
        .map(|stage| (stage.id.as_str(), stage))
        .collect();
    let total_stages = state.stages.len();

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

        // 已完成阶段跳过重跑；但若门禁尚未确认，则从持久化产物重新触发人工门禁
        if state.stages[stage_idx].status == UnitStatus::Completed {
            if stage_def.require_approval && !state.stages[stage_idx].approved {
                let preview = load_stage_artifact_preview(store, &state.run_id, stage_def)?;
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
            read_optional_artifact(store, &state.run_id, &gate_note_artifact_name(prev_id))?
        } else {
            None
        };

        let outcome = match stage_def.kind {
            WorkflowStageKind::Subagent => {
                execute_subagent_stage(
                    state,
                    stage_idx,
                    stage_def,
                    prev_gate_note.as_deref(),
                    env,
                    store,
                    cancel.clone(),
                    on_event,
                )
                .await?
            }
            WorkflowStageKind::MainTurn => {
                execute_main_turn_stage(
                    state,
                    stage_idx,
                    stage_def,
                    prev_gate_note.as_deref(),
                    store,
                    cancel.clone(),
                    on_main_turn,
                )
                .await?
            }
            WorkflowStageKind::DagWave => {
                execute_dag_wave_stage(
                    state,
                    stage_idx,
                    stage_def,
                    prev_gate_note.as_deref(),
                    env,
                    store,
                    cancel.clone(),
                    on_event,
                )
                .await?
            }
        };

        match outcome {
            StageOutcome::Completed {
                artifact_path,
                artifact_content,
            } => {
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
                let now = now_unix_secs();
                let short_err = truncate_utf8(&error, MAX_UNIT_ERROR_BYTES);
                state.stages[stage_idx].status = UnitStatus::Failed;
                state.stages[stage_idx].error = Some(short_err.clone());
                state.stages[stage_idx].updated_at_secs = now;
                state.status = UnitStatus::Failed;
                state.current_stage_index = stage_idx;
                state.updated_at_secs = now;
                store.save(state)?;

                on_event(WorkflowEvent::StageCompleted {
                    stage_id: &stage_def.id,
                    ok: false,
                    artifact_path: artifact_path.as_deref(),
                });
                let summary = format!("阶段 `{}` 失败：{short_err}", stage_def.id);
                let short_summary = truncate_utf8(&summary, MAX_RUN_SUMMARY_BYTES);
                on_event(WorkflowEvent::RunCompleted {
                    run_id: &state.run_id,
                    ok: false,
                    summary: &short_summary,
                });
                return Ok(state.clone());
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
                store.write_artifact(
                    &state.run_id,
                    &gate_note_artifact_name(&stage_def.id),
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
    env: &SubagentEnv<C>,
    store: &WorkflowStore,
    cancel: CancellationToken,
    on_event: &mut FEvent,
) -> Result<StageOutcome>
where
    C: LlmClient,
    FEvent: FnMut(WorkflowEvent<'_>) + Send,
{
    let role = stage_def
        .role
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .with_context(|| format!("subagent 阶段 `{}` 缺少 role 配置", stage_def.id))?
        .to_string();

    let prompt = render_stage_prompt(
        store,
        &state.run_id,
        &state.task,
        stage_def,
        prev_gate_note,
        MAX_INJECTED_ARTIFACT_BYTES,
    )?;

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
    store.save(state)?;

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
        if let Some(summary) = format_subagent_progress(&prog) {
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
        Some(truncate_utf8(&format_report_error(&report), MAX_UNIT_ERROR_BYTES))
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
            let artifact_path = if let Some(output_name) = &stage_def.output_artifact {
                Some(store.write_artifact(&state.run_id, output_name, &report.summary)?)
            } else {
                None
            };
            Ok(StageOutcome::Completed {
                artifact_path,
                artifact_content: report.summary,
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

async fn execute_main_turn_stage<FMain, FutMain>(
    state: &mut WorkflowRunState,
    stage_idx: usize,
    stage_def: &WorkflowStageDef,
    prev_gate_note: Option<&str>,
    store: &WorkflowStore,
    cancel: CancellationToken,
    on_main_turn: &mut FMain,
) -> Result<StageOutcome>
where
    FMain: FnMut(&WorkflowStageDef, &str, CancellationToken) -> FutMain + Send,
    FutMain: Future<Output = Result<String>> + Send,
{
    let prompt = render_stage_prompt(
        store,
        &state.run_id,
        &state.task,
        stage_def,
        prev_gate_note,
        MAX_INJECTED_ARTIFACT_BYTES,
    )?;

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
    store.save(state)?;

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

            let artifact_path = if let Some(output_name) = &stage_def.output_artifact {
                Some(store.write_artifact(&state.run_id, output_name, &output)?)
            } else {
                None
            };
            if let Some(unit) = state.stages[stage_idx].units.first_mut() {
                unit.status = UnitStatus::Completed;
                unit.summary = Some(truncate_utf8(&output, MAX_UNIT_SUMMARY_BYTES));
                unit.error = None;
                unit.updated_at_secs = now_unix_secs();
            }
            Ok(StageOutcome::Completed {
                artifact_path,
                artifact_content: output,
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
) -> Result<StageOutcome>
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

    let parsed_units = match load_and_parse_dag_units(store, &state.run_id, stage_def, default_role) {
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
        store.save(state)?;
    }

    let parsed_by_id: HashMap<&str, &ParsedDagUnit> = parsed_units
        .iter()
        .map(|u| (u.unit_id.as_str(), u))
        .collect();

    // 仅调度处于 Pending / Running 且未被未重置的 Failed/Skipped 上游阻断的单元；
    // 已 Completed 的单元绝不重跑，仅用于满足下游依赖。
    let completed_ids: BTreeSet<String> = state.stages[stage_idx]
        .units
        .iter()
        .filter(|u| u.status == UnitStatus::Completed)
        .map(|u| u.unit_id.clone())
        .collect();

    let blocked_ids = compute_blocked_unit_ids(&state.stages[stage_idx].units);
    let mut runnable_indices: Vec<usize> = Vec::new();
    for (idx, unit) in state.stages[stage_idx].units.iter().enumerate() {
        if matches!(unit.status, UnitStatus::Pending | UnitStatus::Running)
            && !blocked_ids.contains(&unit.unit_id)
        {
            runnable_indices.push(idx);
        }
    }

    if !runnable_indices.is_empty() {
        let artifact_refs =
            collect_unit_artifact_refs(store, &state.run_id, stage_def, MAX_UNIT_ARTIFACT_PREVIEW_BYTES)?;
        let runnable_id_set: BTreeSet<String> = runnable_indices
            .iter()
            .map(|&i| state.stages[stage_idx].units[i].unit_id.clone())
            .collect();

        let mut specs: Vec<SubagentSpec> = Vec::with_capacity(runnable_indices.len());
        let mut prev_attempts: HashMap<String, u32> = HashMap::with_capacity(runnable_indices.len());
        let now = now_unix_secs();
        for &unit_idx in &runnable_indices {
            let unit_state = &mut state.stages[stage_idx].units[unit_idx];
            let Some(parsed) = parsed_by_id.get(unit_state.unit_id.as_str()) else {
                return Ok(StageOutcome::Failed {
                    error: format!(
                        "上游产物中找不到待执行 DAG 单元 `{}`",
                        unit_state.unit_id
                    ),
                    artifact_path: None,
                });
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
                return Ok(StageOutcome::Failed {
                    error: format!(
                        "DAG 单元 `{}` 依赖未就绪或未重置的单元 `{missing_dep}`",
                        unit_state.unit_id
                    ),
                    artifact_path: None,
                });
            }

            prev_attempts.insert(unit_state.unit_id.clone(), unit_state.attempt);
            unit_state.status = UnitStatus::Running;
            unit_state.attempt = unit_state.attempt.saturating_add(1);
            unit_state.error = None;
            unit_state.updated_at_secs = now;

            let prompt = build_dag_unit_prompt(
                &state.task,
                &parsed.prompt,
                &artifact_refs,
                prev_gate_note,
            );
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
        state.updated_at_secs = now;
        store.save(state)?;

        let stage_id_owned = stage_def.id.clone();
        let cancel_check = cancel.clone();
        let wave_result = subagent::run_subagent_dag(env, specs, cancel.clone(), |prog| {
            if let Some(summary) = format_subagent_progress(&prog) {
                on_event(WorkflowEvent::UnitProgress {
                    stage_id: &stage_id_owned,
                    summary: &summary,
                });
            }
            if let SubagentProgress::Done {
                task_id, ok, ..
            } = prog
                && let Some(unit) = state.stages[stage_idx]
                    .units
                    .iter_mut()
                    .find(|u| u.unit_id == task_id)
            {
                let now_done = now_unix_secs();
                if ok {
                    unit.status = UnitStatus::Completed;
                    unit.error = None;
                } else if cancel_check.is_cancelled() {
                    unit.status = UnitStatus::Pending;
                } else {
                    unit.status = UnitStatus::Failed;
                }
                unit.updated_at_secs = now_done;
                state.updated_at_secs = now_done;
                if let Err(err) = store.save(state) {
                    tracing::warn!(
                        run_id = %state.run_id,
                        unit_id = %task_id,
                        error = %err,
                        "单元完成回调中持久化 WorkflowRunState 失败"
                    );
                }
            }
        })
        .await;

        match wave_result {
            Ok(wave_report) => {
                let now_after = now_unix_secs();
                for report in &wave_report.reports {
                    if let Some(unit) = state.stages[stage_idx]
                        .units
                        .iter_mut()
                        .find(|u| u.unit_id == report.task_id)
                    {
                        unit.status = classify_dag_unit_status(report);
                        // 未真正启动（因前置依赖失败被跳过或未启动即取消）时回滚 attempt 计数
                        let not_started = unit.status == UnitStatus::Skipped
                            || (report.status == SubagentStatus::Cancelled && report.steps == 0);
                        if not_started
                            && let Some(&prev_attempt) = prev_attempts.get(&unit.unit_id)
                        {
                            unit.attempt = prev_attempt;
                        }
                        unit.trace_path = Some(report.trace_path.clone());
                        unit.summary = Some(truncate_utf8(&report.summary, MAX_UNIT_SUMMARY_BYTES));
                        unit.error = if unit.status == UnitStatus::Completed
                            || unit.status == UnitStatus::Pending
                        {
                            None
                        } else {
                            Some(truncate_utf8(&format_report_error(report), MAX_UNIT_ERROR_BYTES))
                        };
                        unit.modified_files = report.modified_files.clone();
                        unit.updated_at_secs = now_after;
                    }
                }
                state.updated_at_secs = now_after;
                store.save(state)?;
            }
            Err(err) => {
                let now_err = now_unix_secs();
                let err_msg = truncate_utf8(&format!("{err:#}"), MAX_UNIT_ERROR_BYTES);
                for &unit_idx in &runnable_indices {
                    let unit = &mut state.stages[stage_idx].units[unit_idx];
                    if unit.status == UnitStatus::Running {
                        unit.status = UnitStatus::Failed;
                        unit.error = Some(err_msg.clone());
                        unit.updated_at_secs = now_err;
                    }
                }
                state.updated_at_secs = now_err;
                store.save(state)?;
                let report_text = format_wave_report(stage_def, &state.stages[stage_idx].units);
                let artifact_path = if let Some(output_name) = &stage_def.output_artifact {
                    Some(store.write_artifact(&state.run_id, output_name, &report_text)?)
                } else {
                    None
                };
                return Ok(StageOutcome::Failed {
                    error: format!("DAG 波次调度失败: {err_msg}"),
                    artifact_path,
                });
            }
        }
    }

    let report_text = format_wave_report(stage_def, &state.stages[stage_idx].units);
    let artifact_path = if let Some(output_name) = &stage_def.output_artifact {
        Some(store.write_artifact(&state.run_id, output_name, &report_text)?)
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
        return Ok(StageOutcome::Failed {
            error: format!("DAG 阶段存在失败单元: {}", failed_ids.join(", ")),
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
            if report.steps == 0
                && (report.summary.starts_with("已跳过：前置依赖未成功完成")
                    || report.summary.starts_with("已暂停：前置波次发生冲突"))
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

    if def.default_tier != WorkflowTier::Auto && def.tiers.contains_key(def.default_tier.as_str()) {
        return Ok(def.default_tier);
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
    for stage in &state.stages {
        if !def.stages.iter().any(|s| s.id == stage.stage_id) {
            bail!(
                "工作流 `{}` 中未找到历史运行阶段 `{}`",
                def.name,
                stage.stage_id
            );
        }
    }
    Ok(())
}

/// 精确重置指定 `target`（优先匹配 `unit_id`，其次匹配 `stage_id`）及安全可级联的下游 `Skipped` 单元
fn reset_targeted_failed(state: &mut WorkflowRunState, target: &str) -> Result<()> {
    let now = now_unix_secs();

    for stage in &mut state.stages {
        if let Some(pos) = stage.units.iter().position(|u| u.unit_id == target) {
            if stage.units[pos].status != UnitStatus::Failed {
                bail!(
                    "单元 `{target}` 当前状态为 {:?}，仅允许重试 failed 单元",
                    stage.units[pos].status
                );
            }

            stage.units[pos].status = UnitStatus::Pending;
            stage.units[pos].error = None;
            stage.units[pos].summary = None;
            stage.units[pos].updated_at_secs = now;

            let mut reset_ids = BTreeSet::new();
            reset_ids.insert(target.to_string());
            let still_blocked = compute_blocked_unit_ids(&stage.units);
            propagate_skipped_resets(&mut stage.units, &mut reset_ids, &still_blocked, now);

            stage.status = UnitStatus::Pending;
            stage.error = None;
            stage.updated_at_secs = now;
            mark_state_ready_to_resume(state, now);
            return Ok(());
        }
    }

    if let Some(stage) = state.stages.iter_mut().find(|s| s.stage_id == target) {
        if stage.status != UnitStatus::Failed {
            bail!(
                "阶段 `{target}` 当前状态为 {:?}，仅允许重试 failed 阶段",
                stage.status
            );
        }

        let mut reset_ids = BTreeSet::new();
        for unit in &mut stage.units {
            if unit.status == UnitStatus::Failed {
                unit.status = UnitStatus::Pending;
                unit.error = None;
                unit.summary = None;
                unit.updated_at_secs = now;
                reset_ids.insert(unit.unit_id.clone());
            }
        }
        if !reset_ids.is_empty() {
            let still_blocked = compute_blocked_unit_ids(&stage.units);
            propagate_skipped_resets(&mut stage.units, &mut reset_ids, &still_blocked, now);
        }

        stage.status = UnitStatus::Pending;
        stage.error = None;
        stage.updated_at_secs = now;
        mark_state_ready_to_resume(state, now);
        return Ok(());
    }

    bail!("工作流 `{}` 中未找到单元或阶段 `{target}`", state.run_id)
}

fn mark_state_ready_to_resume(state: &mut WorkflowRunState, now: u64) {
    if state.status == UnitStatus::Failed {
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

/// 计算仍处于 `Failed` 以及传递依赖这些 `Failed` 单元的节点集合
fn compute_blocked_unit_ids(units: &[UnitRunState]) -> BTreeSet<String> {
    let mut blocked: BTreeSet<String> = units
        .iter()
        .filter(|u| u.status == UnitStatus::Failed)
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

fn propagate_skipped_resets(
    units: &mut [UnitRunState],
    reset_ids: &mut BTreeSet<String>,
    still_blocked: &BTreeSet<String>,
    now: u64,
) {
    loop {
        let mut propagated = false;
        for unit in units.iter_mut() {
            if unit.status == UnitStatus::Skipped
                && !still_blocked.contains(&unit.unit_id)
                && unit.depends_on.iter().any(|dep| reset_ids.contains(dep))
            {
                unit.status = UnitStatus::Pending;
                unit.error = None;
                unit.summary = None;
                unit.updated_at_secs = now;
                if reset_ids.insert(unit.unit_id.clone()) {
                    propagated = true;
                }
            }
        }
        if !propagated {
            break;
        }
    }
}

fn gate_note_artifact_name(stage_id: &str) -> String {
    format!("gate-note-{stage_id}.md")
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

fn load_stage_artifact_preview(
    store: &WorkflowStore,
    run_id: &str,
    stage_def: &WorkflowStageDef,
) -> Result<String> {
    let Some(output_name) = &stage_def.output_artifact else {
        return Ok(String::new());
    };
    let content = read_optional_artifact(store, run_id, output_name)?.unwrap_or_default();
    Ok(build_gate_preview(&content))
}

fn render_stage_prompt(
    store: &WorkflowStore,
    run_id: &str,
    goal: &str,
    stage_def: &WorkflowStageDef,
    prev_gate_note: Option<&str>,
    max_artifact_bytes: usize,
) -> Result<String> {
    let template = stage_def.prompt_template.trim();
    let mut prompt = if template.is_empty() {
        goal.to_string()
    } else if template.contains("{{task}}") {
        template.replace("{{task}}", goal)
    } else {
        format!("{template}\n\n任务：{goal}")
    };

    let artifacts_dir = store.artifacts_dir(run_id)?;
    let mut sections: Vec<String> = Vec::new();

    for name in &stage_def.input_artifacts {
        let content = store
            .read_artifact(run_id, name)
            .with_context(|| format!("阶段 `{}` 缺少必需输入产物 `{name}`", stage_def.id))?;
        let path = artifacts_dir.join(name);
        sections.push(format_artifact_section(name, &path, &content, max_artifact_bytes));
    }
    for name in &stage_def.optional_input_artifacts {
        if let Some(content) = read_optional_artifact(store, run_id, name)? {
            let path = artifacts_dir.join(name);
            sections.push(format_artifact_section(name, &path, &content, max_artifact_bytes));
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
        sections.push(format_artifact_section(name, &path, &content, max_artifact_bytes));
    }
    for name in &stage_def.optional_input_artifacts {
        if let Some(content) = read_optional_artifact(store, run_id, name)? {
            let path = artifacts_dir.join(name);
            sections.push(format_artifact_section(name, &path, &content, max_artifact_bytes));
        }
    }
    Ok(sections)
}

fn build_dag_unit_prompt(
    goal: &str,
    unit_prompt: &str,
    artifact_refs: &[String],
    prev_gate_note: Option<&str>,
) -> String {
    let mut out = String::new();
    out.push_str(unit_prompt.trim());
    out.push_str("\n\n## 所属工作流任务\n");
    out.push_str(goal.trim());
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
    let after = after.strip_prefix("\r\n").or_else(|| after.strip_prefix('\n'))?;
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
                bail!(
                    "DAG 单元 `{}` 依赖了不存在的单元 `{dep}`",
                    unit.unit_id
                );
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

fn format_subagent_progress(prog: &SubagentProgress) -> Option<String> {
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
        } => Some(format!(
            "波次 {wave}/{total_waves} 启动：{}",
            units.join(", ")
        )),
        SubagentProgress::WaveMerged {
            wave,
            clean,
            summary,
        } => Some(format!(
            "波次 {wave} {}：{summary}",
            if *clean { "已合入" } else { "合入异常" }
        )),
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
    use crate::llm::{ChatOutcome, LlmTarget, Message, RetryNotice, StreamDelta, ToolDefinition};
    use crate::mcp::McpManager;
    use crate::permission::{AgentMode, PermissionEngine};
    use crate::skills::SkillRegistry;
    use crate::tools::ToolBox;
    use crate::workflow::WorkflowRegistry;
    use std::fs;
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
            F: Fn(String, Option<LlmTarget>, Vec<Message>, Vec<ToolDefinition>, CancellationToken) -> Fut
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
        let subagents_dir = root.join("sess_subagents");
        let cp_dir = root.join("sess_checkpoints");
        let mut tools = ToolBox::new(work_dir.to_path_buf()).unwrap();
        tools.add_extra_read_dir(subagents_dir.clone());
        let checkpoints = CheckpointStore::open(work_dir.to_path_buf(), cp_dir).unwrap();
        let config = Config {
            api_key: "test-key".to_string(),
            base_url: "https://test.example/v1".to_string(),
            model: "test-model".to_string(),
            work_dir: work_dir.to_path_buf(),
            ..Config::default()
        };
        let active_connection = Connection {
            base_url: config.base_url.clone(),
            api_key: config.api_key.clone(),
            model: config.model.clone(),
            reasoning_effort: None,
        };
        let hooks = HookRunner::new(&FileHooksConfig::default(), work_dir);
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
            hooks: Arc::new(hooks),
            #[allow(clippy::arc_with_non_send_sync)]
            checkpoints: Some(Arc::new(Mutex::new(checkpoints))),
            worktrees: None,
        }
    }

    fn assistant_outcome(text: &str) -> ChatOutcome {
        ChatOutcome {
            message: Message::assistant(text),
            usage: None,
        }
    }

    #[test]
    fn classify_tier_routes_explicit_and_adaptive_goals() {
        // 显式指定档位一律直接采纳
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

        // 简单任务走 fast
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

        // 设计 / 重构 / 审查任务走 standard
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

        // 并行 / 多模块 / 多列表结构任务走 parallel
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

        let tagged_fenced = "<dag-units>\n```json\n[{\"task_id\":\"a\",\"prompt\":\"do a\"}]\n```\n</dag-units>";
        let units = parse_dag_units(tagged_fenced, "research").unwrap();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].unit_id, "a");
        assert_eq!(units[0].title, "a");
        assert_eq!(units[0].role, "research");

        let pure_json = r#"{"units":[{"unit_id":"x","prompt":"run x"}]}"#;
        assert_eq!(parse_dag_units(pure_json, "worker").unwrap().len(), 1);

        let markdown_fenced = "计划如下：\n```json\n{\"units\":[{\"unit_id\":\"m\",\"prompt\":\"run m\"}]}\n```";
        assert_eq!(parse_dag_units(markdown_fenced, "worker").unwrap().len(), 1);

        // 非法场景全部显式报错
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
    async fn fast_tier_runs_main_turn_and_persists_state_and_artifact() {
        let root = TestDir::new("fast");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def = WorkflowRegistry::builtin().get("dev").unwrap().clone();
        let llm = MockLlm::new(|_, _, _, _, _| async move {
            panic!("fast 档位不应调用子代理 LLM")
        });
        let env = make_env(root.path(), &work_dir, llm);

        let mut events = Vec::new();
        let mut main_prompts = Vec::new();
        let state = WorkflowOrchestrator::start_run(
            &def,
            "修复 README 错别字",
            WorkflowTier::Auto,
            &env,
            &store,
            CancellationToken::new(),
            |evt| match evt {
                WorkflowEvent::RunStarted { tier, .. } => events.push(format!("run_start:{tier:?}")),
                WorkflowEvent::StageStarted { stage_id, index, total, .. } => {
                    events.push(format!("stage_start:{stage_id}:{index}/{total}"));
                }
                WorkflowEvent::StageCompleted { stage_id, ok, artifact_path } => {
                    events.push(format!("stage_done:{stage_id}:{ok}:{}", artifact_path.is_some()));
                }
                WorkflowEvent::RunCompleted { ok, .. } => events.push(format!("run_done:{ok}")),
                _ => {}
            },
            |_, _| panic!("fast 档位无门禁"),
            |stage, prompt, _cancel| {
                let stage_id = stage.id.clone();
                let prompt = prompt.to_string();
                main_prompts.push((stage_id, prompt));
                async move { Ok("已修复错别字并通过检查".to_string()) }
            },
        )
        .await
        .unwrap();

        assert_eq!(state.tier, WorkflowTier::Fast);
        assert_eq!(state.status, UnitStatus::Completed);
        assert_eq!(state.stages.len(), 1);
        assert_eq!(state.stages[0].stage_id, "implement");
        assert_eq!(state.stages[0].status, UnitStatus::Completed);
        assert_eq!(main_prompts.len(), 1);
        assert!(main_prompts[0].1.contains("修复 README 错别字"));
        assert_eq!(
            store.read_artifact(&state.run_id, "implementation.md").unwrap(),
            "已修复错别字并通过检查"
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

        // 第一轮：在 architect 门禁选择 Abort，停在已持久化检查点
        let mut saw_gate_preview = String::new();
        let paused = WorkflowOrchestrator::start_run(
            &def,
            "设计并实现用户会话过期清理机制",
            WorkflowTier::Standard,
            &env,
            &store,
            CancellationToken::new(),
            |evt| {
                if let WorkflowEvent::StageGatePrompt { artifact_preview, .. } = evt {
                    saw_gate_preview = artifact_preview.to_string();
                }
            },
            |stage, _preview| {
                assert_eq!(stage.id, "architect");
                GateDecision::Abort
            },
            |_, _, _| async move { panic!("Abort 后不应进入 implement") },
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

        // 第二轮：resume，architect 不重跑；门禁返回 Modify(note)，确认补充意见注入 implement
        let captured_impl_prompt = Arc::new(StdMutex::new(String::new()));
        let captured_clone = Arc::clone(&captured_impl_prompt);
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
            |stage, prompt, _cancel| {
                assert_eq!(stage.id, "implement");
                *captured_clone.lock().unwrap() = prompt.to_string();
                async move { Ok("已按方案实现并已补充边界日志".to_string()) }
            },
        )
        .await
        .unwrap();

        assert_eq!(finished.status, UnitStatus::Completed);
        assert!(finished.stages[0].approved);
        assert_eq!(finished.stages[1].status, UnitStatus::Completed);
        assert_eq!(finished.stages[2].status, UnitStatus::Completed);

        let impl_prompt = captured_impl_prompt.lock().unwrap().clone();
        assert!(impl_prompt.contains("实现会话过期清理策略"));
        assert!(impl_prompt.contains("补充边界校验并记录清理日志"));
        assert!(impl_prompt.contains("plan.md"));

        // architect 仅执行过 1 次；verify 执行 1 次，总共 2 次 LLM 调用
        assert_eq!(llm.recorded_calls().len(), 2);
        assert_eq!(
            store.read_artifact(&paused.run_id, "review.md").unwrap(),
            "审查通过：0 P0 / 0 P1"
        );
    }

    #[tokio::test]
    async fn parallel_tier_dag_wave_failure_retries_only_failed_and_dependent_units() {
        let root = TestDir::new("parallel_retry");
        let work_dir = root.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        let store = WorkflowStore::new(root.path().join("workflows"));
        let def = WorkflowRegistry::builtin().get("dev").unwrap().clone();

        let u1_calls = Arc::new(AtomicUsize::new(0));
        let u2_calls = Arc::new(AtomicUsize::new(0));
        let u3_calls = Arc::new(AtomicUsize::new(0));
        let research_calls = Arc::new(AtomicUsize::new(0));
        let architect_calls = Arc::new(AtomicUsize::new(0));
        let verify_calls = Arc::new(AtomicUsize::new(0));
        let u2_should_fail = Arc::new(AtomicBool::new(true));

        let (u1_c, u2_c, u3_c, r_c, a_c, v_c, u2_fail) = (
            Arc::clone(&u1_calls),
            Arc::clone(&u2_calls),
            Arc::clone(&u3_calls),
            Arc::clone(&research_calls),
            Arc::clone(&architect_calls),
            Arc::clone(&verify_calls),
            Arc::clone(&u2_should_fail),
        );
        let llm = MockLlm::new(move |sid, _, msgs, _, _| {
            let (u1_c, u2_c, u3_c, r_c, a_c, v_c, u2_fail) = (
                Arc::clone(&u1_c),
                Arc::clone(&u2_c),
                Arc::clone(&u3_c),
                Arc::clone(&r_c),
                Arc::clone(&a_c),
                Arc::clone(&v_c),
                Arc::clone(&u2_fail),
            );
            async move {
                if sid.contains("-research") {
                    r_c.fetch_add(1, Ordering::SeqCst);
                    Ok(assistant_outcome("调研完成：定位 3 个独立文件"))
                } else if sid.contains("-architect") {
                    a_c.fetch_add(1, Ordering::SeqCst);
                    let user_text = msgs
                        .iter()
                        .find(|m| m.role == "user")
                        .and_then(|m| m.content.as_deref())
                        .unwrap_or("");
                    assert!(user_text.contains("调研完成"));
                    Ok(assistant_outcome(
                        r#"# 规划方案
<dag-units>
{
  "units": [
    { "unit_id": "u1", "title": "单元一", "prompt": "实现 u1", "owned_paths": ["u1.txt"] },
    { "unit_id": "u2", "title": "单元二", "prompt": "实现 u2", "owned_paths": ["u2.txt"] },
    { "unit_id": "u3", "title": "单元三", "prompt": "实现 u3", "depends_on": ["u2"], "owned_paths": ["u3.txt"] }
  ]
}
</dag-units>"#,
                    ))
                } else if sid.contains("-u1") {
                    u1_c.fetch_add(1, Ordering::SeqCst);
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
                } else if sid.contains("-verify") {
                    v_c.fetch_add(1, Ordering::SeqCst);
                    let user_text = msgs
                        .iter()
                        .find(|m| m.role == "user")
                        .and_then(|m| m.content.as_deref())
                        .unwrap_or("");
                    assert!(user_text.contains("u1 已完成"));
                    assert!(user_text.contains("u2 重试完成"));
                    assert!(user_text.contains("u3 完成"));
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
            |evt| {
                if let WorkflowEvent::UnitProgress { summary, .. } = evt {
                    progress_msgs.push(summary.to_string());
                }
            },
            |_, _| GateDecision::Proceed,
            |_, _, _| async move { panic!("parallel 档位不应调用 main_turn") },
        )
        .await
        .unwrap();

        assert_eq!(failed.tier, WorkflowTier::Parallel);
        assert_eq!(failed.status, UnitStatus::Failed);
        assert_eq!(failed.stages[0].status, UnitStatus::Completed);
        assert_eq!(failed.stages[1].status, UnitStatus::Completed);
        assert_eq!(failed.stages[2].status, UnitStatus::Failed);
        assert_eq!(failed.stages[3].status, UnitStatus::Pending);

        let wave_units: HashMap<&str, &UnitRunState> = failed.stages[2]
            .units
            .iter()
            .map(|u| (u.unit_id.as_str(), u))
            .collect();
        assert_eq!(wave_units["u1"].status, UnitStatus::Completed);
        assert_eq!(wave_units["u1"].attempt, 1);
        assert!(wave_units["u1"].trace_path.as_ref().unwrap().is_file());
        assert_eq!(wave_units["u2"].status, UnitStatus::Failed);
        assert_eq!(wave_units["u2"].attempt, 1);
        assert!(wave_units["u2"].trace_path.as_ref().unwrap().is_file());
        assert_eq!(wave_units["u3"].status, UnitStatus::Skipped);
        assert_eq!(wave_units["u3"].attempt, 0);
        assert!(!progress_msgs.is_empty());

        // 恢复 u2 后仅重试 u2（并级联执行依赖它的 u3），保留 u1/research/architect 成果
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
            |_, _, _| async move { panic!("parallel 档位不应调用 main_turn") },
        )
        .await
        .unwrap();

        assert_eq!(recovered.status, UnitStatus::Completed);
        assert_eq!(research_calls.load(Ordering::SeqCst), 1);
        assert_eq!(architect_calls.load(Ordering::SeqCst), 1);
        assert_eq!(u1_calls.load(Ordering::SeqCst), 1);
        assert_eq!(u2_calls.load(Ordering::SeqCst), 2);
        assert_eq!(u3_calls.load(Ordering::SeqCst), 1);
        assert_eq!(verify_calls.load(Ordering::SeqCst), 1);

        let wave_units_after: HashMap<&str, &UnitRunState> = recovered.stages[2]
            .units
            .iter()
            .map(|u| (u.unit_id.as_str(), u))
            .collect();
        assert_eq!(wave_units_after["u1"].attempt, 1);
        assert_eq!(wave_units_after["u2"].attempt, 2);
        assert_eq!(wave_units_after["u3"].attempt, 1);
        assert!(wave_units_after.values().all(|u| u.status == UnitStatus::Completed));

        let wave_report = store
            .read_artifact(&failed.run_id, "wave_report.md")
            .unwrap();
        assert!(wave_report.contains("u1 已完成"));
        assert!(wave_report.contains("u2 重试完成"));
        assert!(wave_report.contains("u3 完成"));
        assert_eq!(
            store.read_artifact(&failed.run_id, "review.md").unwrap(),
            "全波次审查全绿"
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
            |_, _, _| async move { Ok(plan_json.to_string()) },
        )
        .await
        .unwrap();
        assert_eq!(first.status, UnitStatus::Failed);

        // 仅重试 u2：u3 随 u2 恢复执行；u4 维持 Failed，依赖 u2+u4 的 u5 维持 Skipped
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
            |_, _, _| async move { panic!("plan 已完成不应重跑") },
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

        // 再全量重试失败项：u4 与 u5 恢复全绿，u1/u2/u3 均不重跑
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
            |_, _, _| async move { panic!("plan 已完成不应重跑") },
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
        assert!(final_by_id.values().all(|u| u.status == UnitStatus::Completed));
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

        // 显式要求未定义的 parallel 应报错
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
                |_, _, _| async move { Ok("ok".to_string()) },
            )
            .await
            .is_err()
        );

        // Auto 判为 Parallel 但自定义工作流仅含 fast 时自动回退到 fast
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
            |stage, _, _| {
                let stage_id = stage.id.clone();
                let ct = cancel_trigger.clone();
                async move {
                    if stage_id == "step1" {
                        ct.cancel();
                        Ok("step1 输出".to_string())
                    } else {
                        panic!("step1 已取消不应执行 step2")
                    }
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
            |stage, prompt, _| {
                let id = stage.id.clone();
                let p = prompt.to_string();
                async move {
                    if id == "step2" {
                        assert!(p.contains("step1 done"));
                    }
                    Ok(format!("{id} done"))
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(resumed.status, UnitStatus::Completed);
        assert_eq!(resumed.stages[0].status, UnitStatus::Completed);
        assert_eq!(resumed.stages[1].status, UnitStatus::Completed);
    }
}
