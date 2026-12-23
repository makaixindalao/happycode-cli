use anyhow::Result;
use futures_util::future::join_all;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::compact::{self, CompactionResult};
use crate::llm::{
    Cancelled, LlmClient, LlmTarget, Message, ModelLimits, StreamDelta, ToolCall, Usage,
    is_cancelled_error,
};
use crate::session::{CompactionRecord, SessionStore, generate_session_id};
use crate::tools::{AgentMode, ToolBox, ToolKind, subagent_tool_definition};
use crate::ui::ApprovalDecision;

const DEFAULT_SUBAGENT_MAX_STEPS: usize = 20;
const MAX_SUBAGENT_STEPS: usize = 30;
const MAX_SUBAGENT_OUTPUT_BYTES: usize = 12 * 1024;

/// Ask 模式下触发人工确认的请求载荷
pub struct ToolApprovalRequest<'a> {
    pub name: &'a str,
    pub preview: &'a str,
}

/// 【编排层 -> 交互层】向上汇报的状态事件（Agent 本身不直接 println!，解耦 UI）
pub enum AgentEvent<'a> {
    Thinking {
        step: usize,
    },
    ReasoningDelta(&'a str),
    TextDelta(&'a str),
    ToolCall {
        name: &'a str,
        arguments: &'a str,
    },
    ToolResult {
        name: &'a str,
        output: &'a str,
    },
    SubagentStart {
        id: usize,
        role: &'a str,
        prompt: &'a str,
    },
    SubagentStep {
        id: usize,
        tool_name: &'a str,
        arguments: &'a str,
    },
    SubagentDone {
        id: usize,
        role: &'a str,
        steps: usize,
        elapsed_ms: u64,
        ok: bool,
    },
    TurnUsage {
        usage: &'a Usage,
        context_window: u64,
    },
    AutoPruned {
        pruned_count: usize,
        saved_chars: usize,
    },
    AutoCompacted {
        before_tokens: u64,
        after_tokens: u64,
        summarized_count: usize,
        kept_count: usize,
    },
    PasteArchived {
        path: &'a Path,
        line_count: usize,
        char_count: usize,
    },
    ModeChanged(AgentMode),
    AwaitingApproval,
    AssistantDone,
}

/// 创建 Agent 的可选配置项
#[derive(Debug, Clone)]
pub struct AgentOptions {
    pub model_limits: ModelLimits,
    pub mode: AgentMode,
    pub project_guide: Option<(PathBuf, String)>,
    pub session_id: Option<String>,
}

impl Default for AgentOptions {
    fn default() -> Self {
        Self {
            model_limits: ModelLimits {
                context_window: crate::config::DEFAULT_CONTEXT_WINDOW,
                max_output: None,
            },
            mode: AgentMode::Auto,
            project_guide: None,
            session_id: None,
        }
    }
}

#[derive(Deserialize)]
struct SpawnSubagentArgs {
    prompt: String,
    #[serde(default = "default_subagent_role")]
    role: String,
    #[serde(default)]
    max_steps: Option<usize>,
}

fn default_subagent_role() -> String {
    "research".to_string()
}

struct SubagentOutcome {
    id: usize,
    role: String,
    output: String,
    steps: usize,
    elapsed_ms: u64,
    ok: bool,
}

/// 【大脑编排层】核心 Agent 状态机：
/// 驱动流式「思考 → 调工具 / 派子代理 → 回传结果」闭环，支持 Auto/Plan/Ask 模式、
/// 运行时模型热切换、后台命令、并发子代理调研、随时取消、两级上下文压缩与 `.jsonl` 持久化
pub struct Agent<C: LlmClient> {
    client: Arc<C>,
    tools: ToolBox,
    session_id: String,
    session_store: Option<SessionStore>,
    messages: Vec<Message>,
    paste_refs: HashMap<usize, PathBuf>,
    model_limits: ModelLimits,
    mode: AgentMode,
    project_guide: Option<(PathBuf, String)>,
    last_usage: Option<Usage>,
    subagent_seq: usize,
}

impl<C: LlmClient> Agent<C> {
    pub fn new(
        client: C,
        mut tools: ToolBox,
        options: AgentOptions,
        session_store: Option<SessionStore>,
        restored_messages: Vec<Message>,
    ) -> Self {
        let session_id = session_store
            .as_ref()
            .map(|s| s.session_id().to_string())
            .or(options.session_id)
            .unwrap_or_else(generate_session_id);

        if let Some(store) = &session_store {
            tools.set_extra_read_dir(Some(store.pastes_dir()));
        }

        let system_prompt =
            build_system_prompt(tools.root(), options.mode, options.project_guide.as_ref());
        let mut messages = Vec::with_capacity(1 + restored_messages.len());
        messages.push(Message::system(system_prompt));
        messages.extend(restored_messages);

        Self {
            client: Arc::new(client),
            tools,
            session_id,
            session_store,
            messages,
            paste_refs: HashMap::new(),
            model_limits: options.model_limits,
            mode: options.mode,
            project_guide: options.project_guide,
            last_usage: None,
            subagent_seq: 0,
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn mode(&self) -> AgentMode {
        self.mode
    }

    pub fn context_window(&self) -> u64 {
        self.model_limits.context_window
    }

    /// 运行时切换工作模式（Auto / Plan / Ask），同步刷新 System Prompt
    pub fn set_mode(&mut self, mode: AgentMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        self.messages[0] = Message::system(build_system_prompt(
            self.tools.root(),
            mode,
            self.project_guide.as_ref(),
        ));
        tracing::info!(session_id = %self.session_id, mode = mode.as_str(), "已切换 Agent 工作模式");
    }

    /// 运行时热切换底层 LLM 目标及模型容量上限，不丢失当前会话历史
    pub fn switch_model(&mut self, target: LlmTarget, model_limits: ModelLimits) {
        tracing::info!(
            session_id = %self.session_id,
            model = %target.model,
            context_window = model_limits.context_window,
            max_output = model_limits.max_output,
            "会话运行时热切换模型"
        );
        self.client.switch_target(target);
        self.model_limits = model_limits;
        self.last_usage = None;
    }

    pub fn estimated_context_tokens(&self) -> u64 {
        let estimated = compact::estimate_messages_tokens(&self.messages);
        self.last_usage
            .as_ref()
            .map_or(estimated, |u| u.prompt_tokens.max(estimated))
    }

    /// 清空对话历史并切换到新会话（如果启用了持久化则创建新的 `.jsonl` 文件）
    pub fn clear_history(&mut self, new_store: Option<SessionStore>) {
        self.messages.truncate(1);
        self.paste_refs.clear();
        self.last_usage = None;

        if let Some(store) = new_store {
            self.session_id = store.session_id().to_string();
            self.tools.set_extra_read_dir(Some(store.pastes_dir()));
            self.session_store = Some(store);
        } else {
            self.session_id = generate_session_id();
            self.tools.set_extra_read_dir(None);
            self.session_store = None;
        }
    }

    /// 手动执行 `/compact [focus]`
    pub async fn compact(
        &mut self,
        focus: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<Option<CompactionResult>> {
        self.compact_internal(true, focus, cancel).await
    }

    /// 执行一轮用户对话（带 Ask 模式审批回调）
    pub async fn run_turn(
        &mut self,
        user_input: &str,
        cancel: &CancellationToken,
        mut on_event: impl FnMut(AgentEvent<'_>) + Send,
        mut on_approve: impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send,
    ) -> Result<()> {
        let turn_checkpoint = self.messages.len();
        let user_msg_index = self.messages.len();

        if let Some(store) = &self.session_store
            && let Ok(Some(archived)) = store.maybe_archive_large_paste(user_input)
        {
            on_event(AgentEvent::PasteArchived {
                path: &archived.path,
                line_count: archived.line_count,
                char_count: archived.char_count,
            });
            self.paste_refs.insert(user_msg_index, archived.path);
        }

        self.messages.push(Message::user(user_input));

        match self
            .run_loop(turn_checkpoint, cancel, &mut on_event, &mut on_approve)
            .await
        {
            Ok(()) => Ok(()),
            Err(err) => {
                if self.messages.len() <= turn_checkpoint + 1 {
                    self.rollback_to(turn_checkpoint);
                }
                Err(err)
            }
        }
    }

    async fn run_loop(
        &mut self,
        mut turn_checkpoint: usize,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
        on_approve: &mut (impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send),
    ) -> Result<()> {
        let mut step = 0usize;
        let mut persisted_up_to = turn_checkpoint;

        loop {
            if cancel.is_cancelled() {
                self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                return Err(Cancelled.into());
            }

            match self.maybe_auto_manage_context(cancel, on_event).await {
                Ok(true) => {
                    persisted_up_to = self.messages.len();
                    turn_checkpoint = self.messages.len();
                }
                Ok(false) => {}
                Err(_) if cancel.is_cancelled() => {
                    self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                    return Err(Cancelled.into());
                }
                Err(err) => {
                    tracing::warn!(error = %err, "自动上下文压缩失败，继续正常执行");
                }
            }

            // 按当前模式动态生成工具列表，并为主 Agent 挂上 `spawn_subagent`（子代理不再递归提供）
            let mut tool_defs = self.tools.definitions_for_mode(self.mode);
            tool_defs.push(subagent_tool_definition(self.mode));

            step += 1;
            on_event(AgentEvent::Thinking { step });

            let step_checkpoint = self.messages.len();
            let mut stream_cb = |delta: StreamDelta<'_>| match delta {
                StreamDelta::Reasoning(s) => on_event(AgentEvent::ReasoningDelta(s)),
                StreamDelta::Text(s) => on_event(AgentEvent::TextDelta(s)),
            };

            let outcome = match self
                .client
                .chat_stream(
                    &self.session_id,
                    &self.messages,
                    &tool_defs,
                    cancel,
                    &mut stream_cb,
                )
                .await
            {
                Ok(out) => out,
                Err(err) => {
                    if is_cancelled_error(&err) || cancel.is_cancelled() {
                        self.rollback_to(step_checkpoint);
                        self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                        return Err(Cancelled.into());
                    }
                    if step == 1 {
                        self.rollback_to(turn_checkpoint);
                    } else {
                        self.rollback_to(step_checkpoint);
                        self.persist_range(persisted_up_to..self.messages.len());
                    }
                    return Err(err);
                }
            };

            if let Some(usage) = &outcome.usage {
                self.last_usage = Some(usage.clone());
                on_event(AgentEvent::TurnUsage {
                    usage,
                    context_window: self.model_limits.context_window,
                });
            }

            let reply = outcome.message;
            let tool_calls = reply.tool_calls.clone().unwrap_or_default();

            self.messages.push(reply);

            if tool_calls.is_empty() {
                self.persist_range(persisted_up_to..self.messages.len());
                on_event(AgentEvent::AssistantDone);
                return Ok(());
            }

            // 若本轮模型一次发起 2+ 个只读 research 子代理调用，直接并发执行提速
            let mut idx = 0;
            while idx < tool_calls.len() {
                if cancel.is_cancelled() {
                    self.rollback_to(step_checkpoint);
                    self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                    return Err(Cancelled.into());
                }

                // 探测连续的只读 research 子代理批次
                let batch_end = collect_parallel_research_batch(&tool_calls, idx);
                if batch_end - idx >= 2 {
                    let batch = &tool_calls[idx..batch_end];
                    let outputs = self.run_parallel_research_subagents(batch, cancel, on_event).await;
                    if cancel.is_cancelled() {
                        self.rollback_to(step_checkpoint);
                        self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                        return Err(Cancelled.into());
                    }
                    for (call, output) in batch.iter().zip(outputs) {
                        on_event(AgentEvent::ToolResult {
                            name: &call.function.name,
                            output: &output,
                        });
                        self.messages.push(Message::tool_result(&call.id, output));
                    }
                    idx = batch_end;
                    continue;
                }

                let call = &tool_calls[idx];
                idx += 1;

                on_event(AgentEvent::ToolCall {
                    name: &call.function.name,
                    arguments: &call.function.arguments,
                });

                let output = if call.function.name == "spawn_subagent" {
                    self.execute_single_subagent(&call.function.arguments, cancel, on_event, on_approve)
                        .await
                } else {
                    self.execute_regular_tool(call, cancel, on_event, on_approve)
                        .await
                };

                if cancel.is_cancelled() {
                    self.rollback_to(step_checkpoint);
                    self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                    return Err(Cancelled.into());
                }

                on_event(AgentEvent::ToolResult {
                    name: &call.function.name,
                    output: &output,
                });

                self.messages.push(Message::tool_result(&call.id, output));
            }

            self.persist_range(persisted_up_to..self.messages.len());
            persisted_up_to = self.messages.len();
        }
    }

    async fn execute_regular_tool(
        &mut self,
        call: &ToolCall,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
        on_approve: &mut (impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send),
    ) -> String {
        let mut denied = false;
        if self.mode == AgentMode::Ask
            && ToolBox::tool_kind(&call.function.name) == ToolKind::Mutating
            && let Some(preview) = self
                .tools
                .preview_action(&call.function.name, &call.function.arguments)
        {
            on_event(AgentEvent::AwaitingApproval);
            match on_approve(ToolApprovalRequest {
                name: &call.function.name,
                preview: &preview,
            }) {
                ApprovalDecision::AllowOnce => {}
                ApprovalDecision::AllowSessionAuto => {
                    self.set_mode(AgentMode::Auto);
                    on_event(AgentEvent::ModeChanged(AgentMode::Auto));
                }
                ApprovalDecision::Deny => {
                    denied = true;
                }
            }
        }

        let started = Instant::now();
        let output = if denied {
            "Error: 用户拒绝了本次工具执行，请停止该操作或说明原因后等待用户指示。".to_string()
        } else {
            self.tools
                .execute_with_mode(
                    &call.function.name,
                    &call.function.arguments,
                    self.mode,
                    cancel,
                )
                .await
        };

        tracing::debug!(
            session_id = %self.session_id,
            tool = %call.function.name,
            denied,
            elapsed_ms = started.elapsed().as_millis() as u64,
            output_bytes = output.len(),
            "工具执行完成"
        );
        output
    }

    /// 并发执行一批只读 `research` 子代理，同时把它们的实时步骤事件透传到 UI
    async fn run_parallel_research_subagents(
        &mut self,
        calls: &[ToolCall],
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
    ) -> Vec<String> {
        let (progress_tx, mut progress_rx) = mpsc::unbounded_channel::<(usize, String, String)>();
        let mut tasks = Vec::with_capacity(calls.len());

        for call in calls {
            on_event(AgentEvent::ToolCall {
                name: &call.function.name,
                arguments: &call.function.arguments,
            });
            let parsed = serde_json::from_str::<SpawnSubagentArgs>(&call.function.arguments)
                .expect("已预校验的 research 子代理参数");
            self.subagent_seq += 1;
            let id = self.subagent_seq;
            let max_steps = parsed
                .max_steps
                .unwrap_or(DEFAULT_SUBAGENT_MAX_STEPS)
                .clamp(1, MAX_SUBAGENT_STEPS);

            on_event(AgentEvent::SubagentStart {
                id,
                role: "research",
                prompt: &parsed.prompt,
            });

            let child_cancel = cancel.child_token();
            tasks.push(run_subagent_task(
                Arc::clone(&self.client),
                self.tools.clone(),
                self.session_id.clone(),
                id,
                "research".to_string(),
                AgentMode::Plan,
                parsed.prompt,
                max_steps,
                self.project_guide.clone(),
                child_cancel,
                progress_tx.clone(),
            ));
        }
        drop(progress_tx);

        let mut batch_fut = pin!(join_all(tasks));
        let outcomes = loop {
            tokio::select! {
                biased;
                Some((id, tool_name, arguments)) = progress_rx.recv() => {
                    on_event(AgentEvent::SubagentStep {
                        id,
                        tool_name: &tool_name,
                        arguments: &arguments,
                    });
                }
                res = &mut batch_fut => break res,
            }
        };
        while let Ok((id, tool_name, arguments)) = progress_rx.try_recv() {
            on_event(AgentEvent::SubagentStep {
                id,
                tool_name: &tool_name,
                arguments: &arguments,
            });
        }

        let mut outputs = Vec::with_capacity(outcomes.len());
        for outcome in outcomes {
            on_event(AgentEvent::SubagentDone {
                id: outcome.id,
                role: &outcome.role,
                steps: outcome.steps,
                elapsed_ms: outcome.elapsed_ms,
                ok: outcome.ok,
            });
            outputs.push(outcome.output);
        }
        outputs
    }

    async fn execute_single_subagent(
        &mut self,
        arguments_json: &str,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
        on_approve: &mut (impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send),
    ) -> String {
        let args: SpawnSubagentArgs = match serde_json::from_str(arguments_json) {
            Ok(a) => a,
            Err(err) => return format!("Error: spawn_subagent 参数 JSON 格式无效: {err}"),
        };

        let prompt = args.prompt.trim();
        if prompt.is_empty() {
            return "Error: spawn_subagent 的 prompt 不能为空".to_string();
        }

        let role = args.role.trim().to_ascii_lowercase();
        let child_mode = match role.as_str() {
            "research" => AgentMode::Plan,
            "worker" => AgentMode::Auto,
            other => {
                return format!("Error: 无效的子代理 role `{other}`，仅支持 research 或 worker");
            }
        };

        let max_steps = args
            .max_steps
            .unwrap_or(DEFAULT_SUBAGENT_MAX_STEPS)
            .clamp(1, MAX_SUBAGENT_STEPS);

        // 权限护栏：Plan 模式下禁止 worker 子代理；Ask 模式下启动 worker 子代理需人工确认
        if role == "worker" {
            if self.mode == AgentMode::Plan {
                return "Error: 当前处于 Plan 只读规划模式，禁止启动可写 worker 子代理（请使用 role=\"research\" 进行只读调研）。"
                    .to_string();
            }
            if self.mode == AgentMode::Ask {
                let preview = format!("启动读写子代理（worker，最多 {max_steps} 步）：\n{prompt}");
                on_event(AgentEvent::AwaitingApproval);
                match on_approve(ToolApprovalRequest {
                    name: "spawn_subagent",
                    preview: &preview,
                }) {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::AllowSessionAuto => {
                        self.set_mode(AgentMode::Auto);
                        on_event(AgentEvent::ModeChanged(AgentMode::Auto));
                    }
                    ApprovalDecision::Deny => {
                        return "Error: 用户拒绝启动 worker 子代理。".to_string();
                    }
                }
            }
        }

        self.subagent_seq += 1;
        let id = self.subagent_seq;
        on_event(AgentEvent::SubagentStart {
            id,
            role: &role,
            prompt,
        });

        let (progress_tx, mut progress_rx) = mpsc::unbounded_channel::<(usize, String, String)>();
        let child_cancel = cancel.child_token();
        let mut task_fut = pin!(run_subagent_task(
            Arc::clone(&self.client),
            self.tools.clone(),
            self.session_id.clone(),
            id,
            role.clone(),
            child_mode,
            prompt.to_string(),
            max_steps,
            self.project_guide.clone(),
            child_cancel,
            progress_tx,
        ));

        let outcome = loop {
            tokio::select! {
                biased;
                Some((sid, tool_name, arguments)) = progress_rx.recv() => {
                    on_event(AgentEvent::SubagentStep {
                        id: sid,
                        tool_name: &tool_name,
                        arguments: &arguments,
                    });
                }
                res = &mut task_fut => break res,
            }
        };
        while let Ok((sid, tool_name, arguments)) = progress_rx.try_recv() {
            on_event(AgentEvent::SubagentStep {
                id: sid,
                tool_name: &tool_name,
                arguments: &arguments,
            });
        }

        on_event(AgentEvent::SubagentDone {
            id: outcome.id,
            role: &outcome.role,
            steps: outcome.steps,
            elapsed_ms: outcome.elapsed_ms,
            ok: outcome.ok,
        });

        outcome.output
    }

    async fn maybe_auto_manage_context(
        &mut self,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
    ) -> Result<bool> {
        let current = self.estimated_context_tokens();
        let prune_at = compact::prune_threshold(self.model_limits);

        if current >= prune_at {
            let stats = compact::prune_old_tool_outputs(
                &mut self.messages,
                compact::PROTECT_RECENT_TOOL_TOKENS,
            );
            if stats.pruned_count > 0 {
                self.last_usage = None;
                tracing::info!(
                    session_id = %self.session_id,
                    pruned_count = stats.pruned_count,
                    saved_chars = stats.saved_chars,
                    "自动折叠早期大工具输出"
                );
                on_event(AgentEvent::AutoPruned {
                    pruned_count: stats.pruned_count,
                    saved_chars: stats.saved_chars,
                });
            }
        }

        let after_prune = self.estimated_context_tokens();
        let compact_at = compact::auto_compact_threshold(self.model_limits);

        if after_prune >= compact_at
            && let Some(res) = self.compact_internal(false, None, cancel).await?
        {
            on_event(AgentEvent::AutoCompacted {
                before_tokens: res.before_tokens,
                after_tokens: res.after_tokens,
                summarized_count: res.summarized_count,
                kept_count: res.kept_count,
            });
            return Ok(true);
        }

        Ok(false)
    }

    async fn compact_internal(
        &mut self,
        manual: bool,
        focus: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<Option<CompactionResult>> {
        let Some(plan) = compact::prepare_compaction(
            &self.messages,
            compact::KEEP_RECENT_TOKENS,
            manual,
            focus,
            &self.paste_refs,
        ) else {
            return Ok(None);
        };

        let outcome = self
            .client
            .chat_once(&self.session_id, &plan.summary_request_messages, cancel)
            .await?;

        let summary_text = outcome.message.content.as_deref().unwrap_or("").trim();
        let result = compact::finalize_compaction(&self.messages, &plan, summary_text);

        let system_prompt = self.messages[0].clone();
        let mut rebuilt = Vec::with_capacity(3 + result.kept_messages.len());
        rebuilt.push(system_prompt);
        rebuilt.push(result.summary_message.clone());
        rebuilt.push(result.ack_message.clone());
        rebuilt.extend(result.kept_messages.clone());

        let mut remapped_pastes = HashMap::new();
        for (&old_idx, path) in &self.paste_refs {
            if old_idx >= plan.cut_index {
                let new_idx = 3 + (old_idx - plan.cut_index);
                remapped_pastes.insert(new_idx, path.clone());
            }
        }

        self.messages = rebuilt;
        self.paste_refs = remapped_pastes;
        self.last_usage = None;

        tracing::info!(
            session_id = %self.session_id,
            manual,
            before_tokens = result.before_tokens,
            after_tokens = result.after_tokens,
            summarized_count = result.summarized_count,
            kept_count = result.kept_count,
            "上下文压缩完成"
        );

        if let Some(store) = &self.session_store {
            let record = CompactionRecord {
                summary_message: result.summary_message.clone(),
                ack_message: result.ack_message.clone(),
                kept_messages: result.kept_messages.clone(),
                read_files: result.read_files.clone(),
                modified_files: result.modified_files.clone(),
                created_at_secs: now_unix_secs(),
            };
            let _ = store.append_compaction(&record);
        }

        Ok(Some(result))
    }

    fn rollback_to(&mut self, checkpoint: usize) {
        self.messages.truncate(checkpoint);
        self.paste_refs.retain(|&idx, _| idx < checkpoint);
    }

    fn handle_mid_turn_cancel(&mut self, turn_checkpoint: usize, persisted_up_to: usize) {
        if persisted_up_to <= turn_checkpoint {
            self.rollback_to(turn_checkpoint);
        } else {
            let notice = Message::assistant("[本轮任务在执行中途被用户取消]");
            self.messages.push(notice);
            self.persist_range(persisted_up_to..self.messages.len());
        }
    }

    fn persist_range(&self, range: std::ops::Range<usize>) {
        let Some(store) = &self.session_store else {
            return;
        };
        if range.start >= range.end || range.end > self.messages.len() {
            return;
        }
        for msg in &self.messages[range] {
            let _ = store.append_message(msg);
        }
    }
}

/// 扫描从 `start` 开始连续可并发执行的只读 `research` 子代理调用区间
fn collect_parallel_research_batch(calls: &[ToolCall], start: usize) -> usize {
    let mut end = start;
    while end < calls.len() {
        let call = &calls[end];
        if call.function.name != "spawn_subagent" {
            break;
        }
        let Ok(args) = serde_json::from_str::<SpawnSubagentArgs>(&call.function.arguments) else {
            break;
        };
        if args.prompt.trim().is_empty() || !args.role.trim().eq_ignore_ascii_case("research") {
            break;
        }
        end += 1;
    }
    end
}

/// 独立运行的子代理状态机（无递归 `spawn_subagent` 工具、独立上下文窗口、支持级联取消）
#[allow(clippy::too_many_arguments)]
async fn run_subagent_task<C: LlmClient>(
    client: Arc<C>,
    tools: ToolBox,
    parent_session_id: String,
    id: usize,
    role: String,
    child_mode: AgentMode,
    prompt: String,
    max_steps: usize,
    project_guide: Option<(PathBuf, String)>,
    cancel: CancellationToken,
    progress_tx: mpsc::UnboundedSender<(usize, String, String)>,
) -> SubagentOutcome {
    let started = Instant::now();
    let child_session_id = format!("{parent_session_id}-sub-{id}");
    let child_tool_defs = tools.definitions_for_mode(child_mode);
    let child_system = build_subagent_system_prompt(tools.root(), &role, project_guide.as_ref());
    let mut messages = vec![Message::system(child_system), Message::user(prompt)];

    tracing::info!(
        parent_session = %parent_session_id,
        child_session = %child_session_id,
        subagent_id = id,
        role = %role,
        max_steps,
        "启动子代理任务"
    );

    let mut steps = 0usize;
    for step in 1..=max_steps {
        steps = step;
        if cancel.is_cancelled() {
            return SubagentOutcome {
                id,
                role,
                output: "Error: 子代理任务已被用户中断".to_string(),
                steps,
                elapsed_ms: started.elapsed().as_millis() as u64,
                ok: false,
            };
        }

        let mut sink = |_delta: StreamDelta<'_>| {};
        let outcome = match client
            .chat_stream(&child_session_id, &messages, &child_tool_defs, &cancel, &mut sink)
            .await
        {
            Ok(out) => out,
            Err(err) => {
                let msg = if is_cancelled_error(&err) || cancel.is_cancelled() {
                    "Error: 子代理任务已被用户中断".to_string()
                } else {
                    format!("Error: 子代理调用模型失败: {err:#}")
                };
                return SubagentOutcome {
                    id,
                    role,
                    output: msg,
                    steps,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    ok: false,
                };
            }
        };

        let reply = outcome.message;
        let tool_calls = reply.tool_calls.clone().unwrap_or_default();
        messages.push(reply);

        if tool_calls.is_empty() {
            let text = messages
                .last()
                .and_then(|m| m.content.as_deref())
                .unwrap_or("(子代理未返回文本内容)")
                .trim();
            let capped = cap_subagent_output(text);
            let elapsed_ms = started.elapsed().as_millis() as u64;
            tracing::info!(
                child_session = %child_session_id,
                subagent_id = id,
                steps,
                elapsed_ms,
                output_bytes = capped.len(),
                "子代理任务完成"
            );
            return SubagentOutcome {
                id,
                role,
                output: capped,
                steps,
                elapsed_ms,
                ok: true,
            };
        }

        for call in &tool_calls {
            if cancel.is_cancelled() {
                return SubagentOutcome {
                    id,
                    role,
                    output: "Error: 子代理任务已被用户中断".to_string(),
                    steps,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    ok: false,
                };
            }

            let _ = progress_tx.send((
                id,
                call.function.name.clone(),
                call.function.arguments.clone(),
            ));

            let output = tools
                .execute_with_mode(
                    &call.function.name,
                    &call.function.arguments,
                    child_mode,
                    &cancel,
                )
                .await;
            messages.push(Message::tool_result(&call.id, output));
        }
    }

    SubagentOutcome {
        id,
        role,
        output: format!("Error: 子代理达到最大步数上限（{max_steps} 步）仍未收敛，请缩小子任务范围后重试。"),
        steps,
        elapsed_ms: started.elapsed().as_millis() as u64,
        ok: false,
    }
}

fn cap_subagent_output(text: &str) -> String {
    if text.len() <= MAX_SUBAGENT_OUTPUT_BYTES {
        return text.to_string();
    }
    let cut = text.floor_char_boundary(MAX_SUBAGENT_OUTPUT_BYTES);
    format!(
        "{}\n... (子代理返回已截断，原长 {} 字节)",
        &text[..cut],
        text.len()
    )
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn build_subagent_system_prompt(
    work_dir: &Path,
    role: &str,
    project_guide: Option<&(PathBuf, String)>,
) -> String {
    let role_desc = if role == "worker" {
        "你是独立执行子代理（worker），拥有文件读写与命令执行能力。请专注完成指派的单一子任务并验证结果，最后向主代理汇报精炼结论（改了什么文件、测试结果、遗留风险）。"
    } else {
        "你是只读调研子代理（research），仅可使用只读工具（list_dir / read_file / find_files / grep / bg_status）。请高效检索源码，最后直接向主代理输出高密度、带精确文件路径与行号的结论摘要。"
    };

    let mut prompt = format!(
        "你是 hac 主代理委派的子代理（工作目录={}，OS={}）。\n{role_desc}",
        work_dir.display(),
        std::env::consts::OS
    );

    if let Some((guide_path, guide_content)) = project_guide {
        prompt.push_str(&format!(
            "\n\n项目规范（来自 {}）：\n{}",
            guide_path.display(),
            guide_content
        ));
    }
    prompt
}

fn build_system_prompt(
    work_dir: &Path,
    mode: AgentMode,
    project_guide: Option<&(PathBuf, String)>,
) -> String {
    let shell = if cfg!(windows) {
        "PowerShell"
    } else {
        "/bin/bash"
    };

    let mode_rules = match mode {
        AgentMode::Auto => {
            "当前模式：Auto（自动执行）。\n\
             工作原则：\n\
             1. 定位文件或搜索符号时优先使用内置的 find_files / grep（自动忽略 .gitignore），阅读代码用 read_file，查看单层目录用 list_dir，不要凭空猜测。\n\
             2. 局部修改已有文件时优先用 edit_file（提供足够上下文确保唯一匹配）；新建文件或整体重写时用 write_file。\n\
             3. 常规命令用 bash；需要后台常驻（如启动 dev server）或长时间并行构建时用 bash_bg，再用 bg_status 查看日志、bg_kill 停止。\n\
             4. 遇到需要大范围多目录调研或独立隔离上下文的子任务，可调用 spawn_subagent（同轮发起多个 role=\"research\" 会自动并行执行）。\n\
             5. 修改代码后主动运行构建/测试验证，回答简洁准确。"
        }
        AgentMode::Plan => {
            "当前模式：Plan（只读规划模式）。\n\
             工作原则：\n\
             1. 你当前只拥有只读工具（list_dir / read_file / find_files / grep / bg_status）以及只读调研子代理 spawn_subagent(role=\"research\")，严禁修改任何文件或运行变更命令。\n\
             2. 先充分阅读相关源码与上下文，给出清晰、可执行的分步修改方案、涉及文件路径与风险点。\n\
             3. 提醒用户确认方案后可通过 `/mode auto` 或 `/mode ask` 切换回执行模式。"
        }
        AgentMode::Ask => {
            "当前模式：Ask（交互审批模式）。\n\
             工作原则：\n\
             1. 只读工具（find_files / grep / read_file / list_dir / bg_status）与只读子代理 spawn_subagent(role=\"research\") 会自动放行。\n\
             2. 所有写入、修改、命令执行（含 bash_bg / bg_kill）以及 worker 子代理都会先展示预览并等待用户确认；请保持改动小而精准。\n\
             3. 若用户拒绝某次操作，请尊重决定并询问替代方案。"
        }
    };

    let mut prompt = format!(
        "你是一个运行在命令行里的编程助手（hac / HappyCode）。\n\
         当前运行环境：OS={}，Shell={}，工作目录={}。\n\
         {mode_rules}",
        std::env::consts::OS,
        shell,
        work_dir.display()
    );

    if let Some((guide_path, guide_content)) = project_guide {
        prompt.push_str(&format!(
            "\n\n以下是当前项目的规范说明（来自 {}），请严格遵守：\n{}",
            guide_path.display(),
            guide_content
        ));
    }

    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{ChatOutcome, FunctionCall, ToolDefinition};
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::Mutex;

    struct MockLlm {
        stream_replies: Mutex<VecDeque<Result<ChatOutcome>>>,
        once_replies: Mutex<VecDeque<Result<ChatOutcome>>>,
        switched: Mutex<Vec<LlmTarget>>,
    }

    impl MockLlm {
        fn with_stream(replies: Vec<Result<ChatOutcome>>) -> Self {
            Self {
                stream_replies: Mutex::new(VecDeque::from(replies)),
                once_replies: Mutex::new(VecDeque::new()),
                switched: Mutex::new(Vec::new()),
            }
        }

        fn with_both(stream: Vec<Result<ChatOutcome>>, once: Vec<Result<ChatOutcome>>) -> Self {
            Self {
                stream_replies: Mutex::new(VecDeque::from(stream)),
                once_replies: Mutex::new(VecDeque::from(once)),
                switched: Mutex::new(Vec::new()),
            }
        }
    }

    impl LlmClient for MockLlm {
        async fn chat_stream(
            &self,
            _session_id: &str,
            _messages: &[Message],
            _tools: &[ToolDefinition],
            cancel: &CancellationToken,
            on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
        ) -> Result<ChatOutcome> {
            if cancel.is_cancelled() {
                return Err(Cancelled.into());
            }
            let outcome = self
                .stream_replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("MockLlm 预设流式回复已用完")?;
            if let Some(text) = outcome.message.content.as_deref() {
                on_delta(StreamDelta::Text(text));
            }
            Ok(outcome)
        }

        async fn chat_once(
            &self,
            _session_id: &str,
            _messages: &[Message],
            cancel: &CancellationToken,
        ) -> Result<ChatOutcome> {
            if cancel.is_cancelled() {
                return Err(Cancelled.into());
            }
            self.once_replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("MockLlm 预设单次回复已用完")
        }

        fn switch_target(&self, target: LlmTarget) {
            self.switched.lock().unwrap().push(target);
        }
    }

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("happycode_agent_test_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn agent_loop_streams_tools_and_finishes() {
        let dir = make_temp_dir("stream");
        fs::write(dir.join("note.txt"), "hello agent\n").unwrap();

        let mock = MockLlm::with_stream(vec![
            Ok(ChatOutcome {
                message: Message {
                    role: "assistant".into(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_1".into(),
                        kind: "function".into(),
                        function: FunctionCall {
                            name: "list_dir".into(),
                            arguments: r#"{"path":"."}"#.into(),
                        },
                    }]),
                    tool_call_id: None,
                },
                usage: None,
            }),
            Ok(ChatOutcome {
                message: Message {
                    role: "assistant".into(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_2".into(),
                        kind: "function".into(),
                        function: FunctionCall {
                            name: "read_file".into(),
                            arguments: r#"{"path":"note.txt"}"#.into(),
                        },
                    }]),
                    tool_call_id: None,
                },
                usage: None,
            }),
            Ok(ChatOutcome {
                message: Message::assistant("note.txt 的内容是 hello agent。"),
                usage: Some(Usage {
                    prompt_tokens: 500,
                    completion_tokens: 30,
                    total_tokens: 530,
                    cached_tokens: 200,
                }),
            }),
        ]);

        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), None, Vec::new());
        let cancel = CancellationToken::new();

        let mut called_tools = Vec::new();
        let mut streamed_text = String::new();
        let mut saw_usage = false;

        agent
            .run_turn(
                "帮我看看目录里有什么并读一下 note.txt",
                &cancel,
                |event| match event {
                    AgentEvent::ToolCall { name, .. } => called_tools.push(name.to_string()),
                    AgentEvent::TextDelta(s) => streamed_text.push_str(s),
                    AgentEvent::TurnUsage { usage, .. } => {
                        saw_usage = usage.prompt_tokens == 500 && usage.cached_tokens == 200;
                    }
                    _ => {}
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        assert_eq!(called_tools, vec!["list_dir", "read_file"]);
        assert_eq!(streamed_text, "note.txt 的内容是 hello agent。");
        assert!(saw_usage);
        assert_eq!(agent.messages.len(), 7);

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn parallel_research_subagents_run_and_report_back() {
        let dir = make_temp_dir("subagents");
        fs::write(dir.join("alpha.txt"), "ALPHA_CONTENT").unwrap();
        fs::write(dir.join("beta.txt"), "BETA_CONTENT").unwrap();

        // 路由型 Mock：按 session_id 区分主代理和两个并行子代理，避免竞态顺序耦合
        struct RoutedMock;
        impl LlmClient for RoutedMock {
            async fn chat_stream(
                &self,
                session_id: &str,
                messages: &[Message],
                tools: &[ToolDefinition],
                _cancel: &CancellationToken,
                on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
            ) -> Result<ChatOutcome> {
                if session_id.ends_with("-sub-1") {
                    // 子代理不应收到 spawn_subagent（防递归）
                    assert!(tools.iter().all(|t| t.function.name != "spawn_subagent"));
                    if messages.len() == 2 {
                        return Ok(ChatOutcome {
                            message: Message {
                                role: "assistant".into(),
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(vec![ToolCall {
                                    id: "sub1_read".into(),
                                    kind: "function".into(),
                                    function: FunctionCall {
                                        name: "read_file".into(),
                                        arguments: r#"{"path":"alpha.txt"}"#.into(),
                                    },
                                }]),
                                tool_call_id: None,
                            },
                            usage: None,
                        });
                    }
                    return Ok(ChatOutcome {
                        message: Message::assistant("sub1 读到 ALPHA_CONTENT"),
                        usage: None,
                    });
                }

                if session_id.ends_with("-sub-2") {
                    assert!(tools.iter().all(|t| t.function.name != "spawn_subagent"));
                    if messages.len() == 2 {
                        return Ok(ChatOutcome {
                            message: Message {
                                role: "assistant".into(),
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(vec![ToolCall {
                                    id: "sub2_read".into(),
                                    kind: "function".into(),
                                    function: FunctionCall {
                                        name: "read_file".into(),
                                        arguments: r#"{"path":"beta.txt"}"#.into(),
                                    },
                                }]),
                                tool_call_id: None,
                            },
                            usage: None,
                        });
                    }
                    return Ok(ChatOutcome {
                        message: Message::assistant("sub2 读到 BETA_CONTENT"),
                        usage: None,
                    });
                }

                // 主代理：第 1 步同时派出 2 个只读 research 子代理；第 2 步汇总
                if messages.len() == 2 {
                    Ok(ChatOutcome {
                        message: Message {
                            role: "assistant".into(),
                            content: None,
                            reasoning_content: None,
                            tool_calls: Some(vec![
                                ToolCall {
                                    id: "p_1".into(),
                                    kind: "function".into(),
                                    function: FunctionCall {
                                        name: "spawn_subagent".into(),
                                        arguments: r#"{"prompt":"读 alpha.txt","role":"research"}"#
                                            .into(),
                                    },
                                },
                                ToolCall {
                                    id: "p_2".into(),
                                    kind: "function".into(),
                                    function: FunctionCall {
                                        name: "spawn_subagent".into(),
                                        arguments: r#"{"prompt":"读 beta.txt","role":"research"}"#
                                            .into(),
                                    },
                                },
                            ]),
                            tool_call_id: None,
                        },
                        usage: None,
                    })
                } else {
                    let final_text = "两个并行子代理均已完成汇报。";
                    on_delta(StreamDelta::Text(final_text));
                    Ok(ChatOutcome {
                        message: Message::assistant(final_text),
                        usage: None,
                    })
                }
            }

            async fn chat_once(
                &self,
                _session_id: &str,
                _messages: &[Message],
                _cancel: &CancellationToken,
            ) -> Result<ChatOutcome> {
                unreachable!()
            }
        }

        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(RoutedMock, tools, AgentOptions::default(), None, Vec::new());
        let cancel = CancellationToken::new();

        let mut started_ids = Vec::new();
        let mut done_ids = Vec::new();
        let mut step_count = 0usize;
        let mut final_reply = String::new();

        agent
            .run_turn(
                "并行调研 alpha 和 beta",
                &cancel,
                |event| match event {
                    AgentEvent::SubagentStart { id, .. } => started_ids.push(id),
                    AgentEvent::SubagentStep { .. } => step_count += 1,
                    AgentEvent::SubagentDone { id, ok, .. } => {
                        assert!(ok);
                        done_ids.push(id);
                    }
                    AgentEvent::TextDelta(s) => final_reply.push_str(s),
                    _ => {}
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        assert_eq!(started_ids, vec![1, 2]);
        assert_eq!(done_ids, vec![1, 2]);
        assert_eq!(step_count, 2);
        assert_eq!(final_reply, "两个并行子代理均已完成汇报。");

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn agent_rolls_back_history_on_llm_error() {
        let dir = make_temp_dir("err");

        let mock = MockLlm::with_stream(vec![Err(anyhow::anyhow!("模拟网络超时"))]);
        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), None, Vec::new());
        let cancel = CancellationToken::new();

        let err = agent
            .run_turn("测试失败回滚", &cancel, |_| {}, |_| ApprovalDecision::Deny)
            .await;
        assert!(err.is_err());
        assert_eq!(agent.messages.len(), 1);

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn ask_mode_respects_deny_and_session_auto_upgrade() {
        let dir = make_temp_dir("ask_mode");
        let mock = MockLlm::with_stream(vec![
            Ok(ChatOutcome {
                message: Message {
                    role: "assistant".into(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_deny".into(),
                        kind: "function".into(),
                        function: FunctionCall {
                            name: "write_file".into(),
                            arguments: r#"{"path":"blocked.txt","content":"nope"}"#.into(),
                        },
                    }]),
                    tool_call_id: None,
                },
                usage: None,
            }),
            Ok(ChatOutcome {
                message: Message {
                    role: "assistant".into(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_allow".into(),
                        kind: "function".into(),
                        function: FunctionCall {
                            name: "write_file".into(),
                            arguments: r#"{"path":"allowed.txt","content":"yes"}"#.into(),
                        },
                    }]),
                    tool_call_id: None,
                },
                usage: None,
            }),
            Ok(ChatOutcome {
                message: Message::assistant("已完成。"),
                usage: None,
            }),
        ]);

        let tools = ToolBox::new(dir.clone()).unwrap();
        let options = AgentOptions {
            mode: AgentMode::Ask,
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(mock, tools, options, None, Vec::new());
        let cancel = CancellationToken::new();

        let mut approval_count = 0usize;
        agent
            .run_turn(
                "测试审批",
                &cancel,
                |_| {},
                |req| {
                    approval_count += 1;
                    assert_eq!(req.name, "write_file");
                    if approval_count == 1 {
                        ApprovalDecision::Deny
                    } else {
                        ApprovalDecision::AllowSessionAuto
                    }
                },
            )
            .await
            .unwrap();

        assert_eq!(approval_count, 2);
        assert!(!dir.join("blocked.txt").exists());
        assert_eq!(fs::read_to_string(dir.join("allowed.txt")).unwrap(), "yes");
        assert_eq!(agent.mode(), AgentMode::Auto);

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn plan_mode_blocks_writes_and_worker_subagent_and_switch_model_works() {
        let dir = make_temp_dir("plan_swap");
        let mock = MockLlm::with_stream(vec![
            Ok(ChatOutcome {
                message: Message {
                    role: "assistant".into(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![
                        ToolCall {
                            id: "call_plan".into(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: "write_file".into(),
                                arguments: r#"{"path":"nope.txt","content":"x"}"#.into(),
                            },
                        },
                        ToolCall {
                            id: "call_worker".into(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: "spawn_subagent".into(),
                                arguments: r#"{"prompt":"改代码","role":"worker"}"#.into(),
                            },
                        },
                    ]),
                    tool_call_id: None,
                },
                usage: None,
            }),
            Ok(ChatOutcome {
                message: Message::assistant("仅给出规划。"),
                usage: None,
            }),
        ]);

        let tools = ToolBox::new(dir.clone()).unwrap();
        let options = AgentOptions {
            mode: AgentMode::Plan,
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(mock, tools, options, None, Vec::new());
        let cancel = CancellationToken::new();

        let mut tool_outputs = Vec::new();
        agent
            .run_turn(
                "写个文件",
                &cancel,
                |event| {
                    if let AgentEvent::ToolResult { output, .. } = event {
                        tool_outputs.push(output.to_string());
                    }
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();
        assert!(!dir.join("nope.txt").exists());
        assert_eq!(tool_outputs.len(), 2);
        assert!(tool_outputs[0].starts_with("Error:"));
        assert!(tool_outputs[1].contains("禁止启动可写 worker 子代理"));

        agent.switch_model(
            LlmTarget {
                endpoint: "https://example.com/v1/chat/completions".into(),
                api_key: "sk-new".into(),
                model: "deepseek-v4-pro".into(),
            },
            ModelLimits {
                context_window: 200_000,
                max_output: Some(32_000),
            },
        );
        assert_eq!(agent.context_window(), 200_000);
        assert_eq!(agent.client.switched.lock().unwrap().len(), 1);

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn manual_compact_preserves_user_intent_and_persists_boundary() {
        let dir = make_temp_dir("compact");
        let sessions_dir = dir.join("sessions");
        fs::write(dir.join("a.txt"), "alpha\n").unwrap();

        let store =
            SessionStore::create(sessions_dir.clone(), "sess_compact".into(), &dir, "mock")
                .unwrap();

        let mock = MockLlm::with_both(
            vec![
                Ok(ChatOutcome {
                    message: Message {
                        role: "assistant".into(),
                        content: None,
                        reasoning_content: None,
                        tool_calls: Some(vec![ToolCall {
                            id: "call_1".into(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: "read_file".into(),
                                arguments: r#"{"path":"a.txt"}"#.into(),
                            },
                        }]),
                        tool_call_id: None,
                    },
                    usage: None,
                }),
                Ok(ChatOutcome {
                    message: Message::assistant("已经读完 a.txt。"),
                    usage: None,
                }),
            ],
            vec![Ok(ChatOutcome {
                message: Message::assistant("## 1. 用户核心目标与硬约束\n保留 Auto 模式。"),
                usage: None,
            })],
        );

        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), Some(store), Vec::new());
        let cancel = CancellationToken::new();

        agent
            .run_turn(
                "请读一下 a.txt，注意保持 Auto 模式",
                &cancel,
                |_| {},
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        let compacted = agent
            .compact(Some("保留 Auto 模式"), &cancel)
            .await
            .unwrap()
            .expect("手动 compact 应生成压缩结果");

        assert!(compacted.read_files.contains(&"a.txt".to_string()));
        assert!(
            compacted
                .summary_message
                .content
                .as_deref()
                .unwrap()
                .contains("请读一下 a.txt，注意保持 Auto 模式")
        );

        let (_, _, restored) = SessionStore::open_existing(sessions_dir, "sess_compact").unwrap();
        assert_eq!(restored.len(), 2);
        assert!(compact::is_compaction_summary(&restored[0]));

        fs::remove_dir_all(dir).unwrap();
    }
}
