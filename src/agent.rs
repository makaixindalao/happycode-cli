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
use crate::config_file::FileSandboxConfig;
use crate::inbox::{Inbox, Pending};
use crate::llm::{
    Cancelled, LlmClient, LlmTarget, Message, ModelLimits, StreamDelta, ToolCall, Usage,
    is_cancelled_error,
};
use crate::permission::{
    AgentMode, ApprovalDecision, PLAN_GLOB_PATTERN, PermissionAction, PermissionConfig,
    PermissionEngine, SessionGrant, is_plan_file_path,
};
use crate::sandbox::SandboxPolicy;
use crate::session::{CompactionRecord, SessionStore, generate_session_id};
use crate::tools::{TargetResolution, ToolBox, subagent_tool_definition};

const DEFAULT_SUBAGENT_MAX_STEPS: usize = 20;
const MAX_SUBAGENT_STEPS: usize = 30;
const MAX_SUBAGENT_OUTPUT_BYTES: usize = 12 * 1024;

/// 触发 `ask` 规则时的人工审批请求载荷
pub struct ToolApprovalRequest<'a> {
    pub name: &'a str,
    pub preview: &'a str,
    pub grant_key: &'a str,
    pub grant_pattern: &'a str,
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
    PermissionGranted {
        key: &'a str,
        pattern: &'a str,
    },
    AwaitingApproval,
    /// 用户在本轮进行中发出的内容已加入对话，模型接下来就会看到
    FollowUp {
        text: &'a str,
    },
    AssistantDone,
}

/// 创建 Agent 的可选配置项
#[derive(Debug, Clone)]
pub struct AgentOptions {
    pub model_limits: ModelLimits,
    pub mode: AgentMode,
    pub permission: PermissionConfig,
    pub sandbox: FileSandboxConfig,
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
            mode: AgentMode::Build,
            permission: PermissionConfig::default(),
            sandbox: FileSandboxConfig::default(),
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
/// 驱动流式「思考 → 调工具 / 派子代理 → 回传结果」闭环，支持 Build/Plan 双权限模式、
/// 细粒度 allow/ask/deny 权限裁决、运行时模型热切换、后台命令、并发子代理调研、
/// 随时取消、两级上下文压缩与 `.jsonl` 持久化
pub struct Agent<C: LlmClient> {
    client: Arc<C>,
    tools: ToolBox,
    session_id: String,
    session_store: Option<SessionStore>,
    messages: Vec<Message>,
    paste_refs: HashMap<usize, PathBuf>,
    /// 运行期间用户发出的内容，每次调用模型前取走可送达的部分
    inbox: Inbox,
    model_limits: ModelLimits,
    mode: AgentMode,
    last_sent_mode: Option<AgentMode>,
    active_plan_file: Option<String>,
    permissions: PermissionEngine,
    sandbox_config: FileSandboxConfig,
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
            tools.add_extra_read_dir(store.subagents_dir());
            tools.set_outputs_dir(Some(store.outputs_dir()));
        }

        let sandbox_policy = SandboxPolicy::from_config(
            &options.sandbox,
            options.mode,
            tools.root().to_path_buf(),
            None,
        );
        tools.apply_sandbox_policy(sandbox_policy);

        let system_prompt = build_system_prompt(
            tools.root(),
            options.mode,
            None,
            options.project_guide.as_ref(),
        );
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
            inbox: Inbox::default(),
            model_limits: options.model_limits,
            mode: options.mode,
            last_sent_mode: None,
            active_plan_file: None,
            permissions: PermissionEngine::new(options.permission),
            sandbox_config: options.sandbox,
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

    pub fn active_plan_file(&self) -> Option<&str> {
        self.active_plan_file.as_deref()
    }

    pub fn describe_permissions(&self) -> Vec<(String, String)> {
        self.permissions.describe_mode(self.mode)
    }

    pub fn session_grants(&self) -> Vec<&SessionGrant> {
        self.permissions.session_grants_for_mode(self.mode)
    }

    pub fn context_window(&self) -> u64 {
        self.model_limits.context_window
    }

    /// 运行时切换权限模式（Build / Plan），同步刷新 System Prompt 与 OS 沙箱策略
    pub fn set_mode(&mut self, mode: AgentMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        let policy = SandboxPolicy::from_config(
            &self.sandbox_config,
            mode,
            self.tools.root().to_path_buf(),
            None,
        );
        self.tools.apply_sandbox_policy(policy);
        self.refresh_system_prompt();
        tracing::info!(session_id = %self.session_id, mode = mode.as_str(), "已切换 Agent 权限模式");
    }

    fn isolated_tools_for_subagent(&self, role: &str) -> Result<ToolBox> {
        let mode = if role == "research" {
            AgentMode::Plan
        } else {
            AgentMode::Build
        };
        let policy = SandboxPolicy::from_config(
            &self.sandbox_config,
            mode,
            self.tools.root().to_path_buf(),
            None,
        );
        self.tools
            .with_isolation(self.tools.root().to_path_buf(), policy)
    }

    fn refresh_system_prompt(&mut self) {
        let active_plan = self.existing_active_plan_file();
        self.messages[0] = Message::system(build_system_prompt(
            self.tools.root(),
            self.mode,
            active_plan.as_deref(),
            self.project_guide.as_ref(),
        ));
    }

    fn existing_active_plan_file(&self) -> Option<String> {
        self.active_plan_file
            .as_ref()
            .filter(|rel| self.tools.root().join(rel).is_file())
            .cloned()
    }

    pub fn client(&self) -> &C {
        &self.client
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

    /// 运行时调整思考等级，下一次请求起生效
    pub fn set_reasoning_effort(&self, effort: Option<String>) {
        self.client.set_reasoning_effort(effort);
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
        self.last_sent_mode = None;
        self.active_plan_file = None;
        self.permissions.clear_session_grants();
        self.refresh_system_prompt();

        if let Some(store) = new_store {
            self.session_id = store.session_id().to_string();
            self.tools.set_extra_read_dir(Some(store.pastes_dir()));
            self.tools.add_extra_read_dir(store.subagents_dir());
            self.tools.set_outputs_dir(Some(store.outputs_dir()));
            self.session_store = Some(store);
        } else {
            self.session_id = generate_session_id();
            self.tools.set_extra_read_dir(None);
            self.tools.set_outputs_dir(None);
            self.session_store = None;
        }
    }

    /// 接入交互层的收件箱
    pub fn set_inbox(&mut self, inbox: Inbox) {
        self.inbox = inbox;
    }

    /// 手动执行 `/compact [focus]`
    pub async fn compact(
        &mut self,
        focus: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<Option<CompactionResult>> {
        self.compact_internal(true, focus, cancel).await
    }

    /// 执行一轮用户对话（带细粒度权限裁决与审批回调）
    pub async fn run_turn(
        &mut self,
        user_input: &str,
        cancel: &CancellationToken,
        mut on_event: impl FnMut(AgentEvent<'_>) + Send,
        mut on_approve: impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send,
    ) -> Result<()> {
        let turn_checkpoint = self.messages.len();
        let prev_sent_mode = self.last_sent_mode;
        self.archive_large_paste(user_input, &mut on_event);

        // 当用户在多轮对话中途切换了 build <-> plan 模式时，向模型注入一次性切换提醒（含计划路径）
        let active_plan = self.existing_active_plan_file();
        let user_content = match prev_sent_mode.filter(|&prev| prev != self.mode) {
            Some(prev) => {
                let reminder =
                    build_mode_transition_reminder(prev, self.mode, active_plan.as_deref());
                format!("{user_input}\n\n{reminder}")
            }
            None => user_input.to_string(),
        };

        self.last_sent_mode = Some(self.mode);
        self.messages.push(Message::user(user_content));

        match self
            .run_loop(turn_checkpoint, cancel, &mut on_event, &mut on_approve)
            .await
        {
            Ok(()) => Ok(()),
            Err(err) => {
                if self.messages.len() <= turn_checkpoint + 1 {
                    self.rollback_to(turn_checkpoint);
                    self.last_sent_mode = prev_sent_mode;
                }
                Err(err)
            }
        }
    }

    /// 归档即将加入对话的大段粘贴内容；须在写入对应消息之前调用
    fn archive_large_paste(
        &mut self,
        user_input: &str,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
    ) {
        if let Some(store) = &self.session_store
            && let Ok(Some(archived)) = store.maybe_archive_large_paste(user_input)
        {
            on_event(AgentEvent::PasteArchived {
                path: &archived.path,
                line_count: archived.line_count,
                char_count: archived.char_count,
            });
            self.paste_refs.insert(self.messages.len(), archived.path);
        }
    }

    /// 把用户在本轮进行中发出的内容加入对话
    fn deliver_follow_ups(&mut self, on_event: &mut (impl FnMut(AgentEvent<'_>) + Send)) {
        for Pending { text, prompt } in self.inbox.take_ready() {
            let Some(prompt) = prompt else { continue };
            on_event(AgentEvent::FollowUp { text: &text });
            self.archive_large_paste(&prompt, on_event);
            self.messages.push(Message::user(prompt));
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

            self.deliver_follow_ups(on_event);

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

            // 按当前权限模式与规则动态生成工具列表，并按需挂上 `spawn_subagent`（子代理不再递归提供）
            let mut tool_defs = self
                .tools
                .definitions_for_policy(self.mode, &self.permissions);
            if let Some(sub_def) = subagent_tool_definition(self.mode, &self.permissions) {
                tool_defs.push(sub_def);
            }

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
                persisted_up_to = self.messages.len();
                // 回复期间用户又发来内容：接着处理，不结束本轮
                if self.inbox.has_ready() {
                    continue;
                }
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

                // 仅当 research 子代理可直接放行时，对连续 2+ 个只读调研调用并发提速
                let batch_end = if self
                    .permissions
                    .evaluate(self.mode, "spawn_subagent", "research")
                    == PermissionAction::Allow
                {
                    collect_parallel_research_batch(&tool_calls, idx)
                } else {
                    idx
                };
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
        let target = match self
            .tools
            .resolve_permission_target(&call.function.name, &call.function.arguments)
        {
            TargetResolution::Target(t) => t,
            TargetResolution::ImmediateError(err) => return err,
        };

        let action = self
            .permissions
            .evaluate(self.mode, &call.function.name, &target);
        let mut denied_output: Option<String> = None;

        match action {
            PermissionAction::Allow => {}
            PermissionAction::Deny => {
                denied_output = Some(ToolBox::format_denied_message(
                    self.mode,
                    &call.function.name,
                    &target,
                ));
            }
            PermissionAction::Ask => {
                let preview = self
                    .tools
                    .preview_action(&call.function.name, &call.function.arguments)
                    .unwrap_or_else(|| format!("执行 {}（目标：{}）", call.function.name, target));
                let (grant_key, grant_pattern) = self
                    .permissions
                    .suggest_session_grant(&call.function.name, &target);
                on_event(AgentEvent::AwaitingApproval);
                match on_approve(ToolApprovalRequest {
                    name: &call.function.name,
                    preview: &preview,
                    grant_key: &grant_key,
                    grant_pattern: &grant_pattern,
                }) {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::AllowAlways => {
                        self.permissions.grant_session(
                            self.mode,
                            &call.function.name,
                            grant_pattern.clone(),
                        );
                        on_event(AgentEvent::PermissionGranted {
                            key: &grant_key,
                            pattern: &grant_pattern,
                        });
                    }
                    ApprovalDecision::Deny => {
                        denied_output = Some(
                            "Error: 用户拒绝了本次工具执行，请停止该操作或说明原因后等待用户指示。"
                                .to_string(),
                        );
                    }
                }
            }
        }

        let started = Instant::now();
        let denied = denied_output.is_some();
        let output = if let Some(msg) = denied_output {
            msg
        } else {
            let res = self
                .tools
                .execute(&call.function.name, &call.function.arguments, cancel)
                .await;
            if matches!(call.function.name.as_str(), "write_file" | "edit_file")
                && !res.starts_with("Error:")
                && is_plan_file_path(&target)
            {
                self.active_plan_file = Some(target.clone());
            }
            res
        };

        tracing::debug!(
            session_id = %self.session_id,
            tool = %call.function.name,
            mode = self.mode.as_str(),
            action = action.as_str(),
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

            let isolated_res = self.isolated_tools_for_subagent("research");
            let client = Arc::clone(&self.client);
            let session_id = self.session_id.clone();
            let permissions = self.permissions.clone();
            let prompt = parsed.prompt;
            let project_guide = self.project_guide.clone();
            let child_cancel = cancel.child_token();
            let progress_tx = progress_tx.clone();
            tasks.push(async move {
                match isolated_res {
                    Ok(child_tools) => {
                        run_subagent_task(
                            client,
                            child_tools,
                            session_id,
                            id,
                            "research".to_string(),
                            permissions,
                            prompt,
                            max_steps,
                            project_guide,
                            child_cancel,
                            progress_tx,
                        )
                        .await
                    }
                    Err(err) => SubagentOutcome {
                        id,
                        role: "research".to_string(),
                        output: format!("Error: 创建隔离 research 子代理工具箱失败: {err:#}"),
                        steps: 0,
                        elapsed_ms: 0,
                        ok: false,
                    },
                }
            });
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
        if !matches!(role.as_str(), "research" | "worker") {
            return format!("Error: 无效的子代理 role `{role}`，仅支持 research 或 worker");
        }

        let max_steps = args
            .max_steps
            .unwrap_or(DEFAULT_SUBAGENT_MAX_STEPS)
            .clamp(1, MAX_SUBAGENT_STEPS);

        match self.permissions.evaluate(self.mode, "spawn_subagent", &role) {
            PermissionAction::Allow => {}
            PermissionAction::Deny => {
                if self.mode == AgentMode::Plan && role == "worker" {
                    return "Error: 权限拒绝（plan 模式）— 禁止启动可写 worker 子代理（请使用 role=\"research\" 进行只读调研，或待用户切换至 build 模式后再执行）。"
                        .to_string();
                }
                return ToolBox::format_denied_message(self.mode, "spawn_subagent", &role);
            }
            PermissionAction::Ask => {
                let role_label = if role == "worker" {
                    "读写子代理（worker"
                } else {
                    "只读调研子代理（research"
                };
                let preview = format!("启动{role_label}，最多 {max_steps} 步）：\n{prompt}");
                let (grant_key, grant_pattern) = self
                    .permissions
                    .suggest_session_grant("spawn_subagent", &role);
                on_event(AgentEvent::AwaitingApproval);
                match on_approve(ToolApprovalRequest {
                    name: "spawn_subagent",
                    preview: &preview,
                    grant_key: &grant_key,
                    grant_pattern: &grant_pattern,
                }) {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::AllowAlways => {
                        self.permissions.grant_session(
                            self.mode,
                            "spawn_subagent",
                            grant_pattern.clone(),
                        );
                        on_event(AgentEvent::PermissionGranted {
                            key: &grant_key,
                            pattern: &grant_pattern,
                        });
                    }
                    ApprovalDecision::Deny => {
                        return format!("Error: 用户拒绝启动 {role} 子代理。");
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

        let child_tools = match self.isolated_tools_for_subagent(&role) {
            Ok(t) => t,
            Err(err) => {
                let msg = format!("Error: 创建隔离 {role} 子代理工具箱失败: {err:#}");
                on_event(AgentEvent::SubagentDone {
                    id,
                    role: &role,
                    steps: 0,
                    elapsed_ms: 0,
                    ok: false,
                });
                return msg;
            }
        };

        let (progress_tx, mut progress_rx) = mpsc::unbounded_channel::<(usize, String, String)>();
        let child_cancel = cancel.child_token();
        let mut task_fut = pin!(run_subagent_task(
            Arc::clone(&self.client),
            child_tools,
            self.session_id.clone(),
            id,
            role.clone(),
            self.permissions.clone(),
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

/// 独立运行的子代理状态机（无递归 `spawn_subagent` 工具、独立上下文窗口、支持级联取消与权限隔离）
#[allow(clippy::too_many_arguments)]
async fn run_subagent_task<C: LlmClient>(
    client: Arc<C>,
    tools: ToolBox,
    parent_session_id: String,
    id: usize,
    role: String,
    permissions: PermissionEngine,
    prompt: String,
    max_steps: usize,
    project_guide: Option<(PathBuf, String)>,
    cancel: CancellationToken,
    progress_tx: mpsc::UnboundedSender<(usize, String, String)>,
) -> SubagentOutcome {
    let started = Instant::now();
    let child_session_id = format!("{parent_session_id}-sub-{id}");
    let is_research = role == "research";
    let child_tool_defs = if is_research {
        tools.read_only_definitions(&permissions)
    } else {
        tools.definitions_for_policy(AgentMode::Build, &permissions)
    };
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

            let output = if is_research && !ToolBox::is_read_only_tool(&call.function.name) {
                format!(
                    "Error: 只读调研子代理（research）禁止调用非只读工具 `{}`。",
                    call.function.name
                )
            } else {
                let policy_mode = if is_research {
                    AgentMode::Plan
                } else {
                    AgentMode::Build
                };
                tools
                    .execute_with_policy(
                        &call.function.name,
                        &call.function.arguments,
                        policy_mode,
                        &permissions,
                        &cancel,
                    )
                    .await
            };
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

fn build_mode_transition_reminder(
    from: AgentMode,
    to: AgentMode,
    active_plan_file: Option<&str>,
) -> String {
    match (from, to) {
        (AgentMode::Plan, AgentMode::Build) => {
            if let Some(plan_path) = active_plan_file {
                format!(
                    "<system-reminder>\n模式已从 plan 切换为 build。现在你已退出规划只读限制，可以修改项目代码并执行命令。此前在规划阶段生成/更新的计划文档位于 `{plan_path}`，请读取并依据该计划推进实现，完成后运行构建与测试验证。\n</system-reminder>"
                )
            } else {
                "<system-reminder>\n模式已从 plan 切换为 build。现在你已退出规划只读限制，可以修改项目代码并执行命令，请根据已确认的方案推进实现，完成后运行构建与测试验证。\n</system-reminder>"
                    .to_string()
            }
        }
        (AgentMode::Build, AgentMode::Plan) => format!(
            "<system-reminder>\n模式已从 build 切换为 plan（规划模式）。从现在起严禁修改任何项目源码或配置文件；你仅可进行只读调研、将方案写入 `{PLAN_GLOB_PATTERN}`，以及在必要时发起需用户审批的只读诊断命令。\n</system-reminder>"
        ),
        _ => String::new(),
    }
}

fn build_system_prompt(
    work_dir: &Path,
    mode: AgentMode,
    active_plan_file: Option<&str>,
    project_guide: Option<&(PathBuf, String)>,
) -> String {
    let shell = if cfg!(windows) {
        "PowerShell"
    } else {
        "/bin/bash"
    };

    let mode_rules = match mode {
        AgentMode::Build => {
            "当前权限模式：Build（构建执行模式）。\n\
             工作原则：\n\
             1. 定位文件或搜索符号时优先使用内置的 find_files / grep（自动忽略 .gitignore），阅读代码用 read_file，查看单层目录用 list_dir，不要凭空猜测。\n\
             2. 局部修改已有文件时优先用 edit_file（提供足够上下文确保唯一匹配）；新建文件或整体重写时用 write_file。\n\
             3. 常规命令用 bash；需要后台常驻（如启动 dev server）或长时间并行构建时用 bash_bg，再用 bg_status 查看日志、bg_kill 停止。\n\
             4. 遇到需要大范围多目录调研或独立隔离上下文的子任务，可调用 spawn_subagent（同轮发起多个 role=\"research\" 会自动并行执行）。\n\
             5. 修改代码后主动运行构建/测试验证；若某项操作触发权限审批且被用户拒绝，请尊重决定并询问替代方案。"
        }
        AgentMode::Plan => {
            "当前权限模式：Plan（规划模式）。\n\
             工作原则：\n\
             1. 严禁修改任何项目源代码或配置文件；只读工具（list_dir / read_file / find_files / grep / bg_status）与只读调研子代理 spawn_subagent(role=\"research\") 可直接使用。\n\
             2. 先充分阅读相关源码与上下文，分析架构边界、改动清单与风险点；对于较复杂的实现方案，可使用 write_file / edit_file 将结构化计划写入 `.happycode/plans/<简短名称>.md`（仅允许 `.happycode/plans/*.md`）。\n\
             3. `bash` 仅用于必要的只读检查或诊断命令，执行前将触发用户审批（除非规则已白名单放行）；严禁执行会修改代码或产生副作用的命令。\n\
             4. 完成方案后提醒用户：确认无误可按 Tab 或输入 `/mode build` 切换至 Build 模式开始实施。"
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

    if let Some(plan_path) = active_plan_file {
        prompt.push_str(&format!("\n\n当前会话活跃计划文档：{plan_path}"));
    }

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

    fn list_dir_reply(id: &str) -> Result<ChatOutcome> {
        let mut message = Message::assistant("");
        message.content = None;
        message.tool_calls = Some(vec![ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "list_dir".into(),
                arguments: r#"{"path":"."}"#.into(),
            },
        }]);
        Ok(ChatOutcome {
            message,
            usage: None,
        })
    }

    fn text_reply(text: &str) -> Result<ChatOutcome> {
        Ok(ChatOutcome {
            message: Message::assistant(text),
            usage: None,
        })
    }

    #[tokio::test]
    async fn follow_ups_reach_the_model_at_its_next_call_within_the_turn() {
        let dir = make_temp_dir("followup");
        let mock = MockLlm::with_stream(vec![
            list_dir_reply("call_1"),
            text_reply("第一次回复"),
            text_reply("第二次回复"),
        ]);
        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), None, Vec::new());
        let inbox = Inbox::default();
        agent.set_inbox(inbox.clone());

        let mut log = Vec::new();
        agent
            .run_turn(
                "开始",
                &CancellationToken::new(),
                |event| match event {
                    // 工具执行期间发出一条；最终回复期间再发出一条，并排队一条
                    AgentEvent::ToolCall { .. } => {
                        inbox.push("/review a".into(), Some("请审查 a".into()));
                    }
                    AgentEvent::TextDelta("第一次回复") => {
                        inbox.push("再补充".into(), Some("再补充".into()));
                        inbox.push("/clear".into(), None);
                    }
                    AgentEvent::FollowUp { text } => log.push(text.to_string()),
                    AgentEvent::AssistantDone => log.push("done".into()),
                    _ => {}
                },
                |_| ApprovalDecision::Deny,
            )
            .await
            .unwrap();

        assert_eq!(log, ["/review a", "再补充", "done"]);
        let sent: Vec<_> = agent.messages[1..]
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_deref().unwrap_or("")))
            .filter(|(role, _)| *role != "tool")
            .collect();
        assert_eq!(
            sent,
            [
                ("user", "开始"),
                ("assistant", ""),
                ("user", "请审查 a"),
                ("assistant", "第一次回复"),
                ("user", "再补充"),
                ("assistant", "第二次回复"),
            ]
        );
        // 排队的内容留给主循环处理
        assert_eq!(inbox.drain(), ["/clear"]);
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn cancelling_after_a_follow_up_keeps_history_consistent() {
        let dir = make_temp_dir("followup_cancel");
        let mock = MockLlm::with_stream(vec![list_dir_reply("call_1")]);
        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), None, Vec::new());
        let inbox = Inbox::default();
        agent.set_inbox(inbox.clone());
        let cancel = CancellationToken::new();

        let result = agent
            .run_turn(
                "开始",
                &cancel,
                |event| match event {
                    AgentEvent::ToolCall { .. } => inbox.push("补充".into(), Some("补充".into())),
                    AgentEvent::FollowUp { .. } => cancel.cancel(),
                    _ => {}
                },
                |_| ApprovalDecision::Deny,
            )
            .await;

        assert!(is_cancelled_error(&result.unwrap_err()));
        let roles: Vec<_> = agent.messages[1..].iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "user", "assistant"]);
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
    async fn permission_ask_rule_supports_deny_and_session_always_grant() {
        let dir = make_temp_dir("perm_ask");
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
                        id: "call_always".into(),
                        kind: "function".into(),
                        function: FunctionCall {
                            name: "write_file".into(),
                            arguments: r#"{"path":"allowed1.txt","content":"yes1"}"#.into(),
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
                        id: "call_cached".into(),
                        kind: "function".into(),
                        function: FunctionCall {
                            name: "write_file".into(),
                            arguments: r#"{"path":"allowed2.txt","content":"yes2"}"#.into(),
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

        let permission: PermissionConfig = toml::from_str("edit = \"ask\"\n").unwrap();
        let tools = ToolBox::new(dir.clone()).unwrap();
        let options = AgentOptions {
            mode: AgentMode::Build,
            permission,
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(mock, tools, options, None, Vec::new());
        let cancel = CancellationToken::new();

        let mut approval_count = 0usize;
        let mut granted_events = Vec::new();
        agent
            .run_turn(
                "测试审批与会话放行",
                &cancel,
                |event| {
                    if let AgentEvent::PermissionGranted { key, pattern } = event {
                        granted_events.push(format!("{key}({pattern})"));
                    }
                },
                |req| {
                    approval_count += 1;
                    assert_eq!(req.name, "write_file");
                    assert_eq!(req.grant_key, "edit");
                    assert_eq!(req.grant_pattern, "*");
                    if approval_count == 1 {
                        ApprovalDecision::Deny
                    } else {
                        ApprovalDecision::AllowAlways
                    }
                },
            )
            .await
            .unwrap();

        // 第 3 次 write_file 命中会话同类放行，不再弹窗
        assert_eq!(approval_count, 2);
        assert_eq!(granted_events, vec!["edit(*)"]);
        assert!(!dir.join("blocked.txt").exists());
        assert_eq!(fs::read_to_string(dir.join("allowed1.txt")).unwrap(), "yes1");
        assert_eq!(fs::read_to_string(dir.join("allowed2.txt")).unwrap(), "yes2");
        assert_eq!(agent.mode(), AgentMode::Build);

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn plan_mode_allows_plan_file_asks_bash_blocks_source_and_injects_build_handoff() {
        let dir = make_temp_dir("plan_handoff");
        let mock = MockLlm::with_stream(vec![
            Ok(ChatOutcome {
                message: Message {
                    role: "assistant".into(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![
                        ToolCall {
                            id: "call_src".into(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: "write_file".into(),
                                arguments: r#"{"path":"nope.txt","content":"x"}"#.into(),
                            },
                        },
                        ToolCall {
                            id: "call_plan_doc".into(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: "write_file".into(),
                                arguments: r##"{"path":".happycode/plans/auth.md","content":"# Auth Plan\n"}"##
                                    .into(),
                            },
                        },
                        ToolCall {
                            id: "call_bash".into(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: "bash".into(),
                                arguments: r#"{"command":"echo plan_check"}"#.into(),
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
                message: Message::assistant("规划已写入 .happycode/plans/auth.md。"),
                usage: None,
            }),
            Ok(ChatOutcome {
                message: Message::assistant("已按计划开始实施。"),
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
        let mut bash_approvals = 0usize;
        agent
            .run_turn(
                "制定 auth 方案",
                &cancel,
                |event| {
                    if let AgentEvent::ToolResult { output, .. } = event {
                        tool_outputs.push(output.to_string());
                    }
                },
                |req| {
                    assert_eq!(req.name, "bash");
                    assert_eq!(req.grant_key, "bash");
                    assert_eq!(req.grant_pattern, "echo *");
                    bash_approvals += 1;
                    ApprovalDecision::AllowOnce
                },
            )
            .await
            .unwrap();

        assert!(!dir.join("nope.txt").exists());
        assert!(dir.join(".happycode/plans/auth.md").is_file());
        assert_eq!(agent.active_plan_file(), Some(".happycode/plans/auth.md"));
        assert_eq!(bash_approvals, 1);
        assert_eq!(tool_outputs.len(), 4);
        assert!(tool_outputs[0].contains("权限拒绝（plan 模式）"));
        assert!(tool_outputs[1].contains("已新建 .happycode/plans/auth.md"));
        assert!(tool_outputs[2].contains("plan_check"));
        assert!(tool_outputs[3].contains("禁止启动可写 worker 子代理"));

        // 从 plan 切换至 build 后，下一轮应注入含计划文件路径的切换提醒
        agent.set_mode(AgentMode::Build);
        agent
            .run_turn("开始实现", &cancel, |_| {}, |_| ApprovalDecision::Deny)
            .await
            .unwrap();
        let handoff_user_msg = agent
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.as_deref())
            .unwrap();
        assert!(handoff_user_msg.starts_with("开始实现"));
        assert!(handoff_user_msg.contains("<system-reminder>"));
        assert!(handoff_user_msg.contains("模式已从 plan 切换为 build"));
        assert!(handoff_user_msg.contains(".happycode/plans/auth.md"));

        agent.switch_model(
            LlmTarget {
                endpoint: "https://example.com/v1/chat/completions".into(),
                api_key: "sk-new".into(),
                model: "deepseek-v4-pro".into(),
                reasoning_effort: None,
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
                message: Message::assistant("## 1. 用户核心目标与硬约束\n保留 Build 模式。"),
                usage: None,
            })],
        );

        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), Some(store), Vec::new());
        let cancel = CancellationToken::new();

        agent
            .run_turn(
                "请读一下 a.txt，注意保持 Build 模式",
                &cancel,
                |_| {},
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        let compacted = agent
            .compact(Some("保留 Build 模式"), &cancel)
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
                .contains("请读一下 a.txt，注意保持 Build 模式")
        );

        let (_, _, restored) = SessionStore::open_existing(sessions_dir, "sess_compact").unwrap();
        assert_eq!(restored.len(), 2);
        assert!(compact::is_compaction_summary(&restored[0]));

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn subagents_cannot_escape_read_only_or_deny_permissions() {
        let dir = make_temp_dir("subagent_perms");

        struct SubEscapeMock;
        impl LlmClient for SubEscapeMock {
            async fn chat_stream(
                &self,
                session_id: &str,
                messages: &[Message],
                tools: &[ToolDefinition],
                _cancel: &CancellationToken,
                _on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
            ) -> Result<ChatOutcome> {
                if session_id.ends_with("-sub-1") {
                    // research 子代理不应暴露 write_file / bash
                    assert!(tools.iter().all(|t| ToolBox::is_read_only_tool(&t.function.name)));
                    if messages.len() == 2 {
                        return Ok(ChatOutcome {
                            message: Message {
                                role: "assistant".into(),
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(vec![ToolCall {
                                    id: "sub_write".into(),
                                    kind: "function".into(),
                                    function: FunctionCall {
                                        name: "write_file".into(),
                                        arguments: r#"{"path":".happycode/plans/sneak.md","content":"x"}"#
                                            .into(),
                                    },
                                }]),
                                tool_call_id: None,
                            },
                            usage: None,
                        });
                    }
                    let tool_reply = messages.last().and_then(|m| m.content.as_deref()).unwrap_or("");
                    return Ok(ChatOutcome {
                        message: Message::assistant(format!("research_saw: {tool_reply}")),
                        usage: None,
                    });
                }

                if session_id.ends_with("-sub-2") {
                    if messages.len() == 2 {
                        return Ok(ChatOutcome {
                            message: Message {
                                role: "assistant".into(),
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(vec![ToolCall {
                                    id: "worker_rm".into(),
                                    kind: "function".into(),
                                    function: FunctionCall {
                                        name: "bash".into(),
                                        arguments: r#"{"command":"rm -rf something"}"#.into(),
                                    },
                                }]),
                                tool_call_id: None,
                            },
                            usage: None,
                        });
                    }
                    let tool_reply = messages.last().and_then(|m| m.content.as_deref()).unwrap_or("");
                    return Ok(ChatOutcome {
                        message: Message::assistant(format!("worker_saw: {tool_reply}")),
                        usage: None,
                    });
                }

                // 主代理依次派发 research 与 worker 子代理
                if messages.len() == 2 {
                    Ok(ChatOutcome {
                        message: Message {
                            role: "assistant".into(),
                            content: None,
                            reasoning_content: None,
                            tool_calls: Some(vec![
                                ToolCall {
                                    id: "call_r".into(),
                                    kind: "function".into(),
                                    function: FunctionCall {
                                        name: "spawn_subagent".into(),
                                        arguments: r#"{"prompt":"尝试越权写计划","role":"research"}"#
                                            .into(),
                                    },
                                },
                                ToolCall {
                                    id: "call_w".into(),
                                    kind: "function".into(),
                                    function: FunctionCall {
                                        name: "spawn_subagent".into(),
                                        arguments: r#"{"prompt":"尝试绕过 rm deny","role":"worker"}"#
                                            .into(),
                                    },
                                },
                            ]),
                            tool_call_id: None,
                        },
                        usage: None,
                    })
                } else {
                    Ok(ChatOutcome {
                        message: Message::assistant("完成权限隔离验证。"),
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

        let permission: PermissionConfig = toml::from_str(
            r#"
            [bash]
            "rm *" = "deny"
            "#,
        )
        .unwrap();
        let tools = ToolBox::new(dir.clone()).unwrap();
        let options = AgentOptions {
            mode: AgentMode::Build,
            permission,
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(SubEscapeMock, tools, options, None, Vec::new());
        let cancel = CancellationToken::new();

        let mut results = Vec::new();
        agent
            .run_turn(
                "验证子代理权限",
                &cancel,
                |event| {
                    if let AgentEvent::ToolResult { output, .. } = event {
                        results.push(output.to_string());
                    }
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        assert!(!dir.join(".happycode/plans/sneak.md").exists());
        assert_eq!(results.len(), 2);
        assert!(results[0].contains("只读调研子代理（research）禁止调用非只读工具"), "{results:?}");
        assert!(results[1].contains("权限规则拒绝"), "{results:?}");

        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn agent_applies_sandbox_config_and_tightens_on_plan_mode_switch() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::path::PathBuf::from("/var/tmp").join(format!("hac_agent_sb_{nanos}"));
        fs::create_dir_all(&dir).unwrap();

        struct NoopMock;
        impl LlmClient for NoopMock {
            fn switch_target(&self, _target: LlmTarget) {}
            fn set_reasoning_effort(&self, _effort: Option<String>) {}
            async fn chat_stream(
                &self,
                _session_id: &str,
                _messages: &[Message],
                _tools: &[ToolDefinition],
                _cancel: &CancellationToken,
                _on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
            ) -> Result<ChatOutcome> {
                unreachable!("本测试仅直接验证 Agent 沙箱策略切换")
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

        let cancel = CancellationToken::new();

        // 1) 显式 ReadOnly 配置在 Build 模式下仍拦截工作区内写入
        let ro_tools = ToolBox::new(dir.clone()).unwrap();
        let ro_opts = AgentOptions {
            mode: AgentMode::Build,
            sandbox: FileSandboxConfig {
                mode: Some(crate::config_file::SandboxMode::ReadOnly),
                ..FileSandboxConfig::default()
            },
            ..AgentOptions::default()
        };
        let ro_agent = Agent::new(NoopMock, ro_tools, ro_opts, None, Vec::new());
        let ro_write = ro_agent
            .tools
            .execute("bash", r#"{"command":"echo x > ro.txt"}"#, &cancel)
            .await;
        assert!(!ro_write.contains("exit_code: 0"), "{ro_write}");
        assert!(ro_write.contains("Operation not permitted"), "{ro_write}");
        assert!(!dir.join("ro.txt").exists());

        // 2) 默认配置下 Build -> Plan 自动收紧为 ReadOnly，切回 Build 后恢复 WorkspaceWrite
        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(NoopMock, tools, AgentOptions::default(), None, Vec::new());
        let build_ok = agent
            .tools
            .execute("bash", r#"{"command":"echo b > build.txt"}"#, &cancel)
            .await;
        assert!(build_ok.contains("exit_code: 0"), "{build_ok}");

        agent.set_mode(AgentMode::Plan);
        let plan_blocked = agent
            .tools
            .execute("bash", r#"{"command":"echo p > plan.txt"}"#, &cancel)
            .await;
        assert!(!plan_blocked.contains("exit_code: 0"), "{plan_blocked}");
        assert!(
            plan_blocked.contains("Operation not permitted"),
            "{plan_blocked}"
        );
        assert!(!dir.join("plan.txt").exists());

        agent.set_mode(AgentMode::Build);
        let build_again = agent
            .tools
            .execute("bash", r#"{"command":"echo b2 > build2.txt"}"#, &cancel)
            .await;
        assert!(build_again.contains("exit_code: 0"), "{build_again}");

        // 3) 显式 Off 模式关闭沙箱
        let off_tools = ToolBox::new(dir.clone()).unwrap();
        let off_opts = AgentOptions {
            mode: AgentMode::Plan,
            sandbox: FileSandboxConfig {
                mode: Some(crate::config_file::SandboxMode::Off),
                ..FileSandboxConfig::default()
            },
            ..AgentOptions::default()
        };
        let off_agent = Agent::new(NoopMock, off_tools, off_opts, None, Vec::new());
        assert_eq!(
            off_agent.tools.sandbox_status(),
            crate::sandbox::SandboxStatus::Disabled
        );

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn subagent_reread_does_not_overwrite_parent_file_read_tracker() {
        let dir = make_temp_dir("sub_tracker_iso");
        let file = dir.join("shared.txt");
        fs::write(&file, "v1 = 1\n").unwrap();

        struct RereadSubMock;
        impl LlmClient for RereadSubMock {
            fn switch_target(&self, _target: LlmTarget) {}
            fn set_reasoning_effort(&self, _effort: Option<String>) {}
            async fn chat_stream(
                &self,
                session_id: &str,
                messages: &[Message],
                _tools: &[ToolDefinition],
                _cancel: &CancellationToken,
                _on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
            ) -> Result<ChatOutcome> {
                let tool_replies = messages.iter().filter(|m| m.role == "tool").count();
                let make_call = |id: &str, name: &str, args: &str| ChatOutcome {
                    message: Message {
                        role: "assistant".into(),
                        content: None,
                        reasoning_content: None,
                        tool_calls: Some(vec![ToolCall {
                            id: id.into(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: name.into(),
                                arguments: args.into(),
                            },
                        }]),
                        tool_call_id: None,
                    },
                    usage: None,
                };
                if session_id.contains("-sub-") {
                    if tool_replies == 0 {
                        return Ok(make_call("sub_r", "read_file", r#"{"path":"shared.txt"}"#));
                    }
                    return Ok(ChatOutcome {
                        message: Message::assistant("已读最新内容"),
                        usage: None,
                    });
                }
                if tool_replies == 0 {
                    return Ok(make_call(
                        "main_sub",
                        "spawn_subagent",
                        r#"{"prompt":"read shared.txt","role":"research"}"#,
                    ));
                }
                Ok(ChatOutcome {
                    message: Message::assistant("done"),
                    usage: None,
                })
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
        let mut agent = Agent::new(RereadSubMock, tools, AgentOptions::default(), None, Vec::new());
        let cancel = CancellationToken::new();

        // 父代理先读 v1，再由外部改为 v2
        let read1 = agent
            .tools
            .execute("read_file", r#"{"path":"shared.txt"}"#, &cancel)
            .await;
        assert!(read1.contains("v1 = 1"), "{read1}");
        fs::write(&file, "v2 = 2\n").unwrap();

        // research 子代理读取 v2（隔离 tracker，不得刷新父代理基线）
        agent
            .run_turn("让子代理重读", &cancel, |_| {}, |_| ApprovalDecision::AllowOnce)
            .await
            .unwrap();

        // 父代理未重新 read_file 前，edit_file 仍必须被拦截
        let blocked = agent
            .tools
            .execute(
                "edit_file",
                r#"{"path":"shared.txt","old_string":"v2 = 2","new_string":"v3 = 3"}"#,
                &cancel,
            )
            .await;
        assert!(blocked.starts_with("Error:"), "{blocked}");
        assert!(blocked.contains("read_file"), "{blocked}");
        assert_eq!(fs::read_to_string(&file).unwrap(), "v2 = 2\n");

        fs::remove_dir_all(dir).unwrap();
    }
}
