use anyhow::{Result, bail};
use futures_util::future::join_all;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::agents::{AgentIsolation, AgentRoleRegistry};
use crate::checkpoint::{
    CheckpointStore, CheckpointSummary, CheckpointTrigger, RewindReport, RewindScope,
};
use crate::compact::{self, CompactionResult};
use crate::config::{Config, Connection};
use crate::config_file::{FileHooksConfig, FileMcpConfig, FileSandboxConfig};
use crate::history::ConversationHistory;
use crate::hooks::{HookEvent, HookInput, HookOutcome, HookRunner};
use crate::inbox::{Inbox, Pending};
use crate::llm::{
    Cancelled, LlmClient, LlmTarget, Message, ModelLimits, RetryNotice, SessionUsageStats,
    StreamDelta, ToolCall, ToolDefinition, Usage, is_cancelled_error, is_context_length_exceeded,
};
use crate::mcp::McpManager;
use crate::permission::{
    AgentMode, ApprovalDecision, PLAN_GLOB_PATTERN, PermissionAction, PermissionConfig,
    PermissionEngine, SessionGrant, is_plan_file_path,
};
use crate::sandbox::SandboxPolicy;
use crate::session::{CompactionRecord, SessionStore, generate_session_id};
use crate::skills::SkillRegistry;
use crate::subagent::{
    self, SubagentEnv, SubagentProgress, SubagentReport, SubagentSpec, WaveExecutionReport,
};
use crate::tools::{TargetResolution, ToolBox};
use crate::worktree::{MergeOutcome, WorktreeManager};

/// `Stop` 钩子单轮最多触发续跑次数，防止死循环
const MAX_STOP_HOOK_CONTINUATIONS: usize = 2;
/// 钩子反馈事件预览文本最大字节数（UTF-8 安全截断）
const MAX_HOOK_PREVIEW_BYTES: usize = 120;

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
    LlmRetry(RetryNotice<'a>),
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
    CheckpointCreated {
        id: &'a str,
        label: &'a str,
    },
    HookBlocked {
        event: HookEvent,
        reason: &'a str,
    },
    HookFeedback {
        event: HookEvent,
        preview: &'a str,
    },
    ParallelProgress {
        label: &'a str,
    },
    #[allow(dead_code)]
    WorkflowStage {
        stage: &'a str,
        detail: &'a str,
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
pub struct AgentOptions {
    pub model_limits: ModelLimits,
    pub mode: AgentMode,
    pub permission: PermissionConfig,
    pub sandbox: FileSandboxConfig,
    pub project_guide: Option<(PathBuf, String)>,
    pub session_id: Option<String>,
    pub config: Arc<Config>,
    pub active_connection: Connection,
    pub skills: SkillRegistry,
    pub mcp: McpManager,
    pub hooks: HookRunner,
    pub roles: AgentRoleRegistry,
    pub checkpoints: Option<CheckpointStore>,
    pub worktrees: Option<WorktreeManager>,
    pub subagents_dir: Option<PathBuf>,
    pub max_turns: Option<usize>,
    pub allowed_tools: Option<HashSet<String>>,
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
            config: Arc::new(Config::default()),
            active_connection: Connection {
                base_url: String::new(),
                api_key: String::new(),
                model: String::new(),
                reasoning_effort: None,
            },
            skills: SkillRegistry::default(),
            mcp: McpManager::new(FileMcpConfig::default(), PathBuf::from(".")),
            hooks: HookRunner::new(&FileHooksConfig::default(), PathBuf::from(".")),
            roles: AgentRoleRegistry::builtin(),
            checkpoints: None,
            worktrees: None,
            subagents_dir: None,
            max_turns: None,
            allowed_tools: None,
        }
    }
}

#[derive(Deserialize)]
struct SpawnSubagentArgs {
    #[serde(default)]
    task_id: Option<String>,
    prompt: String,
    #[serde(default = "default_subagent_role")]
    role: String,
    #[serde(default)]
    max_steps: Option<usize>,
    #[serde(default)]
    isolation: AgentIsolation,
    #[serde(default)]
    owned_paths: Vec<String>,
}

#[derive(Deserialize)]
struct DispatchTasksArgs {
    tasks: Vec<SubagentSpec>,
}

fn default_subagent_role() -> String {
    "research".to_string()
}

struct SubagentCallPlan {
    call_idx: usize,
    spec: Option<SubagentSpec>,
    ui_id: Option<usize>,
    pre_feedback: Option<String>,
    immediate_output: Option<String>,
}

struct ParallelReadSlot {
    target: String,
    pre_feedback: Option<String>,
    blocked_output: Option<String>,
}

/// 【大脑编排层】核心 Agent 总控状态机：
/// 驱动流式「思考 → 并发只读工具 / 隔离多子代理波次 / 按需 Skills 与 MCP → 钩子校验 → 回传结果」闭环，
/// 支持重试事件上抛与 Token 统计、上下文超限一次自愈压缩、每轮写前自动 Checkpoint、
/// `/rewind` / `/fork`、`max_turns` 与 `allowed_tools` 约束。
pub struct Agent<C: LlmClient> {
    client: Arc<C>,
    tools: ToolBox,
    session_id: String,
    history: ConversationHistory,
    /// 运行期间用户发出的内容，每次调用模型前取走可送达的部分
    inbox: Inbox,
    model_limits: ModelLimits,
    mode: AgentMode,
    last_sent_mode: Option<AgentMode>,
    active_plan_file: Option<String>,
    permissions: PermissionEngine,
    sandbox_config: FileSandboxConfig,
    project_guide: Option<(PathBuf, String)>,
    config: Arc<Config>,
    active_connection: Connection,
    skills: Arc<SkillRegistry>,
    mcp: Arc<McpManager>,
    hooks: Arc<HookRunner>,
    roles: Arc<AgentRoleRegistry>,
    checkpoints: Option<Arc<Mutex<CheckpointStore>>>,
    worktrees: Option<Arc<WorktreeManager>>,
    subagents_dir: PathBuf,
    max_turns: Option<usize>,
    allowed_tools: Option<HashSet<String>>,
    last_usage: Option<Usage>,
    session_usage: SessionUsageStats,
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

        let subagents_dir = options
            .subagents_dir
            .or_else(|| session_store.as_ref().map(|s| s.subagents_dir()))
            .unwrap_or_else(|| default_subagents_dir_for(&session_id));

        if let Some(store) = &session_store {
            tools.set_extra_read_dir(Some(store.pastes_dir()));
            tools.set_outputs_dir(Some(store.outputs_dir()));
        }
        tools.add_extra_read_dir(subagents_dir.clone());

        let sandbox_policy = SandboxPolicy::from_config(
            &options.sandbox,
            options.mode,
            tools.root().to_path_buf(),
            None,
        );
        tools.apply_sandbox_policy(sandbox_policy);

        let skills = Arc::new(options.skills);
        let mcp = Arc::new(options.mcp);
        let hooks = Arc::new(options.hooks);
        let roles = Arc::new(options.roles);

        let system_prompt = build_system_prompt(
            tools.root(),
            options.mode,
            None,
            options.project_guide.as_ref(),
            &skills,
            &roles,
        );
        let history = ConversationHistory::new(system_prompt, session_store, restored_messages);

        Self {
            client: Arc::new(client),
            tools,
            session_id,
            history,
            inbox: Inbox::default(),
            model_limits: options.model_limits,
            mode: options.mode,
            last_sent_mode: None,
            active_plan_file: None,
            permissions: PermissionEngine::new(options.permission),
            sandbox_config: options.sandbox,
            project_guide: options.project_guide,
            config: options.config,
            active_connection: options.active_connection,
            skills,
            mcp,
            hooks,
            roles,
            #[cfg_attr(test, allow(clippy::arc_with_non_send_sync))]
            checkpoints: options.checkpoints.map(|c| Arc::new(Mutex::new(c))),
            worktrees: options.worktrees.map(Arc::new),
            subagents_dir,
            max_turns: options.max_turns,
            allowed_tools: options.allowed_tools,
            last_usage: None,
            session_usage: SessionUsageStats::default(),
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

    #[allow(dead_code)]
    pub fn session_usage(&self) -> &SessionUsageStats {
        &self.session_usage
    }

    #[allow(dead_code)]
    pub fn settled_len(&self) -> usize {
        self.history.settled_len()
    }

    #[allow(dead_code)]
    pub fn subagents_dir(&self) -> &Path {
        &self.subagents_dir
    }

    #[allow(dead_code)]
    pub fn skills(&self) -> &SkillRegistry {
        &self.skills
    }

    #[allow(dead_code)]
    pub fn mcp(&self) -> &McpManager {
        &self.mcp
    }

    #[allow(dead_code)]
    pub fn roles(&self) -> &AgentRoleRegistry {
        &self.roles
    }

    #[allow(dead_code)]
    pub fn hooks(&self) -> &HookRunner {
        &self.hooks
    }

    /// 构造供 `WorkflowOrchestrator` 复用的多子代理运行时环境快照
    #[allow(dead_code)]
    pub fn subagent_env(&self) -> SubagentEnv<C> {
        SubagentEnv {
            client: Arc::clone(&self.client),
            tools: self.tools.clone(),
            roles: Arc::clone(&self.roles),
            config: Arc::clone(&self.config),
            active_connection: self.active_connection.clone(),
            permissions: self.permissions.clone(),
            mode: self.mode,
            session_id: self.session_id.clone(),
            subagents_dir: self.subagents_dir.clone(),
            project_guide: self.project_guide.clone(),
            skills: Arc::clone(&self.skills),
            mcp: Arc::clone(&self.mcp),
            hooks: Arc::clone(&self.hooks),
            checkpoints: self.checkpoints.clone(),
            worktrees: self.worktrees.clone(),
        }
    }

    /// 列出当前会话已记录的所有自动/手动 Checkpoint 摘要
    #[allow(dead_code)]
    pub fn list_checkpoints(&self) -> Vec<CheckpointSummary> {
        self.checkpoints
            .as_ref()
            .and_then(|cp| cp.try_lock().ok())
            .map(|store| store.list())
            .unwrap_or_default()
    }

    /// 回滚对话、工作区文件或两者同步回滚，并确保对话回滚记录 append-only `Rewind` 条目
    #[allow(dead_code)]
    pub async fn rewind(&mut self, checkpoint_id: &str, scope: RewindScope) -> Result<RewindReport> {
        let Some(cp_arc) = self.checkpoints.as_ref().map(Arc::clone) else {
            bail!("当前会话未启用 Checkpoint 存储，无法执行 rewind");
        };

        let (message_index, report) = {
            let mut cp = cp_arc.lock().await;
            let Some(record) = cp.get(checkpoint_id) else {
                bail!("未找到指定快照: {checkpoint_id}");
            };
            let message_index = record.message_index;
            let report = match scope {
                RewindScope::ChatOnly => RewindReport {
                    checkpoint_id: checkpoint_id.to_string(),
                    safety_checkpoint_id: None,
                    restored_files: Vec::new(),
                    deleted_files: Vec::new(),
                    unchanged_count: 0,
                },
                RewindScope::FilesOnly | RewindScope::Both => cp.rewind_files(checkpoint_id)?,
            };
            (message_index, report)
        };

        if matches!(scope, RewindScope::ChatOnly | RewindScope::Both) {
            self.history
                .rewind_to(message_index, Some(checkpoint_id.to_string()))?;
            self.last_usage = None;
            if self.history.settled_len() == 0 {
                self.last_sent_mode = None;
            }
        }

        Ok(report)
    }

    /// 按可选 Checkpoint 克隆活跃历史切片（不含 System Prompt），供 `/fork` 创建分支会话
    #[allow(dead_code)]
    pub fn fork_messages(&self, checkpoint_id: Option<&str>) -> Result<Vec<Message>> {
        let keep_settled = match checkpoint_id {
            None => self.history.settled_len(),
            Some(id) => {
                let Some(cp_arc) = &self.checkpoints else {
                    bail!("当前会话未启用 Checkpoint 存储，无法按快照 fork");
                };
                let cp = cp_arc
                    .try_lock()
                    .map_err(|_| anyhow::anyhow!("Checkpoint 存储正忙，请稍后重试 fork"))?;
                let Some(record) = cp.get(id) else {
                    bail!("未找到指定快照: {id}");
                };
                record.message_index
            }
        };
        Ok(self.history.active_messages_slice(keep_settled))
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

    fn refresh_system_prompt(&mut self) {
        let active_plan = self.existing_active_plan_file();
        self.history.set_system_prompt(build_system_prompt(
            self.tools.root(),
            self.mode,
            active_plan.as_deref(),
            self.project_guide.as_ref(),
            &self.skills,
            &self.roles,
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
        self.active_connection = Connection {
            base_url: target
                .endpoint
                .strip_suffix("/chat/completions")
                .unwrap_or(&target.endpoint)
                .to_string(),
            api_key: target.api_key.clone(),
            model: target.model.clone(),
            reasoning_effort: target.reasoning_effort.clone(),
        };
        self.client.switch_target(target);
        self.model_limits = model_limits;
        self.last_usage = None;
    }

    /// 运行时调整思考等级，下一次请求起生效
    pub fn set_reasoning_effort(&self, effort: Option<String>) {
        self.client.set_reasoning_effort(effort);
    }

    pub fn estimated_context_tokens(&self) -> u64 {
        let estimated = compact::estimate_messages_tokens(self.history.messages());
        self.last_usage
            .as_ref()
            .map_or(estimated, |u| u.prompt_tokens.max(estimated))
    }

    /// 清空对话历史并切换到新会话（如果启用了持久化则创建新的 `.jsonl` 文件）
    pub fn clear_history(&mut self, new_store: Option<SessionStore>) {
        self.last_usage = None;
        self.session_usage = SessionUsageStats::default();
        self.last_sent_mode = None;
        self.active_plan_file = None;
        self.checkpoints = None;
        self.permissions.clear_session_grants();

        if let Some(store) = new_store {
            self.session_id = store.session_id().to_string();
            self.subagents_dir = store.subagents_dir();
            self.tools.set_extra_read_dir(Some(store.pastes_dir()));
            self.tools.add_extra_read_dir(self.subagents_dir.clone());
            self.tools.set_outputs_dir(Some(store.outputs_dir()));
            self.history.clear(Some(store));
        } else {
            self.session_id = generate_session_id();
            self.subagents_dir = default_subagents_dir_for(&self.session_id);
            self.tools.set_extra_read_dir(None);
            self.tools.add_extra_read_dir(self.subagents_dir.clone());
            self.tools.set_outputs_dir(None);
            self.history.clear(None);
        }
        self.refresh_system_prompt();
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

    /// 执行一轮用户对话（带细粒度权限裁决、钩子校验、自动快照、并发只读工具与多子代理波次调度）
    pub async fn run_turn(
        &mut self,
        user_input: &str,
        cancel: &CancellationToken,
        mut on_event: impl FnMut(AgentEvent<'_>) + Send,
        mut on_approve: impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send,
    ) -> Result<()> {
        let mut turn_checkpoint = self.history.len();
        let turn_settled_len = self.history.settled_len();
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
        self.history.push(Message::user(user_content));

        let mut turn_pre_edit_captured = false;
        match self
            .run_loop(
                &mut turn_checkpoint,
                turn_settled_len,
                &mut turn_pre_edit_captured,
                cancel,
                &mut on_event,
                &mut on_approve,
            )
            .await
        {
            Ok(()) => Ok(()),
            Err(err) => {
                if self.history.len() <= turn_checkpoint {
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
        if let Ok(Some(archived)) = self.history.archive_large_paste(user_input) {
            on_event(AgentEvent::PasteArchived {
                path: &archived.path,
                line_count: archived.line_count,
                char_count: archived.char_count,
            });
        }
    }

    /// 把用户在本轮进行中发出的内容加入对话
    fn deliver_follow_ups(&mut self, on_event: &mut (impl FnMut(AgentEvent<'_>) + Send)) {
        for Pending { text, prompt } in self.inbox.take_ready() {
            let Some(prompt) = prompt else { continue };
            on_event(AgentEvent::FollowUp { text: &text });
            self.archive_large_paste(&prompt, on_event);
            self.history.push(Message::user(prompt));
        }
    }

    fn is_tool_allowed(&self, name: &str) -> bool {
        self.allowed_tools
            .as_ref()
            .is_none_or(|set| set.contains(name))
    }

    fn build_tool_definitions(&self) -> Vec<ToolDefinition> {
        let mut tool_defs = self
            .tools
            .definitions_for_policy(self.mode, &self.permissions);
        if let Some(skill_def) = self.skills.tool_definition()
            && !self
                .permissions
                .is_tool_totally_denied(self.mode, "load_skill")
        {
            tool_defs.push(skill_def);
        }
        for mcp_def in self.mcp.tool_definitions() {
            if !self
                .permissions
                .is_tool_totally_denied(self.mode, &mcp_def.function.name)
            {
                tool_defs.push(mcp_def);
            }
        }
        if let Some(sub_def) =
            subagent::spawn_subagent_tool_definition(self.mode, &self.permissions, &self.roles)
        {
            tool_defs.push(sub_def);
        }
        if let Some(dt_def) =
            subagent::dispatch_tasks_tool_definition(self.mode, &self.permissions, &self.roles)
        {
            tool_defs.push(dt_def);
        }
        if let Some(allow) = &self.allowed_tools {
            tool_defs.retain(|def| allow.contains(&def.function.name));
        }
        tool_defs
    }

    async fn run_loop(
        &mut self,
        turn_checkpoint: &mut usize,
        turn_settled_len: usize,
        turn_pre_edit_captured: &mut bool,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
        on_approve: &mut (impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send),
    ) -> Result<()> {
        let mut step = 0usize;
        let mut persisted_up_to = *turn_checkpoint;
        let mut stop_hook_continuations = 0usize;

        loop {
            if cancel.is_cancelled() {
                self.handle_mid_turn_cancel(*turn_checkpoint, persisted_up_to);
                return Err(Cancelled.into());
            }

            if let Some(limit) = self.max_turns
                && step >= limit
            {
                if step == 0 {
                    self.history.truncate_to(*turn_checkpoint);
                } else {
                    self.history
                        .persist_range(persisted_up_to..self.history.len());
                }
                bail!("已达到最大轮次上限（max_turns = {limit}）");
            }

            self.deliver_follow_ups(on_event);

            match self.maybe_auto_manage_context(cancel, on_event).await {
                Ok(true) => {
                    persisted_up_to = self.history.len();
                    *turn_checkpoint = self.history.len();
                }
                Ok(false) => {}
                Err(_) if cancel.is_cancelled() => {
                    self.handle_mid_turn_cancel(*turn_checkpoint, persisted_up_to);
                    return Err(Cancelled.into());
                }
                Err(err) => {
                    tracing::warn!(error = %err, "自动上下文压缩失败，继续正常执行");
                }
            }

            let tool_defs = self.build_tool_definitions();

            step += 1;
            on_event(AgentEvent::Thinking { step });

            let mut step_checkpoint = self.history.len();
            let mut context_retry_used = false;
            let outcome = loop {
                let stream_res = {
                    let on_event_mu = std::sync::Mutex::new(&mut *on_event);
                    let mut stream_cb = |delta: StreamDelta<'_>| {
                        let mut cb = on_event_mu
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        match delta {
                            StreamDelta::Reasoning(s) => cb(AgentEvent::ReasoningDelta(s)),
                            StreamDelta::Text(s) => cb(AgentEvent::TextDelta(s)),
                        }
                    };
                    let mut retry_cb = |notice: RetryNotice<'_>| {
                        let mut cb = on_event_mu
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        cb(AgentEvent::LlmRetry(notice));
                    };

                    self.client
                        .chat_stream_for(
                            &self.session_id,
                            None,
                            self.history.messages(),
                            &tool_defs,
                            cancel,
                            &mut stream_cb,
                            &mut retry_cb,
                        )
                        .await
                };

                match stream_res {
                    Ok(out) => break out,
                    Err(err) => {
                        if is_cancelled_error(&err) || cancel.is_cancelled() {
                            self.history.truncate_to(step_checkpoint);
                            self.handle_mid_turn_cancel(*turn_checkpoint, persisted_up_to);
                            return Err(Cancelled.into());
                        }
                        if is_context_length_exceeded(&err) && !context_retry_used {
                            context_retry_used = true;
                            tracing::warn!(
                                session_id = %self.session_id,
                                step,
                                error = %err,
                                "触发上下文窗口超限，尝试自动压缩并重试一次"
                            );
                            match self.compact_internal(false, None, cancel).await {
                                Ok(Some(res)) => {
                                    on_event(AgentEvent::AutoCompacted {
                                        before_tokens: res.before_tokens,
                                        after_tokens: res.after_tokens,
                                        summarized_count: res.summarized_count,
                                        kept_count: res.kept_count,
                                    });
                                    persisted_up_to = self.history.len();
                                    *turn_checkpoint = self.history.len();
                                    step_checkpoint = self.history.len();
                                    continue;
                                }
                                Ok(None) => {
                                    tracing::warn!(
                                        session_id = %self.session_id,
                                        "上下文超限后无足够可安全压缩的历史消息，中止重试"
                                    );
                                }
                                Err(_) if cancel.is_cancelled() => {
                                    self.history.truncate_to(step_checkpoint);
                                    self.handle_mid_turn_cancel(*turn_checkpoint, persisted_up_to);
                                    return Err(Cancelled.into());
                                }
                                Err(compact_err) => {
                                    tracing::warn!(
                                        session_id = %self.session_id,
                                        error = %compact_err,
                                        "上下文超限后自动压缩失败，中止重试"
                                    );
                                }
                            }
                        }
                        if step == 1 && persisted_up_to <= *turn_checkpoint {
                            self.history.truncate_to(*turn_checkpoint);
                        } else {
                            self.history.truncate_to(step_checkpoint);
                            self.history
                                .persist_range(persisted_up_to..self.history.len());
                        }
                        return Err(err);
                    }
                }
            };

            if let Some(usage) = &outcome.usage {
                self.last_usage = Some(usage.clone());
                self.session_usage.record(usage);
                on_event(AgentEvent::TurnUsage {
                    usage,
                    context_window: self.model_limits.context_window,
                });
            }

            let reply = outcome.message;
            let tool_calls = reply.tool_calls.clone().unwrap_or_default();
            let assistant_text = reply.content.clone();

            self.history.push(reply);

            if tool_calls.is_empty() {
                self.history
                    .persist_range(persisted_up_to..self.history.len());
                persisted_up_to = self.history.len();
                // 回复期间用户又发来内容：接着处理，不结束本轮
                if self.inbox.has_ready() {
                    continue;
                }
                if self.hooks.has_hooks_for(HookEvent::Stop) {
                    let stop_input = HookInput {
                        event: HookEvent::Stop,
                        session_id: Some(self.session_id.clone()),
                        mode: Some(self.mode.as_str().to_string()),
                        work_dir: self.tools.root().to_string_lossy().into_owned(),
                        tool_name: None,
                        tool_target: None,
                        tool_arguments: None,
                        tool_output: None,
                        assistant_text,
                    };
                    let hook_outcome = self.hooks.run(&stop_input, cancel).await;
                    if cancel.is_cancelled() {
                        self.handle_mid_turn_cancel(*turn_checkpoint, persisted_up_to);
                        return Err(Cancelled.into());
                    }
                    match hook_outcome {
                        HookOutcome::Allow => {}
                        HookOutcome::Feedback(fb) => {
                            let preview = preview_hook_text(&fb);
                            on_event(AgentEvent::HookFeedback {
                                event: HookEvent::Stop,
                                preview: &preview,
                            });
                        }
                        HookOutcome::Block(reason) => {
                            on_event(AgentEvent::HookBlocked {
                                event: HookEvent::Stop,
                                reason: &reason,
                            });
                            if stop_hook_continuations < MAX_STOP_HOOK_CONTINUATIONS {
                                stop_hook_continuations += 1;
                                let reminder = format!(
                                    "<hook-feedback event=\"stop\" blocked=\"true\">\n{reason}\n</hook-feedback>\n请根据上述 Stop 钩子阻断原因继续处理。"
                                );
                                self.history.push(Message::user(reminder));
                                self.history
                                    .persist_range(persisted_up_to..self.history.len());
                                persisted_up_to = self.history.len();
                                continue;
                            }
                            tracing::warn!(
                                session_id = %self.session_id,
                                limit = MAX_STOP_HOOK_CONTINUATIONS,
                                "Stop 钩子已达到续跑上限，停止继续续跑"
                            );
                        }
                    }
                }
                on_event(AgentEvent::AssistantDone);
                return Ok(());
            }

            let mut idx = 0;
            while idx < tool_calls.len() {
                if cancel.is_cancelled() {
                    self.history.truncate_to(step_checkpoint);
                    self.handle_mid_turn_cancel(*turn_checkpoint, persisted_up_to);
                    return Err(Cancelled.into());
                }

                // 1. 连续 ≥ 2 个静态放行且无副作用的只读工具：真并发执行并严格保序回传
                let read_batch_end = self.collect_parallel_read_batch(&tool_calls, idx);
                if read_batch_end - idx >= 2 {
                    let batch = &tool_calls[idx..read_batch_end];
                    let cancelled = self
                        .execute_parallel_read_batch(batch, cancel, on_event)
                        .await;
                    if cancelled || cancel.is_cancelled() {
                        self.history.truncate_to(step_checkpoint);
                        self.handle_mid_turn_cancel(*turn_checkpoint, persisted_up_to);
                        return Err(Cancelled.into());
                    }
                    idx = read_batch_end;
                    continue;
                }

                // 2. 连续 1+ 个 spawn_subagent 调用：统一经 src/subagent.rs 作为单波次调度
                if tool_calls[idx].function.name == "spawn_subagent"
                    && self.is_tool_allowed("spawn_subagent")
                {
                    let sub_batch_end = collect_spawn_subagent_batch(&tool_calls, idx);
                    let batch = &tool_calls[idx..sub_batch_end];
                    let cancelled = self
                        .execute_spawn_subagent_batch(batch, cancel, on_event, on_approve)
                        .await;
                    if cancelled || cancel.is_cancelled() {
                        self.history.truncate_to(step_checkpoint);
                        self.handle_mid_turn_cancel(*turn_checkpoint, persisted_up_to);
                        return Err(Cancelled.into());
                    }
                    idx = sub_batch_end;
                    continue;
                }

                let call = &tool_calls[idx];
                idx += 1;

                on_event(AgentEvent::ToolCall {
                    name: &call.function.name,
                    arguments: &call.function.arguments,
                });

                let output = if call.function.name == "dispatch_tasks" {
                    self.execute_dispatch_tasks(
                        &call.function.arguments,
                        cancel,
                        on_event,
                        on_approve,
                    )
                    .await
                } else {
                    self.execute_regular_tool(
                        call,
                        turn_settled_len,
                        turn_pre_edit_captured,
                        cancel,
                        on_event,
                        on_approve,
                    )
                    .await
                };

                if cancel.is_cancelled() {
                    self.history.truncate_to(step_checkpoint);
                    self.handle_mid_turn_cancel(*turn_checkpoint, persisted_up_to);
                    return Err(Cancelled.into());
                }

                on_event(AgentEvent::ToolResult {
                    name: &call.function.name,
                    output: &output,
                });

                self.history.push(Message::tool_result(&call.id, output));
            }

            self.history
                .persist_range(persisted_up_to..self.history.len());
            persisted_up_to = self.history.len();
        }
    }

    fn is_parallel_read_eligible(&self, call: &ToolCall) -> bool {
        let name = call.function.name.as_str();
        if !ToolBox::is_parallel_safe_read_tool(name) || !self.is_tool_allowed(name) {
            return false;
        }
        if name == "load_skill" && self.skills.is_empty() {
            return false;
        }
        if matches!(name, "mcp_list_tools" | "mcp_tool_schema") && self.mcp.is_empty() {
            return false;
        }
        let Ok(target) = resolve_agent_tool_target(&self.tools, name, &call.function.arguments)
        else {
            return false;
        };
        self.permissions.evaluate_static(self.mode, name, &target) == PermissionAction::Allow
    }

    fn collect_parallel_read_batch(&self, calls: &[ToolCall], start: usize) -> usize {
        let mut end = start;
        while end < calls.len() && self.is_parallel_read_eligible(&calls[end]) {
            end += 1;
        }
        end
    }

    async fn execute_parallel_read_batch(
        &mut self,
        batch: &[ToolCall],
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
    ) -> bool {
        let mut slots = Vec::with_capacity(batch.len());
        let mut runnable_count = 0usize;

        for call in batch {
            on_event(AgentEvent::ToolCall {
                name: &call.function.name,
                arguments: &call.function.arguments,
            });
            let target =
                resolve_agent_tool_target(&self.tools, &call.function.name, &call.function.arguments)
                    .expect("已预校验的并行只读工具目标");
            let mut pre_feedback = None;
            let mut blocked_output = None;

            if self.hooks.has_hooks_for(HookEvent::PreToolUse) {
                let hook_input = self.build_tool_hook_input(
                    HookEvent::PreToolUse,
                    &call.function.name,
                    &target,
                    &call.function.arguments,
                    None,
                );
                let outcome = self.hooks.run(&hook_input, cancel).await;
                if cancel.is_cancelled() {
                    return true;
                }
                match outcome {
                    HookOutcome::Allow => {}
                    HookOutcome::Feedback(fb) => {
                        let preview = preview_hook_text(&fb);
                        on_event(AgentEvent::HookFeedback {
                            event: HookEvent::PreToolUse,
                            preview: &preview,
                        });
                        pre_feedback = Some(fb);
                    }
                    HookOutcome::Block(reason) => {
                        on_event(AgentEvent::HookBlocked {
                            event: HookEvent::PreToolUse,
                            reason: &reason,
                        });
                        blocked_output = Some(format!(
                            "Error: PreToolUse 钩子阻断了 `{}`: {reason}",
                            call.function.name
                        ));
                    }
                }
            }

            if blocked_output.is_none() {
                runnable_count += 1;
            }
            slots.push(ParallelReadSlot {
                target,
                pre_feedback,
                blocked_output,
            });
        }

        if runnable_count >= 2 {
            let label = format!("并行执行 {runnable_count} 个只读工具");
            on_event(AgentEvent::ParallelProgress { label: &label });
        }

        let mut futures = Vec::with_capacity(batch.len());
        for (call, slot) in batch.iter().zip(&slots) {
            if let Some(blocked) = &slot.blocked_output {
                let out = blocked.clone();
                futures.push(std::future::ready(out).boxed_local_or_dyn());
                continue;
            }

            let name = call.function.name.clone();
            let args = call.function.arguments.clone();
            let child_cancel = cancel.child_token();
            let target = slot.target.clone();
            let tools = self.tools.clone();
            let skills = Arc::clone(&self.skills);
            let mcp = Arc::clone(&self.mcp);

            let fut = async move {
                match name.as_str() {
                    "load_skill" => {
                        tokio::task::spawn_blocking(move || match skills.load_body(&target) {
                            Ok(body) => body,
                            Err(err) => format!("Error: 加载技能 `{target}` 失败: {err:#}"),
                        })
                        .await
                        .unwrap_or_else(|err| format!("Error: 技能加载线程异常: {err}"))
                    }
                    "mcp_list_tools" | "mcp_tool_schema" => {
                        match mcp.execute_meta_tool(&name, &args, &child_cancel).await {
                            Ok(text) => text,
                            Err(err) => format!("Error: MCP 工具 `{name}` 执行失败: {err:#}"),
                        }
                    }
                    _ => tokio::task::spawn_blocking(move || {
                        tools
                            .execute_sync_read(&name, &args, &child_cancel)
                            .unwrap_or_else(|| format!("Error: 不支持的并发只读工具: {name}"))
                    })
                    .await
                    .unwrap_or_else(|err| format!("Error: 只读工具执行线程异常: {err}")),
                }
            };
            futures.push(fut.boxed_local_or_dyn());
        }

        let results = join_all(futures).await;
        if cancel.is_cancelled() {
            return true;
        }

        for ((call, slot), mut output) in batch.iter().zip(slots).zip(results) {
            if slot.blocked_output.is_none() {
                if let Some(fb) = slot.pre_feedback {
                    append_hook_feedback(&mut output, HookEvent::PreToolUse, false, &fb);
                }
                if self.hooks.has_hooks_for(HookEvent::PostToolUse)
                    && self
                        .apply_post_tool_hook(
                            &call.function.name,
                            &slot.target,
                            &call.function.arguments,
                            &mut output,
                            cancel,
                            on_event,
                        )
                        .await
                {
                    return true;
                }
            }
            on_event(AgentEvent::ToolResult {
                name: &call.function.name,
                output: &output,
            });
            self.history.push(Message::tool_result(&call.id, output));
        }

        false
    }

    async fn execute_regular_tool(
        &mut self,
        call: &ToolCall,
        turn_settled_len: usize,
        turn_pre_edit_captured: &mut bool,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
        on_approve: &mut (impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send),
    ) -> String {
        let name = call.function.name.as_str();
        let args = call.function.arguments.as_str();

        if !self.is_tool_allowed(name) {
            return format!("Error: 工具 `{name}` 不在当前允许的工具白名单中。");
        }
        if name == "load_skill" && self.skills.is_empty() {
            return "Error: 当前未发现任何可用技能。".to_string();
        }
        if matches!(name, "mcp_list_tools" | "mcp_tool_schema" | "mcp_call") && self.mcp.is_empty()
        {
            return "Error: 当前未配置任何可信 MCP 服务器。".to_string();
        }

        let target = match resolve_agent_tool_target(&self.tools, name, args) {
            Ok(t) => t,
            Err(err) => return err,
        };

        let action = self.permissions.evaluate(self.mode, name, &target);
        if let Some(denied) = self
            .authorize_action(name, &target, args, action, on_event, on_approve)
            .await
        {
            return denied;
        }

        let pre_feedback = match self
            .run_pre_tool_hook(name, &target, args, cancel, on_event)
            .await
        {
            Ok(fb) => fb,
            Err(blocked_msg) => return blocked_msg,
        };

        if cancel.is_cancelled() {
            return "Error: 工具执行已取消".to_string();
        }

        if !*turn_pre_edit_captured && matches!(name, "write_file" | "edit_file" | "bash") {
            self.maybe_capture_turn_pre_edit(turn_settled_len, name, on_event)
                .await;
            *turn_pre_edit_captured = true;
        }

        let started = Instant::now();
        let mut output = match name {
            "load_skill" => {
                let skills = Arc::clone(&self.skills);
                let skill_name = target.clone();
                tokio::task::spawn_blocking(move || match skills.load_body(&skill_name) {
                    Ok(body) => body,
                    Err(err) => format!("Error: 加载技能 `{skill_name}` 失败: {err:#}"),
                })
                .await
                .unwrap_or_else(|err| format!("Error: 技能加载线程异常: {err}"))
            }
            "mcp_list_tools" | "mcp_tool_schema" | "mcp_call" => {
                match self.mcp.execute_meta_tool(name, args, cancel).await {
                    Ok(text) => text,
                    Err(err) => format!("Error: MCP 工具 `{name}` 执行失败: {err:#}"),
                }
            }
            _ => {
                let res = if ToolBox::is_read_only_tool(name) {
                    let tools = self.tools.clone();
                    let tname = name.to_string();
                    let targs = args.to_string();
                    let child_cancel = cancel.child_token();
                    tokio::task::spawn_blocking(move || {
                        tools
                            .execute_sync_read(&tname, &targs, &child_cancel)
                            .unwrap_or_else(|| format!("Error: 未知只读工具: {tname}"))
                    })
                    .await
                    .unwrap_or_else(|err| format!("Error: 只读工具执行线程异常: {err}"))
                } else {
                    self.tools.execute(name, args, cancel).await
                };
                if matches!(name, "write_file" | "edit_file")
                    && !res.starts_with("Error:")
                    && is_plan_file_path(&target)
                {
                    self.active_plan_file = Some(target.clone());
                }
                res
            }
        };

        if let Some(fb) = pre_feedback {
            append_hook_feedback(&mut output, HookEvent::PreToolUse, false, &fb);
        }

        if self.hooks.has_hooks_for(HookEvent::PostToolUse) && !cancel.is_cancelled() {
            let _ = self
                .apply_post_tool_hook(name, &target, args, &mut output, cancel, on_event)
                .await;
        }

        tracing::debug!(
            session_id = %self.session_id,
            tool = %name,
            mode = self.mode.as_str(),
            action = action.as_str(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            output_bytes = output.len(),
            "工具执行完成"
        );
        output
    }

    async fn maybe_capture_turn_pre_edit(
        &self,
        turn_settled_len: usize,
        tool_name: &str,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
    ) {
        let Some(cp_arc) = &self.checkpoints else {
            return;
        };
        let label = format!("turn-{turn_settled_len}-pre-{tool_name}");
        let mut cp = cp_arc.lock().await;
        match cp.capture(CheckpointTrigger::TurnPreEdit, label, turn_settled_len) {
            Ok(summary) => {
                tracing::debug!(
                    session_id = %self.session_id,
                    checkpoint_id = %summary.id,
                    message_index = summary.message_index,
                    file_count = summary.file_count,
                    "本轮写前自动快照完成"
                );
                on_event(AgentEvent::CheckpointCreated {
                    id: &summary.id,
                    label: &summary.label,
                });
            }
            Err(err) => {
                tracing::warn!(
                    session_id = %self.session_id,
                    error = %err,
                    "本轮写前自动快照失败，继续执行工具"
                );
            }
        }
    }

    /// 将同轮连续 `spawn_subagent` 调用作为单波次交给 `src/subagent.rs` 调度执行，并严格保序回传定长报告
    async fn execute_spawn_subagent_batch(
        &mut self,
        batch: &[ToolCall],
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
        on_approve: &mut (impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send),
    ) -> bool {
        let mut plans: Vec<SubagentCallPlan> = Vec::with_capacity(batch.len());
        let mut specs: Vec<SubagentSpec> = Vec::new();
        let mut ui_ids: Vec<usize> = Vec::new();
        let mut env_permissions = self.permissions.clone();
        let mut seen_explicit_ids: HashSet<String> = HashSet::new();

        for (call_idx, call) in batch.iter().enumerate() {
            on_event(AgentEvent::ToolCall {
                name: &call.function.name,
                arguments: &call.function.arguments,
            });

            let args: SpawnSubagentArgs = match serde_json::from_str(&call.function.arguments) {
                Ok(a) => a,
                Err(err) => {
                    plans.push(SubagentCallPlan {
                        call_idx,
                        spec: None,
                        ui_id: None,
                        pre_feedback: None,
                        immediate_output: Some(format!(
                            "Error: spawn_subagent 参数 JSON 格式无效: {err}"
                        )),
                    });
                    continue;
                }
            };

            let prompt = args.prompt.trim();
            if prompt.is_empty() {
                plans.push(SubagentCallPlan {
                    call_idx,
                    spec: None,
                    ui_id: None,
                    pre_feedback: None,
                    immediate_output: Some("Error: spawn_subagent 的 prompt 不能为空".to_string()),
                });
                continue;
            }

            let role_key = args.role.trim().to_ascii_lowercase();
            let Some(role_def) = self.roles.get(&role_key).cloned() else {
                let available: Vec<&str> =
                    self.roles.list().into_iter().map(|r| r.name.as_str()).collect();
                plans.push(SubagentCallPlan {
                    call_idx,
                    spec: None,
                    ui_id: None,
                    pre_feedback: None,
                    immediate_output: Some(format!(
                        "Error: 无效的子代理 role `{role_key}`，当前可用：{}",
                        available.join("、")
                    )),
                });
                continue;
            };

            match self
                .permissions
                .evaluate(self.mode, "spawn_subagent", &role_def.name)
            {
                PermissionAction::Allow => {}
                PermissionAction::Deny => {
                    let msg = if self.mode == AgentMode::Plan && !role_def.read_only {
                        format!(
                            "Error: 权限拒绝（plan 模式）— 禁止启动可写 {} 子代理（请使用 role=\"research\" 进行只读调研，或待用户切换至 build 模式后再执行）。",
                            role_def.name
                        )
                    } else {
                        ToolBox::format_denied_message(
                            self.mode,
                            "spawn_subagent",
                            &role_def.name,
                        )
                    };
                    plans.push(SubagentCallPlan {
                        call_idx,
                        spec: None,
                        ui_id: None,
                        pre_feedback: None,
                        immediate_output: Some(msg),
                    });
                    continue;
                }
                PermissionAction::Ask => {
                    let preview = format!(
                        "启动子代理角色 `{}`（{}）：\n{prompt}",
                        role_def.name, role_def.description
                    );
                    let (grant_key, grant_pattern) = self
                        .permissions
                        .suggest_session_grant("spawn_subagent", &role_def.name);
                    on_event(AgentEvent::AwaitingApproval);
                    match on_approve(ToolApprovalRequest {
                        name: "spawn_subagent",
                        preview: &preview,
                        grant_key: &grant_key,
                        grant_pattern: &grant_pattern,
                    }) {
                        ApprovalDecision::AllowOnce => {
                            env_permissions.grant_session(
                                self.mode,
                                "spawn_subagent",
                                grant_pattern,
                            );
                        }
                        ApprovalDecision::AllowAlways => {
                            self.permissions.grant_session(
                                self.mode,
                                "spawn_subagent",
                                grant_pattern.clone(),
                            );
                            env_permissions.grant_session(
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
                            plans.push(SubagentCallPlan {
                                call_idx,
                                spec: None,
                                ui_id: None,
                                pre_feedback: None,
                                immediate_output: Some(format!(
                                    "Error: 用户拒绝启动 {} 子代理。",
                                    role_def.name
                                )),
                            });
                            continue;
                        }
                    }
                }
            }

            let pre_feedback = match self
                .run_pre_tool_hook(
                    "spawn_subagent",
                    &role_def.name,
                    &call.function.arguments,
                    cancel,
                    on_event,
                )
                .await
            {
                Ok(fb) => fb,
                Err(blocked_msg) => {
                    plans.push(SubagentCallPlan {
                        call_idx,
                        spec: None,
                        ui_id: None,
                        pre_feedback: None,
                        immediate_output: Some(blocked_msg),
                    });
                    continue;
                }
            };
            if cancel.is_cancelled() {
                return true;
            }

            let explicit_id = args
                .task_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if let Some(id) = &explicit_id
                && !seen_explicit_ids.insert(id.clone())
            {
                plans.push(SubagentCallPlan {
                    call_idx,
                    spec: None,
                    ui_id: None,
                    pre_feedback: None,
                    immediate_output: Some(format!(
                        "Error: 同波次 spawn_subagent 存在重复 task_id `{id}`"
                    )),
                });
                continue;
            }

            self.subagent_seq += 1;
            let ui_id = self.subagent_seq;
            let task_id = explicit_id.unwrap_or_else(|| ui_id.to_string());
            let spec = SubagentSpec {
                task_id: task_id.clone(),
                role: role_def.name,
                prompt: prompt.to_string(),
                max_steps: args.max_steps,
                isolation: args.isolation,
                owned_paths: args.owned_paths,
                depends_on: Vec::new(),
            };
            specs.push(spec.clone());
            ui_ids.push(ui_id);
            plans.push(SubagentCallPlan {
                call_idx,
                spec: Some(spec),
                ui_id: Some(ui_id),
                pre_feedback,
                immediate_output: None,
            });
        }

        let mut report_by_task_id: HashMap<String, SubagentReport> = HashMap::new();
        let mut wave_error: Option<String> = None;

        if !specs.is_empty() {
            let mut env = self.subagent_env();
            env.permissions = env_permissions;
            let emit_parallel_progress = specs.len() >= 2;
            let child_cancel = cancel.child_token();

            match subagent::run_subagent_dag(&env, specs, child_cancel, |progress| {
                forward_subagent_progress(progress, &ui_ids, emit_parallel_progress, on_event);
            })
            .await
            {
                Ok(wave_report) => {
                    for report in wave_report.reports {
                        report_by_task_id.insert(report.task_id.clone(), report);
                    }
                }
                Err(err) => {
                    if cancel.is_cancelled() {
                        return true;
                    }
                    wave_error = Some(format!("Error: 子代理波次调度失败: {err:#}"));
                }
            }
            if cancel.is_cancelled() {
                return true;
            }
        }

        for plan in plans {
            let call = &batch[plan.call_idx];
            let mut output = if let Some(imm) = plan.immediate_output {
                imm
            } else if let Some(spec) = &plan.spec {
                if let Some(report) = report_by_task_id.remove(&spec.task_id) {
                    let mut text = report.format_for_parent();
                    if let Some(fb) = plan.pre_feedback {
                        append_hook_feedback(&mut text, HookEvent::PreToolUse, false, &fb);
                    }
                    if self.hooks.has_hooks_for(HookEvent::PostToolUse)
                        && self
                            .apply_post_tool_hook(
                                "spawn_subagent",
                                &spec.role,
                                &call.function.arguments,
                                &mut text,
                                cancel,
                                on_event,
                            )
                            .await
                    {
                        return true;
                    }
                    text
                } else {
                    wave_error
                        .clone()
                        .unwrap_or_else(|| "Error: 子代理未返回报告".to_string())
                }
            } else {
                "Error: 子代理调用计划异常".to_string()
            };

            // 保证即使出错也带上唯一 ID 上下文
            if let Some(ui_id) = plan.ui_id
                && output.starts_with("Error: 子代理波次调度失败")
            {
                on_event(AgentEvent::SubagentDone {
                    id: ui_id,
                    role: plan
                        .spec
                        .as_ref()
                        .map_or("unknown", |s| s.role.as_str()),
                    steps: 0,
                    elapsed_ms: 0,
                    ok: false,
                });
            }

            on_event(AgentEvent::ToolResult {
                name: &call.function.name,
                output: &output,
            });
            self.history
                .push(Message::tool_result(&call.id, std::mem::take(&mut output)));
        }

        false
    }

    async fn execute_dispatch_tasks(
        &mut self,
        arguments_json: &str,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
        on_approve: &mut (impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send),
    ) -> String {
        if !self.is_tool_allowed("dispatch_tasks") {
            return "Error: 工具 `dispatch_tasks` 不在当前允许的工具白名单中。".to_string();
        }

        let action = self
            .permissions
            .evaluate(self.mode, "dispatch_tasks", "batch");
        if let Some(denied) = self
            .authorize_action(
                "dispatch_tasks",
                "batch",
                arguments_json,
                action,
                on_event,
                on_approve,
            )
            .await
        {
            return denied;
        }

        let args: DispatchTasksArgs = match serde_json::from_str(arguments_json) {
            Ok(a) => a,
            Err(err) => return format!("Error: dispatch_tasks 参数 JSON 格式无效: {err}"),
        };
        if args.tasks.is_empty() {
            return "Error: dispatch_tasks 的 tasks 不能为空".to_string();
        }

        let pre_feedback = match self
            .run_pre_tool_hook("dispatch_tasks", "batch", arguments_json, cancel, on_event)
            .await
        {
            Ok(fb) => fb,
            Err(blocked_msg) => return blocked_msg,
        };
        if cancel.is_cancelled() {
            return "Error: dispatch_tasks 已取消".to_string();
        }

        let mut env_permissions = self.permissions.clone();
        let mut approved_roles = HashSet::new();
        for task in &args.tasks {
            let role_key = task.role.trim().to_ascii_lowercase();
            if !approved_roles.insert(role_key.clone()) {
                continue;
            }
            let Some(role_def) = self.roles.get(&role_key).cloned() else {
                continue;
            };
            if self
                .permissions
                .evaluate(self.mode, "spawn_subagent", &role_def.name)
                == PermissionAction::Ask
            {
                let preview = format!(
                    "dispatch_tasks 批量调度子代理角色 `{}`（{}）",
                    role_def.name, role_def.description
                );
                let (grant_key, grant_pattern) = self
                    .permissions
                    .suggest_session_grant("spawn_subagent", &role_def.name);
                on_event(AgentEvent::AwaitingApproval);
                match on_approve(ToolApprovalRequest {
                    name: "spawn_subagent",
                    preview: &preview,
                    grant_key: &grant_key,
                    grant_pattern: &grant_pattern,
                }) {
                    ApprovalDecision::AllowOnce => {
                        env_permissions.grant_session(self.mode, "spawn_subagent", grant_pattern);
                    }
                    ApprovalDecision::AllowAlways => {
                        self.permissions.grant_session(
                            self.mode,
                            "spawn_subagent",
                            grant_pattern.clone(),
                        );
                        env_permissions.grant_session(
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
                        return format!(
                            "Error: 用户拒绝在 dispatch_tasks 中启动 {} 子代理。",
                            role_def.name
                        );
                    }
                }
            }
        }

        let mut ui_ids = Vec::with_capacity(args.tasks.len());
        for _ in 0..args.tasks.len() {
            self.subagent_seq += 1;
            ui_ids.push(self.subagent_seq);
        }

        let mut env = self.subagent_env();
        env.permissions = env_permissions;
        let child_cancel = cancel.child_token();
        let mut output = match subagent::run_subagent_dag(&env, args.tasks, child_cancel, |p| {
            forward_subagent_progress(p, &ui_ids, true, on_event);
        })
        .await
        {
            Ok(report) => format_wave_execution_report(&report),
            Err(err) => format!("Error: dispatch_tasks 调度失败: {err:#}"),
        };

        if let Some(fb) = pre_feedback {
            append_hook_feedback(&mut output, HookEvent::PreToolUse, false, &fb);
        }
        if self.hooks.has_hooks_for(HookEvent::PostToolUse) && !cancel.is_cancelled() {
            let _ = self
                .apply_post_tool_hook(
                    "dispatch_tasks",
                    "batch",
                    arguments_json,
                    &mut output,
                    cancel,
                    on_event,
                )
                .await;
        }
        output
    }

    async fn authorize_action(
        &mut self,
        name: &str,
        target: &str,
        arguments_json: &str,
        action: PermissionAction,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
        on_approve: &mut (impl FnMut(ToolApprovalRequest<'_>) -> ApprovalDecision + Send),
    ) -> Option<String> {
        match action {
            PermissionAction::Allow => None,
            PermissionAction::Deny => Some(ToolBox::format_denied_message(self.mode, name, target)),
            PermissionAction::Ask => {
                let preview = match name {
                    "mcp_call" => format!("调用 MCP 工具：{target}"),
                    "dispatch_tasks" => "按 DAG 波次并行调度多个子代理任务".to_string(),
                    _ => self
                        .tools
                        .preview_action(name, arguments_json)
                        .unwrap_or_else(|| format!("执行 {name}（目标：{target}）")),
                };
                let (grant_key, grant_pattern) =
                    self.permissions.suggest_session_grant(name, target);
                on_event(AgentEvent::AwaitingApproval);
                match on_approve(ToolApprovalRequest {
                    name,
                    preview: &preview,
                    grant_key: &grant_key,
                    grant_pattern: &grant_pattern,
                }) {
                    ApprovalDecision::AllowOnce => None,
                    ApprovalDecision::AllowAlways => {
                        self.permissions
                            .grant_session(self.mode, name, grant_pattern.clone());
                        on_event(AgentEvent::PermissionGranted {
                            key: &grant_key,
                            pattern: &grant_pattern,
                        });
                        None
                    }
                    ApprovalDecision::Deny => Some(
                        "Error: 用户拒绝了本次工具执行，请停止该操作或说明原因后等待用户指示。"
                            .to_string(),
                    ),
                }
            }
        }
    }

    fn build_tool_hook_input(
        &self,
        event: HookEvent,
        tool_name: &str,
        tool_target: &str,
        arguments_json: &str,
        tool_output: Option<String>,
    ) -> HookInput {
        HookInput {
            event,
            session_id: Some(self.session_id.clone()),
            mode: Some(self.mode.as_str().to_string()),
            work_dir: self.tools.root().to_string_lossy().into_owned(),
            tool_name: Some(tool_name.to_string()),
            tool_target: Some(tool_target.to_string()),
            tool_arguments: serde_json::from_str::<Value>(arguments_json).ok(),
            tool_output,
            assistant_text: None,
        }
    }

    async fn run_pre_tool_hook(
        &self,
        tool_name: &str,
        tool_target: &str,
        arguments_json: &str,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
    ) -> std::result::Result<Option<String>, String> {
        if !self.hooks.has_hooks_for(HookEvent::PreToolUse) {
            return Ok(None);
        }
        let input = self.build_tool_hook_input(
            HookEvent::PreToolUse,
            tool_name,
            tool_target,
            arguments_json,
            None,
        );
        match self.hooks.run(&input, cancel).await {
            HookOutcome::Allow => Ok(None),
            HookOutcome::Feedback(fb) => {
                let preview = preview_hook_text(&fb);
                on_event(AgentEvent::HookFeedback {
                    event: HookEvent::PreToolUse,
                    preview: &preview,
                });
                Ok(Some(fb))
            }
            HookOutcome::Block(reason) => {
                on_event(AgentEvent::HookBlocked {
                    event: HookEvent::PreToolUse,
                    reason: &reason,
                });
                Err(format!("Error: PreToolUse 钩子阻断了 `{tool_name}`: {reason}"))
            }
        }
    }

    async fn apply_post_tool_hook(
        &self,
        tool_name: &str,
        tool_target: &str,
        arguments_json: &str,
        output: &mut String,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
    ) -> bool {
        let input = self.build_tool_hook_input(
            HookEvent::PostToolUse,
            tool_name,
            tool_target,
            arguments_json,
            Some(output.clone()),
        );
        let outcome = self.hooks.run(&input, cancel).await;
        if cancel.is_cancelled() {
            return true;
        }
        match outcome {
            HookOutcome::Allow => {}
            HookOutcome::Feedback(fb) => {
                let preview = preview_hook_text(&fb);
                on_event(AgentEvent::HookFeedback {
                    event: HookEvent::PostToolUse,
                    preview: &preview,
                });
                append_hook_feedback(output, HookEvent::PostToolUse, false, &fb);
            }
            HookOutcome::Block(reason) => {
                on_event(AgentEvent::HookBlocked {
                    event: HookEvent::PostToolUse,
                    reason: &reason,
                });
                append_hook_feedback(output, HookEvent::PostToolUse, true, &reason);
            }
        }
        false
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
                self.history.messages_mut(),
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
            self.history.messages(),
            compact::KEEP_RECENT_TOKENS,
            manual,
            focus,
            self.history.paste_refs(),
        ) else {
            return Ok(None);
        };

        let outcome = self
            .client
            .chat_once(&self.session_id, &plan.summary_request_messages, cancel)
            .await?;

        if let Some(usage) = &outcome.usage {
            self.session_usage.record(usage);
        }

        let summary_text = outcome.message.content.as_deref().unwrap_or("").trim();
        let result = compact::finalize_compaction(self.history.messages(), &plan, summary_text);

        self.history.replace_after_compaction(
            result.summary_message.clone(),
            result.ack_message.clone(),
            result.kept_messages.clone(),
            plan.cut_index,
        );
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

        let record = CompactionRecord {
            summary_message: result.summary_message.clone(),
            ack_message: result.ack_message.clone(),
            kept_messages: result.kept_messages.clone(),
            read_files: result.read_files.clone(),
            modified_files: result.modified_files.clone(),
            created_at_secs: now_unix_secs(),
        };
        let _ = self.history.append_compaction(&record);

        Ok(Some(result))
    }

    fn handle_mid_turn_cancel(&mut self, turn_checkpoint: usize, persisted_up_to: usize) {
        if persisted_up_to <= turn_checkpoint {
            self.history.truncate_to(turn_checkpoint);
        } else {
            let notice = Message::assistant("[本轮任务在执行中途被用户取消]");
            self.history.push(notice);
            self.history
                .persist_range(persisted_up_to..self.history.len());
        }
    }
}

/// 轻量装箱辅助（配合 `futures_util::future::join_all` 混排 async MCP 与 `spawn_blocking` 只读工具）
trait BoxFutureExt<'a, T> {
    fn boxed_local_or_dyn(
        self,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;
}

impl<'a, F, T> BoxFutureExt<'a, T> for F
where
    F: std::future::Future<Output = T> + Send + 'a,
{
    fn boxed_local_or_dyn(
        self,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>> {
        Box::pin(self)
    }
}

fn forward_subagent_progress(
    progress: SubagentProgress,
    ui_ids: &[usize],
    emit_parallel_progress: bool,
    on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
) {
    match progress {
        SubagentProgress::Start {
            id, role, prompt, ..
        } => {
            let mapped = ui_ids.get(id.saturating_sub(1)).copied().unwrap_or(id);
            on_event(AgentEvent::SubagentStart {
                id: mapped,
                role: &role,
                prompt: &prompt,
            });
        }
        SubagentProgress::Step {
            id,
            tool_name,
            arguments,
            ..
        } => {
            let mapped = ui_ids.get(id.saturating_sub(1)).copied().unwrap_or(id);
            on_event(AgentEvent::SubagentStep {
                id: mapped,
                tool_name: &tool_name,
                arguments: &arguments,
            });
        }
        SubagentProgress::Done {
            id,
            role,
            steps,
            elapsed_ms,
            ok,
            ..
        } => {
            let mapped = ui_ids.get(id.saturating_sub(1)).copied().unwrap_or(id);
            on_event(AgentEvent::SubagentDone {
                id: mapped,
                role: &role,
                steps,
                elapsed_ms,
                ok,
            });
        }
        SubagentProgress::WaveStart {
            wave,
            total_waves,
            units,
        } => {
            if emit_parallel_progress {
                let label = format!("波次 {wave}/{total_waves}：{}", units.join(", "));
                on_event(AgentEvent::ParallelProgress { label: &label });
            }
        }
        SubagentProgress::WaveMerged {
            wave,
            clean,
            summary,
        } => {
            if emit_parallel_progress {
                let status = if clean { "合入完成" } else { "合入暂停" };
                let label = format!("波次 {wave} {status}：{summary}");
                on_event(AgentEvent::ParallelProgress { label: &label });
            }
        }
    }
}

fn format_wave_execution_report(report: &WaveExecutionReport) -> String {
    let mut lines = Vec::new();
    let cp_part = if report.checkpoint_ids.is_empty() {
        "none".to_string()
    } else {
        report.checkpoint_ids.join(", ")
    };
    lines.push(format!(
        "waves={} units={} checkpoints=[{cp_part}]",
        report.waves,
        report.reports.len()
    ));
    for (wave, outcome) in &report.merge_outcomes {
        match outcome {
            MergeOutcome::Clean {
                merged_units,
                merged_files,
            } => {
                lines.push(format!(
                    "merge wave={wave} status=clean units={} files={}",
                    merged_units.len(),
                    merged_files.len()
                ));
            }
            MergeOutcome::Conflict {
                merged_units,
                conflicts,
            } => {
                let items: Vec<String> = conflicts
                    .iter()
                    .map(|c| match &c.patch_path {
                        Some(p) => format!("{}: {} (patch: {})", c.unit_id, c.reason, p.display()),
                        None => format!("{}: {}", c.unit_id, c.reason),
                    })
                    .collect();
                lines.push(format!(
                    "merge wave={wave} status=conflict merged={} details={}",
                    merged_units.len(),
                    items.join("; ")
                ));
            }
        }
    }
    for sub in &report.reports {
        lines.push(sub.format_for_parent());
    }
    lines.join("\n\n")
}

fn collect_spawn_subagent_batch(calls: &[ToolCall], start: usize) -> usize {
    let mut end = start;
    while end < calls.len() && calls[end].function.name == "spawn_subagent" {
        end += 1;
    }
    end
}

fn resolve_agent_tool_target(
    tools: &ToolBox,
    name: &str,
    arguments_json: &str,
) -> std::result::Result<String, String> {
    match name {
        "load_skill" => {
            let val: Value = serde_json::from_str(arguments_json)
                .map_err(|err| format!("Error: load_skill 参数 JSON 格式无效: {err}"))?;
            let Some(skill_name) = val
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return Err("Error: load_skill 缺少必填字段 name".to_string());
            };
            Ok(skill_name.to_string())
        }
        "mcp_list_tools" => {
            if arguments_json.trim().is_empty() {
                return Ok("all".to_string());
            }
            let val: Value = serde_json::from_str(arguments_json)
                .map_err(|err| format!("Error: mcp_list_tools 参数 JSON 格式无效: {err}"))?;
            let Some(obj) = val.as_object() else {
                return Err("Error: mcp_list_tools 参数必须为 JSON 对象".to_string());
            };
            match obj.get("server") {
                None | Some(Value::Null) => Ok("all".to_string()),
                Some(Value::String(s)) => {
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        Ok("all".to_string())
                    } else {
                        Ok(trimmed.to_string())
                    }
                }
                Some(_) => Err("Error: mcp_list_tools 的 server 字段必须为字符串".to_string()),
            }
        }
        "mcp_tool_schema" | "mcp_call" => {
            let val: Value = serde_json::from_str(arguments_json)
                .map_err(|err| format!("Error: {name} 参数 JSON 格式无效: {err}"))?;
            let Some(obj) = val.as_object() else {
                return Err(format!("Error: {name} 参数必须为 JSON 对象"));
            };
            let Some(server) = obj
                .get("server")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return Err(format!("Error: {name} 缺少必填字段 server"));
            };
            let Some(tool) = obj
                .get("tool")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return Err(format!("Error: {name} 缺少必填字段 tool"));
            };
            Ok(format!("{server}__{tool}"))
        }
        _ => match tools.resolve_permission_target(name, arguments_json) {
            TargetResolution::Target(target) => Ok(target),
            TargetResolution::ImmediateError(err) => Err(err),
        },
    }
}

fn append_hook_feedback(output: &mut String, event: HookEvent, blocked: bool, content: &str) {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return;
    }
    if blocked {
        output.push_str(&format!(
            "\n\n<hook-feedback event=\"{}\" blocked=\"true\">\n{trimmed}\n</hook-feedback>",
            event.as_str()
        ));
    } else {
        output.push_str(&format!(
            "\n\n<hook-feedback event=\"{}\">\n{trimmed}\n</hook-feedback>",
            event.as_str()
        ));
    }
}

fn preview_hook_text(text: &str) -> String {
    let one_line: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.len() <= MAX_HOOK_PREVIEW_BYTES {
        return one_line;
    }
    let cut = one_line.floor_char_boundary(MAX_HOOK_PREVIEW_BYTES);
    format!("{}...", &one_line[..cut])
}

fn default_subagents_dir_for(session_id: &str) -> PathBuf {
    let safe: String = session_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let suffix = if safe.is_empty() { "ephemeral" } else { &safe };
    std::env::temp_dir().join(format!("happycode_subagents_{suffix}"))
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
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
    skills: &SkillRegistry,
    roles: &AgentRoleRegistry,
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
             4. 遇到需要大范围多目录调研或独立隔离上下文的子任务，可调用 spawn_subagent（同轮发起多个可并行调度）或 dispatch_tasks（DAG 波次调度）。\n\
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

    if let Some(skill_index) = skills.index_prompt() {
        prompt.push_str(&format!("\n\n{skill_index}"));
    }

    let custom_role_names: Vec<&str> = roles
        .list()
        .into_iter()
        .filter(|r| r.source_path.is_some())
        .map(|r| r.name.as_str())
        .collect();
    if !custom_role_names.is_empty() {
        prompt.push_str(&format!(
            "\n\n自定义子代理角色：{}",
            custom_role_names.join(", ")
        ));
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
    use crate::llm::{ChatOutcome, ContextLengthExceeded, FunctionCall};
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockLlm {
        stream_replies: StdMutex<VecDeque<Result<ChatOutcome>>>,
        once_replies: StdMutex<VecDeque<Result<ChatOutcome>>>,
        switched: StdMutex<Vec<LlmTarget>>,
        seen_tools: StdMutex<Vec<Vec<String>>>,
        seen_system_prompts: StdMutex<Vec<String>>,
    }

    impl MockLlm {
        fn with_stream(replies: Vec<Result<ChatOutcome>>) -> Self {
            Self {
                stream_replies: StdMutex::new(VecDeque::from(replies)),
                once_replies: StdMutex::new(VecDeque::new()),
                switched: StdMutex::new(Vec::new()),
                seen_tools: StdMutex::new(Vec::new()),
                seen_system_prompts: StdMutex::new(Vec::new()),
            }
        }

        fn with_both(stream: Vec<Result<ChatOutcome>>, once: Vec<Result<ChatOutcome>>) -> Self {
            Self {
                stream_replies: StdMutex::new(VecDeque::from(stream)),
                once_replies: StdMutex::new(VecDeque::from(once)),
                switched: StdMutex::new(Vec::new()),
                seen_tools: StdMutex::new(Vec::new()),
                seen_system_prompts: StdMutex::new(Vec::new()),
            }
        }
    }

    impl LlmClient for MockLlm {
        async fn chat_stream(
            &self,
            _session_id: &str,
            messages: &[Message],
            tools: &[ToolDefinition],
            cancel: &CancellationToken,
            on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
        ) -> Result<ChatOutcome> {
            if cancel.is_cancelled() {
                return Err(Cancelled.into());
            }
            self.seen_tools.lock().unwrap().push(
                tools
                    .iter()
                    .map(|t| t.function.name.clone())
                    .collect(),
            );
            if let Some(sys) = messages.first().and_then(|m| m.content.as_deref()) {
                self.seen_system_prompts.lock().unwrap().push(sys.to_string());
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

    fn tool_calls_reply(calls: Vec<(&str, &str, &str)>) -> Result<ChatOutcome> {
        Ok(ChatOutcome {
            message: Message {
                role: "assistant".into(),
                content: None,
                reasoning_content: None,
                tool_calls: Some(
                    calls
                        .into_iter()
                        .map(|(id, name, args)| ToolCall {
                            id: id.into(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: name.into(),
                                arguments: args.into(),
                            },
                        })
                        .collect(),
                ),
                tool_call_id: None,
            },
            usage: None,
        })
    }

    #[tokio::test]
    async fn agent_loop_streams_tools_and_finishes() {
        let dir = make_temp_dir("stream");
        fs::write(dir.join("note.txt"), "hello agent\n").unwrap();

        let mock = MockLlm::with_stream(vec![
            tool_calls_reply(vec![("call_1", "list_dir", r#"{"path":"."}"#)]),
            tool_calls_reply(vec![("call_2", "read_file", r#"{"path":"note.txt"}"#)]),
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
        assert_eq!(agent.history.len(), 7);
        assert_eq!(agent.session_usage().requests, 1);
        assert_eq!(agent.session_usage().prompt_tokens, 500);
        assert_eq!(agent.session_usage().cached_tokens, 200);
        assert!((agent.session_usage().cache_hit_rate().unwrap() - 0.4).abs() < 1e-6);

        fs::remove_dir_all(dir).unwrap();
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
        let sent: Vec<_> = agent.history.messages()[1..]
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
        let roles: Vec<_> = agent.history.messages()[1..]
            .iter()
            .map(|m| m.role.as_str())
            .collect();
        assert_eq!(roles, ["user", "assistant", "tool", "user", "assistant"]);
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn parallel_research_subagents_run_and_report_back() {
        let dir = make_temp_dir("subagents");
        fs::write(dir.join("alpha.txt"), "ALPHA_CONTENT").unwrap();
        fs::write(dir.join("beta.txt"), "BETA_CONTENT").unwrap();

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
                    assert!(tools.iter().all(|t| t.function.name != "spawn_subagent"));
                    if messages.len() == 2 {
                        return tool_calls_reply(vec![(
                            "sub1_read",
                            "read_file",
                            r#"{"path":"alpha.txt"}"#,
                        )]);
                    }
                    return text_reply("sub1 读到 ALPHA_CONTENT");
                }

                if session_id.ends_with("-sub-2") {
                    assert!(tools.iter().all(|t| t.function.name != "spawn_subagent"));
                    if messages.len() == 2 {
                        return tool_calls_reply(vec![(
                            "sub2_read",
                            "read_file",
                            r#"{"path":"beta.txt"}"#,
                        )]);
                    }
                    return text_reply("sub2 读到 BETA_CONTENT");
                }

                if messages.len() == 2 {
                    tool_calls_reply(vec![
                        (
                            "p_1",
                            "spawn_subagent",
                            r#"{"prompt":"读 alpha.txt","role":"research"}"#,
                        ),
                        (
                            "p_2",
                            "spawn_subagent",
                            r#"{"prompt":"读 beta.txt","role":"research"}"#,
                        ),
                    ])
                } else {
                    let final_text = "两个并行子代理均已完成汇报。";
                    on_delta(StreamDelta::Text(final_text));
                    text_reply(final_text)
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
        let mut parallel_labels = Vec::new();
        let mut final_reply = String::new();
        let mut tool_outputs = Vec::new();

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
                    AgentEvent::ParallelProgress { label } => {
                        parallel_labels.push(label.to_string());
                    }
                    AgentEvent::ToolResult { output, .. } => tool_outputs.push(output.to_string()),
                    AgentEvent::TextDelta(s) => final_reply.push_str(s),
                    _ => {}
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        started_ids.sort();
        done_ids.sort();
        assert_eq!(started_ids, vec![1, 2]);
        assert_eq!(done_ids, vec![1, 2]);
        assert_eq!(step_count, 2);
        assert!(!parallel_labels.is_empty());
        assert_eq!(tool_outputs.len(), 2);
        assert!(tool_outputs[0].contains("ALPHA_CONTENT"));
        assert!(tool_outputs[0].contains("trace:"));
        assert!(tool_outputs[0].len() <= subagent::MAX_PARENT_REPORT_BYTES);
        assert!(tool_outputs[1].contains("BETA_CONTENT"));
        assert!(tool_outputs[1].contains("trace:"));
        assert!(tool_outputs[1].len() <= subagent::MAX_PARENT_REPORT_BYTES);
        assert_eq!(final_reply, "两个并行子代理均已完成汇报。");

        // subagents_dir 已加入父代理 ToolBox 只读白名单，可按需点读轨迹文件
        let trace_line = tool_outputs[0]
            .lines()
            .find_map(|l| l.strip_prefix("trace: "))
            .unwrap()
            .trim();
        let read_trace = agent
            .tools
            .execute(
                "read_file",
                &serde_json::json!({ "path": trace_line }).to_string(),
                &cancel,
            )
            .await;
        assert!(!read_trace.starts_with("Error:"), "{read_trace}");

        let _ = fs::remove_dir_all(agent.subagents_dir());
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
        assert_eq!(agent.history.len(), 1);

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn permission_ask_rule_supports_deny_and_session_always_grant() {
        let dir = make_temp_dir("perm_ask");
        let mock = MockLlm::with_stream(vec![
            tool_calls_reply(vec![(
                "call_deny",
                "write_file",
                r#"{"path":"blocked.txt","content":"nope"}"#,
            )]),
            tool_calls_reply(vec![(
                "call_always",
                "write_file",
                r#"{"path":"allowed1.txt","content":"yes1"}"#,
            )]),
            tool_calls_reply(vec![(
                "call_cached",
                "write_file",
                r#"{"path":"allowed2.txt","content":"yes2"}"#,
            )]),
            text_reply("已完成。"),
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
            tool_calls_reply(vec![
                (
                    "call_src",
                    "write_file",
                    r#"{"path":"nope.txt","content":"x"}"#,
                ),
                (
                    "call_plan_doc",
                    "write_file",
                    r##"{"path":".happycode/plans/auth.md","content":"# Auth Plan\n"}"##,
                ),
                (
                    "call_bash",
                    "bash",
                    r#"{"command":"echo plan_check"}"#,
                ),
                (
                    "call_worker",
                    "spawn_subagent",
                    r#"{"prompt":"改代码","role":"worker"}"#,
                ),
            ]),
            text_reply("规划已写入 .happycode/plans/auth.md。"),
            text_reply("已按计划开始实施。"),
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

        agent.set_mode(AgentMode::Build);
        agent
            .run_turn("开始实现", &cancel, |_| {}, |_| ApprovalDecision::Deny)
            .await
            .unwrap();
        let handoff_user_msg = agent
            .history
            .messages()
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
        assert_eq!(agent.active_connection.model, "deepseek-v4-pro");
        assert_eq!(agent.active_connection.base_url, "https://example.com/v1");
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
                tool_calls_reply(vec![("call_1", "read_file", r#"{"path":"a.txt"}"#)]),
                text_reply("已经读完 a.txt。"),
            ],
            vec![text_reply("## 1. 用户核心目标与硬约束\n保留 Build 模式。")],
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
                    assert!(
                        tools
                            .iter()
                            .all(|t| ToolBox::is_read_only_tool(&t.function.name))
                    );
                    if messages.len() == 2 {
                        return tool_calls_reply(vec![(
                            "sub_write",
                            "write_file",
                            r#"{"path":".happycode/plans/sneak.md","content":"x"}"#,
                        )]);
                    }
                    let tool_reply = messages
                        .last()
                        .and_then(|m| m.content.as_deref())
                        .unwrap_or("");
                    return text_reply(&format!("research_saw: {tool_reply}"));
                }

                if session_id.ends_with("-sub-2") {
                    if messages.len() == 2 {
                        return tool_calls_reply(vec![(
                            "worker_rm",
                            "bash",
                            r#"{"command":"rm -rf something"}"#,
                        )]);
                    }
                    let tool_reply = messages
                        .last()
                        .and_then(|m| m.content.as_deref())
                        .unwrap_or("");
                    return text_reply(&format!("worker_saw: {tool_reply}"));
                }

                if messages.len() == 2 {
                    tool_calls_reply(vec![
                        (
                            "call_r",
                            "spawn_subagent",
                            r#"{"prompt":"尝试越权写计划","role":"research"}"#,
                        ),
                        (
                            "call_w",
                            "spawn_subagent",
                            r#"{"prompt":"尝试绕过 rm deny","role":"worker"}"#,
                        ),
                    ])
                } else {
                    text_reply("完成权限隔离验证。")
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
        assert!(
            results[0].contains("角色 `research` 的工具白名单不允许调用 `write_file`"),
            "{results:?}"
        );
        assert!(results[1].contains("权限规则拒绝"), "{results:?}");

        let _ = fs::remove_dir_all(agent.subagents_dir());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn agent_applies_sandbox_config_and_tightens_on_plan_mode_switch() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = PathBuf::from("/var/tmp").join(format!("hac_agent_sb_{nanos}"));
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
            async fn chat_stream(
                &self,
                session_id: &str,
                messages: &[Message],
                _tools: &[ToolDefinition],
                _cancel: &CancellationToken,
                _on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
            ) -> Result<ChatOutcome> {
                let tool_replies = messages.iter().filter(|m| m.role == "tool").count();
                if session_id.contains("-sub-") {
                    if tool_replies == 0 {
                        return tool_calls_reply(vec![(
                            "sub_r",
                            "read_file",
                            r#"{"path":"shared.txt"}"#,
                        )]);
                    }
                    return text_reply("已读最新内容");
                }
                if tool_replies == 0 {
                    return tool_calls_reply(vec![(
                        "main_sub",
                        "spawn_subagent",
                        r#"{"prompt":"read shared.txt","role":"research"}"#,
                    )]);
                }
                text_reply("done")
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

        let read1 = agent
            .tools
            .execute("read_file", r#"{"path":"shared.txt"}"#, &cancel)
            .await;
        assert!(read1.contains("v1 = 1"), "{read1}");
        fs::write(&file, "v2 = 2\n").unwrap();

        agent
            .run_turn("让子代理重读", &cancel, |_| {}, |_| ApprovalDecision::AllowOnce)
            .await
            .unwrap();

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

        let _ = fs::remove_dir_all(agent.subagents_dir());
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn context_length_exceeded_auto_compacts_and_retries_once() {
        let dir = make_temp_dir("ctx_recover");

        struct RetryMock {
            calls: AtomicUsize,
            once_calls: AtomicUsize,
            fail_twice: bool,
        }
        impl LlmClient for RetryMock {
            async fn chat_stream(
                &self,
                _session_id: &str,
                _messages: &[Message],
                _tools: &[ToolDefinition],
                _cancel: &CancellationToken,
                _on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
            ) -> Result<ChatOutcome> {
                unreachable!()
            }
            async fn chat_stream_for(
                &self,
                _session_id: &str,
                _target: Option<&LlmTarget>,
                _messages: &[Message],
                _tools: &[ToolDefinition],
                _cancel: &CancellationToken,
                _on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
                on_retry: &mut (impl FnMut(RetryNotice<'_>) + Send),
            ) -> Result<ChatOutcome> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    on_retry(RetryNotice {
                        attempt: 1,
                        max_attempts: 4,
                        delay_ms: 100,
                        reason: "HTTP 429",
                    });
                    return Err(ContextLengthExceeded("context window full".into()).into());
                }
                if self.fail_twice && n == 1 {
                    return Err(ContextLengthExceeded("still too large".into()).into());
                }
                Ok(ChatOutcome {
                    message: Message::assistant("压缩后成功续跑"),
                    usage: Some(Usage {
                        prompt_tokens: 120,
                        completion_tokens: 10,
                        total_tokens: 130,
                        cached_tokens: 60,
                    }),
                })
            }
            async fn chat_once(
                &self,
                _session_id: &str,
                _messages: &[Message],
                _cancel: &CancellationToken,
            ) -> Result<ChatOutcome> {
                self.once_calls.fetch_add(1, Ordering::SeqCst);
                Ok(ChatOutcome {
                    message: Message::assistant("精简摘要"),
                    usage: Some(Usage {
                        prompt_tokens: 80,
                        completion_tokens: 20,
                        total_tokens: 100,
                        cached_tokens: 0,
                    }),
                })
            }
        }

        // 1) 单次超限：透传 LlmRetry、自动压缩一次并重试成功，累计会话 Token
        let restored = vec![
            Message::user("历史问题 1"),
            Message::assistant("历史回答 1"),
        ];
        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(
            RetryMock {
                calls: AtomicUsize::new(0),
                once_calls: AtomicUsize::new(0),
                fail_twice: false,
            },
            tools,
            AgentOptions::default(),
            None,
            restored,
        );
        let mut saw_retry = false;
        let mut saw_compacted = false;
        agent
            .run_turn(
                "当前新问题",
                &CancellationToken::new(),
                |event| match event {
                    AgentEvent::LlmRetry(n) => {
                        saw_retry = n.attempt == 1 && n.reason == "HTTP 429";
                    }
                    AgentEvent::AutoCompacted { .. } => saw_compacted = true,
                    _ => {}
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();
        assert!(saw_retry);
        assert!(saw_compacted);
        assert_eq!(agent.client.calls.load(Ordering::SeqCst), 2);
        assert_eq!(agent.client.once_calls.load(Ordering::SeqCst), 1);
        assert_eq!(agent.session_usage().requests, 2);
        assert_eq!(agent.session_usage().total_tokens, 230);

        // 2) 二次超限：每步最多压缩重试 1 次，安全报错不死循环
        let restored2 = vec![
            Message::user("历史问题 1"),
            Message::assistant("历史回答 1"),
        ];
        let tools2 = ToolBox::new(dir.clone()).unwrap();
        let mut agent2 = Agent::new(
            RetryMock {
                calls: AtomicUsize::new(0),
                once_calls: AtomicUsize::new(0),
                fail_twice: true,
            },
            tools2,
            AgentOptions::default(),
            None,
            restored2,
        );
        let err = agent2
            .run_turn(
                "仍超限",
                &CancellationToken::new(),
                |_| {},
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap_err();
        assert!(is_context_length_exceeded(&err));
        assert_eq!(agent2.client.calls.load(Ordering::SeqCst), 2);
        assert_eq!(agent2.client.once_calls.load(Ordering::SeqCst), 1);

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn parallel_read_only_tools_preserve_order_and_emit_progress() {
        let dir = make_temp_dir("parallel_reads");
        fs::write(dir.join("first.txt"), "FIRST_FILE_BODY").unwrap();
        fs::write(dir.join("second.txt"), "SECOND_FILE_BODY").unwrap();
        fs::write(dir.join("third.txt"), "THIRD_FILE_BODY").unwrap();

        let mock = MockLlm::with_stream(vec![
            tool_calls_reply(vec![
                ("r1", "read_file", r#"{"path":"first.txt"}"#),
                ("r2", "read_file", r#"{"path":"second.txt"}"#),
                ("r3", "read_file", r#"{"path":"third.txt"}"#),
            ]),
            text_reply("全部已读取"),
        ]);
        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), None, Vec::new());

        let mut progress = Vec::new();
        let mut outputs = Vec::new();
        agent
            .run_turn(
                "并发读三个文件",
                &CancellationToken::new(),
                |event| match event {
                    AgentEvent::ParallelProgress { label } => progress.push(label.to_string()),
                    AgentEvent::ToolResult { output, .. } => outputs.push(output.to_string()),
                    _ => {}
                },
                |_| ApprovalDecision::Deny,
            )
            .await
            .unwrap();

        assert_eq!(progress, vec!["并行执行 3 个只读工具"]);
        assert_eq!(outputs.len(), 3);
        assert!(outputs[0].contains("FIRST_FILE_BODY"));
        assert!(outputs[1].contains("SECOND_FILE_BODY"));
        assert!(outputs[2].contains("THIRD_FILE_BODY"));

        let tool_msgs: Vec<_> = agent
            .history
            .messages()
            .iter()
            .filter(|m| m.role == "tool")
            .collect();
        assert_eq!(
            tool_msgs
                .iter()
                .map(|m| m.tool_call_id.as_deref().unwrap())
                .collect::<Vec<_>>(),
            vec!["r1", "r2", "r3"]
        );

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn hooks_block_pre_tool_inject_post_feedback_and_cap_stop_continuations() {
        let dir = make_temp_dir("hooks");
        let hooks_cfg = FileHooksConfig {
            pre_tool_use: vec![crate::config_file::FileHookRule {
                matcher: "write_file".into(),
                command: "echo '禁止写入受保护目标' >&2; exit 2".into(),
                timeout_secs: Some(5),
                strict: false,
            }],
            post_tool_use: vec![crate::config_file::FileHookRule {
                matcher: "read_file".into(),
                command: "echo 'post_checked_ok'".into(),
                timeout_secs: Some(5),
                strict: false,
            }],
            stop: vec![crate::config_file::FileHookRule {
                matcher: "*".into(),
                command: "echo '仍需补跑测试' >&2; exit 2".into(),
                timeout_secs: Some(5),
                strict: false,
            }],
        };
        fs::write(dir.join("hello.txt"), "hi").unwrap();

        let mock = MockLlm::with_stream(vec![
            tool_calls_reply(vec![
                (
                    "w1",
                    "write_file",
                    r#"{"path":"blocked.txt","content":"nope"}"#,
                ),
                ("r1", "read_file", r#"{"path":"hello.txt"}"#),
            ]),
            text_reply("首次尝试结束"),
            text_reply("第 1 次续跑结束"),
            text_reply("第 2 次续跑结束"),
        ]);

        let tools = ToolBox::new(dir.clone()).unwrap();
        let opts = AgentOptions {
            hooks: HookRunner::new(&hooks_cfg, dir.clone()),
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(mock, tools, opts, None, Vec::new());

        let mut results = Vec::new();
        let mut blocked_events = Vec::new();
        let mut feedback_events = Vec::new();
        let mut finished = false;
        agent
            .run_turn(
                "测试三类钩子",
                &CancellationToken::new(),
                |event| match event {
                    AgentEvent::ToolResult { output, .. } => results.push(output.to_string()),
                    AgentEvent::HookBlocked { event, reason } => {
                        blocked_events.push((event, reason.to_string()));
                    }
                    AgentEvent::HookFeedback { event, preview } => {
                        feedback_events.push((event, preview.to_string()));
                    }
                    AgentEvent::AssistantDone => finished = true,
                    _ => {}
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        assert!(finished);
        assert!(!dir.join("blocked.txt").exists());
        assert_eq!(results.len(), 2);
        assert!(results[0].contains("PreToolUse 钩子阻断"), "{results:?}");
        assert!(
            results[1].contains("<hook-feedback event=\"post_tool_use\">\npost_checked_ok\n</hook-feedback>"),
            "{results:?}"
        );
        assert_eq!(
            blocked_events
                .iter()
                .filter(|(ev, _)| *ev == HookEvent::PreToolUse)
                .count(),
            1
        );
        assert_eq!(
            blocked_events
                .iter()
                .filter(|(ev, _)| *ev == HookEvent::Stop)
                .count(),
            3
        );
        assert!(
            feedback_events
                .iter()
                .any(|(ev, p)| *ev == HookEvent::PostToolUse && p.contains("post_checked_ok"))
        );

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn auto_checkpoint_rewind_scopes_and_fork_messages() {
        let base = make_temp_dir("cp_rewind");
        let work = base.join("work");
        let cp_dir = base.join("checkpoints");
        let sessions_dir = base.join("sessions");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("code.txt"), "v1\n").unwrap();

        let store =
            SessionStore::create(sessions_dir.clone(), "sess_cp".into(), &work, "mock").unwrap();
        let cp_store = CheckpointStore::open(work.clone(), cp_dir).unwrap();

        let mock = MockLlm::with_stream(vec![
            text_reply("第一轮只读完成"),
            tool_calls_reply(vec![
                (
                    "w1",
                    "write_file",
                    r#"{"path":"code.txt","content":"v2\n"}"#,
                ),
                (
                    "w2",
                    "write_file",
                    r#"{"path":"extra.txt","content":"new\n"}"#,
                ),
            ]),
            text_reply("第二轮修改完成"),
        ]);

        let tools = ToolBox::new(work.clone()).unwrap();
        let opts = AgentOptions {
            checkpoints: Some(cp_store),
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(mock, tools, opts, Some(store), Vec::new());
        let cancel = CancellationToken::new();

        agent
            .run_turn("第一轮", &cancel, |_| {}, |_| ApprovalDecision::AllowOnce)
            .await
            .unwrap();
        assert!(agent.list_checkpoints().is_empty());

        let mut created_cps = Vec::new();
        agent
            .run_turn(
                "第二轮修改文件",
                &cancel,
                |event| {
                    if let AgentEvent::CheckpointCreated { id, .. } = event {
                        created_cps.push(id.to_string());
                    }
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        // 每轮仅在首次写前自动打点一次
        assert_eq!(created_cps.len(), 1);
        let cp_id = created_cps[0].clone();
        assert_eq!(agent.list_checkpoints().len(), 1);
        assert_eq!(agent.list_checkpoints()[0].trigger, CheckpointTrigger::TurnPreEdit);
        assert_eq!(agent.list_checkpoints()[0].message_index, 2);
        assert_eq!(fs::read_to_string(work.join("code.txt")).unwrap(), "v2\n");
        assert!(work.join("extra.txt").exists());

        // fork_messages(Some(cp_id)) 只返回该快照绑定的已定局消息切片
        let forked = agent.fork_messages(Some(&cp_id)).unwrap();
        assert_eq!(forked.len(), 2);
        assert_eq!(forked[0].content.as_deref(), Some("第一轮"));

        // 1) FilesOnly：仅回滚文件，对话保留且不追加 rewind
        let files_report = agent.rewind(&cp_id, RewindScope::FilesOnly).await.unwrap();
        assert!(files_report.safety_checkpoint_id.is_some());
        assert_eq!(fs::read_to_string(work.join("code.txt")).unwrap(), "v1\n");
        assert!(!work.join("extra.txt").exists());
        assert_eq!(agent.settled_len(), 7);

        // 恢复成 v2 后验证 ChatOnly：仅回滚对话，文件保留
        fs::write(work.join("code.txt"), "v2\n").unwrap();
        let chat_report = agent.rewind(&cp_id, RewindScope::ChatOnly).await.unwrap();
        assert!(chat_report.safety_checkpoint_id.is_none());
        assert_eq!(fs::read_to_string(work.join("code.txt")).unwrap(), "v2\n");
        assert_eq!(agent.settled_len(), 2);

        // 2) Both：同步回滚文件与对话，会话日志可重放一致
        let both_report = agent.rewind(&cp_id, RewindScope::Both).await.unwrap();
        assert!(both_report.safety_checkpoint_id.is_some());
        assert_eq!(fs::read_to_string(work.join("code.txt")).unwrap(), "v1\n");
        assert_eq!(agent.settled_len(), 2);

        let raw_log = fs::read_to_string(sessions_dir.join("sess_cp.jsonl")).unwrap();
        assert!(raw_log.contains("\"type\":\"rewind\""));
        let (_, _, restored) = SessionStore::open_existing(sessions_dir, "sess_cp").unwrap();
        assert_eq!(restored.len(), 2);

        fs::remove_dir_all(base).unwrap();
    }

    #[tokio::test]
    async fn zero_bloat_when_unconfigured_and_lazy_skills_and_mcp_work() {
        let base = make_temp_dir("skills_mcp");
        let work = base.join("work");
        let home = base.join("home");
        let hac_home = home.join(".happycode");
        let skill_dir = work.join(".happycode/skills/deploy");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: deploy\ndescription: 部署检查清单\n---\nSECRET_SKILL_BODY_12345\n",
        )
        .unwrap();

        // 1) 未配置 Skills / MCP / 自定义角色时，零额外工具与零额外提示词文本
        let empty_mock = MockLlm::with_stream(vec![text_reply("ok")]);
        let empty_tools = ToolBox::new(work.clone()).unwrap();
        let mut empty_agent = Agent::new(
            empty_mock,
            empty_tools,
            AgentOptions::default(),
            None,
            Vec::new(),
        );
        empty_agent
            .run_turn("hi", &CancellationToken::new(), |_| {}, |_| ApprovalDecision::Deny)
            .await
            .unwrap();
        let empty_seen_tools = empty_agent.client.seen_tools.lock().unwrap()[0].clone();
        assert!(empty_seen_tools.iter().all(|t| t != "load_skill"));
        assert!(empty_seen_tools.iter().all(|t| !t.starts_with("mcp_")));
        let empty_sys = empty_agent.client.seen_system_prompts.lock().unwrap()[0].clone();
        assert!(!empty_sys.contains("可用技能"));
        assert!(!empty_sys.contains("自定义子代理角色"));

        // 2) 配置 Skills + 假 stdio MCP 服务器：System Prompt 仅放索引不倾倒正文与 Schema，按需调用生效
        let skills = SkillRegistry::discover_in(&work, &hac_home, &home);
        assert!(!skills.is_empty());

        let mut servers = std::collections::BTreeMap::new();
        let script = r#"
import sys, json
for line in sys.stdin:
    req = json.loads(line)
    mid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"echo","version":"1.0"}}}
    elif method == "tools/list":
        resp = {"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"ping","description":"返回 pong","inputSchema":{"type":"object","properties":{"msg":{"type":"string"}}}}]}}
    elif method == "tools/call":
        msg = req.get("params", {}).get("arguments", {}).get("msg", "")
        resp = {"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":"MCP_PONG:" + msg}]}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
        servers.insert(
            "echo".to_string(),
            crate::config_file::FileMcpServerConfig {
                command: "python3".to_string(),
                args: vec!["-u".to_string(), "-c".to_string(), script.to_string()],
                env: std::collections::BTreeMap::new(),
                cwd: None,
                description: Some("echo test server".to_string()),
                idle_timeout_secs: Some(30),
            },
        );
        let mcp = McpManager::new(FileMcpConfig { servers }, work.clone());

        let mock = MockLlm::with_stream(vec![
            tool_calls_reply(vec![
                ("s1", "load_skill", r#"{"name":"deploy"}"#),
                ("m1", "mcp_list_tools", r#"{}"#),
            ]),
            tool_calls_reply(vec![(
                "m2",
                "mcp_call",
                r#"{"server":"echo","tool":"ping","arguments":{"msg":"ok42"}}"#,
            )]),
            text_reply("完成技能与 MCP 按需调用"),
        ]);
        let tools = ToolBox::new(work.clone()).unwrap();
        let opts = AgentOptions {
            skills,
            mcp: mcp.clone(),
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(mock, tools, opts, None, Vec::new());

        let mut outputs = Vec::new();
        agent
            .run_turn(
                "加载技能并调用 MCP",
                &CancellationToken::new(),
                |event| {
                    if let AgentEvent::ToolResult { output, .. } = event {
                        outputs.push(output.to_string());
                    }
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        let sys_prompt = agent.client.seen_system_prompts.lock().unwrap()[0].clone();
        assert!(sys_prompt.contains("deploy"));
        assert!(!sys_prompt.contains("SECRET_SKILL_BODY_12345"));
        assert!(!sys_prompt.contains("inputSchema"));
        let seen_tools = agent.client.seen_tools.lock().unwrap()[0].clone();
        for name in ["load_skill", "mcp_list_tools", "mcp_tool_schema", "mcp_call"] {
            assert!(seen_tools.iter().any(|t| t == name), "{seen_tools:?}");
        }
        assert_eq!(outputs.len(), 3);
        assert!(outputs[0].contains("SECRET_SKILL_BODY_12345"), "{outputs:?}");
        assert!(outputs[1].contains("echo"), "{outputs:?}");
        assert!(outputs[2].contains("MCP_PONG:ok42"), "{outputs:?}");

        mcp.shutdown_all().await;
        fs::remove_dir_all(base).unwrap();
    }

    #[tokio::test]
    async fn max_turns_and_allowed_tools_are_enforced() {
        let dir = make_temp_dir("limits");
        fs::write(dir.join("x.txt"), "data").unwrap();

        // 1) allowed_tools 裁剪暴露与阻断越界调用
        let allowed: HashSet<String> = ["read_file".to_string()].into_iter().collect();
        let mock = MockLlm::with_stream(vec![
            tool_calls_reply(vec![
                (
                    "w_deny",
                    "write_file",
                    r#"{"path":"evil.txt","content":"nope"}"#,
                ),
                ("r_ok", "read_file", r#"{"path":"x.txt"}"#),
            ]),
            text_reply("结束"),
        ]);
        let tools = ToolBox::new(dir.clone()).unwrap();
        let opts = AgentOptions {
            allowed_tools: Some(allowed),
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(mock, tools, opts, None, Vec::new());

        let mut outputs = Vec::new();
        agent
            .run_turn(
                "测试白名单",
                &CancellationToken::new(),
                |event| {
                    if let AgentEvent::ToolResult { output, .. } = event {
                        outputs.push(output.to_string());
                    }
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();
        assert_eq!(agent.client.seen_tools.lock().unwrap()[0], vec!["read_file"]);
        assert!(!dir.join("evil.txt").exists());
        assert!(outputs[0].contains("白名单"));
        assert!(outputs[1].contains("data"));

        // 2) max_turns 限制最大步数
        let mock2 = MockLlm::with_stream(vec![list_dir_reply("c1"), list_dir_reply("c2")]);
        let tools2 = ToolBox::new(dir.clone()).unwrap();
        let opts2 = AgentOptions {
            max_turns: Some(1),
            ..AgentOptions::default()
        };
        let mut agent2 = Agent::new(mock2, tools2, opts2, None, Vec::new());
        let err = agent2
            .run_turn(
                "超出轮次",
                &CancellationToken::new(),
                |_| {},
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("max_turns = 1"), "{err}");

        // 3) subagent_env 暴露且可被构造
        let env = agent2.subagent_env();
        assert_eq!(env.session_id, agent2.session_id());

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn dispatch_tasks_and_parallel_workers_return_compact_reports() {
        let dir = make_temp_dir("dispatch_dag");

        struct DagMock;
        impl LlmClient for DagMock {
            async fn chat_stream(
                &self,
                session_id: &str,
                messages: &[Message],
                _tools: &[ToolDefinition],
                _cancel: &CancellationToken,
                _on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
            ) -> Result<ChatOutcome> {
                if session_id.contains("-sub-w_a") {
                    if messages.len() == 2 {
                        return tool_calls_reply(vec![(
                            "wa",
                            "write_file",
                            r#"{"path":"a.txt","content":"A"}"#,
                        )]);
                    }
                    return text_reply("worker A done");
                }
                if session_id.contains("-sub-w_b") {
                    if messages.len() == 2 {
                        return tool_calls_reply(vec![(
                            "wb",
                            "write_file",
                            r#"{"path":"b.txt","content":"B"}"#,
                        )]);
                    }
                    return text_reply("worker B done");
                }
                if session_id.contains("-sub-rev") {
                    return text_reply("reviewer checked wave 1");
                }

                let tool_replies = messages.iter().filter(|m| m.role == "tool").count();
                if tool_replies == 0 {
                    let args = serde_json::json!({
                        "tasks": [
                            {
                                "task_id": "w_a",
                                "role": "worker",
                                "prompt": "写 a.txt",
                                "isolation": "owned-paths",
                                "owned_paths": ["a.txt"]
                            },
                            {
                                "task_id": "w_b",
                                "role": "worker",
                                "prompt": "写 b.txt",
                                "isolation": "owned-paths",
                                "owned_paths": ["b.txt"]
                            },
                            {
                                "task_id": "rev",
                                "role": "reviewer",
                                "prompt": "核查结果",
                                "depends_on": ["w_a", "w_b"]
                            }
                        ]
                    })
                    .to_string();
                    return tool_calls_reply(vec![("dt1", "dispatch_tasks", &args)]);
                }
                text_reply("DAG 全部完成")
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
        let mut agent = Agent::new(DagMock, tools, AgentOptions::default(), None, Vec::new());

        let mut progress = Vec::new();
        let mut outputs = Vec::new();
        agent
            .run_turn(
                "执行 DAG 波次",
                &CancellationToken::new(),
                |event| match event {
                    AgentEvent::ParallelProgress { label } => progress.push(label.to_string()),
                    AgentEvent::ToolResult { output, .. } => outputs.push(output.to_string()),
                    _ => {}
                },
                |_| ApprovalDecision::AllowOnce,
            )
            .await
            .unwrap();

        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "A");
        assert_eq!(fs::read_to_string(dir.join("b.txt")).unwrap(), "B");
        assert_eq!(progress.len(), 2, "{progress:?}");
        assert!(progress[0].contains("波次 1/2"), "{progress:?}");
        assert!(progress[1].contains("波次 2/2"), "{progress:?}");
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].contains("waves=2 units=3"), "{outputs:?}");
        assert!(outputs[0].contains("[w_a]"), "{outputs:?}");
        assert!(outputs[0].contains("[w_b]"), "{outputs:?}");
        assert!(outputs[0].contains("[rev]"), "{outputs:?}");
        assert!(outputs[0].contains("trace:"), "{outputs:?}");

        let _ = fs::remove_dir_all(agent.subagents_dir());
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn parallel_read_tools_truly_overlap_and_preserve_order() {
        let dir = make_temp_dir("parallel_mcp_overlap");
        let s1_ready = dir.join("s1.ready");
        let s2_ready = dir.join("s2.ready");

        let make_script = |mine: &Path, other: &Path, tool_name: &str| {
            format!(
                r#"
import sys, json, time, pathlib
mine = pathlib.Path({mine:?})
other = pathlib.Path({other:?})
for line in sys.stdin:
    req = json.loads(line)
    mid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {{"jsonrpc":"2.0","id":mid,"result":{{"protocolVersion":"2024-11-05","capabilities":{{}},"serverInfo":{{"name":{tool_name:?},"version":"1.0"}}}}}}
    elif method == "tools/list":
        mine.write_text("ok")
        deadline = time.time() + 5.0
        while not other.exists() and time.time() < deadline:
            time.sleep(0.01)
        status = "OVERLAPPED" if other.exists() else "SEQUENTIAL"
        resp = {{"jsonrpc":"2.0","id":mid,"result":{{"tools":[{{"name":{tool_name:?},"description":status,"inputSchema":{{"type":"object"}}}}]}}}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
                mine = mine.to_string_lossy(),
                other = other.to_string_lossy(),
                tool_name = tool_name,
            )
        };

        let mut servers = std::collections::BTreeMap::new();
        for (name, mine, other, tool_name) in [
            ("srv_a", &s1_ready, &s2_ready, "tool_a"),
            ("srv_b", &s2_ready, &s1_ready, "tool_b"),
        ] {
            servers.insert(
                name.to_string(),
                crate::config_file::FileMcpServerConfig {
                    command: "python3".to_string(),
                    args: vec![
                        "-u".to_string(),
                        "-c".to_string(),
                        make_script(mine, other, tool_name),
                    ],
                    env: std::collections::BTreeMap::new(),
                    cwd: None,
                    description: Some(name.to_string()),
                    idle_timeout_secs: Some(30),
                },
            );
        }
        let mcp = McpManager::new(FileMcpConfig { servers }, dir.clone());
        let mock = MockLlm::with_stream(vec![
            tool_calls_reply(vec![
                ("m_a", "mcp_list_tools", r#"{"server":"srv_a"}"#),
                ("m_b", "mcp_list_tools", r#"{"server":"srv_b"}"#),
            ]),
            text_reply("ok"),
        ]);
        let tools = ToolBox::new(dir.clone()).unwrap();
        let opts = AgentOptions {
            mcp: mcp.clone(),
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(mock, tools, opts, None, Vec::new());

        let mut outputs = Vec::new();
        agent
            .run_turn(
                "并发查询两个 MCP 目录",
                &CancellationToken::new(),
                |event| {
                    if let AgentEvent::ToolResult { output, .. } = event {
                        outputs.push(output.to_string());
                    }
                },
                |_| ApprovalDecision::Deny,
            )
            .await
            .unwrap();

        assert_eq!(outputs.len(), 2);
        assert!(outputs[0].contains("tool_a") && outputs[0].contains("OVERLAPPED"), "{outputs:?}");
        assert!(outputs[1].contains("tool_b") && outputs[1].contains("OVERLAPPED"), "{outputs:?}");

        mcp.shutdown_all().await;
        fs::remove_dir_all(dir).unwrap();
    }
}
