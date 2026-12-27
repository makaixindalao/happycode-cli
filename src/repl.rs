//! 交互层：REPL 会话状态、斜杠命令分发与单轮对话驱动。
//!
//! 从 `main.rs` 中拆出交互式主循环与命令处理器，避免 `main::run` 演变为巨型上帝函数，
//! 同时将工作流 `Start / Resume / Retry` 收口到单一执行入口消除重复样板。

use anyhow::{Result, bail};
use rustyline::error::ReadlineError;
use std::collections::{HashSet, VecDeque};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command as TokioCommand;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use crate::agent::{Agent, AgentEvent, AgentOptions};
use crate::agents::AgentRoleRegistry;
use crate::checkpoint::{CheckpointStore, RewindScope};
use crate::commands::{BUILTINS, Command, CommandRegistry, ConfigSetting, group_unsent};
use crate::compact::CompactionOutcome;
use crate::composer::Draft;
use crate::config::{Config, Connection, DEFAULT_EFFORT, Saved};
use crate::config_file::default_home_dir;
use crate::hooks::HookRunner;
use crate::inbox::{Inbox, SendMode};
use crate::input::{
    FileIndex, InputBox, SettingRow, edit_settings, select_interactive,
    supports_interactive_selector,
};
use crate::llm::{LlmClient, ModelLimits, OpenAiClient, is_cancelled_error};
use crate::mcp::McpManager;
use crate::memory::{MemoryRecallMode, MemorySourceKind, MemoryStore};
use crate::menu::MenuItem;
use crate::models::{EffortSource, EffortSupport, REASONING_EFFORTS};
use crate::orchestrator::{WorkflowEvent, WorkflowOrchestrator};
use crate::permission::{AgentMode, PLAN_GLOB_PATTERN};
use crate::project::{TrustPrompt, TrustStore};
use crate::screen::{KEY_POLL, Screen, TICK};
use crate::session::{Detached, SessionStore, generate_session_id};
use crate::skills::SkillRegistry;
use crate::status::StatusInfo;
use crate::style::{format_tokens, shorten_home, strip_control};
use crate::switcher::{Activation, Listing, ModelSwitcher};
use crate::tools::ToolBox;
use crate::ui::{self, Notice, StreamRenderer};
use crate::workflow::{
    UnitStatus, WorkflowDef, WorkflowRegistry, WorkflowRunState, WorkflowStore, WorkflowTier,
};
use crate::worktree::WorktreeManager;

/// `!cmd` 本地直跑捕获并保留在内存中的最大字节数（64 KiB）
pub(crate) const MAX_LOCAL_CAPTURE_BYTES: usize = 64 * 1024;
/// `!cmd` 单次读取与无换行刷新分块大小（4 KiB）
pub(crate) const LOCAL_STREAM_CHUNK_BYTES: usize = 4 * 1024;
/// REPL 空闲期间周期性回收过期 MCP 子进程的间隔
pub(crate) const MCP_REAP_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);

/// 单步 REPL 迭代控制流
enum LoopControl {
    Continue,
    Exit,
}

/// 交互式 REPL 会话初始化参数
pub(crate) struct ReplInit {
    pub config: Config,
    pub models: ModelSwitcher,
    pub agent: Agent<OpenAiClient>,
    pub work_dir: PathBuf,
    pub sessions_dir: PathBuf,
    pub workflows_dir: PathBuf,
    pub commands: CommandRegistry,
    pub workflows: WorkflowRegistry,
    pub mcp_handle: McpManager,
    pub screen: Screen,
    pub use_color: bool,
    pub interactive_trust: bool,
    pub roles_declined: bool,
    pub skills_declined: bool,
    pub max_turns: Option<usize>,
    pub allowed_tools: Option<HashSet<String>>,
}

/// 交互式 REPL 运行上下文：集中管理会话期可变状态与命令分发
pub(crate) struct ReplApp {
    config: Config,
    models: ModelSwitcher,
    agent: Agent<OpenAiClient>,
    work_dir: PathBuf,
    sessions_dir: PathBuf,
    current_workflows_dir: PathBuf,
    commands: CommandRegistry,
    workflows: WorkflowRegistry,
    mcp_handle: McpManager,
    screen: Screen,
    input_box: InputBox,
    inbox: Inbox,
    draft: Draft,
    held: VecDeque<String>,
    send_mode: SendMode,
    recall_mode: MemoryRecallMode,
    sandbox_allow_network: bool,
    use_color: bool,
    is_tty: bool,
    interactive_trust: bool,
    roles_declined: bool,
    skills_declined: bool,
    max_turns: Option<usize>,
    allowed_tools: Option<HashSet<String>>,
}

impl ReplApp {
    pub(crate) fn new(mut init: ReplInit) -> Result<Self> {
        let send_mode = init.config.send_mode;
        let recall_mode = init.config.memory_recall;
        let sandbox_allow_network = init.config.sandbox.allow_network.unwrap_or(false);
        let menu = init.screen.menu();
        let mut input_box = InputBox::new(menu, init.agent.mode(), init.use_color)?;
        input_box.set_file_index(FileIndex::new(init.work_dir.clone()));

        let inbox = init.screen.inbox();
        init.agent.set_inbox(inbox.clone());

        Ok(Self {
            config: init.config,
            models: init.models,
            agent: init.agent,
            work_dir: init.work_dir,
            sessions_dir: init.sessions_dir,
            current_workflows_dir: init.workflows_dir,
            commands: init.commands,
            workflows: init.workflows,
            mcp_handle: init.mcp_handle,
            screen: init.screen,
            input_box,
            inbox,
            draft: Draft::default(),
            held: VecDeque::new(),
            send_mode,
            recall_mode,
            sandbox_allow_network,
            use_color: init.use_color,
            is_tty: supports_interactive_selector(),
            interactive_trust: init.interactive_trust,
            roles_declined: init.roles_declined,
            skills_declined: init.skills_declined,
            max_turns: init.max_turns,
            allowed_tools: init.allowed_tools,
        })
    }

    /// 运行主循环，并在退出时可靠清理后台 MCP 回收任务与子进程
    pub(crate) async fn run(mut self) -> Result<()> {
        let reaper_cancel = CancellationToken::new();
        let reaper_task = spawn_mcp_reaper(self.mcp_handle.clone(), reaper_cancel.clone());

        let repl_res = loop {
            match self.step().await {
                Ok(LoopControl::Continue) => {}
                Ok(LoopControl::Exit) => break Ok(()),
                Err(err) => break Err(err),
            }
        };

        warn_if_lost(&mut self.agent, self.use_color);
        reaper_cancel.cancel();
        let _ = reaper_task.await;
        let mcp = self.mcp_handle.clone();
        drop(self);
        mcp.shutdown_all().await;
        repl_res
    }

    fn notice(&self, kind: Notice, text: &str) {
        ui::print_notice(self.use_color, kind, text);
    }

    fn build_status(&self) -> StatusInfo {
        StatusInfo {
            model: self.models.active().model.clone(),
            reasoning_effort: self.models.effort().map(str::to_string),
            used_tokens: self.agent.estimated_context_tokens(),
            context_window: self.agent.context_window(),
            cache_hit_pct: self
                .agent
                .session_usage()
                .cache_hit_rate()
                .map(|r| (r * 100.0).round() as u64),
            mode: self.agent.mode(),
            active_progress: None,
            work_dir: self.work_dir.clone(),
        }
    }

    fn prepare_prompt_state(&mut self) {
        // 还有暂停的内容没处理完时，后来发出的也排在它们后面
        if !self.held.is_empty() {
            hold_unsent(None, &mut self.held, &self.inbox, &mut self.draft);
        }
        while self.draft.is_empty()
            && let Some(next) = self.held.pop_front()
        {
            self.draft = Draft::returned(next);
        }
        let effort_options = effort_items(&self.models.known_efforts(), self.models.effort());
        self.screen
            .menu()
            .set_items(menu_items(&self.commands, &effort_options));
    }

    async fn step(&mut self) -> Result<LoopControl> {
        self.mcp_handle.reap_idle().await;
        self.prepare_prompt_state();

        let mut status = self.build_status();
        let queued = self.inbox.pop_front();
        let from_queue = queued.is_some();
        let input = match queued.map_or_else(
            || self.input_box.read_line(&status, &std::mem::take(&mut self.draft)),
            Ok,
        ) {
            Ok(line) if from_queue => {
                println!("\n{}", ui::format_user_input(self.use_color, &line));
                line
            }
            Ok(line) => {
                // 输入期间可能通过 Tab / Shift+Tab 切换了模式，立刻同步给 Agent 与底栏状态
                self.agent.set_mode(self.input_box.mode());
                status.mode = self.agent.mode();
                line
            }
            Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
                println!("再见！");
                return Ok(LoopControl::Exit);
            }
            Err(err) => return Err(err.into()),
        };

        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Ok(LoopControl::Continue);
        }
        if !from_queue {
            self.input_box.add_history(trimmed);
        }

        if let Some(rest) = trimmed.strip_prefix('!') {
            self.handle_bang_command(rest).await;
            return Ok(LoopControl::Continue);
        }

        let command = match Command::parse(trimmed) {
            Ok(command) => command,
            Err(reason) => {
                self.notice(Notice::Fail, &reason);
                hold_unsent(Some(input), &mut self.held, &self.inbox, &mut self.draft);
                return Ok(LoopControl::Continue);
            }
        };

        if let Some(command) = command {
            return self.dispatch_command(command, input, status).await;
        }

        self.run_user_turn(trimmed, status).await;
        Ok(LoopControl::Continue)
    }

    async fn handle_bang_command(&mut self, rest: &str) {
        let (auto_inject, raw_cmd) = match rest.strip_prefix('+') {
            Some(cmd) => (true, cmd.trim()),
            None => (false, rest.trim()),
        };
        if raw_cmd.is_empty() {
            self.notice(
                Notice::Info,
                "用法：!<命令> 本地直接执行（!+<命令> 直接将输出带入对话上下文）",
            );
            return;
        }
        let cancel = CancellationToken::new();
        let sig_task = spawn_ctrl_c_watcher(cancel.clone());
        let (captured, exit_code, cancelled) = run_local_command(
            raw_cmd,
            &self.work_dir,
            &cancel,
            self.use_color,
            self.screen.cols(),
        )
        .await;
        sig_task.abort();
        self.input_box.refresh_file_index();

        let inject = auto_inject || ui::prompt_inject_local_output(self.use_color);
        if inject {
            let ctx = ui::format_local_command_context(raw_cmd, &captured, exit_code, cancelled);
            self.agent.inject_user_message(ctx);
            self.notice(Notice::Done, "已将命令输出加入对话上下文");
        } else {
            println!();
        }
    }

    async fn dispatch_command(
        &mut self,
        command: Command,
        raw_input: String,
        status: StatusInfo,
    ) -> Result<LoopControl> {
        match command {
            Command::Exit => {
                println!("再见！");
                return Ok(LoopControl::Exit);
            }
            Command::Clear => self.cmd_clear(raw_input),
            Command::Sessions => self.cmd_sessions()?,
            Command::Commands => self.cmd_commands(),
            Command::Mode(mode) => self.cmd_mode(mode),
            Command::Memory => {
                print_memory_overview(&self.agent, self.use_color, self.screen.cols());
            }
            Command::Model(name) if name.is_empty() => {
                self.cmd_model_select().await;
            }
            Command::Model(name) => {
                if !switch_model(
                    &mut self.config,
                    &mut self.models,
                    &mut self.agent,
                    &name,
                    self.use_color,
                )
                .await
                {
                    hold_unsent(Some(raw_input), &mut self.held, &self.inbox, &mut self.draft);
                }
            }
            Command::Effort(arg) => self.cmd_effort(arg, raw_input).await,
            Command::Config(change) => self.cmd_config(change),
            Command::Help => print_help(self.use_color, self.screen.cols(), &self.commands),
            Command::Compact(focus) => self.cmd_compact(focus, status).await,
            Command::Rewind(arg) => self.cmd_rewind(arg).await,
            Command::Fork(arg) => self.cmd_fork(arg),
            Command::Workflow(arg) => self.cmd_workflow(arg, status).await,
            Command::Skills => self.cmd_skills(),
            Command::Mcp => self.cmd_mcp(),
            Command::Agents => self.cmd_agents(),
        }
        Ok(LoopControl::Continue)
    }

    fn cmd_clear(&mut self, raw_input: String) {
        let new_id = generate_session_id();
        let model = &self.models.active().model;
        let new_store = match SessionStore::create(
            self.sessions_dir.clone(),
            new_id,
            &self.work_dir,
            model,
        ) {
            Ok(store) => store,
            Err(err) => {
                self.notice(
                    Notice::Fail,
                    &format!("没能开启新会话，仍在原来的会话里：{err:#}"),
                );
                hold_unsent(Some(raw_input), &mut self.held, &self.inbox, &mut self.draft);
                return;
            }
        };
        let shown_id = new_store.session_id().to_string();
        self.current_workflows_dir = new_store.workflows_dir();
        warn_if_lost(&mut self.agent, self.use_color);
        self.agent.clear_history(Some(new_store));
        self.notice(Notice::Done, &format!("已开启新会话 {shown_id}"));
    }

    fn cmd_sessions(&mut self) -> Result<()> {
        let list = SessionStore::list_sessions(&self.sessions_dir, Some(&self.work_dir), 20)?;
        if list.is_empty() {
            self.notice(
                Notice::Info,
                "当前目录还没有历史会话，发送第一条消息后会自动保存",
            );
            return Ok(());
        }
        let rows: Vec<_> = list
            .iter()
            .map(|item| {
                let current = if item.session_id == self.agent.session_id() {
                    "当前 · "
                } else {
                    ""
                };
                let preview = if item.preview.is_empty() {
                    "暂无对话"
                } else {
                    &item.preview
                };
                (
                    item.session_id.clone(),
                    format!("{current}{} 条 · {preview}", item.message_count),
                )
            })
            .collect();

        if !self.is_tty {
            ui::print_section(self.use_color, "最近会话，用 hac --resume <ID> 恢复");
            ui::print_rows(self.use_color, self.screen.cols(), &rows);
            println!();
            return Ok(());
        }

        let idx = match select_interactive("选择要切换的会话", &rows, self.use_color) {
            Ok(Some(idx)) => idx,
            Ok(None) => {
                self.notice(Notice::Info, "已取消切换会话");
                return Ok(());
            }
            Err(err) => {
                self.notice(Notice::Fail, &format!("会话选择器异常：{err:#}"));
                return Ok(());
            }
        };

        let target_id = &list[idx].session_id;
        if target_id == self.agent.session_id() {
            self.notice(Notice::Info, "已在当前会话中");
            return Ok(());
        }

        match open_or_fork_session(
            &self.sessions_dir,
            target_id,
            &self.work_dir,
            &self.models.active().model,
        ) {
            Ok((new_store, msgs, switch_notice, epoch)) => {
                let next_workflows_dir = new_store.workflows_dir();
                let refreshed_roles = load_roles_with_trust(
                    &self.work_dir,
                    self.interactive_trust,
                    self.use_color,
                    &mut self.roles_declined,
                );
                let refreshed_skills = load_skills_with_trust(
                    &self.work_dir,
                    self.interactive_trust,
                    self.use_color,
                    &mut self.skills_declined,
                );
                warn_if_lost(&mut self.agent, self.use_color);
                if let Err(err) = rebuild_agent_in_place(
                    &mut self.agent,
                    &self.config,
                    &self.work_dir,
                    new_store,
                    msgs,
                    epoch,
                    self.max_turns,
                    self.allowed_tools.clone(),
                    &self.mcp_handle,
                    &self.inbox,
                    refreshed_roles,
                    refreshed_skills,
                ) {
                    self.notice(Notice::Fail, &format!("切换会话失败：{err:#}"));
                } else {
                    self.current_workflows_dir = next_workflows_dir;
                    let msg =
                        switch_notice.unwrap_or_else(|| format!("已切换至会话 {target_id}"));
                    self.notice(Notice::Done, &msg);
                }
            }
            Err(err) => self.notice(Notice::Fail, &format!("打开会话失败：{err:#}")),
        }
        Ok(())
    }

    fn cmd_commands(&self) {
        let list = self.commands.list();
        if list.is_empty() {
            self.notice(
                Notice::Info,
                "还没有自定义命令，可新建 .happycode/commands/<名称>.md（支持 $ARGUMENTS 占位符）",
            );
            return;
        }
        ui::print_section(self.use_color, "自定义命令");
        let rows: Vec<_> = list
            .into_iter()
            .map(|cmd| {
                (
                    format!("/{}", cmd.name),
                    format!("{} · {}", cmd.description, shorten_home(&cmd.source_path)),
                )
            })
            .collect();
        ui::print_rows(self.use_color, self.screen.cols(), &rows);
        println!();
    }

    fn cmd_mode(&mut self, mode: Option<AgentMode>) {
        if let Some(mode) = mode {
            self.agent.set_mode(mode);
            self.notice(Notice::Done, &format!("已切换为 {} 模式", mode.as_str()));
            return;
        }
        ui::print_section(
            self.use_color,
            &format!(
                "权限模式，当前 {}（输入时按 Tab / Shift+Tab 也可切换）",
                self.agent.mode().as_str()
            ),
        );
        let mode_rows = [
            (
                "/mode build".to_string(),
                "构建执行（默认放行读写与命令，受 config.toml 规则约束）".to_string(),
            ),
            (
                "/mode plan".to_string(),
                format!("规划模式（源码禁写，可写 {PLAN_GLOB_PATTERN}，bash 需审批）"),
            ),
        ];
        ui::print_rows(self.use_color, self.screen.cols(), &mode_rows);

        ui::print_section(self.use_color, "当前模式权限策略");
        ui::print_rows(
            self.use_color,
            self.screen.cols(),
            &self.agent.describe_permissions(),
        );

        if let Some(plan_file) = self.agent.active_plan_file() {
            ui::print_section(self.use_color, "当前活跃计划文档");
            ui::print_rows(
                self.use_color,
                self.screen.cols(),
                &[(
                    plan_file.to_string(),
                    "切换至 build 模式时自动提醒执行".to_string(),
                )],
            );
        }

        let grants = self.agent.session_grants();
        if !grants.is_empty() {
            ui::print_section(self.use_color, "本会话动态放行");
            let rows: Vec<_> = grants
                .into_iter()
                .map(|g| (g.key.to_string(), g.scope.to_string()))
                .collect();
            ui::print_rows(self.use_color, self.screen.cols(), &rows);
        }
        println!();
    }

    async fn cmd_model_select(&mut self) {
        let items = model_preset_rows(&self.config, &self.models);
        if !self.is_tty || items.is_empty() {
            print_models(&self.config, &self.models, self.use_color, self.screen.cols());
            return;
        }
        let title = format!("选择模型（当前 {}）", self.models.active().model);
        match select_interactive(&title, &items, self.use_color) {
            Ok(Some(idx)) => {
                if let Some((alias, _)) = items.get(idx) {
                    switch_model(
                        &mut self.config,
                        &mut self.models,
                        &mut self.agent,
                        alias,
                        self.use_color,
                    )
                    .await;
                }
            }
            Ok(None) => {
                print_models(&self.config, &self.models, self.use_color, self.screen.cols());
            }
            Err(err) => {
                self.notice(Notice::Fail, &format!("模型选择器异常：{err:#}"));
                print_models(&self.config, &self.models, self.use_color, self.screen.cols());
            }
        }
    }

    async fn cmd_effort(&mut self, arg: String, raw_input: String) {
        let arg = arg.to_ascii_lowercase();
        let (support, changed) = self.models.refresh(self.agent.client()).await;
        if let Some(activation) = changed {
            apply_activation(&mut self.agent, activation, self.use_color);
        }
        let model = self.models.active().model.clone();
        if arg == DEFAULT_EFFORT || (!arg.is_empty() && support.allows(&arg)) {
            let effort = (arg != DEFAULT_EFFORT).then_some(arg);
            let label = effort.as_deref().unwrap_or("接口默认");
            match self
                .config
                .save_effort(&self.models.active().name, effort.as_deref())
            {
                Ok(path) => self.notice(
                    Notice::Done,
                    &format!("思考等级已设为 {label}，已保存到 {}", shorten_home(&path)),
                ),
                Err(err) => self.notice(
                    Notice::Warn,
                    &format!("思考等级已设为 {label}，但保存失败，仅本次有效：{err:#}"),
                ),
            }
            self.agent
                .set_model_reasoning_effort(&self.models.active().name, effort.clone());
            self.models.set_effort(effort);
            return;
        }

        if !arg.is_empty() {
            let reason = if support.levels.is_empty() {
                format!("{model} 没有可调的思考等级")
            } else {
                let levels = support.levels.join("、");
                format!("{model} 不支持 {arg}，可选 {levels}、{DEFAULT_EFFORT}")
            };
            self.notice(Notice::Fail, &reason);
            hold_unsent(Some(raw_input), &mut self.held, &self.inbox, &mut self.draft);
            return;
        }

        if support.levels.is_empty() {
            self.notice(Notice::Info, &format!("{model} 没有可调的思考等级"));
            return;
        }

        if support.source == EffortSource::Unknown {
            self.notice(
                Notice::Info,
                &format!("接口没有说明 {model} 支持哪些思考等级，以下是常见取值"),
            );
        }
        if self.draft.is_empty() && self.input_box.can_show_menu() {
            self.draft = Draft::from("/effort ".to_string());
        } else {
            ui::print_section(self.use_color, &format!("{model} 的思考等级"));
            let rows: Vec<_> = effort_items(&support, self.models.effort())
                .into_iter()
                .map(|item| (item.command, item.summary))
                .collect();
            ui::print_rows(self.use_color, self.screen.cols(), &rows);
            println!();
        }
    }

    fn cmd_config(&mut self, change: Option<ConfigSetting>) {
        if let Some(change) = change {
            let (what, saved) = apply_setting(
                change,
                &mut self.send_mode,
                &mut self.recall_mode,
                &mut self.sandbox_allow_network,
                &mut self.agent,
                &mut self.config,
            );
            match saved {
                Ok(path) => self.notice(
                    Notice::Done,
                    &format!("{what}，已保存到 {}", shorten_home(&path)),
                ),
                Err(err) => self.notice(Notice::Warn, &format!("{what}，仅本次有效：{err:#}")),
            }
            return;
        }

        if self.is_tty && self.input_box.can_show_menu() {
            let before = (self.send_mode, self.recall_mode, self.sandbox_allow_network);
            let rows = setting_rows(self.send_mode, self.recall_mode, self.sandbox_allow_network);
            let mut results: [Option<(Notice, String)>; 3] = [None, None, None];
            let closed = edit_settings("设置", rows, self.use_color, |row, option| {
                let change = setting_at(row, option)?;
                let (what, saved) = apply_setting(
                    change,
                    &mut self.send_mode,
                    &mut self.recall_mode,
                    &mut self.sandbox_allow_network,
                    &mut self.agent,
                    &mut self.config,
                );
                let warning = saved.err().map(|err| format!("仅本次有效：{err:#}"));
                if let Some(slot) = results.get_mut(row) {
                    *slot = Some(match &warning {
                        Some(warning) => (Notice::Warn, format!("{what}，{warning}")),
                        None => (Notice::Done, what),
                    });
                }
                warning
            });
            let changed = [
                before.0 != self.send_mode,
                before.1 != self.recall_mode,
                before.2 != self.sandbox_allow_network,
            ];
            for ((kind, text), changed) in results
                .into_iter()
                .zip(changed)
                .filter_map(|(r, c)| Some((r?, c)))
            {
                if changed {
                    self.notice(kind, &text);
                }
            }
            if let Err(err) = closed {
                self.notice(Notice::Fail, &format!("设置面板异常：{err:#}"));
            }
            return;
        }

        ui::print_section(self.use_color, "设置");
        let rows: Vec<_> = send_mode_items(self.send_mode)
            .into_iter()
            .chain(recall_mode_items(self.recall_mode))
            .chain(sandbox_network_items(self.sandbox_allow_network))
            .map(|item| (item.command, item.summary))
            .collect();
        ui::print_rows(self.use_color, self.screen.cols(), &rows);
        println!();
    }

    async fn cmd_compact(&mut self, focus: String, status: StatusInfo) {
        let focus = Some(focus.as_str()).filter(|f| !f.is_empty());
        let cancel = CancellationToken::new();
        let sig_task = spawn_ctrl_c_watcher(cancel.clone());
        let live = self
            .screen
            .begin(status, "正在压缩上下文", std::mem::take(&mut self.draft));
        let send_mode = self.send_mode;
        let res = with_live(&self.screen, self.agent.compact(focus, &cancel), |line| {
            accept_line(&mut self.input_box, &self.inbox, line, send_mode, &self.commands);
        })
        .await;
        self.draft = live.finish();
        sig_task.abort();

        if res.is_err() {
            hold_unsent(None, &mut self.held, &self.inbox, &mut self.draft);
        }
        match res {
            Ok(CompactionOutcome::Compacted(info)) => self.notice(
                Notice::Done,
                &format!(
                    "上下文已压缩 {} → {}：摘要 {} 条旧消息，保留 {} 条（涉及读取 {} / 修改 {} 个文件）",
                    format_tokens(info.before_tokens),
                    format_tokens(info.after_tokens),
                    info.summarized_count,
                    info.kept_count,
                    info.read_files.len(),
                    info.modified_files.len(),
                ),
            ),
            Ok(CompactionOutcome::NothingToCompact) => {
                self.notice(Notice::Info, "当前没有适合压缩的新对话内容");
            }
            Ok(CompactionOutcome::SkippedNoGain {
                before_tokens,
                after_tokens,
            }) => self.notice(
                Notice::Info,
                &format!(
                    "压缩后未减小上下文（{} → {}），已保留原对话",
                    format_tokens(before_tokens),
                    format_tokens(after_tokens),
                ),
            ),
            Err(err) if is_cancelled_error(&err) => {
                self.notice(Notice::Warn, "已取消压缩，对话历史不变");
            }
            Err(err) => self.notice(Notice::Fail, &format!("压缩失败，对话历史不变：{err:#}")),
        }
        if let Some(text) = unsaved_text(&self.agent) {
            self.notice(Notice::Warn, &text);
        }
    }

    async fn cmd_rewind(&mut self, arg: String) {
        let (target_opt, scope) = match parse_rewind_args(&arg) {
            Ok(parsed) => parsed,
            Err(err) => {
                self.notice(Notice::Fail, &format!("{err:#}"));
                return;
            }
        };
        let Some(target_id) = self.pick_rewind_target(target_opt, scope) else {
            return;
        };
        let scope = match resolve_rewind_target_and_scope(
            &self.agent,
            &target_id,
            scope,
            self.is_tty,
            self.use_color,
        ) {
            RewindScopeResolution::Selected(s) => s,
            RewindScopeResolution::Cancel => {
                self.notice(Notice::Info, "已取消回滚");
                return;
            }
            RewindScopeResolution::Fail(msg) => {
                self.notice(Notice::Fail, &msg);
                return;
            }
        };

        match self.agent.rewind(&target_id, scope).await {
            Ok(report) => {
                self.input_box.refresh_file_index();
                let scope_label = match scope {
                    RewindScope::ChatOnly => "对话",
                    RewindScope::FilesOnly => "文件",
                    RewindScope::Both => "对话与文件",
                };
                let mut msg = format!("已回滚{scope_label}至 {target_id}");
                if scope != RewindScope::ChatOnly {
                    msg.push_str(&format!(
                        "（恢复 {} 文件 · 删除 {} 文件 · 未变更 {} 文件）",
                        report.restored_files.len(),
                        report.deleted_files.len(),
                        report.unchanged_count
                    ));
                }
                if let Some(safety) = report.safety_checkpoint_id {
                    msg.push_str(&format!("，保护快照 {safety}"));
                }
                self.notice(Notice::Done, &msg);
            }
            Err(err) => self.notice(Notice::Fail, &format!("回滚失败：{err:#}")),
        }
    }

    fn pick_rewind_target(
        &self,
        explicit: Option<String>,
        scope: Option<RewindScope>,
    ) -> Option<String> {
        if explicit.is_some() {
            return explicit;
        }
        let cps = if matches!(scope, Some(RewindScope::ChatOnly | RewindScope::Both)) {
            self.agent.list_checkpoints()
        } else {
            self.agent.list_file_checkpoints()
        };
        if cps.is_empty() {
            self.notice(
                Notice::Info,
                "当前会话暂无可用的 Checkpoint 快照（修改文件前会自动创建）",
            );
            return None;
        }
        let items: Vec<(String, String)> = cps
            .iter()
            .rev()
            .map(|cp| {
                let tag = if !self.agent.is_chat_checkpoint(&cp.id) {
                    "[仅文件] "
                } else {
                    ""
                };
                (
                    cp.id.clone(),
                    format!(
                        "{tag}{} · {} 文件 · 消息 #{}",
                        cp.label, cp.file_count, cp.message_index
                    ),
                )
            })
            .collect();

        if !self.is_tty {
            ui::print_section(
                self.use_color,
                "可用 Checkpoint（用法：/rewind <ID> [--chat|--files|--both]）",
            );
            ui::print_rows(self.use_color, self.screen.cols(), &items);
            println!();
            return None;
        }

        match select_interactive("选择要回滚的 Checkpoint", &items, self.use_color) {
            Ok(Some(idx)) => Some(items[idx].0.clone()),
            Ok(None) => {
                self.notice(Notice::Info, "已取消回滚");
                None
            }
            Err(err) => {
                self.notice(Notice::Fail, &format!("快照选择器异常：{err:#}"));
                None
            }
        }
    }

    fn cmd_fork(&mut self, arg: String) {
        let cp_id = (!arg.trim().is_empty()).then_some(arg.trim());
        let forked_msgs = match self.agent.fork_messages(cp_id) {
            Ok(msgs) => msgs,
            Err(err) => {
                self.notice(Notice::Fail, &format!("准备分叉历史失败：{err:#}"));
                return;
            }
        };
        let origin_id = self.agent.session_id().to_string();
        let count = forked_msgs.len();
        match fork_session_with_archives(
            &self.sessions_dir,
            &origin_id,
            &self.work_dir,
            &self.models.active().model,
            forked_msgs,
        ) {
            Ok((new_store, rewritten_msgs)) => {
                let new_id = new_store.session_id().to_string();
                let next_workflows_dir = new_store.workflows_dir();
                let refreshed_roles = load_roles_with_trust(
                    &self.work_dir,
                    self.interactive_trust,
                    self.use_color,
                    &mut self.roles_declined,
                );
                let refreshed_skills = load_skills_with_trust(
                    &self.work_dir,
                    self.interactive_trust,
                    self.use_color,
                    &mut self.skills_declined,
                );
                warn_if_lost(&mut self.agent, self.use_color);
                if let Err(err) = rebuild_agent_in_place(
                    &mut self.agent,
                    &self.config,
                    &self.work_dir,
                    new_store,
                    rewritten_msgs,
                    Some(0),
                    self.max_turns,
                    self.allowed_tools.clone(),
                    &self.mcp_handle,
                    &self.inbox,
                    refreshed_roles,
                    refreshed_skills,
                ) {
                    self.notice(Notice::Fail, &format!("切入分叉会话失败：{err:#}"));
                } else {
                    self.current_workflows_dir = next_workflows_dir;
                    let msg = match cp_id {
                        Some(cp) => format!(
                            "已从 {origin_id} 的快照 {cp} 分叉为新会话 {new_id}（{count} 条消息）"
                        ),
                        None => format!("已从 {origin_id} 分叉为新会话 {new_id}（{count} 条消息）"),
                    };
                    self.notice(Notice::Done, &msg);
                }
            }
            Err(err) => self.notice(Notice::Fail, &format!("分叉会话失败：{err:#}")),
        }
    }

    async fn cmd_workflow(&mut self, arg: String, status: StatusInfo) {
        let wf_cmd = match parse_workflow_args(&arg) {
            Ok(parsed) => parsed,
            Err(err) => {
                self.notice(Notice::Fail, &format!("{err:#}"));
                return;
            }
        };
        let wf_store = WorkflowStore::new(self.current_workflows_dir.clone());
        match wf_cmd {
            WorkflowCommand::List => self.cmd_workflow_list(&wf_store),
            WorkflowCommand::Start { name, tier, goal } => {
                let Some(def) = self.workflows.get(&name).cloned() else {
                    let names: Vec<&str> = self
                        .workflows
                        .list()
                        .into_iter()
                        .map(|d| d.name.as_str())
                        .collect();
                    self.notice(
                        Notice::Fail,
                        &format!("未知工作流 `{name}`，可选：{}", names.join("、")),
                    );
                    return;
                };
                self.execute_workflow_op(
                    status,
                    &format!("工作流 {name}"),
                    WorkflowOp::Start { goal: &goal, tier },
                    &def,
                    &wf_store,
                )
                .await;
            }
            WorkflowCommand::Resume { run_id } => {
                let Some(target) = self.resolve_workflow_target(&wf_store, run_id.as_deref(), false)
                else {
                    return;
                };
                let Some(def) = self.workflows.get(&target.workflow_name).cloned() else {
                    self.notice(
                        Notice::Fail,
                        &format!(
                            "未找到工作流定义 `{}`，无法续跑 {}",
                            target.workflow_name, target.run_id
                        ),
                    );
                    return;
                };
                self.execute_workflow_op(
                    status,
                    &format!("续跑 {}", target.run_id),
                    WorkflowOp::Resume {
                        run_id: &target.run_id,
                    },
                    &def,
                    &wf_store,
                )
                .await;
            }
            WorkflowCommand::Retry {
                run_id,
                target,
                force,
            } => {
                let Some(state) = self.resolve_workflow_target(&wf_store, run_id.as_deref(), true)
                else {
                    return;
                };
                let Some(def) = self.workflows.get(&state.workflow_name).cloned() else {
                    self.notice(
                        Notice::Fail,
                        &format!(
                            "未找到工作流定义 `{}`，无法重试 {}",
                            state.workflow_name, state.run_id
                        ),
                    );
                    return;
                };
                self.execute_workflow_op(
                    status,
                    &format!("重试 {}", state.run_id),
                    WorkflowOp::Retry {
                        run_id: &state.run_id,
                        target: target.as_deref(),
                        force,
                    },
                    &def,
                    &wf_store,
                )
                .await;
            }
        }
    }

    fn resolve_workflow_target(
        &self,
        wf_store: &WorkflowStore,
        run_id: Option<&str>,
        retry_only: bool,
    ) -> Option<crate::workflow::WorkflowRunState> {
        match resolve_workflow_run(
            wf_store,
            run_id,
            retry_only,
            self.is_tty,
            self.screen.cols(),
            self.use_color,
        ) {
            Ok(state) => state,
            Err(err) => {
                self.notice(Notice::Fail, &format!("{err:#}"));
                None
            }
        }
    }

    fn cmd_workflow_list(&self, wf_store: &WorkflowStore) {
        let defs = self.workflows.list();
        ui::print_section(self.use_color, "可用工作流");
        let rows: Vec<_> = defs
            .into_iter()
            .map(|def| {
                let src = def
                    .source_path
                    .as_deref()
                    .map(shorten_home)
                    .unwrap_or_else(|| "内置".to_string());
                (
                    def.name.clone(),
                    format!(
                        "{} · {} 阶段 · 默认 {} · {src}",
                        def.description,
                        def.stages.len(),
                        def.default_tier.as_str()
                    ),
                )
            })
            .collect();
        ui::print_rows(self.use_color, self.screen.cols(), &rows);

        match wf_store.list_runs() {
            Ok(runs) if !runs.is_empty() => {
                ui::print_section(self.use_color, "当前会话工作流记录");
                let run_rows: Vec<_> = runs
                    .into_iter()
                    .take(10)
                    .map(|r| {
                        let done = r
                            .stages
                            .iter()
                            .filter(|s| {
                                matches!(s.status, UnitStatus::Completed | UnitStatus::Skipped)
                                    && s.approved
                            })
                            .count();
                        let preview = crate::style::fit(&r.task, 40);
                        (
                            r.run_id,
                            format!(
                                "{} ({}) · {} · {done}/{} 阶段 · {preview}",
                                r.workflow_name,
                                r.tier.as_str(),
                                unit_status_label(r.status),
                                r.stages.len(),
                            ),
                        )
                    })
                    .collect();
                ui::print_rows(self.use_color, self.screen.cols(), &run_rows);
            }
            Ok(_) => {}
            Err(err) => self.notice(Notice::Warn, &format!("读取工作流记录失败：{err:#}")),
        }

        ui::print_section(self.use_color, "用法");
        ui::print_rows(
            self.use_color,
            self.screen.cols(),
            &[
                (
                    "/workflow <名称> [--tier auto|fast|standard|parallel] <任务>".to_string(),
                    "启动新工作流".to_string(),
                ),
                (
                    "/workflow resume [run_id]".to_string(),
                    "从检查点或人工门禁续跑".to_string(),
                ),
                (
                    "/workflow retry [run_id] [unit_or_stage] [--force]".to_string(),
                    "重试失败阶段或单元".to_string(),
                ),
            ],
        );
        println!();
    }

    async fn execute_workflow_op(
        &mut self,
        status: StatusInfo,
        label: &str,
        op: WorkflowOp<'_>,
        def: &WorkflowDef,
        wf_store: &WorkflowStore,
    ) {
        let cancel = CancellationToken::new();
        let bg_before = self.agent.snapshot_running_bg();
        let sig_task = spawn_ctrl_c_watcher(cancel.clone());
        let live = self
            .screen
            .begin(status, label, std::mem::take(&mut self.draft));
        let res = with_live(
            &self.screen,
            run_workflow_op(
                op,
                def,
                &mut self.agent,
                wf_store,
                &self.screen,
                self.use_color,
                cancel.clone(),
            ),
            |line| {
                accept_line(
                    &mut self.input_box,
                    &self.inbox,
                    line,
                    SendMode::Queue,
                    &self.commands,
                );
            },
        )
        .await;
        sig_task.abort();
        self.screen.set_stage_progress(None);
        self.screen.set_progress(None);
        self.draft = live.finish();
        self.input_box.mark_file_index_dirty();

        let was_cancelled = cancel.is_cancelled() || res.as_ref().is_err_and(is_cancelled_error);
        if was_cancelled {
            self.agent.kill_bg_since(&bg_before).await;
            self.mcp_handle.shutdown_all().await;
        }
        if should_restore_inbox_after_workflow(&res, was_cancelled) {
            hold_unsent(None, &mut self.held, &self.inbox, &mut self.draft);
        }
        report_workflow_result(self.use_color, res);
        if let Some(text) = unsaved_text(&self.agent) {
            self.notice(Notice::Warn, &text);
        }
    }

    fn cmd_skills(&self) {
        let skills = self.agent.skills().list();
        if skills.is_empty() {
            self.notice(
                Notice::Info,
                "未发现可用技能；可新建 .happycode/skills/<名称>/SKILL.md（兼容 .agents/.claude/.codex）",
            );
        } else {
            ui::print_section(self.use_color, "已发现技能（按需经 load_skill 加载正文）");
            let rows: Vec<_> = skills
                .into_iter()
                .map(|skill| {
                    (
                        skill.name.clone(),
                        format!(
                            "{} · {} · {}",
                            skill.source.label(),
                            skill.description,
                            shorten_home(&skill.path)
                        ),
                    )
                })
                .collect();
            ui::print_rows(self.use_color, self.screen.cols(), &rows);
            println!();
        }
        for warn in &self.agent.skills().notices {
            self.notice(Notice::Warn, warn);
        }
    }

    fn cmd_mcp(&self) {
        let servers = self.agent.mcp().server_summaries();
        if servers.is_empty() {
            self.notice(
                Notice::Info,
                "未配置可信 MCP 服务器；可在 config.toml 添加 [mcp.servers.<名称>]（项目级需 TrustStore 确认）",
            );
            return;
        }
        ui::print_section(
            self.use_color,
            "已配置 MCP 服务器（按需懒启动，仅暴露 3 个元工具）",
        );
        ui::print_rows(self.use_color, self.screen.cols(), &servers);
        println!();
    }

    fn cmd_agents(&self) {
        let roles = self.agent.roles().list();
        ui::print_section(
            self.use_color,
            "子代理角色（支持 ~/.happycode/agents/*.md 与 .happycode/agents/*.md 覆写）",
        );
        let rows: Vec<_> = roles
            .into_iter()
            .map(|role| {
                let access = if role.read_only { "只读" } else { "读写" };
                let model = role.model.as_deref().unwrap_or("继承");
                let src = role
                    .source_path
                    .as_deref()
                    .map(|p| format!(" · {}", shorten_home(p)))
                    .unwrap_or_else(|| " · 内置".to_string());
                (
                    role.name.clone(),
                    format!(
                        "{access} · {} · {} 步 · 模型 {model} · {}{src}",
                        role.isolation.as_str(),
                        role.max_steps,
                        role.description
                    ),
                )
            })
            .collect();
        ui::print_rows(self.use_color, self.screen.cols(), &rows);
        println!();
    }

    async fn run_user_turn(&mut self, trimmed: &str, status: StatusInfo) {
        let prompt_to_send = if let Some(expanded) = expand_if_custom_command(trimmed, &self.commands)
        {
            let name = trimmed.split_whitespace().next().unwrap_or(trimmed);
            println!(
                "{}",
                ui::format_notice(
                    self.use_color,
                    Notice::Info,
                    &format!("已展开自定义命令 {name}")
                )
            );
            expanded
        } else {
            trimmed.to_string()
        };

        let cancel = CancellationToken::new();
        let bg_before = self.agent.snapshot_running_bg();
        let sig_task = spawn_ctrl_c_watcher(cancel.clone());
        let live = self
            .screen
            .begin(status, "思考中", std::mem::take(&mut self.draft));
        let mut renderer = StreamRenderer::new(self.screen.clone(), self.use_color, false);
        renderer.seed_session_usage(self.agent.session_usage());

        let screen_for_approve = self.screen.clone();
        let use_color = self.use_color;
        let send_mode = self.send_mode;
        let turn_res = with_live(
            &self.screen,
            self.agent.run_turn(
                &prompt_to_send,
                &cancel,
                |event| dispatch_event(&mut renderer, event),
                |req| {
                    ui::prompt_approval(
                        &mut screen_for_approve.clone(),
                        use_color,
                        req.name,
                        req.preview,
                        req.grant_key,
                        req.grant_pattern,
                        || cancel.is_cancelled(),
                    )
                },
            ),
            |line| {
                accept_line(&mut self.input_box, &self.inbox, line, send_mode, &self.commands);
            },
        )
        .await;

        sig_task.abort();
        renderer.finish_if_open();
        self.draft = live.finish();
        self.input_box.mark_file_index_dirty();

        match turn_res {
            Ok(None) => {}
            Ok(Some(cut)) => {
                self.notice(Notice::Warn, &format!("回答{cut}，没有说完；可以输入「继续」"));
            }
            Err(err) => {
                let was_cancelled = is_cancelled_error(&err) || cancel.is_cancelled();
                if was_cancelled {
                    self.agent.kill_bg_since(&bg_before).await;
                    self.mcp_handle.shutdown_all().await;
                }
                hold_unsent(None, &mut self.held, &self.inbox, &mut self.draft);
                println!();
                if was_cancelled {
                    self.notice(Notice::Warn, "已中断，已完成的操作仍然有效并保留在对话里");
                } else {
                    self.notice(Notice::Fail, &format!("本轮失败：{err:#}"));
                }
            }
        }
        if let Some(text) = unsaved_text(&self.agent) {
            self.notice(Notice::Warn, &text);
        }
    }
}

/// 后台周期性回收空闲超时 MCP 子进程
fn spawn_mcp_reaper(mcp: McpManager, cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(MCP_REAP_INTERVAL);
        interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
        interval.tick().await;
        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                _ = interval.tick() => {
                    mcp.reap_idle().await;
                }
            }
        }
    })
}

/// 等待任务完成，期间响应键盘输入，并持续推进底栏的转圈与耗时
pub(crate) async fn with_live<T>(
    screen: &Screen,
    task: impl Future<Output = T>,
    mut on_submit: impl FnMut(String),
) -> T {
    let mut task = pin!(task);
    let mut frames = tokio::time::interval(TICK);
    let mut keys = tokio::time::interval(KEY_POLL);
    // 等待审批等长时间占用之后，不补发积压的刷新
    frames.set_missed_tick_behavior(MissedTickBehavior::Delay);
    keys.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            biased;
            output = &mut task => return output,
            _ = keys.tick() => screen.poll_input(&mut on_submit),
            _ = frames.tick() => screen.tick(),
        }
    }
}

/// 收下运行期间发出的一行
pub(crate) fn accept_line(
    input_box: &mut InputBox,
    inbox: &Inbox,
    line: String,
    send_mode: SendMode,
    commands: &CommandRegistry,
) {
    input_box.add_history(&line);
    let prompt = deliverable_prompt(&line, send_mode, commands);
    inbox.push(line, prompt);
}

/// 前一步没有按预期完成时由用户决定下一步：被退回的内容、还没处理的内容和正在输入的草稿
/// 一起暂停，逐条放回输入框
pub(crate) fn hold_unsent(
    rejected: Option<String>,
    held: &mut VecDeque<String>,
    inbox: &Inbox,
    draft: &mut Draft,
) {
    let mut waiting: Vec<_> = rejected
        .into_iter()
        .chain(held.drain(..))
        .chain(inbox.drain())
        .collect();
    if waiting.is_empty() {
        // 只有草稿时留在原处，光标位置不变
        return;
    }
    waiting.push(std::mem::take(draft).into_text());
    *held = group_unsent(waiting).into();
}

pub(crate) fn model_preset_rows(config: &Config, models: &ModelSwitcher) -> Vec<(String, String)> {
    let active_name = &models.active().name;
    config
        .preset_names()
        .map(|alias| {
            let current_mark = if alias == active_name { "（当前）" } else { "" };
            let desc = match config.resolve(alias, None) {
                Ok(profile) => match profile.context_window {
                    Some(window) => format!(
                        "{}{current_mark} · 上下文 {}",
                        profile.model,
                        format_tokens(window)
                    ),
                    None => format!("{}{current_mark}", profile.model),
                },
                Err(_) => "没有可用的 API Key".to_string(),
            };
            (alias.to_string(), desc)
        })
        .collect()
}

pub(crate) fn print_models(config: &Config, models: &ModelSwitcher, use_color: bool, cols: usize) {
    ui::print_section(use_color, &format!("模型，当前 {}", models.active().model));
    let rows: Vec<_> = model_preset_rows(config, models)
        .into_iter()
        .map(|(alias, desc)| (format!("/model {alias}"), desc))
        .collect();
    if rows.is_empty() {
        println!("  /model <模型名> 切换模型；在配置文件中添加 [models.*] 可保存预设");
    } else {
        ui::print_rows(use_color, cols, &rows);
    }
    println!();
}

/// 切换模型，返回是否成功。只有确认下次启动也能用上同一个模型时，才保存为默认
pub(crate) async fn switch_model(
    config: &mut Config,
    models: &mut ModelSwitcher,
    agent: &mut Agent<OpenAiClient>,
    name: &str,
    use_color: bool,
) -> bool {
    let notice = |kind, text: &str| ui::print_notice(use_color, kind, text);
    let profile = match config.resolve(name, Some(&models.active().connection)) {
        Ok(profile) => profile,
        Err(err) => {
            notice(Notice::Fail, &format!("没有切换模型：{err:#}"));
            return false;
        }
    };
    let activation = models.activate(agent.client(), profile, true).await;
    let profile = models.active();
    let switched = format!("已切换为 {}（{}）", profile.model, profile.connection.base_url);
    let (kind, outcome) = match activation.listing {
        // 多半是笔误，保存后会影响下次启动
        Listing::Missing => (Notice::Warn, "但接口的模型列表里没有它，仅本次有效".to_string()),
        // 预设是用户自己写在配置里的，无法核实时照常保存
        Listing::Unknown if !config.is_preset(name) => (
            Notice::Warn,
            "接口没有给出模型列表，无法核实名称，仅本次有效".to_string(),
        ),
        _ => match config.save_model(profile) {
            Ok(Saved::To(path)) => (Notice::Done, format!("已保存到 {}", shorten_home(&path))),
            Ok(Saved::No(reason)) => (Notice::Done, format!("{reason}，仅本次有效")),
            Err(err) => (Notice::Warn, format!("但保存失败，仅本次有效：{err:#}")),
        },
    };
    notice(kind, &format!("{switched}，{outcome}"));
    apply_activation(agent, activation, use_color);
    true
}

pub(crate) fn apply_activation(
    agent: &mut Agent<OpenAiClient>,
    activation: Activation,
    use_color: bool,
) {
    if let Some(effort) = &activation.dropped_effort {
        let text = unsupported_effort_text(&activation.target.model, effort);
        ui::print_notice(use_color, Notice::Warn, &text);
    }
    agent.switch_model_connection(activation.connection, activation.target, activation.limits);
}

pub(crate) fn unsupported_effort_text(model: &str, effort: &str) -> String {
    format!("{model} 不支持思考等级 {effort}，本次改用接口默认值")
}

/// `/effort` 的选项：当前模型支持的等级，加上「由接口决定」
pub(crate) fn effort_items(support: &EffortSupport, current: Option<&str>) -> Vec<MenuItem> {
    if support.levels.is_empty() {
        return Vec::new();
    }
    let describe = |level: &str| {
        REASONING_EFFORTS
            .iter()
            .find(|(name, _)| *name == level)
            .map_or("", |(_, summary)| *summary)
    };
    support
        .levels
        .iter()
        .map(|level| (level.as_str(), describe(level), current == Some(level.as_str())))
        .chain([(DEFAULT_EFFORT, "由接口决定", current.is_none())])
        .map(|(level, summary, current)| MenuItem {
            command: format!("/effort {level}"),
            summary: format!("{summary}{}", if current { "（当前）" } else { "" }),
            current,
        })
        .collect()
}

/// 运行期间发出的一行能否直接送达模型：内置命令与 `!cmd` 须在两轮之间执行，其余取决于发送方式
pub(crate) fn deliverable_prompt(
    line: &str,
    mode: SendMode,
    commands: &CommandRegistry,
) -> Option<String> {
    let is_local = line.trim().starts_with('!') || Command::parse(line) != Ok(None);
    (mode == SendMode::Now && !is_local)
        .then(|| expand_if_custom_command(line, commands).unwrap_or_else(|| line.to_string()))
}

pub(crate) fn send_mode_items(current: SendMode) -> Vec<MenuItem> {
    SendMode::ALL
        .into_iter()
        .map(|mode| {
            let mark = if mode == current { "（当前）" } else { "" };
            MenuItem {
                command: format!("/config send {}", mode.as_str()),
                summary: format!("运行时{}{mark}：{}", mode.label(), mode.summary()),
                current: mode == current,
            }
        })
        .collect()
}

pub(crate) fn recall_mode_items(current: MemoryRecallMode) -> Vec<MenuItem> {
    MemoryRecallMode::ALL
        .into_iter()
        .map(|mode| {
            let mark = if mode == current { "（当前）" } else { "" };
            MenuItem {
                command: format!("/config recall {}", mode.as_str()),
                summary: format!("记忆召回{}{mark}：{}", mode.label(), mode.summary()),
                current: mode == current,
            }
        })
        .collect()
}

pub(crate) fn sandbox_network_items(allow_network: bool) -> Vec<MenuItem> {
    [
        (
            false,
            "off",
            "关闭（仅本机回环）",
            "禁止 bash 子进程访问外网（macOS 放行本机回环；Plan 模式始终禁网）",
        ),
        (
            true,
            "on",
            "允许外网",
            "允许 Build 模式 bash 子进程联网（如 npm install / git push）",
        ),
    ]
    .into_iter()
    .map(|(value, arg, label, summary)| {
        let mark = if value == allow_network { "（当前）" } else { "" };
        MenuItem {
            command: format!("/config network {arg}"),
            summary: format!("沙箱联网：{label}{mark}：{summary}"),
            current: value == allow_network,
        }
    })
    .collect()
}

/// 设置面板的各行，顺序与 `setting_at` 一致
pub(crate) fn setting_rows(
    send_mode: SendMode,
    recall_mode: MemoryRecallMode,
    sandbox_allow_network: bool,
) -> Vec<SettingRow> {
    vec![
        SettingRow {
            label: "运行时输入",
            options: SendMode::ALL
                .map(|mode| (mode.label(), mode.summary()))
                .to_vec(),
            selected: SendMode::ALL
                .iter()
                .position(|mode| *mode == send_mode)
                .unwrap_or(0),
        },
        SettingRow {
            label: "记忆召回",
            options: MemoryRecallMode::ALL
                .map(|mode| (mode.label(), mode.summary()))
                .to_vec(),
            selected: MemoryRecallMode::ALL
                .iter()
                .position(|mode| *mode == recall_mode)
                .unwrap_or(0),
        },
        SettingRow {
            label: "沙箱联网",
            options: vec![
                (
                    "关闭（仅本机回环）",
                    "禁止 bash 子进程访问外网（macOS 放行本机回环；Plan 模式始终禁网）",
                ),
                (
                    "允许外网",
                    "允许 Build 模式 bash 子进程联网（如 npm install / git push）",
                ),
            ],
            selected: usize::from(sandbox_allow_network),
        },
    ]
}

/// 设置面板第 `row` 行的第 `option` 个取值
pub(crate) fn setting_at(row: usize, option: usize) -> Option<ConfigSetting> {
    match row {
        0 => SendMode::ALL.get(option).copied().map(ConfigSetting::Send),
        1 => MemoryRecallMode::ALL
            .get(option)
            .copied()
            .map(ConfigSetting::Recall),
        2 => match option {
            0 => Some(ConfigSetting::SandboxNetwork(false)),
            1 => Some(ConfigSetting::SandboxNetwork(true)),
            _ => None,
        },
        _ => None,
    }
}

/// 让一项设置立即生效并写回配置文件，返回改动说明与写入结果；写不进去时本次仍然有效
pub(crate) fn apply_setting(
    change: ConfigSetting,
    send_mode: &mut SendMode,
    recall_mode: &mut MemoryRecallMode,
    sandbox_allow_network: &mut bool,
    agent: &mut Agent<OpenAiClient>,
    config: &mut Config,
) -> (String, Result<PathBuf>) {
    match change {
        ConfigSetting::Send(mode) => {
            *send_mode = mode;
            let what = format!("运行时发送方式已设为{}", mode.label());
            (what, config.save_send_mode(mode))
        }
        ConfigSetting::Recall(mode) => {
            *recall_mode = mode;
            agent.set_memory_recall_mode(mode);
            let what = format!("记忆召回方式已设为{}", mode.label());
            (what, config.save_memory_recall(mode))
        }
        ConfigSetting::SandboxNetwork(allow) => {
            *sandbox_allow_network = allow;
            config.sandbox.allow_network = Some(allow);
            agent.set_sandbox_allow_network(allow);
            let what = if allow {
                if agent.mode() == AgentMode::Plan {
                    "沙箱联网已设为允许外网（当前 Plan 模式仍保持禁网，切至 Build 后生效）"
                        .to_string()
                } else {
                    "沙箱联网已设为允许外网".to_string()
                }
            } else {
                "沙箱联网已设为关闭（仅本机回环）".to_string()
            };
            (what, config.save_sandbox_allow_network(allow))
        }
    }
}

pub(crate) fn format_memory_welcome(store: &MemoryStore) -> String {
    let base = shorten_home(store.primary_dir());
    let mut compat_kinds: Vec<&str> = Vec::new();
    for loc in store.compat_locations() {
        let label = loc.kind.label();
        if !compat_kinds.contains(&label) {
            compat_kinds.push(label);
        }
    }
    if compat_kinds.is_empty() {
        format!("{base}（召回：{}）", store.recall_mode().as_str())
    } else {
        format!(
            "{base}（兼容只读：{} · 召回：{}）",
            compat_kinds.join("/"),
            store.recall_mode().as_str()
        )
    }
}

pub(crate) fn print_memory_overview(agent: &Agent<OpenAiClient>, use_color: bool, cols: usize) {
    let Some(store) = agent.memory_store() else {
        ui::print_notice(use_color, Notice::Info, "当前会话未启用记忆系统");
        return;
    };

    let recall_desc = match store.recall_model_label() {
        Some(model) => format!(
            "{}（{} · 专用模型 {model}）",
            store.recall_mode().label(),
            store.recall_mode().as_str()
        ),
        None => format!(
            "{}（{}）",
            store.recall_mode().label(),
            store.recall_mode().as_str()
        ),
    };
    ui::print_section(use_color, "项目记忆概览（按需动态召回，不预注入 System Prompt）");
    let mut meta_rows = vec![
        (
            "主目录".to_string(),
            format!("{}（可读写）", shorten_home(store.primary_dir())),
        ),
        ("召回策略".to_string(), format!("{recall_desc} · 用 /config 切换")),
    ];
    for loc in store.compat_locations() {
        let kind_label = match loc.kind {
            MemorySourceKind::HappyCode => "happycode",
            MemorySourceKind::Claude => "Claude 兼容",
            MemorySourceKind::Codex => "Codex 兼容",
            MemorySourceKind::Gemini => "Gemini 兼容",
        };
        meta_rows.push((
            kind_label.to_string(),
            format!("{}（只读）", shorten_home(&loc.path)),
        ));
    }
    ui::print_rows(use_color, cols, &meta_rows);

    let entries = store.scan_entries();
    let recalled = agent.recalled_memory_ids();
    if entries.is_empty() {
        ui::print_notice(
            use_color,
            Notice::Info,
            "暂未扫描到记忆条目；对话中需要跨会话沉淀的内容会自动或按指令写入主目录",
        );
        return;
    }

    const MAX_DISPLAY_ENTRIES: usize = 30;
    ui::print_section(
        use_color,
        &format!(
            "已扫描记忆条目（共 {} 条，本会话已召回 {} 条）",
            entries.len(),
            recalled.len()
        ),
    );
    let rows: Vec<_> = entries
        .iter()
        .take(MAX_DISPLAY_ENTRIES)
        .map(|entry| {
            let mut tags = vec![entry.source.label()];
            if let Some(t) = &entry.mem_type {
                tags.push(t.as_str());
            }
            if recalled.contains(&entry.id) {
                tags.push("已召回");
            }
            (
                entry.name.clone(),
                format!("[{}] {}", tags.join(" · "), entry.description),
            )
        })
        .collect();
    ui::print_rows(use_color, cols, &rows);
    if entries.len() > MAX_DISPLAY_ENTRIES {
        ui::print_notice(
            use_color,
            Notice::Info,
            &format!("其余 {} 条已省略", entries.len() - MAX_DISPLAY_ENTRIES),
        );
    } else {
        println!();
    }
}

/// `/` 菜单的候选：内置命令在前，自定义命令在后（与内置同名的不会被执行，故不列出），
/// 最后是 `/effort` 的选项；`/config` 有自己的设置面板，不在这里逐条列出
pub(crate) fn menu_items(commands: &CommandRegistry, effort_options: &[MenuItem]) -> Vec<MenuItem> {
    let custom = commands
        .list()
        .into_iter()
        .filter(|cmd| BUILTINS.iter().all(|builtin| builtin.name != cmd.name))
        .map(|cmd| (cmd.name.as_str(), cmd.description.as_str()));
    BUILTINS
        .iter()
        .map(|builtin| (builtin.name, builtin.summary))
        .chain(custom)
        .map(|(name, summary)| MenuItem {
            command: format!("/{name}"),
            summary: summary.to_string(),
            current: false,
        })
        .chain(effort_options.iter().cloned())
        .collect()
}

/// 对话即将结束：最后补写一次，仍写不进去就说明会丢失
pub(crate) fn warn_if_lost(agent: &mut Agent<OpenAiClient>, use_color: bool) {
    if let Some(reason) = agent.save_history() {
        let text = format!("这次对话没有完整保存，无法用 --resume 恢复：{reason:#}");
        eprintln!("{}", ui::format_notice(use_color, Notice::Warn, &text));
    }
}

/// 会话没能存入文件时的提示
pub(crate) fn unsaved_text(agent: &Agent<OpenAiClient>) -> Option<String> {
    let reason = agent.save_error()?;
    let next = match reason.is::<Detached>() {
        true => "文件恢复原样之前不再保存",
        false => "之后会自动补写",
    };
    Some(format!("对话没有保存到会话文件，{next}：{reason:#}"))
}

/// 增量 UTF-8 流解码与有界行缓冲：避免非 UTF-8 字节中断读取，也避免无换行巨型输出无限累积内存
pub(crate) struct LocalStreamState {
    carry: Vec<u8>,
    line_buf: String,
}

impl LocalStreamState {
    pub(crate) fn new() -> Self {
        Self {
            carry: Vec::with_capacity(4),
            line_buf: String::new(),
        }
    }

    pub(crate) fn push_bytes(
        &mut self,
        chunk: &[u8],
        emit: &mut impl FnMut(&str, bool),
        capture: &mut impl FnMut(&str),
    ) {
        let mut combined = Vec::with_capacity(self.carry.len() + chunk.len());
        combined.extend_from_slice(&self.carry);
        combined.extend_from_slice(chunk);
        self.carry.clear();

        let mut offset = 0usize;
        while offset < combined.len() {
            match std::str::from_utf8(&combined[offset..]) {
                Ok(valid) => {
                    self.push_text(valid, emit, capture);
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&combined[offset..offset + valid_up_to])
                            .expect("valid_up_to 保证 UTF-8 边界有效");
                        self.push_text(valid, emit, capture);
                        offset += valid_up_to;
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            self.push_text("\u{FFFD}", emit, capture);
                            offset += bad_len;
                        }
                        None => {
                            self.carry.extend_from_slice(&combined[offset..]);
                            break;
                        }
                    }
                }
            }
        }

        // 每次读取后立即刷出已完整解码的无换行内容（仅暂存末尾未闭合 ANSI 转义序列），确保低速进度与就绪提示实时可见
        self.flush_partial(emit, capture);
    }

    fn flush_partial(
        &mut self,
        emit: &mut impl FnMut(&str, bool),
        capture: &mut impl FnMut(&str),
    ) {
        if self.line_buf.is_empty() {
            return;
        }
        let (ready, rest) = split_unterminated_escape(&self.line_buf);
        if ready.is_empty() {
            return;
        }
        let clean = strip_control(ready);
        let tail = rest.to_string();
        if !clean.is_empty() {
            emit(&clean, false);
            capture(&clean);
        }
        self.line_buf = tail;
    }

    fn push_text(
        &mut self,
        text: &str,
        emit: &mut impl FnMut(&str, bool),
        capture: &mut impl FnMut(&str),
    ) {
        for ch in text.chars() {
            if ch == '\n' {
                let clean = strip_control(&self.line_buf);
                emit(&clean, true);
                capture(&clean);
                capture("\n");
                self.line_buf.clear();
            } else {
                self.line_buf.push(ch);
                if self.line_buf.len() >= LOCAL_STREAM_CHUNK_BYTES {
                    let clean = strip_control(&self.line_buf);
                    emit(&clean, false);
                    capture(&clean);
                    self.line_buf.clear();
                }
            }
        }
    }

    pub(crate) fn finish(
        &mut self,
        emit: &mut impl FnMut(&str, bool),
        capture: &mut impl FnMut(&str),
    ) {
        if !self.carry.is_empty() {
            self.carry.clear();
            self.push_text("\u{FFFD}", emit, capture);
        }
        if !self.line_buf.is_empty() {
            let clean = strip_control(&self.line_buf);
            emit(&clean, true);
            capture(&clean);
            capture("\n");
            self.line_buf.clear();
        }
    }
}

pub(crate) fn split_unterminated_escape(s: &str) -> (&str, &str) {
    let Some(esc_pos) = s.rfind('\x1b') else {
        return (s, "");
    };
    let tail = &s[esc_pos..];
    if tail.len() == 1 {
        return (&s[..esc_pos], tail);
    }
    if let Some(rest) = tail.strip_prefix("\x1b[") {
        let terminated = rest.bytes().any(|b| (0x40..=0x7E).contains(&b));
        if !terminated && tail.len() <= 64 {
            return (&s[..esc_pos], tail);
        }
    } else if let Some(rest) = tail.strip_prefix("\x1b]") {
        let terminated = rest.contains('\x07') || rest.contains("\x1b\\");
        if !terminated && tail.len() <= 256 {
            return (&s[..esc_pos], tail);
        }
    }
    (s, "")
}

pub(crate) async fn read_pipe_chunk<R: AsyncRead + Unpin>(
    pipe: &mut Option<R>,
    buf: &mut [u8],
) -> io::Result<usize> {
    match pipe.as_mut() {
        Some(reader) => reader.read(buf).await,
        None => std::future::pending().await,
    }
}

/// `!cmd` / `!+cmd` 本地命令直跑：有界分块流式打印（兼容非 UTF-8 与无换行输出），中断时回收整个进程树
pub(crate) async fn run_local_command(
    command: &str,
    work_dir: &Path,
    cancel: &CancellationToken,
    use_color: bool,
    cols: usize,
) -> (String, Option<i32>, bool) {
    ui::print_local_command_header(use_color, cols, command);
    let mut cmd = if cfg!(unix) {
        let mut c = TokioCommand::new("sh");
        c.arg("-c").arg(command);
        #[cfg(unix)]
        c.process_group(0);
        c
    } else {
        let mut c = TokioCommand::new("cmd");
        c.arg("/C").arg(command);
        c
    };
    cmd.current_dir(work_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("启动命令失败: {err}");
            eprintln!("    {}", strip_control(&msg));
            ui::print_local_command_status(use_color, None, false);
            return (msg, None, false);
        }
    };
    let pid = child.id();

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let mut stdout_state = LocalStreamState::new();
    let mut stderr_state = LocalStreamState::new();
    let mut stdout_buf = [0u8; LOCAL_STREAM_CHUNK_BYTES];
    let mut stderr_buf = [0u8; LOCAL_STREAM_CHUNK_BYTES];
    let mut stdout_done = stdout_pipe.is_none();
    let mut stderr_done = stderr_pipe.is_none();

    let mut captured = String::new();
    let mut truncated = false;
    let mut cancelled = false;
    let mut append_capture = |text: &str| {
        if truncated || text.is_empty() {
            return;
        }
        let remain = MAX_LOCAL_CAPTURE_BYTES.saturating_sub(captured.len());
        if text.len() <= remain {
            captured.push_str(text);
        } else {
            let cut = text.floor_char_boundary(remain);
            captured.push_str(&text[..cut]);
            truncated = true;
            captured.push_str("\n... (本地输出超过 64 KiB，后续内容已省略)\n");
        }
    };

    let mut stdout_at_line_start = true;
    let mut stderr_at_line_start = true;
    let mut emit_stdout = |chunk: &str, newline: bool| {
        if stdout_at_line_start {
            print!("    ");
        }
        if newline {
            println!("{chunk}");
        } else {
            print!("{chunk}");
            let _ = io::stdout().flush();
        }
        stdout_at_line_start = newline;
    };
    let mut emit_stderr = |chunk: &str, newline: bool| {
        if stderr_at_line_start {
            eprint!("    ");
        }
        if newline {
            eprintln!("{chunk}");
        } else {
            eprint!("{chunk}");
            let _ = io::stderr().flush();
        }
        stderr_at_line_start = newline;
    };

    while !stdout_done || !stderr_done {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                cancelled = true;
                crate::tools::terminate_process_tree(pid, &mut child).await;
                break;
            }
            res = read_pipe_chunk(&mut stdout_pipe, &mut stdout_buf), if !stdout_done => {
                match res {
                    Ok(0) | Err(_) => stdout_done = true,
                    Ok(n) => stdout_state.push_bytes(&stdout_buf[..n], &mut emit_stdout, &mut append_capture),
                }
            }
            res = read_pipe_chunk(&mut stderr_pipe, &mut stderr_buf), if !stderr_done => {
                match res {
                    Ok(0) | Err(_) => stderr_done = true,
                    Ok(n) => stderr_state.push_bytes(&stderr_buf[..n], &mut emit_stderr, &mut append_capture),
                }
            }
        }
    }

    stdout_state.finish(&mut emit_stdout, &mut append_capture);
    stderr_state.finish(&mut emit_stderr, &mut append_capture);

    let exit_code = if cancelled {
        None
    } else {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                cancelled = true;
                crate::tools::terminate_process_tree(pid, &mut child).await;
                None
            }
            status = child.wait() => status.ok().and_then(|s| s.code()),
        }
    };

    ui::print_local_command_status(use_color, exit_code, cancelled);
    (captured, exit_code, cancelled)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RewindScopeResolution {
    Selected(RewindScope),
    Cancel,
    Fail(String),
}

pub(crate) fn resolve_rewind_target_and_scope<C: LlmClient>(
    agent: &Agent<C>,
    target_id: &str,
    scope: Option<RewindScope>,
    is_tty: bool,
    use_color: bool,
) -> RewindScopeResolution {
    if !agent.has_checkpoint(target_id) {
        return RewindScopeResolution::Fail(format!("未找到指定快照：{target_id}"));
    }
    if let Some(explicit) = scope {
        return RewindScopeResolution::Selected(explicit);
    }
    if !agent.is_chat_checkpoint(target_id) {
        if is_tty {
            let scope_items = vec![(
                "files".to_string(),
                "仅回滚工作区文件（该快照无有效对话边界，保留对话）".to_string(),
            )];
            match select_interactive("选择回滚范围", &scope_items, use_color) {
                Ok(Some(0)) => RewindScopeResolution::Selected(RewindScope::FilesOnly),
                Ok(_) => RewindScopeResolution::Cancel,
                Err(err) => RewindScopeResolution::Fail(format!("回滚范围选择器异常：{err:#}")),
            }
        } else {
            RewindScopeResolution::Fail("该快照仅支持文件回滚，请显式指定 --files".to_string())
        }
    } else if is_tty {
        let scope_items = vec![
            ("both".to_string(), "同时回滚对话历史与工作区文件".to_string()),
            ("chat".to_string(), "仅回滚对话历史".to_string()),
            ("files".to_string(), "仅回滚工作区文件（保留对话）".to_string()),
        ];
        match select_interactive("选择回滚范围", &scope_items, use_color) {
            Ok(Some(0)) => RewindScopeResolution::Selected(RewindScope::Both),
            Ok(Some(1)) => RewindScopeResolution::Selected(RewindScope::ChatOnly),
            Ok(Some(2)) => RewindScopeResolution::Selected(RewindScope::FilesOnly),
            Ok(_) => RewindScopeResolution::Cancel,
            Err(err) => RewindScopeResolution::Fail(format!("回滚范围选择器异常：{err:#}")),
        }
    } else {
        RewindScopeResolution::Fail(
            "非交互模式下请显式指定回滚范围：--chat、--files 或 --both".to_string(),
        )
    }
}

pub(crate) fn parse_rewind_args(arg: &str) -> Result<(Option<String>, Option<RewindScope>)> {
    let mut id: Option<String> = None;
    let mut scope: Option<RewindScope> = None;
    for token in arg.split_whitespace() {
        let parsed_scope = match token {
            "--chat" => Some(RewindScope::ChatOnly),
            "--files" => Some(RewindScope::FilesOnly),
            "--both" => Some(RewindScope::Both),
            _ => None,
        };
        if let Some(next_scope) = parsed_scope {
            if let Some(prev) = scope
                && prev != next_scope
            {
                bail!("回滚范围参数冲突，只能指定 --chat、--files、--both 之一");
            }
            scope = Some(next_scope);
        } else if token.starts_with('-') {
            bail!("未知参数 `{token}`，用法：/rewind [ID] [--chat|--files|--both]");
        } else if id.is_none() {
            id = Some(token.to_string());
        } else {
            bail!("多余的位置参数 `{token}`，用法：/rewind [ID] [--chat|--files|--both]");
        }
    }
    Ok((id, scope))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WorkflowCommand {
    List,
    Start {
        name: String,
        tier: WorkflowTier,
        goal: String,
    },
    Resume {
        run_id: Option<String>,
    },
    Retry {
        run_id: Option<String>,
        target: Option<String>,
        force: bool,
    },
}

fn parse_workflow_tier(raw: &str) -> Option<WorkflowTier> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Some(WorkflowTier::Auto),
        "fast" => Some(WorkflowTier::Fast),
        "standard" => Some(WorkflowTier::Standard),
        "parallel" => Some(WorkflowTier::Parallel),
        _ => None,
    }
}

/// 从切片开头按字节偏移消费一个空白分隔的 token，返回 `(token, 剩余原始切片)`，
/// 完整保留后续内容中的换行与缩进结构。
fn take_first_token(input: &str) -> Option<(&str, &str)> {
    let trimmed = input.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    let end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
    Some((&trimmed[..end], &trimmed[end..]))
}

pub(crate) fn parse_workflow_args(arg: &str) -> Result<WorkflowCommand> {
    let Some((first, mut rest)) = take_first_token(arg) else {
        return Ok(WorkflowCommand::List);
    };
    match first.to_ascii_lowercase().as_str() {
        "resume" => {
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            if tokens.len() > 1 {
                bail!("用法：/workflow resume [run_id]");
            }
            Ok(WorkflowCommand::Resume {
                run_id: tokens.first().map(|s| (*s).to_string()),
            })
        }
        "retry" => {
            let mut force = false;
            let mut positionals = Vec::new();
            for tok in rest.split_whitespace() {
                if tok == "--force" {
                    force = true;
                } else if tok.starts_with('-') {
                    bail!(
                        "未知参数 `{tok}`，用法：/workflow retry [run_id] [unit_or_stage] [--force]"
                    );
                } else {
                    positionals.push(tok.to_string());
                }
            }
            if positionals.len() > 2 {
                bail!("用法：/workflow retry [run_id] [unit_or_stage] [--force]");
            }
            let run_id = positionals.first().cloned();
            let target = positionals.get(1).cloned();
            if force && target.is_none() {
                bail!("`--force` 需要显式指定目标单元或阶段 ID");
            }
            Ok(WorkflowCommand::Retry {
                run_id,
                target,
                force,
            })
        }
        _ => {
            let name = first.to_ascii_lowercase();
            let mut tier = WorkflowTier::Auto;
            loop {
                let Some((tok, after_tok)) = take_first_token(rest) else {
                    rest = "";
                    break;
                };
                if tok == "--tier" {
                    let Some((raw_tier, after_tier)) = take_first_token(after_tok) else {
                        bail!("`--tier` 缺少取值，可选：auto、fast、standard、parallel");
                    };
                    tier = parse_workflow_tier(raw_tier).ok_or_else(|| {
                        anyhow::anyhow!(
                            "无效的工作流档位 `{raw_tier}`，可选：auto、fast、standard、parallel"
                        )
                    })?;
                    rest = after_tier;
                } else if let Some(raw_tier) = tok.strip_prefix("--tier=") {
                    tier = parse_workflow_tier(raw_tier).ok_or_else(|| {
                        anyhow::anyhow!(
                            "无效的工作流档位 `{raw_tier}`，可选：auto、fast、standard、parallel"
                        )
                    })?;
                    rest = after_tok;
                } else {
                    break;
                }
            }
            let goal = rest.trim().to_string();
            if goal.is_empty() {
                bail!("用法：/workflow {name} [--tier auto|fast|standard|parallel] <任务描述>");
            }
            Ok(WorkflowCommand::Start { name, tier, goal })
        }
    }
}

pub(crate) fn unit_status_label(status: UnitStatus) -> &'static str {
    match status {
        UnitStatus::Pending => "待执行",
        UnitStatus::Running => "运行中",
        UnitStatus::Completed => "已完成",
        UnitStatus::Failed => "失败",
        UnitStatus::Skipped => "已跳过",
    }
}

pub(crate) fn resolve_workflow_run(
    store: &WorkflowStore,
    run_id: Option<&str>,
    only_failed: bool,
    is_tty: bool,
    cols: usize,
    use_color: bool,
) -> Result<Option<WorkflowRunState>> {
    if let Some(id) = run_id {
        return Ok(Some(store.load(id)?));
    }
    let runs: Vec<WorkflowRunState> = store
        .list_runs()?
        .into_iter()
        .filter(|r| {
            if only_failed {
                r.status == UnitStatus::Failed
                    || r.stages.iter().any(|s| s.status == UnitStatus::Failed)
            } else {
                r.status != UnitStatus::Completed || r.stages.iter().any(|s| !s.approved)
            }
        })
        .collect();
    if runs.is_empty() {
        let hint = if only_failed {
            "当前会话没有可重试的失败工作流"
        } else {
            "当前会话没有待续跑的工作流"
        };
        ui::print_notice(use_color, Notice::Info, hint);
        return Ok(None);
    }
    if runs.len() == 1 {
        return Ok(runs.into_iter().next());
    }
    let items: Vec<(String, String)> = runs
        .iter()
        .map(|r| {
            (
                r.run_id.clone(),
                format!(
                    "{} ({}) · {} · {}",
                    r.workflow_name,
                    r.tier.as_str(),
                    unit_status_label(r.status),
                    crate::style::fit(&r.task, 40)
                ),
            )
        })
        .collect();
    if !is_tty {
        let heading = if only_failed {
            "可重试的工作流（用法：/workflow retry <run_id> [unit_or_stage] [--force]）"
        } else {
            "待续跑的工作流（用法：/workflow resume <run_id>）"
        };
        ui::print_section(use_color, heading);
        ui::print_rows(use_color, cols, &items);
        println!();
        return Ok(None);
    }
    match select_interactive(
        if only_failed {
            "选择要重试的工作流"
        } else {
            "选择要续跑的工作流"
        },
        &items,
        use_color,
    )? {
        Some(idx) => Ok(Some(runs[idx].clone())),
        None => {
            ui::print_notice(use_color, Notice::Info, "已取消选择工作流");
            Ok(None)
        }
    }
}

pub(crate) fn handle_workflow_event(
    screen: &Screen,
    use_color: bool,
    active_run_id: &std::sync::Mutex<Option<String>>,
    event: WorkflowEvent<'_>,
) {
    match event {
        WorkflowEvent::RunStarted {
            run_id,
            workflow,
            tier,
        } => {
            *active_run_id
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(run_id.to_string());
            let label = format!("工作流 {workflow} ({})", tier.as_str());
            screen.set_stage_progress(Some(label.clone()));
            screen.set_activity(&label);
            let mut out = screen.clone();
            let _ = writeln!(
                out,
                "\n{}",
                ui::format_notice(
                    use_color,
                    Notice::Info,
                    &format!("启动 {label} · run_id={run_id}")
                )
            );
            let _ = out.flush();
        }
        WorkflowEvent::StageStarted {
            stage_id,
            title,
            index,
            total,
        } => {
            let label = format!("工作流 {}/{total} · {stage_id}", index + 1);
            screen.set_progress(None);
            screen.set_stage_progress(Some(label));
            screen.set_activity(&format!("阶段 {}/{total}：{title}", index + 1));
            let mut out = screen.clone();
            let _ = writeln!(
                out,
                "{}",
                ui::format_notice(
                    use_color,
                    Notice::Info,
                    &format!("阶段 {}/{total}：{stage_id} · {title}", index + 1)
                )
            );
            let _ = out.flush();
        }
        WorkflowEvent::StageGatePrompt {
            stage_id, title, ..
        } => {
            screen.set_progress(None);
            screen.set_stage_progress(Some(format!("等待门禁 {stage_id} · {title}")));
        }
        WorkflowEvent::StageCompleted {
            stage_id,
            ok,
            artifact_path,
        } => {
            screen.set_progress(None);
            let kind = if ok { Notice::Done } else { Notice::Fail };
            let mut msg = format!("阶段 {stage_id} {}", if ok { "已完成" } else { "未完成" });
            if let Some(path) = artifact_path {
                msg.push_str(&format!(" · 产物 {}", shorten_home(path)));
            }
            let mut out = screen.clone();
            let _ = writeln!(out, "{}", ui::format_notice(use_color, kind, &msg));
            let _ = out.flush();
        }
        WorkflowEvent::UnitProgress { stage_id, summary } => {
            screen.set_progress(Some(format!("工作流 {stage_id} · {summary}")));
            screen.set_activity(summary);
        }
        WorkflowEvent::RunCompleted {
            run_id,
            ok,
            summary,
        } => {
            screen.set_progress(None);
            screen.set_stage_progress(None);
            let kind = if ok { Notice::Done } else { Notice::Warn };
            let mut out = screen.clone();
            let _ = writeln!(
                out,
                "{}",
                ui::format_notice(use_color, kind, &format!("{summary}（run_id={run_id}）"))
            );
            let _ = out.flush();
        }
    }
}

pub(crate) enum WorkflowOp<'a> {
    Start {
        goal: &'a str,
        tier: WorkflowTier,
    },
    Resume {
        run_id: &'a str,
    },
    Retry {
        run_id: &'a str,
        target: Option<&'a str>,
        force: bool,
    },
}

pub(crate) fn should_restore_inbox_after_workflow(
    res: &Result<WorkflowRunState>,
    cancelled: bool,
) -> bool {
    cancelled || !matches!(res, Ok(state) if state.status == UnitStatus::Completed)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_workflow_op<C: LlmClient>(
    op: WorkflowOp<'_>,
    def: &WorkflowDef,
    agent: &mut Agent<C>,
    store: &WorkflowStore,
    screen: &Screen,
    use_color: bool,
    cancel: CancellationToken,
) -> Result<WorkflowRunState> {
    let gate_screen = screen.clone();
    let gate_cancel = cancel.clone();
    run_workflow_op_with_gate(
        op,
        def,
        agent,
        store,
        screen,
        use_color,
        cancel,
        move |stage, preview| {
            ui::prompt_workflow_gate(
                &mut gate_screen.clone(),
                use_color,
                &stage.id,
                &stage.title,
                preview,
                || gate_cancel.is_cancelled(),
            )
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_workflow_op_with_gate<C: LlmClient>(
    op: WorkflowOp<'_>,
    def: &WorkflowDef,
    agent: &mut Agent<C>,
    store: &WorkflowStore,
    screen: &Screen,
    use_color: bool,
    cancel: CancellationToken,
    on_gate: impl FnMut(&crate::workflow::WorkflowStageDef, &str) -> crate::orchestrator::GateDecision
        + Send,
) -> Result<WorkflowRunState> {
    let initial_run_id = match op {
        WorkflowOp::Start { .. } => None,
        WorkflowOp::Resume { run_id } | WorkflowOp::Retry { run_id, .. } => {
            Some(run_id.to_string())
        }
    };
    let active_run_id = Arc::new(std::sync::Mutex::new(initial_run_id));
    let event_run_id = Arc::clone(&active_run_id);
    let main_run_id = Arc::clone(&active_run_id);
    let env = agent.subagent_env();
    let event_screen = screen.clone();
    let turn_screen = screen.clone();

    let on_event = move |event: WorkflowEvent<'_>| {
        handle_workflow_event(&event_screen, use_color, &event_run_id, event);
    };
    let on_main = async move |_stage: &crate::workflow::WorkflowStageDef,
                              prompt: &str,
                              stage_cancel: CancellationToken| {
        // 临时向主 Agent 开放当前 run 的 artifacts 只读目录，阶段结束后无论成功/失败/取消一律恢复
        let temp_artifacts_dir = main_run_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_deref()
            .and_then(|rid| store.artifacts_dir(rid).ok());
        let prev_read_dirs = temp_artifacts_dir.map(|dir| agent.add_extra_read_dir(dir));

        let mut renderer = StreamRenderer::new(turn_screen.clone(), use_color, false);
        renderer.seed_session_usage(agent.session_usage());
        let res = agent
            .run_turn_isolated(
                prompt,
                &stage_cancel,
                |event| dispatch_event(&mut renderer, event),
                |req| {
                    ui::prompt_approval(
                        &mut turn_screen.clone(),
                        use_color,
                        req.name,
                        req.preview,
                        req.grant_key,
                        req.grant_pattern,
                        || stage_cancel.is_cancelled(),
                    )
                },
            )
            .await;
        renderer.finish_if_open();
        if let Some(prev) = prev_read_dirs {
            agent.restore_extra_read_dirs(prev);
        }
        res?;
        Ok(agent.last_assistant_text().unwrap_or("").to_string())
    };

    match op {
        WorkflowOp::Start { goal, tier } => {
            WorkflowOrchestrator::start_run(
                def, goal, tier, &env, store, cancel, on_event, on_gate, on_main,
            )
            .await
        }
        WorkflowOp::Resume { run_id } => {
            WorkflowOrchestrator::resume_run(
                run_id, def, &env, store, cancel, on_event, on_gate, on_main,
            )
            .await
        }
        WorkflowOp::Retry {
            run_id,
            target,
            force: true,
        } => {
            WorkflowOrchestrator::retry_run_force(
                run_id,
                target.unwrap_or(""),
                def,
                &env,
                store,
                cancel,
                on_event,
                on_gate,
                on_main,
            )
            .await
        }
        WorkflowOp::Retry {
            run_id,
            target,
            force: false,
        } => {
            WorkflowOrchestrator::retry_run(
                run_id, target, def, &env, store, cancel, on_event, on_gate, on_main,
            )
            .await
        }
    }
}

pub(crate) fn report_workflow_result(use_color: bool, res: Result<WorkflowRunState>) {
    match res {
        Ok(_) => {}
        Err(err) if is_cancelled_error(&err) => {
            ui::print_notice(
                use_color,
                Notice::Warn,
                "工作流已中断，状态已持久化，可稍后 resume",
            );
        }
        Err(err) => {
            ui::print_notice(use_color, Notice::Fail, &format!("工作流执行失败：{err:#}"));
        }
    }
}

struct ForkCleanupGuard {
    paths: Vec<PathBuf>,
    armed: bool,
}

impl ForkCleanupGuard {
    fn new(paths: Vec<PathBuf>) -> Self {
        Self { paths, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ForkCleanupGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for path in &self.paths {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

/// 用同一份归档复制/引用改写校验逻辑分叉当前会话（支持同目录 `/fork` 与跨目录恢复）
pub(crate) fn fork_session_with_archives(
    sessions_dir: &Path,
    origin_id: &str,
    work_dir: &Path,
    model: &str,
    msgs: Vec<crate::llm::Message>,
) -> Result<(SessionStore, Vec<crate::llm::Message>)> {
    let new_id = generate_session_id();
    let new_pastes = sessions_dir.join(format!("{new_id}_pastes"));
    let new_subagents = sessions_dir.join(format!("{new_id}_subagents"));
    let new_outputs = sessions_dir.join(format!("{new_id}_outputs"));
    let mut cleanup = ForkCleanupGuard::new(vec![
        new_pastes.clone(),
        new_subagents.clone(),
        new_outputs.clone(),
    ]);

    let target_dirs = [
        (sessions_dir.join(format!("{origin_id}_pastes")), new_pastes),
        (
            sessions_dir.join(format!("{origin_id}_subagents")),
            new_subagents,
        ),
        (
            sessions_dir.join(format!("{origin_id}_outputs")),
            new_outputs,
        ),
    ];
    let replacements = archive_dir_replacements(&target_dirs);
    for (src, dst) in &target_dirs {
        copy_dir_rewriting_refs(src, dst, &replacements)?;
    }

    let rewritten_msgs: Vec<crate::llm::Message> = msgs
        .into_iter()
        .map(|msg| rewrite_message_archive_refs(msg, &replacements))
        .collect();
    let new_dir_strs: Vec<String> = target_dirs
        .iter()
        .map(|(_, dst)| dst.to_string_lossy().into_owned())
        .collect();
    ensure_forked_archive_refs_exist(&rewritten_msgs, &new_dir_strs)?;

    let (forked, archived_msgs) = SessionStore::fork_with_messages(
        sessions_dir.to_path_buf(),
        new_id,
        work_dir,
        model,
        &rewritten_msgs,
    )?;
    cleanup.disarm();
    Ok((forked, archived_msgs))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rebuild_agent_in_place(
    agent: &mut Agent<OpenAiClient>,
    config: &Config,
    work_dir: &Path,
    new_store: SessionStore,
    msgs: Vec<crate::llm::Message>,
    history_epoch: Option<u64>,
    max_turns: Option<usize>,
    allowed_tools: Option<HashSet<String>>,
    mcp_handle: &McpManager,
    inbox: &Inbox,
    roles: AgentRoleRegistry,
    skills: SkillRegistry,
) -> Result<()> {
    let active_mode = agent.mode();
    let active_target = agent.client().active_target();
    let active_limits = agent.model_limits();
    let active_connection = agent.active_connection().clone();
    let new_client = OpenAiClient::new(active_target)?;
    let sandbox_policy = crate::sandbox::SandboxPolicy::from_config(
        &config.sandbox,
        active_mode,
        work_dir.to_path_buf(),
        None,
    );
    let new_tools = ToolBox::with_sandbox_policy(work_dir.to_path_buf(), sandbox_policy)?;
    let memory = agent.memory_store().cloned();
    let new_opts = build_agent_options_with(
        config,
        work_dir,
        &new_store,
        active_limits,
        active_mode,
        history_epoch,
        max_turns,
        allowed_tools,
        Some(mcp_handle.clone()),
        Some(active_connection),
        memory,
        roles,
        skills,
    );
    let mut new_agent = Agent::new(new_client, new_tools, new_opts, Some(new_store), msgs);
    new_agent.set_inbox(inbox.clone());
    *agent = new_agent;
    Ok(())
}

pub(crate) fn expand_if_custom_command(input: &str, commands: &CommandRegistry) -> Option<String> {
    let without_slash = input.strip_prefix('/')?;
    let mut parts = without_slash.splitn(2, char::is_whitespace);
    let name = parts.next()?.trim();
    let args = parts.next().unwrap_or("").trim();
    commands.expand(name, args)
}

fn same_work_dir(stored: &str, current: &Path) -> bool {
    let stored_path = Path::new(stored);
    if stored_path == current {
        return true;
    }
    match (stored_path.canonicalize(), current.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

pub(crate) type ResolvedSession = (
    SessionStore,
    Vec<crate::llm::Message>,
    Option<String>,
    Option<u64>,
);

pub(crate) fn open_or_fork_session(
    sessions_dir: &Path,
    target_id: &str,
    work_dir: &Path,
    model: &str,
) -> Result<ResolvedSession> {
    let (store, meta, msgs, version) =
        SessionStore::open_existing_with_version(sessions_dir.to_path_buf(), target_id)?;
    let count = msgs.len();
    if same_work_dir(&meta.work_dir, work_dir) {
        return Ok((
            store,
            msgs,
            Some(format!("已恢复会话 {target_id}（{count} 条活跃消息）")),
            Some(version),
        ));
    }

    let count = msgs.len();
    let (forked, rewritten_msgs) =
        fork_session_with_archives(sessions_dir, target_id, work_dir, model, msgs)?;
    let new_id = forked.session_id().to_string();
    let notice = format!(
        "原会话 {target_id} 属于 {}，与当前目录 {} 不一致；已 fork 为新会话 {new_id}（{count} 条活跃消息），已复制历史归档并启用独立文件快照",
        meta.work_dir,
        work_dir.display()
    );
    Ok((forked, rewritten_msgs, Some(notice), Some(0)))
}

fn archive_dir_replacements(target_dirs: &[(PathBuf, PathBuf); 3]) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for (src, dst) in target_dirs {
        let dst_str = dst.to_string_lossy().into_owned();
        let src_str = src.to_string_lossy().into_owned();
        if !pairs.iter().any(|(old, _)| old == &src_str) {
            pairs.push((src_str, dst_str.clone()));
        }
        // 当源归档目录缺失时回退规范化父目录 + 文件名，确保 /var -> /private/var 等别名仍能改写并被校验
        let canon_opt = src.canonicalize().ok().or_else(|| {
            src.parent()
                .and_then(|p| p.canonicalize().ok())
                .and_then(|p| src.file_name().map(|n| p.join(n)))
        });
        if let Some(canon) = canon_opt {
            let canon_str = canon.to_string_lossy().into_owned();
            if !pairs.iter().any(|(old, _)| old == &canon_str) {
                pairs.push((canon_str, dst_str));
            }
        }
    }
    // 按前缀长度降序排序，避免短前缀抢先匹配
    pairs.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
    pairs
}

fn rewrite_archive_refs_in_str(text: &str, replacements: &[(String, String)]) -> Option<String> {
    let mut current: Option<String> = None;
    for (old, new) in replacements {
        if old.is_empty() {
            continue;
        }
        let source = current.as_deref().unwrap_or(text);
        if source.contains(old.as_str()) {
            current = Some(source.replace(old.as_str(), new.as_str()));
        }
    }
    current
}

fn rewrite_message_archive_refs(
    mut msg: crate::llm::Message,
    replacements: &[(String, String)],
) -> crate::llm::Message {
    if let Some(content) = msg.content.as_mut()
        && let Some(updated) = rewrite_archive_refs_in_str(content, replacements)
    {
        *content = updated;
    }
    if let Some(tool_calls) = msg.tool_calls.as_mut() {
        for call in tool_calls {
            if let Some(updated) =
                rewrite_archive_refs_in_str(&call.function.arguments, replacements)
            {
                call.function.arguments = updated;
            }
        }
    }
    msg
}

fn copy_dir_rewriting_refs(
    src: &Path,
    dst: &Path,
    replacements: &[(String, String)],
) -> Result<()> {
    let meta = match std::fs::symlink_metadata(src) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    if !meta.file_type().is_dir() {
        return Ok(());
    }
    std::fs::create_dir_all(dst)?;
    for entry_res in std::fs::read_dir(src)? {
        let entry = entry_res?;
        let src_path = entry.path();
        let entry_meta = std::fs::symlink_metadata(&src_path)?;
        let dst_path = dst.join(entry.file_name());
        if entry_meta.file_type().is_symlink() {
            tracing::warn!(
                path = %src_path.display(),
                "跨目录 fork 跳过归档目录中的软链接"
            );
            continue;
        }
        if entry_meta.file_type().is_dir() {
            copy_dir_rewriting_refs(&src_path, &dst_path, replacements)?;
        } else if entry_meta.file_type().is_file() {
            let bytes = std::fs::read(&src_path)?;
            match std::str::from_utf8(&bytes) {
                Ok(text) => {
                    if let Some(rewritten) = rewrite_archive_refs_in_str(text, replacements) {
                        std::fs::write(&dst_path, rewritten.as_bytes())?;
                    } else {
                        std::fs::write(&dst_path, &bytes)?;
                    }
                }
                Err(_) => {
                    std::fs::write(&dst_path, &bytes)?;
                }
            }
        }
    }
    Ok(())
}

fn is_archive_ref_terminator(c: char) -> bool {
    c.is_whitespace()
        || c.is_control()
        || matches!(
            c,
            '"' | '\''
                | '`'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '<'
                | '>'
                | ','
                | ';'
                | ':'
                | '*'
                | '?'
                | '|'
                | '（'
                | '）'
                | '【'
                | '】'
                | '「'
                | '」'
                | '『'
                | '』'
                | '《'
                | '》'
                | '，'
                | '。'
                | '；'
                | '：'
                | '、'
                | '“'
                | '”'
                | '‘'
                | '’'
        )
        || (cfg!(unix) && c == '\\')
}

fn extract_archive_refs_from_text(text: &str, new_dir_strs: &[String]) -> Result<Vec<PathBuf>> {
    let mut refs = Vec::new();
    for prefix in new_dir_strs {
        if prefix.is_empty() {
            continue;
        }
        let mut offset = 0usize;
        while let Some(pos) = text[offset..].find(prefix.as_str()) {
            let start = offset + pos;
            let after_prefix = start + prefix.len();
            let Some(next_ch) = text[after_prefix..].chars().next() else {
                break;
            };
            if next_ch != '/' && next_ch != std::path::MAIN_SEPARATOR {
                offset = after_prefix;
                continue;
            }
            let rel_start = after_prefix + next_ch.len_utf8();
            let rest = &text[rel_start..];
            let end_rel = rest.find(is_archive_ref_terminator).unwrap_or(rest.len());
            let raw_rel = rest[..end_rel].trim_end_matches('.');
            let clean_rel = raw_rel.trim_start_matches(['/', std::path::MAIN_SEPARATOR]);
            if !clean_rel.is_empty() {
                let rel_path = Path::new(clean_rel);
                if rel_path
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir))
                {
                    bail!(
                        "跨目录 fork 校验失败：归档引用包含非法上级路径: {prefix}/{clean_rel}"
                    );
                }
                refs.push(Path::new(prefix).join(clean_rel));
            }
            offset = rel_start + end_rel;
        }
    }
    Ok(refs)
}

fn extract_archive_refs_from_json_value(
    value: &serde_json::Value,
    new_dir_strs: &[String],
    out: &mut Vec<PathBuf>,
) -> Result<()> {
    match value {
        serde_json::Value::String(s) => {
            out.extend(extract_archive_refs_from_text(s, new_dir_strs)?);
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                extract_archive_refs_from_json_value(item, new_dir_strs, out)?;
            }
        }
        serde_json::Value::Object(map) => {
            for item in map.values() {
                extract_archive_refs_from_json_value(item, new_dir_strs, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn extract_archive_refs_from_file_text(
    text: &str,
    new_dir_strs: &[String],
) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let trimmed_all = text.trim();
    if (trimmed_all.starts_with('{') || trimmed_all.starts_with('['))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed_all)
    {
        extract_archive_refs_from_json_value(&val, new_dir_strs, &mut out)?;
        return Ok(out);
    }
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            extract_archive_refs_from_json_value(&val, new_dir_strs, &mut out)?;
        } else {
            out.extend(extract_archive_refs_from_text(line, new_dir_strs)?);
        }
    }
    Ok(out)
}

fn ensure_forked_archive_refs_exist(
    msgs: &[crate::llm::Message],
    new_dir_strs: &[String],
) -> Result<()> {
    let allowed_canon_dirs: Vec<PathBuf> = new_dir_strs
        .iter()
        .filter_map(|d| Path::new(d).canonicalize().ok())
        .collect();
    let mut queue = VecDeque::new();
    for msg in msgs {
        if let Some(content) = msg.content.as_deref() {
            queue.extend(extract_archive_refs_from_text(content, new_dir_strs)?);
        }
        if let Some(tool_calls) = msg.tool_calls.as_deref() {
            for call in tool_calls {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&call.function.arguments)
                {
                    let mut nested = Vec::new();
                    extract_archive_refs_from_json_value(&val, new_dir_strs, &mut nested)?;
                    queue.extend(nested);
                } else {
                    queue.extend(extract_archive_refs_from_text(
                        &call.function.arguments,
                        new_dir_strs,
                    )?);
                }
            }
        }
    }

    let mut visited = HashSet::new();
    while let Some(path) = queue.pop_front() {
        let meta = std::fs::symlink_metadata(&path).map_err(|_| {
            anyhow::anyhow!(
                "跨目录 fork 校验失败：引用的归档文件缺失或不可访问: {}",
                path.display()
            )
        })?;
        if !meta.file_type().is_file() {
            bail!(
                "跨目录 fork 校验失败：引用的归档文件不是普通文件（可能为软链接或目录）: {}",
                path.display()
            );
        }
        let canon = path.canonicalize().map_err(|err| {
            anyhow::anyhow!(
                "跨目录 fork 校验失败：无法规范化归档路径 {}: {err}",
                path.display()
            )
        })?;
        if !allowed_canon_dirs.iter().any(|dir| canon.starts_with(dir)) {
            bail!(
                "跨目录 fork 校验失败：引用的归档路径越出新会话归档目录: {}",
                path.display()
            );
        }
        if !visited.insert(canon.clone()) {
            continue;
        }
        let bytes = std::fs::read(&canon)?;
        if let Ok(text) = std::str::from_utf8(&bytes) {
            queue.extend(extract_archive_refs_from_file_text(text, new_dir_strs)?);
        }
    }
    Ok(())
}

pub(crate) fn load_commands_with_trust(
    work_dir: &Path,
    interactive_trust: bool,
    use_color: bool,
) -> CommandRegistry {
    let trust_path = default_home_dir().join("trust.json");
    let mut trust = match TrustStore::load(trust_path) {
        Ok(store) => store,
        Err(err) => {
            tracing::warn!(error = %err, "读取信任记录失败，跳过项目级自定义命令");
            let mut empty = TrustStore::default();
            return CommandRegistry::load_with_trust(work_dir, &mut empty, &mut |_| None);
        }
    };
    CommandRegistry::load_with_trust(work_dir, &mut trust, &mut |prompt| {
        interactive_trust
            .then(|| prompt_trust_resource(use_color, "项目级自定义命令", "自定义命令", prompt))
    })
}

pub(crate) fn load_skills_with_trust(
    work_dir: &Path,
    interactive_trust: bool,
    use_color: bool,
    skills_declined: &mut bool,
) -> SkillRegistry {
    let trust_path = default_home_dir().join("trust.json");
    let mut trust = match TrustStore::load(trust_path) {
        Ok(store) => store,
        Err(err) => {
            tracing::warn!(error = %err, "读取信任记录失败，跳过项目级技能");
            let mut empty = TrustStore::default();
            return SkillRegistry::discover_with_trust(work_dir, &mut empty, &mut |_| None);
        }
    };
    let already_declined = *skills_declined;
    let mut declined_now = false;
    let registry = SkillRegistry::discover_with_trust(work_dir, &mut trust, &mut |prompt| {
        if already_declined {
            return Some(false);
        }
        if !interactive_trust {
            declined_now = true;
            return None;
        }
        let approved = prompt_trust_resource(use_color, "项目级技能", "技能定义", prompt);
        if !approved {
            declined_now = true;
        }
        Some(approved)
    });
    if declined_now {
        *skills_declined = true;
    }
    registry
}

pub(crate) fn load_workflows_with_trust(
    work_dir: &Path,
    interactive_trust: bool,
    use_color: bool,
) -> WorkflowRegistry {
    let mut prompt_fn = |prompt: TrustPrompt<'_>| prompt_project_workflows_trust(use_color, prompt);
    WorkflowRegistry::load_with_trust(work_dir, |prompt| {
        approve_project_workflows_prompt(prompt, interactive_trust, use_color, &mut prompt_fn)
    })
}

pub(crate) fn approve_project_workflows_prompt(
    prompt: TrustPrompt<'_>,
    interactive_trust: bool,
    use_color: bool,
    prompt_fn: &mut impl FnMut(TrustPrompt<'_>) -> bool,
) -> bool {
    if !interactive_trust {
        let clean_path = strip_control(&prompt.path.display().to_string());
        eprintln!(
            "{}",
            ui::format_notice(
                use_color,
                Notice::Warn,
                &format!("项目级工作流 {clean_path} 未获信任且当前为非交互模式，未予加载"),
            )
        );
        return false;
    }
    prompt_fn(prompt)
}

pub(crate) fn load_roles_with_trust(
    work_dir: &Path,
    interactive_trust: bool,
    use_color: bool,
    roles_declined: &mut bool,
) -> AgentRoleRegistry {
    let mut prompt_fn = |prompt: TrustPrompt<'_>| prompt_project_roles_trust(use_color, prompt);
    AgentRoleRegistry::load_with_trust(work_dir, |prompt| {
        approve_project_roles_prompt(
            prompt,
            interactive_trust,
            use_color,
            roles_declined,
            &mut prompt_fn,
        )
    })
}

pub(crate) fn approve_project_roles_prompt(
    prompt: TrustPrompt<'_>,
    interactive_trust: bool,
    use_color: bool,
    roles_declined: &mut bool,
    prompt_fn: &mut impl FnMut(TrustPrompt<'_>) -> bool,
) -> bool {
    if *roles_declined {
        return false;
    }
    if !interactive_trust {
        let clean_path = strip_control(&prompt.path.display().to_string());
        eprintln!(
            "{}",
            ui::format_notice(
                use_color,
                Notice::Warn,
                &format!("项目级角色 {clean_path} 未获信任且当前为非交互模式，未予加载"),
            )
        );
        *roles_declined = true;
        return false;
    }
    let approved = prompt_fn(prompt);
    if !approved {
        *roles_declined = true;
    }
    approved
}

/// 在交互启动前展示脱敏后的项目级角色 manifest 预览，由用户决定是否信任并写入 `TrustStore`
pub(crate) fn prompt_project_roles_trust(use_color: bool, prompt: TrustPrompt<'_>) -> bool {
    prompt_trust_resource(use_color, "项目级角色", "角色定义", prompt)
}

/// 在交互启动前展示脱敏后的项目级工作流 manifest 预览，由用户决定是否信任并写入 `TrustStore`
pub(crate) fn prompt_project_workflows_trust(use_color: bool, prompt: TrustPrompt<'_>) -> bool {
    prompt_trust_resource(use_color, "项目级工作流", "工作流定义", prompt)
}

pub(crate) fn prompt_trust_resource(
    use_color: bool,
    label: &str,
    noun: &str,
    prompt: TrustPrompt<'_>,
) -> bool {
    let reason = if prompt.changed {
        "内容自上次信任后已变更，需重新确认"
    } else {
        "包含需信任的定义，首次加载需确认"
    };
    let clean_path = strip_control(&prompt.path.display().to_string());
    println!(
        "\n{}\n  路径：{clean_path}\n",
        ui::format_notice(use_color, Notice::Warn, &format!("{label}{reason}")),
    );
    let clean_preview = strip_control(prompt.preview);
    for line in clean_preview.lines() {
        println!("    {line}");
    }
    print!("\n  是否信任并应用该{noun}？[y/N]: ");
    if io::stdout().flush().is_err() {
        return false;
    }
    let mut answer = String::new();
    let approved = io::stdin().read_line(&mut answer).is_ok()
        && matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes");
    if !approved {
        ui::print_notice(
            use_color,
            Notice::Warn,
            &format!("未信任该{label}，将不应用它"),
        );
    }
    approved
}

#[cfg(test)]
pub(crate) fn build_agent_options(
    config: &Config,
    work_dir: &Path,
    store: &SessionStore,
    model_limits: ModelLimits,
    mode: AgentMode,
    history_epoch: Option<u64>,
) -> AgentOptions {
    let mut empty_trust = TrustStore::default();
    let skills = SkillRegistry::discover_with_trust(work_dir, &mut empty_trust, &mut |_| None);
    build_agent_options_with(
        config,
        work_dir,
        store,
        model_limits,
        mode,
        history_epoch,
        None,
        None,
        None,
        None,
        None,
        AgentRoleRegistry::load(work_dir),
        skills,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_agent_options_with(
    config: &Config,
    work_dir: &Path,
    store: &SessionStore,
    model_limits: ModelLimits,
    mode: AgentMode,
    history_epoch: Option<u64>,
    max_turns: Option<usize>,
    allowed_tools: Option<HashSet<String>>,
    existing_mcp: Option<McpManager>,
    active_connection_override: Option<Connection>,
    memory: Option<MemoryStore>,
    roles: AgentRoleRegistry,
    skills: SkillRegistry,
) -> AgentOptions {
    for notice in &skills.notices {
        tracing::warn!(%notice, "技能发现提示");
    }
    let mcp = existing_mcp
        .unwrap_or_else(|| McpManager::new(config.mcp.clone(), work_dir.to_path_buf()));
    let hooks = HookRunner::new(&config.hooks, work_dir);
    let checkpoints = match CheckpointStore::open(work_dir.to_path_buf(), store.checkpoints_dir()) {
        Ok(cp) => Some(cp),
        Err(err) => {
            tracing::warn!(
                session_id = %store.session_id(),
                error = %err,
                "初始化会话 Checkpoint 存储失败，将禁用自动快照"
            );
            None
        }
    };
    let worktrees_root = default_home_dir().join("worktrees");
    let worktrees = WorktreeManager::detect(work_dir, worktrees_root.join(store.session_id()));
    if let Some(wt) = &worktrees {
        wt.reclaim_orphans_under_root(&worktrees_root);
    }

    AgentOptions {
        model_limits,
        mode,
        permission: config.permission.clone(),
        sandbox: config.sandbox.clone(),
        project_guide: config.project_guide.clone(),
        session_id: Some(store.session_id().to_string()),
        config: Arc::new(config.clone()),
        active_connection: active_connection_override.unwrap_or_default(),
        memory,
        skills,
        mcp,
        hooks,
        roles,
        checkpoints,
        worktrees,
        subagents_dir: Some(store.subagents_dir()),
        history_epoch,
        max_turns,
        allowed_tools,
    }
}

pub(crate) fn dispatch_event(renderer: &mut StreamRenderer, event: AgentEvent<'_>) {
    match event {
        AgentEvent::Thinking { step } => renderer.on_thinking(step),
        AgentEvent::ReasoningDelta(s) => renderer.on_reasoning_delta(s),
        AgentEvent::TextDelta(s) => renderer.on_text_delta(s),
        AgentEvent::ToolCall { name, arguments } => renderer.on_tool_call(name, arguments),
        AgentEvent::ToolResult { name, output } => renderer.on_tool_result(name, output),
        AgentEvent::SubagentStart { id, role, prompt } => {
            renderer.on_subagent_start(id, role, prompt);
        }
        AgentEvent::SubagentStep {
            id,
            tool_name,
            arguments,
        } => renderer.on_subagent_step(id, tool_name, arguments),
        AgentEvent::SubagentDone {
            id,
            role,
            steps,
            elapsed_ms,
            ok,
        } => renderer.on_subagent_done(id, role, steps, elapsed_ms, ok),
        AgentEvent::TurnUsage {
            usage,
            context_window,
        } => renderer.on_usage(usage, context_window),
        AgentEvent::LlmRetry(notice) => renderer.on_llm_retry(notice),
        AgentEvent::AutoPruned {
            pruned_count,
            saved_chars,
        } => renderer.on_auto_pruned(pruned_count, saved_chars),
        AgentEvent::AutoCompacted {
            before_tokens,
            after_tokens,
            summarized_count,
            kept_count,
        } => renderer.on_auto_compacted(before_tokens, after_tokens, summarized_count, kept_count),
        AgentEvent::CheckpointCreated { id, label } => {
            renderer.on_checkpoint_created(id, label);
        }
        AgentEvent::HookBlocked { event, reason } => {
            renderer.on_hook_blocked(event, reason);
        }
        AgentEvent::HookFeedback { event, preview } => {
            renderer.on_hook_feedback(event, preview);
        }
        AgentEvent::ParallelProgress { label } => {
            renderer.on_parallel_progress(label);
        }
        AgentEvent::PasteArchived {
            path,
            line_count,
            char_count,
        } => renderer.on_paste_archived(path, line_count, char_count),
        AgentEvent::PermissionGranted { key, pattern } => {
            renderer.on_permission_granted(key, pattern);
        }
        AgentEvent::MemoryRecalled { items } => {
            renderer.on_memory_recalled(items);
        }
        AgentEvent::ImagesAttached { paths } => {
            renderer.on_images_attached(paths);
        }
        AgentEvent::ImageSkipped { path, reason } => {
            renderer.on_image_skipped(path, reason);
        }
        AgentEvent::AwaitingApproval => renderer.on_awaiting_approval(),
        AgentEvent::AnswerCut(cut) => {
            renderer.notice(Notice::Warn, &format!("上面的回答{cut}，没有说完"));
        }
        AgentEvent::FollowUp { text } => renderer.on_follow_up(text),
        AgentEvent::AssistantDone => renderer.on_assistant_done(),
    }
}

pub(crate) fn print_help(use_color: bool, cols: usize, commands: &CommandRegistry) {
    let rows = |items: &[(&str, &str)]| -> Vec<(String, String)> {
        items
            .iter()
            .map(|(name, desc)| (name.to_string(), desc.to_string()))
            .collect()
    };

    ui::print_section(use_color, "命令");
    let builtins: Vec<_> = BUILTINS
        .iter()
        .map(|cmd| {
            let usage = format!("/{} {}", cmd.name, cmd.args);
            (usage.trim_end().to_string(), cmd.summary.to_string())
        })
        .collect();
    ui::print_rows(use_color, cols, &builtins);

    if !commands.is_empty() {
        ui::print_section(use_color, "自定义命令");
        let custom: Vec<_> = commands
            .list()
            .into_iter()
            .map(|cmd| (format!("/{}", cmd.name), cmd.description.clone()))
            .collect();
        ui::print_rows(use_color, cols, &custom);
    }

    ui::print_section(use_color, "按键");
    ui::print_rows(
        use_color,
        cols,
        &rows(&[
            (
                "Tab / Shift+Tab",
                "在 build 与 plan 权限模式间切换（菜单打开时 Tab 补全命令）",
            ),
            ("/", "打开命令菜单，↑↓ 选择，Tab 补全，回车执行"),
            ("@path", "模糊补全工作区文件引用（遵守 .gitignore，含空格路径自动加引号）"),
            ("!cmd / !+cmd", "本地直跑命令（!+cmd 直接将输出加入对话上下文）"),
            (
                "Shift+Enter / Alt+Enter / Ctrl+J",
                "多行换行（Ctrl+G 打开 $VISUAL/$EDITOR 外部编辑器）",
            ),
            (
                "运行时输入",
                "回车立刻发出或排队，用 /config 切换；空行按 ↑ 撤回最近一条；/ 菜单同样可用",
            ),
            ("Ctrl+C", "运行时中断当前轮；输入时清空，连按两次退出"),
            ("Ctrl+D", "退出"),
        ]),
    );

    ui::print_section(use_color, "内置工具");
    ui::print_rows(
        use_color,
        cols,
        &rows(&[
            ("只读", "list_dir  read_file  find_files  grep  bg_status  load_skill"),
            ("写入与命令", "write_file  edit_file  bash  bash_bg  bg_kill"),
            ("MCP", "mcp_list_tools  mcp_tool_schema  mcp_call（配置可信服务器时启用）"),
            ("子代理", "spawn_subagent  dispatch_tasks"),
        ]),
    );

    ui::print_section(use_color, "启动参数");
    ui::print_rows(
        use_color,
        cols,
        &rows(&[
            ("hac -p <任务>", "执行一次后退出，可接管道输入"),
            (
                "hac -p --yes <任务>",
                "无头模式自动放行 ask 规则（--auto-approve，仍严格遵守 deny 规则）",
            ),
            ("hac --output-format <格式>", "无头输出格式：text（默认）、json、stream-json"),
            ("hac --max-turns <N>", "限制单轮最大模型推理步数"),
            ("hac --allowed-tools <列表>", "限制可用工具名（逗号分隔或重复传入）"),
            ("hac --mode <模式>", "以 build / plan 权限模式启动"),
            ("hac --resume [ID]", "恢复最近或指定会话"),
            ("hac -m <模型>", "指定模型或预设"),
            ("hac -c <配置>", "指定配置文件"),
        ]),
    );
    println!();
}

pub(crate) fn spawn_ctrl_c_watcher(cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel.cancel();
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ModelCatalog;

    #[test]
    fn repl_command_parsing_and_deliverable_prompt_rules() {
        let commands = CommandRegistry::default();
        assert_eq!(Command::parse("/help"), Ok(Some(Command::Help)));
        assert_eq!(
            Command::parse("/model pro"),
            Ok(Some(Command::Model("pro".to_string())))
        );
        assert_eq!(
            Command::parse("/effort high"),
            Ok(Some(Command::Effort("high".to_string())))
        );
        assert_eq!(
            Command::parse("/mode plan"),
            Ok(Some(Command::Mode(Some(AgentMode::Plan))))
        );
        assert_eq!(
            Command::parse("/config send queue"),
            Ok(Some(Command::Config(Some(ConfigSetting::Send(
                SendMode::Queue
            )))))
        );
        assert_eq!(
            Command::parse("/config recall local"),
            Ok(Some(Command::Config(Some(ConfigSetting::Recall(
                MemoryRecallMode::Local
            )))))
        );
        assert_eq!(
            Command::parse("/config network on"),
            Ok(Some(Command::Config(Some(ConfigSetting::SandboxNetwork(
                true
            )))))
        );
        assert_eq!(
            Command::parse("/config network off"),
            Ok(Some(Command::Config(Some(ConfigSetting::SandboxNetwork(
                false
            )))))
        );
        assert_eq!(
            Command::parse("/rewind cp-1 --files"),
            Ok(Some(Command::Rewind("cp-1 --files".to_string())))
        );
        assert_eq!(Command::parse("quit"), Ok(Some(Command::Exit)));

        assert_eq!(
            deliverable_prompt("继续检查", SendMode::Now, &commands).as_deref(),
            Some("继续检查")
        );
        assert_eq!(deliverable_prompt("继续检查", SendMode::Queue, &commands), None);
        assert_eq!(deliverable_prompt("/help", SendMode::Now, &commands), None);
        assert_eq!(deliverable_prompt("!ls", SendMode::Now, &commands), None);
        assert_eq!(
            deliverable_prompt("/etc/hosts 内容", SendMode::Now, &commands).as_deref(),
            Some("/etc/hosts 内容")
        );
    }

    #[test]
    fn repl_settings_panel_switches_send_recall_and_sandbox_network() {
        for send in SendMode::ALL {
            for recall in MemoryRecallMode::ALL {
                for allow_net in [false, true] {
                    let rows = setting_rows(send, recall, allow_net);
                    assert_eq!(rows.len(), 3);
                    assert_eq!(rows[0].label, "运行时输入");
                    assert_eq!(rows[1].label, "记忆召回");
                    assert_eq!(rows[2].label, "沙箱联网");
                    assert_eq!(rows[2].options[0].0, "关闭（仅本机回环）");
                    assert_eq!(rows[2].options[1].0, "允许外网");
                    assert_eq!(
                        setting_at(0, rows[0].selected),
                        Some(ConfigSetting::Send(send))
                    );
                    assert_eq!(
                        setting_at(1, rows[1].selected),
                        Some(ConfigSetting::Recall(recall))
                    );
                    assert_eq!(
                        setting_at(2, rows[2].selected),
                        Some(ConfigSetting::SandboxNetwork(allow_net))
                    );
                    assert_eq!(setting_at(2, 2), None);
                    assert_eq!(setting_at(3, 0), None);
                }
            }
        }

        let off_items = sandbox_network_items(false);
        assert_eq!(off_items.len(), 2);
        assert!(off_items[0].current);
        assert!(!off_items[1].current);

        let on_items = sandbox_network_items(true);
        assert!(!on_items[0].current);
        assert!(on_items[1].current);
    }

    #[test]
    fn repl_parses_rewind_and_workflow_arguments() {
        assert_eq!(parse_rewind_args("").unwrap(), (None, None));
        assert_eq!(
            parse_rewind_args("cp-0007").unwrap(),
            (Some("cp-0007".to_string()), None)
        );
        assert_eq!(
            parse_rewind_args("cp-0007 --both").unwrap(),
            (Some("cp-0007".to_string()), Some(RewindScope::Both))
        );
        assert_eq!(
            parse_rewind_args("--files cp-0007").unwrap(),
            (Some("cp-0007".to_string()), Some(RewindScope::FilesOnly))
        );
        assert!(parse_rewind_args("--chat --both").is_err());
        assert!(parse_rewind_args("--bogus").is_err());
        assert!(parse_rewind_args("cp-1 cp-2").is_err());

        assert_eq!(parse_workflow_args("   ").unwrap(), WorkflowCommand::List);
        assert_eq!(
            parse_workflow_args("dev --tier fast 修复单测").unwrap(),
            WorkflowCommand::Start {
                name: "dev".to_string(),
                tier: WorkflowTier::Fast,
                goal: "修复单测".to_string(),
            }
        );
        assert_eq!(
            parse_workflow_args("DEV --tier=parallel\n多行任务\n- 第二行").unwrap(),
            WorkflowCommand::Start {
                name: "dev".to_string(),
                tier: WorkflowTier::Parallel,
                goal: "多行任务\n- 第二行".to_string(),
            }
        );
        assert_eq!(
            parse_workflow_args("resume").unwrap(),
            WorkflowCommand::Resume { run_id: None }
        );
        assert_eq!(
            parse_workflow_args("resume wf-42").unwrap(),
            WorkflowCommand::Resume {
                run_id: Some("wf-42".to_string()),
            }
        );
        assert_eq!(
            parse_workflow_args("retry wf-42 stage-2 --force").unwrap(),
            WorkflowCommand::Retry {
                run_id: Some("wf-42".to_string()),
                target: Some("stage-2".to_string()),
                force: true,
            }
        );
        assert!(parse_workflow_args("resume a b").is_err());
        assert!(parse_workflow_args("retry wf-42 --force").is_err());
        assert!(parse_workflow_args("dev --tier").is_err());
        assert!(parse_workflow_args("dev --tier=invalid goal").is_err());
        assert!(parse_workflow_args("dev").is_err());
    }

    #[test]
    fn repl_menu_and_effort_helpers_format_cleanly() {
        let support = EffortSupport::resolve(&ModelCatalog::EMPTY, "deepseek-flash-v4.1");
        let efforts = effort_items(&support, Some("max"));
        assert_eq!(efforts.len(), 4);
        assert!(efforts[2].current);
        assert!(!efforts[3].current);

        let items = menu_items(&CommandRegistry::default(), &efforts);
        assert!(items.iter().any(|i| i.command == "/config"));
        assert!(items.iter().any(|i| i.command == "/effort max"));
        assert!(unsupported_effort_text("m", "high").contains("不支持思考等级 high"));
    }
}
