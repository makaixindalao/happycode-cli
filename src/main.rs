mod agent;
mod atomic_file;
mod agents;
mod checkpoint;
mod commands;
mod compact;
mod composer;
mod config;
mod config_file;
mod headless;
mod history;
mod hooks;
mod inbox;
mod input;
mod llm;
mod logging;
mod mcp;
mod memory;
mod menu;
mod models;
mod orchestrator;
mod permission;
mod project;
mod protocol;
mod sandbox;
mod screen;
mod session;
mod shell;
mod skills;
mod status;
mod style;
mod subagent;
mod switcher;
mod tools;
mod ui;
mod workflow;
mod worktree;

use anyhow::{Result, bail};
use clap::Parser;
use rustyline::error::ReadlineError;
use std::collections::{HashSet, VecDeque};
use std::io::{self, IsTerminal, Read, Write};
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
use crate::config::{
    CliOverrides, Config, Connection, DEFAULT_EFFORT, Saved, TrustPrompt, default_home_dir,
};
#[cfg(test)]
use crate::config::DEFAULT_CONTEXT_WINDOW;
use crate::headless::{
    HeadlessOptions, JsonAccumulator, OutputFormat, StreamJsonEmitter, emit_fatal_error,
    parse_allowed_tools,
};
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
use crate::permission::{AgentMode, ApprovalDecision, PLAN_GLOB_PATTERN};
use crate::sandbox::SandboxStatus;
use crate::screen::{KEY_POLL, Screen, TICK};
use crate::session::{SessionStore, default_sessions_dir, generate_session_id};
use crate::skills::SkillRegistry;
use crate::status::StatusInfo;
use crate::style::{format_tokens, shorten_home, strip_control};
use crate::switcher::{Activation, Listing, ModelSwitcher};
use crate::tools::ToolBox;
use crate::ui::{Notice, StreamRenderer, WelcomeInfo};
use crate::workflow::{UnitStatus, WorkflowRegistry, WorkflowRunState, WorkflowStore, WorkflowTier};
use crate::worktree::WorktreeManager;

#[cfg(test)]
const DEFAULT_LIMITS: ModelLimits = ModelLimits {
    context_window: DEFAULT_CONTEXT_WINDOW,
    max_output: None,
};

/// `!cmd` 本地直跑捕获并保留在内存中的最大字节数（64 KiB）
const MAX_LOCAL_CAPTURE_BYTES: usize = 64 * 1024;
/// `!cmd` 单次读取与无换行刷新分块大小（4 KiB）
const LOCAL_STREAM_CHUNK_BYTES: usize = 4 * 1024;
/// REPL 空闲期间周期性回收过期 MCP 子进程的间隔
const MCP_REAP_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);

/// 极简 Rust 命令行 Coding Agent（全局命令 `hac`）
#[derive(Parser, Debug)]
#[command(name = "hac", version, about = "极简 Rust 命令行 Coding Agent")]
struct Cli {
    /// 无头单次执行模式：执行一条任务（可配合管道 stdin 输入）后直接退出
    #[arg(short = 'p', long)]
    prompt: Option<String>,

    /// 权限模式：build（默认构建执行）、plan（规划模式：源码禁写、可写 .happycode/plans/*.md、bash 需审批）
    #[arg(long)]
    mode: Option<String>,

    /// 只使用指定的配置文件，不读取项目级与 ~/.happycode/config.toml
    #[arg(short = 'c', long)]
    config: Option<PathBuf>,

    /// 覆盖使用的模型名称或 config.toml 中的 `[models.*]` 别名
    #[arg(short = 'm', long)]
    model: Option<String>,

    /// 覆盖 OpenAI 兼容接口的 Base URL
    #[arg(long)]
    base_url: Option<String>,

    /// 恢复历史会话（不带值默认恢复当前目录最近会话；也可传入具体 session_id）
    #[arg(long, num_args = 0..=1, default_missing_value = "latest")]
    resume: Option<String>,

    /// 无头模式输出格式：text（默认）、json、stream-json
    #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
    output_format: OutputFormat,

    /// 单轮最大推理步数上限（需大于 0，常配合 `-p` 无头模式）
    #[arg(long)]
    max_turns: Option<usize>,

    /// 限制允许调用的工具名称（支持逗号分隔或重复传入，如 `--allowed-tools read_file,grep`）
    #[arg(long = "allowed-tools", value_delimiter = ',')]
    allowed_tools: Vec<String>,
}

#[tokio::main]
async fn main() {
    let _log_guard = logging::init_file_logging();
    if let Err(err) = run(_log_guard.as_ref().map(|g| g.log_dir.clone())).await {
        eprintln!("\n错误：{err:#}");
        std::process::exit(1);
    }
}

async fn run(log_dir: Option<PathBuf>) -> Result<()> {
    let cli = Cli::parse();
    let is_headless = cli.prompt.is_some();
    let output_format = cli.output_format;
    let fatal_if_headless = |err: anyhow::Error| -> anyhow::Error {
        if is_headless && output_format != OutputFormat::Text {
            emit_fatal_error(output_format, "", &format!("{err:#}"));
        }
        err
    };

    if matches!(cli.max_turns, Some(0)) {
        return Err(fatal_if_headless(anyhow::anyhow!("`--max-turns` 必须大于 0")));
    }
    let allowed_tools = parse_allowed_tools(&cli.allowed_tools).map_err(fatal_if_headless)?;
    let headless_opts = HeadlessOptions {
        format: output_format,
        max_turns: cli.max_turns,
        allowed_tools: allowed_tools.clone(),
    };

    let cli_mode = match cli.mode.as_deref() {
        Some(raw) => Some(AgentMode::parse(raw).ok_or_else(|| {
            fatal_if_headless(anyhow::anyhow!(
                "无效的权限模式 `{raw}`，可选值：build、plan"
            ))
        })?),
        None => None,
    };

    let overrides = CliOverrides {
        config: cli.config,
        model: cli.model,
        base_url: cli.base_url,
        mode: cli_mode,
    };

    let use_color = ui::should_use_color();
    let interactive_trust =
        !is_headless && io::stdin().is_terminal() && io::stdout().is_terminal();
    let mut config = Config::load(&overrides, &mut |request| {
        interactive_trust.then(|| ui::confirm_project_config(use_color, request))
    })
    .map_err(fatal_if_headless)?;
    let mut notices = std::mem::take(&mut config.notices);
    let profile = config
        .initial_model()
        .map_err(|err| match notices.is_empty() {
            true => err,
            false => err.context(notices.join("\n")),
        })
        .map_err(fatal_if_headless)?;
    let initial_mode = config.mode;
    let client = OpenAiClient::new(profile.target()).map_err(fatal_if_headless)?;
    let initial_sandbox_policy = crate::sandbox::SandboxPolicy::from_config(
        &config.sandbox,
        initial_mode,
        config.work_dir.clone(),
        None,
    );
    let tools = ToolBox::with_sandbox_policy(config.work_dir.clone(), initial_sandbox_policy)
        .map_err(fatal_if_headless)?;
    let sandbox_status = tools.sandbox_status();
    let commands = CommandRegistry::load(tools.root());
    notices.extend(commands.notices.iter().cloned());
    let workflows = load_workflows_with_trust(tools.root(), interactive_trust, use_color);
    let sessions_dir = default_sessions_dir();

    let (mut models, activation) = ModelSwitcher::start(&client, profile).await;
    client.switch_target(activation.target);
    let model_limits = activation.limits;
    if let Some(effort) = &activation.dropped_effort {
        notices.push(unsupported_effort_text(&models.active().model, effort));
    }
    let (store, restored_messages, resumed_notice, history_epoch) = resolve_resume_session(
        cli.resume.as_deref(),
        &sessions_dir,
        tools.root(),
        &models.active().model,
    )
    .map_err(fatal_if_headless)?;

    if store.damaged_lines() > 0 {
        let lines = store.damaged_lines();
        notices.push(format!("会话文件有 {lines} 行损坏，已跳过，其余内容照常恢复"));
    }

    let work_dir = tools.root().to_path_buf();
    let (recall_target, recall_model_label) =
        match config.resolve_recall_target(&models.active().connection) {
            Ok(Some((target, label))) => (Some(target), Some(label)),
            Ok(None) => (None, None),
            Err(err) => {
                notices.push(format!("记忆召回模型配置不可用，将复用当前模型：{err:#}"));
                (None, None)
            }
        };
    let memory_store = MemoryStore::for_workspace(
        &work_dir,
        config.memory_recall,
        recall_target,
        recall_model_label,
    );
    let memory_summary = format_memory_welcome(&memory_store);
    let mut current_workflows_dir = store.workflows_dir();
    tracing::info!(
        session_id = %store.session_id(),
        session_file = %store.file_path().display(),
        model = %models.active().model,
        context_window = model_limits.context_window,
        mode = initial_mode.as_str(),
        memory_dir = %memory_store.primary_dir().display(),
        memory_recall = config.memory_recall.as_str(),
        sandbox = ?sandbox_status,
        "hac 会话已就绪"
    );
    let mut roles_declined = false;
    let initial_roles = load_roles_with_trust(
        tools.root(),
        interactive_trust,
        use_color,
        &mut roles_declined,
    );
    let options = build_agent_options_with(
        &config,
        tools.root(),
        &store,
        model_limits,
        initial_mode,
        history_epoch,
        cli.max_turns,
        allowed_tools.clone(),
        None,
        Some(models.active().connection.clone()),
        Some(memory_store),
        initial_roles,
    );
    let skill_count = options.skills.list().len();
    let mcp_server_count = options.mcp.server_summaries().len();
    let role_count = options.roles.list().len();
    let workflow_count = workflows.list().len();
    let mcp_handle = options.mcp.clone();

    let active_model_label = models.active().model.clone();

    // 若传入 `-p` 参数，进入无头单次执行模式（支持拼接管道 stdin 与 text/json/stream-json）
    if let Some(prompt_arg) = cli.prompt {
        let mut agent = Agent::new(client, tools, options, Some(store), restored_messages);
        if let SandboxStatus::Degraded { reason } = &sandbox_status {
            eprintln!(
                "{}",
                ui::format_notice(
                    use_color,
                    Notice::Warn,
                    &format!("OS 进程沙箱已降级：{reason}"),
                )
            );
        }
        for text in &notices {
            eprintln!("{}", ui::format_notice(use_color, Notice::Warn, text));
        }
        let full_prompt = match compose_headless_prompt(&prompt_arg, &commands) {
            Ok(p) => p,
            Err(err) => {
                if headless_opts.format != OutputFormat::Text {
                    emit_fatal_error(headless_opts.format, agent.session_id(), &format!("{err:#}"));
                }
                drop(agent);
                mcp_handle.shutdown_all().await;
                return Err(err);
            }
        };
        let res = run_headless(
            &mut agent,
            &full_prompt,
            &work_dir,
            &active_model_label,
            &headless_opts,
            use_color,
        )
        .await;
        drop(agent);
        mcp_handle.shutdown_all().await;
        return res;
    }

    let screen = Screen::new(use_color);
    let notice = |kind, text: &str| ui::print_notice(use_color, kind, text);
    ui::print_welcome(
        &WelcomeInfo {
            version: env!("CARGO_PKG_VERSION"),
            work_dir: &work_dir,
            session_id: store.session_id(),
            config_paths: config.config_paths().collect(),
            guide_path: config.project_guide.as_ref().map(|(p, _)| p.as_path()),
            memory_summary: Some(memory_summary),
            resumed_notice: resumed_notice.as_deref(),
            custom_command_count: commands.list().len(),
            log_dir: log_dir.as_deref(),
            sandbox_status: Some(&sandbox_status),
            skill_count,
            mcp_server_count,
            role_count,
            workflow_count,
        },
        screen.cols(),
        use_color,
    );

    if let SandboxStatus::Degraded { reason } = &sandbox_status {
        notice(Notice::Warn, &format!("OS 进程沙箱已降级：{reason}"));
    }
    for text in &notices {
        notice(Notice::Warn, text);
    }

    let mut agent = Agent::new(client, tools, options, Some(store), restored_messages);
    let mut send_mode = config.send_mode;
    let mut recall_mode = config.memory_recall;
    let menu = screen.menu();
    let mut input_box = match InputBox::new(menu.clone(), agent.mode(), use_color) {
        Ok(b) => b,
        Err(err) => {
            drop(agent);
            mcp_handle.shutdown_all().await;
            return Err(err.into());
        }
    };
    input_box.set_file_index(FileIndex::new(work_dir.clone()));
    // 运行期间发出的内容：可立刻送达的由 Agent 取走，其余在两轮之间按顺序处理
    let inbox = screen.inbox();
    agent.set_inbox(inbox.clone());
    let mut draft = Draft::default();
    // 任务没有正常结束时暂停下来的内容，逐条放回输入框，由用户决定是否发出
    let mut held = VecDeque::new();
    let is_tty = supports_interactive_selector();

    // 后台周期性回收空闲超时 MCP 子进程（即使用户长期停留在输入框等待期间也能生效）
    let reaper_cancel = CancellationToken::new();
    let reaper_mcp = mcp_handle.clone();
    let reaper_token = reaper_cancel.clone();
    let reaper_task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(MCP_REAP_INTERVAL);
        interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
        interval.tick().await;
        loop {
            tokio::select! {
                biased;
                _ = reaper_token.cancelled() => break,
                _ = interval.tick() => {
                    reaper_mcp.reap_idle().await;
                }
            }
        }
    });

    let repl_res: Result<()> = 'repl: loop {
        mcp_handle.reap_idle().await;
        // 还有暂停的内容没处理完时，后来发出的也排在它们后面
        if !held.is_empty() {
            hold_unsent(None, &mut held, &inbox, &mut draft);
        }
        while draft.is_empty() && let Some(next) = held.pop_front() {
            draft = Draft::returned(next);
        }
        let effort_options = effort_items(&models.known_efforts(), models.effort());
        menu.set_items(menu_items(&commands, &effort_options));

        let mut status = StatusInfo {
            model: models.active().model.clone(),
            reasoning_effort: models.effort().map(str::to_string),
            used_tokens: agent.estimated_context_tokens(),
            context_window: agent.context_window(),
            cache_hit_pct: agent
                .session_usage()
                .cache_hit_rate()
                .map(|r| (r * 100.0).round() as u64),
            mode: agent.mode(),
            active_progress: None,
            work_dir: work_dir.clone(),
        };
        let queued = inbox.pop_front();
        let from_queue = queued.is_some();
        let input = match queued.map_or_else(
            || input_box.read_line(&status, &std::mem::take(&mut draft)),
            Ok,
        ) {
            Ok(line) if from_queue => {
                println!("\n{}", ui::format_user_input(use_color, &line));
                line
            }
            Ok(line) => {
                // 输入期间可能通过 Tab / Shift+Tab 切换了模式，立刻同步给 Agent 与底栏状态
                agent.set_mode(input_box.mode());
                status.mode = agent.mode();
                line
            }
            Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
                println!("再见！");
                break 'repl Ok(());
            }
            Err(err) => break 'repl Err(err.into()),
        };

        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }
        // 运行期间发出的内容在发出时已记入历史
        if !from_queue {
            input_box.add_history(trimmed);
        }

        // `!cmd` / `!+cmd` 本地直跑命令（不经模型审批，可选或直接带入对话上下文）
        if let Some(rest) = trimmed.strip_prefix('!') {
            let (auto_inject, raw_cmd) = match rest.strip_prefix('+') {
                Some(cmd) => (true, cmd.trim()),
                None => (false, rest.trim()),
            };
            if raw_cmd.is_empty() {
                notice(
                    Notice::Info,
                    "用法：!<命令> 本地直接执行（!+<命令> 直接将输出带入对话上下文）",
                );
                continue;
            }
            let cancel = CancellationToken::new();
            let sig_task = spawn_ctrl_c_watcher(cancel.clone());
            let (captured, exit_code, cancelled) =
                run_local_command(raw_cmd, &work_dir, &cancel, use_color, screen.cols()).await;
            sig_task.abort();
            input_box.refresh_file_index();
            let inject = auto_inject || ui::prompt_inject_local_output(use_color);
            if inject {
                let ctx = ui::format_local_command_context(raw_cmd, &captured, exit_code, cancelled);
                agent.inject_user_message(ctx);
                notice(Notice::Done, "已将命令输出加入对话上下文");
            } else {
                println!();
            }
            continue;
        }

        let command = match Command::parse(trimmed) {
            Ok(command) => command,
            Err(reason) => {
                notice(Notice::Fail, &reason);
                hold_unsent(Some(input), &mut held, &inbox, &mut draft);
                continue;
            }
        };
        if let Some(command) = command {
            match command {
                Command::Exit => {
                    println!("再见！");
                    break 'repl Ok(());
                }
                Command::Clear => {
                    let new_id = generate_session_id();
                    let model = &models.active().model;
                    let new_store = match SessionStore::create(sessions_dir.clone(), new_id, &work_dir, model) {
                        Ok(store) => store,
                        Err(err) => {
                            notice(Notice::Fail, &format!("没能开启新会话，仍在原来的会话里：{err:#}"));
                            hold_unsent(Some(input), &mut held, &inbox, &mut draft);
                            continue;
                        }
                    };
                    let shown_id = new_store.session_id().to_string();
                    current_workflows_dir = new_store.workflows_dir();
                    warn_if_lost(&mut agent, use_color);
                    agent.clear_history(Some(new_store));
                    notice(Notice::Done, &format!("已开启新会话 {shown_id}"));
                }
                Command::Sessions => {
                    let list = match SessionStore::list_sessions(&sessions_dir, Some(&work_dir), 20)
                    {
                        Ok(l) => l,
                        Err(err) => break 'repl Err(err),
                    };
                    if list.is_empty() {
                        notice(Notice::Info, "当前目录还没有历史会话，发送第一条消息后会自动保存");
                        continue;
                    }
                    let rows: Vec<_> = list
                        .iter()
                        .map(|item| {
                            let current = if item.session_id == agent.session_id() {
                                "当前 · "
                            } else {
                                ""
                            };
                            let preview = if item.preview.is_empty() {
                                "暂无对话"
                            } else {
                                &item.preview
                            };
                            let desc = format!("{current}{} 条 · {preview}", item.message_count);
                            (item.session_id.clone(), desc)
                        })
                        .collect();
                    if is_tty {
                        match select_interactive("选择要切换的会话", &rows, use_color) {
                            Ok(Some(idx)) => {
                                let target_id = &list[idx].session_id;
                                if target_id == agent.session_id() {
                                    notice(Notice::Info, "已在当前会话中");
                                    continue;
                                }
                                match open_or_fork_session(
                                    &sessions_dir,
                                    target_id,
                                    &work_dir,
                                    &models.active().model,
                                ) {
                                    Ok((new_store, msgs, switch_notice, epoch)) => {
                                        let next_workflows_dir = new_store.workflows_dir();
                                        let refreshed_roles = load_roles_with_trust(
                                            &work_dir,
                                            interactive_trust,
                                            use_color,
                                            &mut roles_declined,
                                        );
                                        warn_if_lost(&mut agent, use_color);
                                        if let Err(err) = rebuild_agent_in_place(
                                            &mut agent,
                                            &config,
                                            &work_dir,
                                            new_store,
                                            msgs,
                                            epoch,
                                            cli.max_turns,
                                            allowed_tools.clone(),
                                            &mcp_handle,
                                            &inbox,
                                            refreshed_roles,
                                        ) {
                                            notice(
                                                Notice::Fail,
                                                &format!("切换会话失败：{err:#}"),
                                            );
                                        } else {
                                            current_workflows_dir = next_workflows_dir;
                                            let msg = switch_notice.unwrap_or_else(|| {
                                                format!("已切换至会话 {target_id}")
                                            });
                                            notice(Notice::Done, &msg);
                                        }
                                    }
                                    Err(err) => {
                                        notice(Notice::Fail, &format!("打开会话失败：{err:#}"))
                                    }
                                }
                            }
                            Ok(None) => notice(Notice::Info, "已取消切换会话"),
                            Err(err) => notice(Notice::Fail, &format!("会话选择器异常：{err:#}")),
                        }
                    } else {
                        ui::print_section(use_color, "最近会话，用 hac --resume <ID> 恢复");
                        ui::print_rows(use_color, screen.cols(), &rows);
                        println!();
                    }
                }
                Command::Commands => {
                    let list = commands.list();
                    if list.is_empty() {
                        notice(
                            Notice::Info,
                            "还没有自定义命令，可新建 .happycode/commands/<名称>.md（支持 $ARGUMENTS 占位符）",
                        );
                    } else {
                        ui::print_section(use_color, "自定义命令");
                        let rows: Vec<_> = list
                            .into_iter()
                            .map(|cmd| {
                                let desc =
                                    format!("{} · {}", cmd.description, shorten_home(&cmd.source_path));
                                (format!("/{}", cmd.name), desc)
                            })
                            .collect();
                        ui::print_rows(use_color, screen.cols(), &rows);
                        println!();
                    }
                }
                Command::Mode(Some(mode)) => {
                    agent.set_mode(mode);
                    notice(Notice::Done, &format!("已切换为 {} 模式", mode.as_str()));
                }
                Command::Mode(None) => {
                    ui::print_section(
                        use_color,
                        &format!("权限模式，当前 {}（输入时按 Tab / Shift+Tab 也可切换）", agent.mode().as_str()),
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
                    ui::print_rows(use_color, screen.cols(), &mode_rows);

                    ui::print_section(use_color, "当前模式权限策略");
                    ui::print_rows(use_color, screen.cols(), &agent.describe_permissions());

                    if let Some(plan_file) = agent.active_plan_file() {
                        ui::print_section(use_color, "当前活跃计划文档");
                        ui::print_rows(
                            use_color,
                            screen.cols(),
                            &[(plan_file.to_string(), "切换至 build 模式时自动提醒执行".to_string())],
                        );
                    }

                    let grants = agent.session_grants();
                    if !grants.is_empty() {
                        ui::print_section(use_color, "本会话动态放行");
                        let rows: Vec<_> = grants
                            .into_iter()
                            .map(|g| (g.key.to_string(), g.scope.to_string()))
                            .collect();
                        ui::print_rows(use_color, screen.cols(), &rows);
                    }
                    println!();
                }
                Command::Memory => {
                    print_memory_overview(&agent, use_color, screen.cols());
                }
                Command::Model(name) if name.is_empty() => {
                    print_models(&config, &models, use_color, screen.cols());
                }
                Command::Model(name) => {
                    if !switch_model(&mut config, &mut models, &mut agent, &name, use_color).await {
                        hold_unsent(Some(input), &mut held, &inbox, &mut draft);
                    }
                }
                Command::Effort(arg) => {
                    let arg = arg.to_ascii_lowercase();
                    let (support, changed) = models.refresh(agent.client()).await;
                    if let Some(activation) = changed {
                        apply_activation(&mut agent, activation, use_color);
                    }
                    let model = models.active().model.clone();
                    if arg == DEFAULT_EFFORT || (!arg.is_empty() && support.allows(&arg)) {
                        // 交给接口决定总是允许：模型不可调时，也要能清掉以前保存的等级
                        let effort = (arg != DEFAULT_EFFORT).then_some(arg);
                        let label = effort.as_deref().unwrap_or("接口默认");
                        let saved = config.save_effort(&models.active().name, effort.as_deref());
                        match saved {
                            Ok(path) => notice(
                                Notice::Done,
                                &format!("思考等级已设为 {label}，已保存到 {}", shorten_home(&path)),
                            ),
                            Err(err) => notice(
                                Notice::Warn,
                                &format!("思考等级已设为 {label}，但保存失败，仅本次有效：{err:#}"),
                            ),
                        }
                        agent.set_reasoning_effort(effort.clone());
                        models.set_effort(effort);
                    } else if !arg.is_empty() {
                        let reason = match support.levels.is_empty() {
                            true => format!("{model} 没有可调的思考等级"),
                            false => {
                                let levels = support.levels.join("、");
                                format!("{model} 不支持 {arg}，可选 {levels}、{DEFAULT_EFFORT}")
                            }
                        };
                        notice(Notice::Fail, &reason);
                        hold_unsent(Some(input), &mut held, &inbox, &mut draft);
                    } else if support.levels.is_empty() {
                        notice(Notice::Info, &format!("{model} 没有可调的思考等级"));
                    } else {
                        if support.source == EffortSource::Unknown {
                            notice(
                                Notice::Info,
                                &format!("接口没有说明 {model} 支持哪些思考等级，以下是常见取值"),
                            );
                        }
                        if draft.is_empty() && input_box.can_show_menu() {
                            // 直接打开选项菜单
                            draft = Draft::from("/effort ".to_string());
                        } else {
                            ui::print_section(use_color, &format!("{model} 的思考等级"));
                            let rows: Vec<_> = effort_items(&support, models.effort())
                                .into_iter()
                                .map(|item| (item.command, item.summary))
                                .collect();
                            ui::print_rows(use_color, screen.cols(), &rows);
                            println!();
                        }
                    }
                }
                Command::Config(Some(change)) => {
                    let (what, saved) = apply_setting(
                        change,
                        &mut send_mode,
                        &mut recall_mode,
                        &mut agent,
                        &mut config,
                    );
                    match saved {
                        Ok(path) => notice(
                            Notice::Done,
                            &format!("{what}，已保存到 {}", shorten_home(&path)),
                        ),
                        Err(err) => notice(Notice::Warn, &format!("{what}，仅本次有效：{err:#}")),
                    }
                }
                Command::Config(None) if is_tty && input_box.can_show_menu() => {
                    let before = (send_mode, recall_mode);
                    let rows = setting_rows(send_mode, recall_mode);
                    // 每项最近一次切换的结果，面板关闭后留在对话里
                    let mut results: [Option<(Notice, String)>; 2] = [None, None];
                    let closed = edit_settings("设置", rows, use_color, |row, option| {
                        let change = setting_at(row, option)?;
                        let (what, saved) = apply_setting(
                            change,
                            &mut send_mode,
                            &mut recall_mode,
                            &mut agent,
                            &mut config,
                        );
                        let warning = saved.err().map(|err| format!("仅本次有效：{err:#}"));
                        results[row] = Some(match &warning {
                            Some(warning) => (Notice::Warn, format!("{what}，{warning}")),
                            None => (Notice::Done, what),
                        });
                        warning
                    });
                    let changed = [before.0 != send_mode, before.1 != recall_mode];
                    for ((kind, text), changed) in
                        results.into_iter().zip(changed).filter_map(|(r, c)| Some((r?, c)))
                    {
                        // 切了一圈又回到原值的不必提
                        if changed {
                            notice(kind, &text);
                        }
                    }
                    if let Err(err) = closed {
                        notice(Notice::Fail, &format!("设置面板异常：{err:#}"));
                    }
                }
                Command::Config(None) => {
                    ui::print_section(use_color, "设置");
                    let rows: Vec<_> = send_mode_items(send_mode)
                        .into_iter()
                        .chain(recall_mode_items(recall_mode))
                        .map(|item| (item.command, item.summary))
                        .collect();
                    ui::print_rows(use_color, screen.cols(), &rows);
                    println!();
                }
                Command::Help => {
                    print_help(use_color, screen.cols(), &commands);
                }
                Command::Compact(focus) => {
                    let focus = Some(focus.as_str()).filter(|focus| !focus.is_empty());
                    let cancel = CancellationToken::new();
                    let sig_task = spawn_ctrl_c_watcher(cancel.clone());
                    let live = screen.begin(status, "正在压缩上下文", std::mem::take(&mut draft));
                    let res = with_live(&screen, agent.compact(focus, &cancel), |line| {
                        accept_line(&mut input_box, &inbox, line, send_mode, &commands);
                    })
                    .await;
                    draft = live.finish();
                    sig_task.abort();

                    if res.is_err() {
                        hold_unsent(None, &mut held, &inbox, &mut draft);
                    }
                    match res {
                        Ok(CompactionOutcome::Compacted(info)) => notice(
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
                            notice(Notice::Info, "当前没有适合压缩的新对话内容")
                        }
                        Ok(CompactionOutcome::SkippedNoGain {
                            before_tokens,
                            after_tokens,
                        }) => notice(
                            Notice::Info,
                            &format!(
                                "压缩后未减小上下文（{} → {}），已保留原对话",
                                format_tokens(before_tokens),
                                format_tokens(after_tokens),
                            ),
                        ),
                        Err(err) if is_cancelled_error(&err) => {
                            notice(Notice::Warn, "已取消压缩，对话历史不变");
                        }
                        Err(err) => notice(Notice::Fail, &format!("压缩失败，对话历史不变：{err:#}")),
                    }
                    if let Some(text) = unsaved_text(&agent) {
                        notice(Notice::Warn, &text);
                    }
                }
                Command::Rewind(arg) => {
                    let (mut target_id, scope) = match parse_rewind_args(&arg) {
                        Ok(parsed) => parsed,
                        Err(err) => {
                            notice(Notice::Fail, &format!("{err:#}"));
                            continue;
                        }
                    };
                    if target_id.is_none() {
                        let cps = if matches!(scope, Some(RewindScope::ChatOnly | RewindScope::Both)) {
                            agent.list_checkpoints()
                        } else {
                            agent.list_file_checkpoints()
                        };
                        if cps.is_empty() {
                            notice(
                                Notice::Info,
                                "当前会话暂无可用的 Checkpoint 快照（修改文件前会自动创建）",
                            );
                            continue;
                        }
                        let items: Vec<(String, String)> = cps
                            .iter()
                            .rev()
                            .map(|cp| {
                                let tag = if !agent.is_chat_checkpoint(&cp.id) {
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
                        if is_tty {
                            match select_interactive("选择要回滚的 Checkpoint", &items, use_color) {
                                Ok(Some(idx)) => target_id = Some(items[idx].0.clone()),
                                Ok(None) => {
                                    notice(Notice::Info, "已取消回滚");
                                    continue;
                                }
                                Err(err) => {
                                    notice(Notice::Fail, &format!("快照选择器异常：{err:#}"));
                                    continue;
                                }
                            }
                        } else {
                            ui::print_section(
                                use_color,
                                "可用 Checkpoint（用法：/rewind <ID> [--chat|--files|--both]）",
                            );
                            ui::print_rows(use_color, screen.cols(), &items);
                            println!();
                            continue;
                        }
                    }
                    let target_id = target_id.expect("已选择目标 Checkpoint");
                    let scope = match resolve_rewind_target_and_scope(
                        &agent,
                        &target_id,
                        scope,
                        is_tty,
                        use_color,
                    ) {
                        RewindScopeResolution::Selected(s) => s,
                        RewindScopeResolution::Cancel => {
                            notice(Notice::Info, "已取消回滚");
                            continue;
                        }
                        RewindScopeResolution::Fail(msg) => {
                            notice(Notice::Fail, &msg);
                            continue;
                        }
                    };
                    match agent.rewind(&target_id, scope).await {
                        Ok(report) => {
                            input_box.refresh_file_index();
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
                            notice(Notice::Done, &msg);
                        }
                        Err(err) => notice(Notice::Fail, &format!("回滚失败：{err:#}")),
                    }
                    continue;
                }
                Command::Fork(arg) => {
                    let cp_id = (!arg.trim().is_empty()).then_some(arg.trim());
                    let forked_msgs = match agent.fork_messages(cp_id) {
                        Ok(msgs) => msgs,
                        Err(err) => {
                            notice(Notice::Fail, &format!("准备分叉历史失败：{err:#}"));
                            continue;
                        }
                    };
                    let origin_id = agent.session_id().to_string();
                    let count = forked_msgs.len();
                    match fork_session_with_archives(
                        &sessions_dir,
                        &origin_id,
                        &work_dir,
                        &models.active().model,
                        forked_msgs,
                    ) {
                        Ok((new_store, rewritten_msgs)) => {
                            let new_id = new_store.session_id().to_string();
                            let next_workflows_dir = new_store.workflows_dir();
                            let refreshed_roles = load_roles_with_trust(
                                &work_dir,
                                interactive_trust,
                                use_color,
                                &mut roles_declined,
                            );
                            warn_if_lost(&mut agent, use_color);
                            if let Err(err) = rebuild_agent_in_place(
                                &mut agent,
                                &config,
                                &work_dir,
                                new_store,
                                rewritten_msgs,
                                Some(0),
                                cli.max_turns,
                                allowed_tools.clone(),
                                &mcp_handle,
                                &inbox,
                                refreshed_roles,
                            ) {
                                notice(Notice::Fail, &format!("切入分叉会话失败：{err:#}"));
                            } else {
                                current_workflows_dir = next_workflows_dir;
                                if let Some(cp) = cp_id {
                                    notice(
                                        Notice::Done,
                                        &format!("已从 {origin_id} 的快照 {cp} 分叉为新会话 {new_id}（{count} 条消息）"),
                                    );
                                } else {
                                    notice(
                                        Notice::Done,
                                        &format!("已从 {origin_id} 分叉为新会话 {new_id}（{count} 条消息）"),
                                    );
                                }
                            }
                        }
                        Err(err) => notice(Notice::Fail, &format!("分叉会话失败：{err:#}")),
                    }
                    continue;
                }
                Command::Workflow(arg) => {
                    let wf_cmd = match parse_workflow_args(&arg) {
                        Ok(parsed) => parsed,
                        Err(err) => {
                            notice(Notice::Fail, &format!("{err:#}"));
                            continue;
                        }
                    };
                    let wf_store = WorkflowStore::new(current_workflows_dir.clone());
                    match wf_cmd {
                        WorkflowCommand::List => {
                            let defs = workflows.list();
                            ui::print_section(use_color, "可用工作流");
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
                            ui::print_rows(use_color, screen.cols(), &rows);

                            match wf_store.list_runs() {
                                Ok(runs) if !runs.is_empty() => {
                                    ui::print_section(use_color, "当前会话工作流记录");
                                    let run_rows: Vec<_> = runs
                                        .into_iter()
                                        .take(10)
                                        .map(|r| {
                                            let done = r
                                                .stages
                                                .iter()
                                                .filter(|s| {
                                                    matches!(
                                                        s.status,
                                                        UnitStatus::Completed | UnitStatus::Skipped
                                                    ) && s.approved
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
                                    ui::print_rows(use_color, screen.cols(), &run_rows);
                                }
                                Ok(_) => {}
                                Err(err) => {
                                    notice(Notice::Warn, &format!("读取工作流记录失败：{err:#}"));
                                }
                            }
                            ui::print_section(use_color, "用法");
                            ui::print_rows(
                                use_color,
                                screen.cols(),
                                &[
                                    (
                                        "/workflow <名称> [--tier auto|fast|standard|parallel] <任务>"
                                            .to_string(),
                                        "启动新工作流".to_string(),
                                    ),
                                    (
                                        "/workflow resume [run_id]".to_string(),
                                        "从检查点或人工门禁续跑".to_string(),
                                    ),
                                    (
                                        "/workflow retry [run_id] [unit_or_stage] [--force]"
                                            .to_string(),
                                        "重试失败阶段或单元".to_string(),
                                    ),
                                ],
                            );
                            println!();
                        }
                        WorkflowCommand::Start { name, tier, goal } => {
                            let Some(def) = workflows.get(&name) else {
                                let names: Vec<&str> =
                                    workflows.list().into_iter().map(|d| d.name.as_str()).collect();
                                notice(
                                    Notice::Fail,
                                    &format!("未知工作流 `{name}`，可选：{}", names.join("、")),
                                );
                                continue;
                            };
                            let cancel = CancellationToken::new();
                            let bg_before = agent.snapshot_running_bg();
                            let sig_task = spawn_ctrl_c_watcher(cancel.clone());
                            let live = screen.begin(
                                status,
                                &format!("工作流 {name}"),
                                std::mem::take(&mut draft),
                            );
                            let res = with_live(
                                &screen,
                                run_workflow_op(
                                    WorkflowOp::Start { goal: &goal, tier },
                                    def,
                                    &mut agent,
                                    &wf_store,
                                    &screen,
                                    use_color,
                                    cancel.clone(),
                                ),
                                |line| {
                                    accept_line(&mut input_box, &inbox, line, SendMode::Queue, &commands);
                                },
                            )
                            .await;
                            sig_task.abort();
                            screen.set_stage_progress(None);
                            screen.set_progress(None);
                            draft = live.finish();
                            input_box.mark_file_index_dirty();
                            let was_cancelled = cancel.is_cancelled()
                                || res.as_ref().is_err_and(is_cancelled_error);
                            if was_cancelled {
                                agent.kill_bg_since(&bg_before).await;
                                mcp_handle.shutdown_all().await;
                            }
                            if should_restore_inbox_after_workflow(&res, was_cancelled) {
                                hold_unsent(None, &mut held, &inbox, &mut draft);
                            }
                            report_workflow_result(use_color, res);
                            if let Some(text) = unsaved_text(&agent) {
                                notice(Notice::Warn, &text);
                            }
                        }
                        WorkflowCommand::Resume { run_id } => {
                            let target = match resolve_workflow_run(&wf_store, run_id.as_deref(), false, is_tty, screen.cols(), use_color) {
                                Ok(Some(state)) => state,
                                Ok(None) => continue,
                                Err(err) => {
                                    notice(Notice::Fail, &format!("{err:#}"));
                                    continue;
                                }
                            };
                            let Some(def) = workflows.get(&target.workflow_name) else {
                                notice(
                                    Notice::Fail,
                                    &format!("未找到工作流定义 `{}`，无法续跑 {}", target.workflow_name, target.run_id),
                                );
                                continue;
                            };
                            let cancel = CancellationToken::new();
                            let bg_before = agent.snapshot_running_bg();
                            let sig_task = spawn_ctrl_c_watcher(cancel.clone());
                            let live = screen.begin(
                                status,
                                &format!("续跑 {}", target.run_id),
                                std::mem::take(&mut draft),
                            );
                            let res = with_live(
                                &screen,
                                run_workflow_op(
                                    WorkflowOp::Resume {
                                        run_id: &target.run_id,
                                    },
                                    def,
                                    &mut agent,
                                    &wf_store,
                                    &screen,
                                    use_color,
                                    cancel.clone(),
                                ),
                                |line| {
                                    accept_line(&mut input_box, &inbox, line, SendMode::Queue, &commands);
                                },
                            )
                            .await;
                            sig_task.abort();
                            screen.set_stage_progress(None);
                            screen.set_progress(None);
                            draft = live.finish();
                            input_box.mark_file_index_dirty();
                            let was_cancelled = cancel.is_cancelled()
                                || res.as_ref().is_err_and(is_cancelled_error);
                            if was_cancelled {
                                agent.kill_bg_since(&bg_before).await;
                                mcp_handle.shutdown_all().await;
                            }
                            if should_restore_inbox_after_workflow(&res, was_cancelled) {
                                hold_unsent(None, &mut held, &inbox, &mut draft);
                            }
                            report_workflow_result(use_color, res);
                            if let Some(text) = unsaved_text(&agent) {
                                notice(Notice::Warn, &text);
                            }
                        }
                        WorkflowCommand::Retry {
                            run_id,
                            target,
                            force,
                        } => {
                            let state = match resolve_workflow_run(&wf_store, run_id.as_deref(), true, is_tty, screen.cols(), use_color) {
                                Ok(Some(s)) => s,
                                Ok(None) => continue,
                                Err(err) => {
                                    notice(Notice::Fail, &format!("{err:#}"));
                                    continue;
                                }
                            };
                            let Some(def) = workflows.get(&state.workflow_name) else {
                                notice(
                                    Notice::Fail,
                                    &format!("未找到工作流定义 `{}`，无法重试 {}", state.workflow_name, state.run_id),
                                );
                                continue;
                            };
                            let cancel = CancellationToken::new();
                            let bg_before = agent.snapshot_running_bg();
                            let sig_task = spawn_ctrl_c_watcher(cancel.clone());
                            let live = screen.begin(
                                status,
                                &format!("重试 {}", state.run_id),
                                std::mem::take(&mut draft),
                            );
                            let res = with_live(
                                &screen,
                                run_workflow_op(
                                    WorkflowOp::Retry {
                                        run_id: &state.run_id,
                                        target: target.as_deref(),
                                        force,
                                    },
                                    def,
                                    &mut agent,
                                    &wf_store,
                                    &screen,
                                    use_color,
                                    cancel.clone(),
                                ),
                                |line| {
                                    accept_line(&mut input_box, &inbox, line, SendMode::Queue, &commands);
                                },
                            )
                            .await;
                            sig_task.abort();
                            screen.set_stage_progress(None);
                            screen.set_progress(None);
                            draft = live.finish();
                            input_box.mark_file_index_dirty();
                            let was_cancelled = cancel.is_cancelled()
                                || res.as_ref().is_err_and(is_cancelled_error);
                            if was_cancelled {
                                agent.kill_bg_since(&bg_before).await;
                                mcp_handle.shutdown_all().await;
                            }
                            if should_restore_inbox_after_workflow(&res, was_cancelled) {
                                hold_unsent(None, &mut held, &inbox, &mut draft);
                            }
                            report_workflow_result(use_color, res);
                            if let Some(text) = unsaved_text(&agent) {
                                notice(Notice::Warn, &text);
                            }
                        }
                    }
                    continue;
                }
                Command::Skills => {
                    let skills = agent.skills().list();
                    if skills.is_empty() {
                        notice(
                            Notice::Info,
                            "未发现可用技能；可新建 .happycode/skills/<名称>/SKILL.md（兼容 .agents/.claude/.codex）",
                        );
                    } else {
                        ui::print_section(use_color, "已发现技能（按需经 load_skill 加载正文）");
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
                        ui::print_rows(use_color, screen.cols(), &rows);
                        println!();
                    }
                    for warn in &agent.skills().notices {
                        notice(Notice::Warn, warn);
                    }
                    continue;
                }
                Command::Mcp => {
                    let servers = agent.mcp().server_summaries();
                    if servers.is_empty() {
                        notice(
                            Notice::Info,
                            "未配置可信 MCP 服务器；可在 config.toml 添加 [mcp.servers.<名称>]（项目级需 TrustStore 确认）",
                        );
                    } else {
                        ui::print_section(
                            use_color,
                            "已配置 MCP 服务器（按需懒启动，仅暴露 3 个元工具）",
                        );
                        ui::print_rows(use_color, screen.cols(), &servers);
                        println!();
                    }
                    continue;
                }
                Command::Agents => {
                    let roles = agent.roles().list();
                    ui::print_section(use_color, "子代理角色（支持 ~/.happycode/agents/*.md 与 .happycode/agents/*.md 覆写）");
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
                    ui::print_rows(use_color, screen.cols(), &rows);
                    println!();
                    continue;
                }
            }
            continue;
        }

        // 检查是否命中 `.happycode/commands/*.md` 自定义快捷命令
        let prompt_to_send = if let Some(expanded) = expand_if_custom_command(trimmed, &commands) {
            let name = trimmed.split_whitespace().next().unwrap_or(trimmed);
            println!(
                "{}",
                ui::format_notice(use_color, Notice::Info, &format!("已展开自定义命令 {name}"))
            );
            expanded
        } else {
            trimmed.to_string()
        };

        let cancel = CancellationToken::new();
        let bg_before = agent.snapshot_running_bg();
        let sig_task = spawn_ctrl_c_watcher(cancel.clone());
        let live = screen.begin(status, "思考中", std::mem::take(&mut draft));
        let mut renderer = StreamRenderer::new(screen.clone(), use_color, false);
        renderer.seed_session_usage(agent.session_usage());

        let turn_res = with_live(
            &screen,
            agent.run_turn(
                &prompt_to_send,
                &cancel,
                |event| dispatch_event(&mut renderer, event),
                |req| {
                    ui::prompt_approval(
                        &mut screen.clone(),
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
                accept_line(&mut input_box, &inbox, line, send_mode, &commands);
            },
        )
        .await;

        sig_task.abort();
        renderer.finish_if_open();
        draft = live.finish();
        input_box.mark_file_index_dirty();

        match turn_res {
            Ok(None) => {}
            Ok(Some(cut)) => {
                notice(Notice::Warn, &format!("回答{cut}，没有说完；可以输入「继续」"));
            }
            Err(err) => {
                let was_cancelled = is_cancelled_error(&err) || cancel.is_cancelled();
                if was_cancelled {
                    agent.kill_bg_since(&bg_before).await;
                    mcp_handle.shutdown_all().await;
                }
                hold_unsent(None, &mut held, &inbox, &mut draft);
                println!();
                if was_cancelled {
                    notice(Notice::Warn, "已中断，已完成的操作仍然有效并保留在对话里");
                } else {
                    notice(Notice::Fail, &format!("本轮失败：{err:#}"));
                }
            }
        }
        if let Some(text) = unsaved_text(&agent) {
            notice(Notice::Warn, &text);
        }
    };

    warn_if_lost(&mut agent, use_color);
    reaper_cancel.cancel();
    let _ = reaper_task.await;
    drop(agent);
    mcp_handle.shutdown_all().await;
    repl_res
}

/// 等待任务完成，期间响应键盘输入，并持续推进底栏的转圈与耗时
async fn with_live<T>(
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
fn accept_line(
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
fn hold_unsent(
    rejected: Option<String>,
    held: &mut VecDeque<String>,
    inbox: &Inbox,
    draft: &mut Draft,
) {
    let mut waiting: Vec<_> = rejected.into_iter().chain(held.drain(..)).chain(inbox.drain()).collect();
    if waiting.is_empty() {
        // 只有草稿时留在原处，光标位置不变
        return;
    }
    waiting.push(std::mem::take(draft).into_text());
    *held = group_unsent(waiting).into();
}

fn print_models(config: &Config, models: &ModelSwitcher, use_color: bool, cols: usize) {
    ui::print_section(use_color, &format!("模型，当前 {}", models.active().model));
    let rows: Vec<_> = config
        .preset_names()
        .map(|alias| {
            let desc = match config.resolve(alias, None) {
                Ok(profile) => match profile.context_window {
                    Some(window) => format!("{} · 上下文 {}", profile.model, format_tokens(window)),
                    None => profile.model,
                },
                Err(_) => "没有可用的 API Key".to_string(),
            };
            (format!("/model {alias}"), desc)
        })
        .collect();
    if rows.is_empty() {
        println!("  /model <模型名> 切换模型；在配置文件中添加 [models.*] 可保存预设");
    } else {
        ui::print_rows(use_color, cols, &rows);
    }
    println!();
}

/// 切换模型，返回是否成功。只有确认下次启动也能用上同一个模型时，才保存为默认
async fn switch_model(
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

fn apply_activation(agent: &mut Agent<OpenAiClient>, activation: Activation, use_color: bool) {
    if let Some(effort) = &activation.dropped_effort {
        let text = unsupported_effort_text(&activation.target.model, effort);
        ui::print_notice(use_color, Notice::Warn, &text);
    }
    agent.switch_model(activation.target, activation.limits);
}

fn unsupported_effort_text(model: &str, effort: &str) -> String {
    format!("{model} 不支持思考等级 {effort}，本次改用接口默认值")
}

/// `/effort` 的选项：当前模型支持的等级，加上「由接口决定」
fn effort_items(support: &EffortSupport, current: Option<&str>) -> Vec<MenuItem> {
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
fn deliverable_prompt(line: &str, mode: SendMode, commands: &CommandRegistry) -> Option<String> {
    let is_local = line.trim().starts_with('!') || Command::parse(line) != Ok(None);
    (mode == SendMode::Now && !is_local)
        .then(|| expand_if_custom_command(line, commands).unwrap_or_else(|| line.to_string()))
}

fn send_mode_items(current: SendMode) -> Vec<MenuItem> {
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

/// 设置面板的各行，顺序与 `setting_at` 一致
fn setting_rows(send_mode: SendMode, recall_mode: MemoryRecallMode) -> Vec<SettingRow> {
    vec![
        SettingRow {
            label: "运行时输入",
            options: SendMode::ALL.map(|mode| (mode.label(), mode.summary())).to_vec(),
            selected: SendMode::ALL.iter().position(|mode| *mode == send_mode).unwrap_or(0),
        },
        SettingRow {
            label: "记忆召回",
            options: MemoryRecallMode::ALL.map(|mode| (mode.label(), mode.summary())).to_vec(),
            selected: MemoryRecallMode::ALL
                .iter()
                .position(|mode| *mode == recall_mode)
                .unwrap_or(0),
        },
    ]
}

/// 设置面板第 `row` 行的第 `option` 个取值
fn setting_at(row: usize, option: usize) -> Option<ConfigSetting> {
    match row {
        0 => SendMode::ALL.get(option).copied().map(ConfigSetting::Send),
        1 => MemoryRecallMode::ALL.get(option).copied().map(ConfigSetting::Recall),
        _ => None,
    }
}

/// 让一项设置立即生效并写回配置文件，返回改动说明与写入结果；写不进去时本次仍然有效
fn apply_setting(
    change: ConfigSetting,
    send_mode: &mut SendMode,
    recall_mode: &mut MemoryRecallMode,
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
    }
}

fn format_memory_welcome(store: &MemoryStore) -> String {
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

fn print_memory_overview(agent: &Agent<OpenAiClient>, use_color: bool, cols: usize) {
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
        ("主目录".to_string(), format!("{}（可读写）", shorten_home(store.primary_dir()))),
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

fn recall_mode_items(current: MemoryRecallMode) -> Vec<MenuItem> {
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

/// `/` 菜单的候选：内置命令在前，自定义命令在后（与内置同名的不会被执行，故不列出），
/// 最后是 `/effort` 的选项；`/config` 有自己的设置面板，不在这里逐条列出
fn menu_items(commands: &CommandRegistry, effort_options: &[MenuItem]) -> Vec<MenuItem> {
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

/// 组装无头 `-p` 模式的输入：支持展开自定义命令以及拼接管道 stdin
fn compose_headless_prompt(prompt_arg: &str, commands: &CommandRegistry) -> Result<String> {
    let base = expand_if_custom_command(prompt_arg.trim(), commands)
        .unwrap_or_else(|| prompt_arg.trim().to_string());

    let piped = if !io::stdin().is_terminal() {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        let trimmed = buf.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    } else {
        None
    };

    match (base.is_empty(), piped) {
        (true, None) => bail!("`-p` 提示词为空且未检测到标准输入管道内容"),
        (true, Some(stdin_text)) => Ok(stdin_text),
        (false, None) => Ok(base),
        (false, Some(stdin_text)) => Ok(format!("{base}\n\n<stdin>\n{stdin_text}\n</stdin>")),
    }
}

/// 对话即将结束：最后补写一次，仍写不进去就说明会丢失
fn warn_if_lost(agent: &mut Agent<OpenAiClient>, use_color: bool) {
    if let Some(reason) = agent.save_history() {
        let text = format!("这次对话没有完整保存，无法用 --resume 恢复：{reason:#}");
        eprintln!("{}", ui::format_notice(use_color, Notice::Warn, &text));
    }
}

async fn run_headless(
    agent: &mut Agent<OpenAiClient>,
    prompt: &str,
    work_dir: &Path,
    model: &str,
    options: &HeadlessOptions,
    use_color: bool,
) -> Result<()> {
    let cancel = CancellationToken::new();
    let sig_task = tokio::spawn({
        let (cancel, tools) = (cancel.clone(), agent.tools().clone());
        async move {
            let _ = tokio::signal::ctrl_c().await;
            cancel.cancel();
            // 输出管道没人读取时主线程停在写入上，收不到取消；再按一次直接结束
            let _ = tokio::signal::ctrl_c().await;
            tools.stop_background();
            std::process::exit(130);
        }
    });
    let mode = agent.mode().as_str().to_string();
    let session_id = agent.session_id().to_string();

    let res = match options.format {
        OutputFormat::Text => {
            let screen = Screen::new(use_color);
            let mut renderer = StreamRenderer::new(screen.clone(), use_color, true);
            renderer.seed_session_usage(agent.session_usage());
            let run_res = agent
                .run_turn(
                    prompt,
                    &cancel,
                    |event| dispatch_event(&mut renderer, event),
                    |_| ApprovalDecision::Deny,
                )
                .await;
            renderer.finish_if_open();
            let io_res = screen.take_write_error().map_or(Ok(()), |err| {
                Err(anyhow::Error::new(err).context("回答没有全部写出"))
            });
            match run_res {
                Ok(Some(cut)) => Err(anyhow::anyhow!("回答{cut}，输出不完整")),
                Ok(None) => io_res,
                Err(err) => Err(err),
            }
        }
        OutputFormat::Json => {
            let mut acc = JsonAccumulator::new(&session_id, model, &mode);
            let run_res = agent
                .run_turn(
                    prompt,
                    &cancel,
                    |event| acc.on_event(event),
                    |_| ApprovalDecision::Deny,
                )
                .await;
            let run_res = match run_res {
                Ok(None) => {
                    acc.finish(true, false, agent.session_usage(), None);
                    Ok(())
                }
                Ok(Some(cut)) => {
                    let msg = format!("回答{cut}，输出不完整");
                    acc.finish(false, false, agent.session_usage(), Some(&msg));
                    Err(anyhow::anyhow!(msg))
                }
                Err(err) => {
                    let cancelled = is_cancelled_error(&err) || cancel.is_cancelled();
                    acc.finish(false, cancelled, agent.session_usage(), Some(&format!("{err:#}")));
                    Err(err)
                }
            };
            let io_res = acc.emit_stdout();
            run_res.and(io_res.map_err(Into::into))
        }
        OutputFormat::StreamJson => {
            let mut emitter = StreamJsonEmitter::new();
            emitter.emit_init(&session_id, model, &mode, work_dir, options);
            let run_res = agent
                .run_turn(
                    prompt,
                    &cancel,
                    |event| emitter.on_event(event),
                    |_| ApprovalDecision::Deny,
                )
                .await;
            let run_res = match run_res {
                Ok(None) => {
                    emitter.emit_result(true, false, &session_id, agent.session_usage(), None);
                    Ok(())
                }
                Ok(Some(cut)) => {
                    let msg = format!("回答{cut}，输出不完整");
                    emitter.emit_error(&msg, false);
                    emitter.emit_result(false, false, &session_id, agent.session_usage(), Some(&msg));
                    Err(anyhow::anyhow!(msg))
                }
                Err(err) => {
                    let cancelled = is_cancelled_error(&err) || cancel.is_cancelled();
                    let msg = format!("{err:#}");
                    emitter.emit_error(&msg, cancelled);
                    emitter.emit_result(
                        false,
                        cancelled,
                        &session_id,
                        agent.session_usage(),
                        Some(&msg),
                    );
                    Err(err)
                }
            };
            let io_res = emitter.check_io();
            run_res.and(io_res.map_err(Into::into))
        }
    };

    // 等它真正结束，释放其中的后台命令句柄，否则退出时不会清理后台命令
    sig_task.abort();
    let _ = sig_task.await;
    warn_if_lost(agent, use_color);
    res
}

/// 会话没能存入文件时的提示
fn unsaved_text(agent: &Agent<OpenAiClient>) -> Option<String> {
    let reason = agent.save_error()?;
    let next = match reason.is::<session::Detached>() {
        true => "文件恢复原样之前不再保存",
        false => "之后会自动补写",
    };
    Some(format!("对话没有保存到会话文件，{next}：{reason:#}"))
}

/// 增量 UTF-8 流解码与有界行缓冲：避免非 UTF-8 字节中断读取，也避免无换行巨型输出无限累积内存
struct LocalStreamState {
    carry: Vec<u8>,
    line_buf: String,
}

impl LocalStreamState {
    fn new() -> Self {
        Self {
            carry: Vec::with_capacity(4),
            line_buf: String::new(),
        }
    }

    fn push_bytes(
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

    fn finish(&mut self, emit: &mut impl FnMut(&str, bool), capture: &mut impl FnMut(&str)) {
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

fn split_unterminated_escape(s: &str) -> (&str, &str) {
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

async fn read_pipe_chunk<R: AsyncRead + Unpin>(
    pipe: &mut Option<R>,
    buf: &mut [u8],
) -> io::Result<usize> {
    match pipe.as_mut() {
        Some(reader) => reader.read(buf).await,
        None => std::future::pending().await,
    }
}

/// `!cmd` / `!+cmd` 本地命令直跑：有界分块流式打印（兼容非 UTF-8 与无换行输出），中断时回收整个进程树
async fn run_local_command(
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
enum RewindScopeResolution {
    Selected(RewindScope),
    Cancel,
    Fail(String),
}

fn resolve_rewind_target_and_scope<C: LlmClient>(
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

fn parse_rewind_args(arg: &str) -> Result<(Option<String>, Option<RewindScope>)> {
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
enum WorkflowCommand {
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

fn parse_workflow_args(arg: &str) -> Result<WorkflowCommand> {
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
                    bail!("未知参数 `{tok}`，用法：/workflow retry [run_id] [unit_or_stage] [--force]");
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

fn unit_status_label(status: UnitStatus) -> &'static str {
    match status {
        UnitStatus::Pending => "待执行",
        UnitStatus::Running => "运行中",
        UnitStatus::Completed => "已完成",
        UnitStatus::Failed => "失败",
        UnitStatus::Skipped => "已跳过",
    }
}

fn resolve_workflow_run(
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
                r.status != UnitStatus::Completed
                    || r.stages.iter().any(|s| !s.approved)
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

fn handle_workflow_event(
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
                ui::format_notice(use_color, Notice::Info, &format!("启动 {label} · run_id={run_id}"))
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
            let mut msg = format!(
                "阶段 {stage_id} {}",
                if ok { "已完成" } else { "未完成" }
            );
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

enum WorkflowOp<'a> {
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

fn should_restore_inbox_after_workflow(
    res: &Result<WorkflowRunState>,
    cancelled: bool,
) -> bool {
    cancelled
        || !matches!(res, Ok(state) if state.status == UnitStatus::Completed)
}

#[allow(clippy::too_many_arguments)]
async fn run_workflow_op<C: LlmClient>(
    op: WorkflowOp<'_>,
    def: &crate::workflow::WorkflowDef,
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
async fn run_workflow_op_with_gate<C: LlmClient>(
    op: WorkflowOp<'_>,
    def: &crate::workflow::WorkflowDef,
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
        WorkflowOp::Resume { run_id } | WorkflowOp::Retry { run_id, .. } => Some(run_id.to_string()),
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

fn report_workflow_result(use_color: bool, res: Result<WorkflowRunState>) {
    match res {
        Ok(_) => {}
        Err(err) if is_cancelled_error(&err) => {
            ui::print_notice(use_color, Notice::Warn, "工作流已中断，状态已持久化，可稍后 resume");
        }
        Err(err) => {
            ui::print_notice(use_color, Notice::Fail, &format!("工作流执行失败：{err:#}"));
        }
    }
}

/// 用同一份归档复制/引用改写校验逻辑分叉当前会话（支持同目录 `/fork` 与跨目录恢复）
fn fork_session_with_archives(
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

    let forked = SessionStore::fork(sessions_dir.to_path_buf(), new_id, work_dir, model, &rewritten_msgs)?;
    cleanup.disarm();
    Ok((forked, rewritten_msgs))
}

#[allow(clippy::too_many_arguments)]
fn rebuild_agent_in_place(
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
    );
    let mut new_agent = Agent::new(new_client, new_tools, new_opts, Some(new_store), msgs);
    new_agent.set_inbox(inbox.clone());
    *agent = new_agent;
    Ok(())
}

fn expand_if_custom_command(input: &str, commands: &CommandRegistry) -> Option<String> {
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

type ResolvedSession = (SessionStore, Vec<crate::llm::Message>, Option<String>, Option<u64>);

fn resolve_resume_session(
    resume: Option<&str>,
    sessions_dir: &Path,
    work_dir: &Path,
    model: &str,
) -> Result<ResolvedSession> {
    match resume {
        Some("latest") => match SessionStore::open_latest(sessions_dir, work_dir)? {
            Some((store, msgs, skipped)) => {
                let (id, count) = (store.session_id(), msgs.len());
                let version = store.structural_version()?;
                let skipped = match skipped {
                    0 => String::new(),
                    _ => format!("；更近的 {skipped} 个会话正在别的 hac 里使用"),
                };
                let text = format!("已恢复最近会话 {id}（{count} 条活跃消息）{skipped}");
                Ok((store, msgs, Some(text), Some(version)))
            }
            None => bail!(
                "当前目录 {} 下暂无可恢复的历史会话，请先不带 --resume 启动一次会话。",
                work_dir.display()
            ),
        },
        Some(target_id) => open_or_fork_session(sessions_dir, target_id, work_dir, model),
        None => {
            let id = generate_session_id();
            let store = SessionStore::create(sessions_dir.to_path_buf(), id, work_dir, model)?;
            Ok((store, Vec::new(), None, Some(0)))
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

fn open_or_fork_session(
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
    let mut queue = std::collections::VecDeque::new();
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

    let mut visited = std::collections::HashSet::new();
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

fn load_workflows_with_trust(
    work_dir: &Path,
    interactive_trust: bool,
    use_color: bool,
) -> WorkflowRegistry {
    let mut prompt_fn = |prompt: TrustPrompt<'_>| prompt_project_workflows_trust(use_color, prompt);
    WorkflowRegistry::load_with_trust(work_dir, |prompt| {
        approve_project_workflows_prompt(prompt, interactive_trust, use_color, &mut prompt_fn)
    })
}

fn approve_project_workflows_prompt(
    prompt: TrustPrompt<'_>,
    interactive_trust: bool,
    use_color: bool,
    prompt_fn: &mut impl FnMut(TrustPrompt<'_>) -> bool,
) -> bool {
    if !interactive_trust {
        eprintln!(
            "{}",
            ui::format_notice(
                use_color,
                Notice::Warn,
                &format!(
                    "项目级工作流 {} 未获信任且当前为非交互模式，未予加载",
                    prompt.path.display()
                ),
            )
        );
        return false;
    }
    prompt_fn(prompt)
}

fn load_roles_with_trust(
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

fn approve_project_roles_prompt(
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
        eprintln!(
            "{}",
            ui::format_notice(
                use_color,
                Notice::Warn,
                &format!(
                    "项目级角色 {} 未获信任且当前为非交互模式，未予加载",
                    prompt.path.display()
                ),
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

#[cfg(test)]
fn build_agent_options(
    config: &Config,
    work_dir: &Path,
    store: &SessionStore,
    model_limits: ModelLimits,
    mode: AgentMode,
    history_epoch: Option<u64>,
) -> AgentOptions {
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
    )
}

#[allow(clippy::too_many_arguments)]
fn build_agent_options_with(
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
) -> AgentOptions {
    let skills = SkillRegistry::discover(work_dir);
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

fn dispatch_event(renderer: &mut StreamRenderer, event: AgentEvent<'_>) {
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
        AgentEvent::AwaitingApproval => renderer.on_awaiting_approval(),
        AgentEvent::AnswerCut(cut) => {
            renderer.notice(Notice::Warn, &format!("上面的回答{cut}，没有说完"));
        }
        AgentEvent::FollowUp { text } => renderer.on_follow_up(text),
        AgentEvent::AssistantDone => renderer.on_assistant_done(),
    }
}

fn print_help(use_color: bool, cols: usize, commands: &CommandRegistry) {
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
            ("Tab / Shift+Tab", "在 build 与 plan 权限模式间切换（菜单打开时 Tab 补全命令）"),
            ("/", "打开命令菜单，↑↓ 选择，Tab 补全，回车执行"),
            ("@path", "模糊补全工作区文件引用（遵守 .gitignore）"),
            ("!cmd / !+cmd", "本地直跑命令（!+cmd 直接将输出加入对话上下文）"),
            ("Alt+Enter / Ctrl+J", "多行换行（Ctrl+G 打开 $EDITOR 外部编辑器）"),
            ("运行时输入", "回车立刻发出或排队，用 /config 切换；空行按 ↑ 撤回最近一条；/ 菜单同样可用"),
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

/// 在交互启动前展示脱敏后的项目级角色 manifest 预览，由用户决定是否信任并写入 `TrustStore`
fn prompt_project_roles_trust(use_color: bool, prompt: TrustPrompt<'_>) -> bool {
    prompt_trust_resource(use_color, "项目级角色", "角色定义", prompt)
}

/// 在交互启动前展示脱敏后的项目级工作流 manifest 预览，由用户决定是否信任并写入 `TrustStore`
fn prompt_project_workflows_trust(use_color: bool, prompt: TrustPrompt<'_>) -> bool {
    prompt_trust_resource(use_color, "项目级工作流", "工作流定义", prompt)
}

fn prompt_trust_resource(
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
    println!(
        "\n{}\n  路径：{}\n",
        ui::format_notice(use_color, Notice::Warn, &format!("{label}{reason}")),
        prompt.path.display()
    );
    for line in prompt.preview.lines() {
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
        ui::print_notice(use_color, Notice::Warn, &format!("未信任该{label}，将不应用它"));
    }
    approved
}

fn spawn_ctrl_c_watcher(cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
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

    fn test_client() -> OpenAiClient {
        OpenAiClient::new(crate::llm::LlmTarget {
            endpoint: "https://example.test/v1/chat/completions".to_string(),
            api_key: "sk-test".to_string(),
            model: "test-model".to_string(),
            reasoning_effort: None,
        })
        .unwrap()
    }

    fn append_test_msg(store: &mut SessionStore, message: crate::llm::Message) {
        store
            .append(&[crate::session::SessionEntry::Message { message, ts: 0 }])
            .unwrap();
    }

    #[test]
    fn settings_panel_rows_match_the_settings_they_change() {
        for send in SendMode::ALL {
            for recall in MemoryRecallMode::ALL {
                let rows = setting_rows(send, recall);
                assert_eq!(setting_at(0, rows[0].selected), Some(ConfigSetting::Send(send)));
                assert_eq!(setting_at(1, rows[1].selected), Some(ConfigSetting::Recall(recall)));
                assert_eq!(setting_at(rows.len(), 0), None);
            }
        }
    }

    #[test]
    fn effort_menu_lists_only_supported_levels() {
        let support = EffortSupport::resolve(&ModelCatalog::EMPTY, "deepseek-flash-v4.1");
        let items = effort_items(&support, Some("high"));
        let commands: Vec<_> = items.iter().map(|item| item.command.as_str()).collect();
        assert_eq!(commands, ["/effort low", "/effort high", "/effort max", "/effort default"]);
        let current: Vec<_> = items.iter().map(|item| item.current).collect();
        assert_eq!(current, [false, true, false, false]);

        assert!(effort_items(&support, None)[3].current);
        let fixed = EffortSupport::resolve(&ModelCatalog::EMPTY, "mimo-v2.6-pro");
        assert!(effort_items(&fixed, None).is_empty());
    }

    #[test]
    fn only_messages_for_the_model_are_deliverable_mid_turn() {
        let commands = CommandRegistry::default();
        let now = |line| deliverable_prompt(line, SendMode::Now, &commands);
        assert_eq!(now("顺便更新 README").as_deref(), Some("顺便更新 README"));
        assert_eq!(now("/usr/bin 是什么").as_deref(), Some("/usr/bin 是什么"));
        for local in ["/clear", "/mode plan", "/config send queue", "exit", "/quit", "!ls -la", "!+cargo test"] {
            assert_eq!(now(local), None, "{local}");
        }
        assert_eq!(deliverable_prompt("顺便", SendMode::Queue, &commands), None);
    }

    #[test]
    fn parses_cli_headless_flags_and_subcommands() {
        let cli = Cli::try_parse_from([
            "hac",
            "-p",
            "检查代码",
            "--output-format",
            "stream-json",
            "--max-turns",
            "4",
            "--allowed-tools",
            "read_file,grep",
            "--allowed-tools",
            "bash",
        ])
        .unwrap();
        assert_eq!(cli.output_format, OutputFormat::StreamJson);
        assert_eq!(cli.max_turns, Some(4));
        assert_eq!(cli.allowed_tools, vec!["read_file", "grep", "bash"]);

        assert_eq!(parse_rewind_args("").unwrap(), (None, None));
        assert_eq!(
            parse_rewind_args("cp-0002 --files").unwrap(),
            (Some("cp-0002".to_string()), Some(RewindScope::FilesOnly))
        );
        assert_eq!(
            parse_rewind_args("--chat cp-0001").unwrap(),
            (Some("cp-0001".to_string()), Some(RewindScope::ChatOnly))
        );
        assert!(parse_rewind_args("--chat --files").is_err());
        assert!(parse_rewind_args("--unknown").is_err());

        assert_eq!(parse_workflow_args("").unwrap(), WorkflowCommand::List);
        assert_eq!(
            parse_workflow_args("dev --tier parallel 重构权限引擎").unwrap(),
            WorkflowCommand::Start {
                name: "dev".to_string(),
                tier: WorkflowTier::Parallel,
                goal: "重构权限引擎".to_string(),
            }
        );
        assert_eq!(
            parse_workflow_args("resume run_123").unwrap(),
            WorkflowCommand::Resume {
                run_id: Some("run_123".to_string()),
            }
        );
        assert_eq!(
            parse_workflow_args("retry run_123 unit-a --force").unwrap(),
            WorkflowCommand::Retry {
                run_id: Some("run_123".to_string()),
                target: Some("unit-a".to_string()),
                force: true,
            }
        );
        assert!(parse_workflow_args("retry run_123 --force").is_err());
        assert!(parse_workflow_args("dev --tier bogus task").is_err());
    }

    #[test]
    fn cross_dir_resume_forks_with_isolated_checkpoints_and_preserves_origin() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_resume_fork_{nanos}"));
        let dir_a = base.join("dir_a");
        let dir_b = base.join("dir_b");
        let sessions_dir = base.join("sessions");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        let mut store_a =
            SessionStore::create(sessions_dir.clone(), "sess_a".into(), &dir_a, "mock").unwrap();
        std::fs::create_dir_all(store_a.subagents_dir()).unwrap();
        std::fs::create_dir_all(store_a.outputs_dir()).unwrap();
        std::fs::create_dir_all(store_a.pastes_dir()).unwrap();
        let orig_trace = store_a.subagents_dir().join("1.jsonl");
        let orig_report = store_a.outputs_dir().join("dispatch_tasks_1.log");
        let orig_paste = store_a.pastes_dir().join("paste_001.txt");
        std::fs::write(
            &orig_trace,
            format!("{{\"type\":\"done\",\"full_report\":\"{}\"}}\n", orig_report.display()),
        )
        .unwrap();
        std::fs::write(
            &orig_report,
            format!("FULL_REPORT_BODY\ntrace: {}\n", orig_trace.display()),
        )
        .unwrap();
        std::fs::write(&orig_paste, "LARGE_PASTE_BODY\n").unwrap();

        append_test_msg(
            &mut store_a,
            crate::llm::Message::user(format!("hello from A {}", orig_paste.display())),
        );
        append_test_msg(
            &mut store_a,
            crate::llm::Message::assistant(format!(
                "trace: {}\nfull_report: {}",
                orig_trace.display(),
                orig_report.display()
            )),
        );
        let store_a_path = store_a.file_path().to_path_buf();
        let raw_a_before = std::fs::read_to_string(&store_a_path).unwrap();
        drop(store_a);

        // 从 dir_b 恢复 dir_a 的会话应 fork 为独立新会话，并复制/重写归档路径（含嵌套引用）且启用 dir_b 独立 CheckpointStore
        let (store_b, msgs_b, notice, epoch_b) =
            resolve_resume_session(Some("sess_a"), &sessions_dir, &dir_b, "mock").unwrap();
        let store_b_id = store_b.session_id().to_string();
        assert_ne!(store_b_id, "sess_a");
        assert_eq!(epoch_b, Some(0));
        assert_eq!(msgs_b.len(), 2);
        assert!(notice.unwrap().contains("fork"));

        let new_trace = store_b.subagents_dir().join("1.jsonl");
        let new_report = store_b.outputs_dir().join("dispatch_tasks_1.log");
        let new_paste = store_b.pastes_dir().join("paste_001.txt");
        assert!(new_trace.is_file());
        assert!(new_report.is_file());
        assert!(new_paste.is_file());
        assert!(msgs_b[0].content.as_deref().unwrap().contains(&new_paste.to_string_lossy().to_string()));
        assert!(msgs_b[1].content.as_deref().unwrap().contains(&new_trace.to_string_lossy().to_string()));
        assert!(msgs_b[1].content.as_deref().unwrap().contains(&new_report.to_string_lossy().to_string()));
        assert!(!msgs_b[1].content.as_deref().unwrap().contains(&orig_trace.to_string_lossy().to_string()));

        // 验证 B 的 Agent ToolBox 能读取复制后的 trace/full_report，且文件内部嵌套引用同样已改写到 B 归档目录
        let opts_b = build_agent_options(
            &Config::default(),
            &dir_b,
            &store_b,
            DEFAULT_LIMITS,
            AgentMode::Build,
            epoch_b,
        );
        assert!(opts_b.checkpoints.is_some());
        let agent_b = Agent::new(
            test_client(),
            ToolBox::new(dir_b.clone()).unwrap(),
            opts_b,
            Some(store_b),
            msgs_b,
        );
        let cancel = CancellationToken::new();
        let read_new_trace = agent_b
            .subagent_env()
            .tools
            .execute_sync_read(
                "read_file",
                &serde_json::json!({ "path": new_trace.to_string_lossy() }).to_string(),
                &|_| true,
                &cancel,
            )
            .unwrap();
        assert!(read_new_trace.contains("done"), "{read_new_trace}");
        assert!(
            read_new_trace.contains(&new_report.to_string_lossy().to_string()),
            "嵌套 full_report 引用未改写到 B: {read_new_trace}"
        );
        assert!(
            !read_new_trace.contains(&orig_report.to_string_lossy().to_string()),
            "嵌套 full_report 仍指向原会话 A: {read_new_trace}"
        );
        let read_new_report = agent_b
            .subagent_env()
            .tools
            .execute_sync_read(
                "read_file",
                &serde_json::json!({ "path": new_report.to_string_lossy() }).to_string(),
                &|_| true,
                &cancel,
            )
            .unwrap();
        assert!(read_new_report.contains("FULL_REPORT_BODY"), "{read_new_report}");
        assert!(
            read_new_report.contains(&new_trace.to_string_lossy().to_string()),
            "嵌套 trace 引用未改写到 B: {read_new_report}"
        );
        assert!(
            !read_new_report.contains(&orig_trace.to_string_lossy().to_string()),
            "嵌套 trace 仍指向原会话 A: {read_new_report}"
        );
        let read_old_trace = agent_b
            .subagent_env()
            .tools
            .execute_sync_read(
                "read_file",
                &serde_json::json!({ "path": orig_trace.to_string_lossy() }).to_string(),
                &|_| true,
                &cancel,
            )
            .unwrap();
        assert!(read_old_trace.starts_with("Error:"), "{read_old_trace}");
        drop(agent_b);

        // 再次恢复分叉后的会话 B，引用仍指向 B 的独立归档
        let (mut store_b, msgs_b_reopen, _, epoch_b_reopen) =
            resolve_resume_session(Some(&store_b_id), &sessions_dir, &dir_b, "mock")
                .unwrap();
        assert_eq!(epoch_b_reopen, Some(0));
        assert!(
            msgs_b_reopen[1]
                .content
                .as_deref()
                .unwrap()
                .contains(&new_trace.to_string_lossy().to_string())
        );

        append_test_msg(&mut store_b, crate::llm::Message::user("only in B"));
        drop(store_b);

        // 原会话 A 完全未被 B 改动，再次从 dir_a 恢复仍打开原会话
        let raw_a_after = std::fs::read_to_string(&store_a_path).unwrap();
        assert_eq!(raw_a_before, raw_a_after);
        let (store_a_again, msgs_a_again, _, epoch_a_again) =
            resolve_resume_session(Some("sess_a"), &sessions_dir, &dir_a, "mock").unwrap();
        assert_eq!(store_a_again.session_id(), "sess_a");
        assert_eq!(epoch_a_again, Some(0));
        assert_eq!(msgs_a_again.len(), 2);

        std::fs::remove_dir_all(base).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn cross_dir_resume_fails_without_publishing_fork_when_archive_ref_is_symlink() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_resume_fork_sym_{nanos}"));
        let dir_a = base.join("dir_a");
        let dir_b = base.join("dir_b");
        let sessions_dir = base.join("sessions");
        let outside = base.join("outside_secret.txt");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        std::fs::write(&outside, "SECRET\n").unwrap();

        let mut store_a =
            SessionStore::create(sessions_dir.clone(), "sess_sym".into(), &dir_a, "mock").unwrap();
        std::fs::create_dir_all(store_a.subagents_dir()).unwrap();
        let sym_trace = store_a.subagents_dir().join("1.jsonl");
        std::os::unix::fs::symlink(&outside, &sym_trace).unwrap();
        append_test_msg(
            &mut store_a,
            crate::llm::Message::assistant(format!("trace: {}", sym_trace.display())),
        );
        let store_a_path = store_a.file_path().to_path_buf();
        let raw_a_before = std::fs::read_to_string(&store_a_path).unwrap();
        drop(store_a);

        // 跳过软链接导致引用文件缺失，必须报错且不发布新 `.jsonl`、不残留暂存目录
        let err = resolve_resume_session(Some("sess_sym"), &sessions_dir, &dir_b, "mock")
            .unwrap_err();
        assert!(
            err.to_string().contains("跨目录 fork 校验失败"),
            "unexpected error: {err:#}"
        );

        let entries: Vec<String> = std::fs::read_dir(&sessions_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries.len(), 2, "不应发布新会话或残留暂存归档目录: {entries:?}");
        assert!(entries.contains(&"sess_sym.jsonl".to_string()));
        assert!(entries.contains(&"sess_sym_subagents".to_string()));
        assert_eq!(std::fs::read_to_string(&store_a_path).unwrap(), raw_a_before);

        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn cross_dir_resume_handles_real_full_report_format_and_markdown_backticks() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_resume_fork_fmt_{nanos}"));
        let dir_a = base.join("dir_a");
        let dir_b = base.join("dir_b");
        let sessions_dir = base.join("sessions with space");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        let mut store_a =
            SessionStore::create(sessions_dir.clone(), "sess_fmt".into(), &dir_a, "mock").unwrap();
        std::fs::create_dir_all(store_a.outputs_dir()).unwrap();
        let orig_report = store_a.outputs_dir().join("dispatch_tasks_1.log");
        std::fs::write(&orig_report, "REAL_OVERFLOW_REPORT\n").unwrap();

        // 模拟 agent.rs:2603,2709 真实超长报告提示格式（紧跟中文全角左括号）及 Markdown 反引号包裹
        append_test_msg(
            &mut store_a,
            crate::llm::Message::assistant(format!(
                "full_report: {}（总长 9000 字节，已超过 8192 字节上限，请按需 read_file 查阅）\n参考 `{}`.",
                orig_report.display(),
                orig_report.display()
            )),
        );
        drop(store_a);

        let (store_b, msgs_b, _, epoch_b) =
            resolve_resume_session(Some("sess_fmt"), &sessions_dir, &dir_b, "mock").unwrap();
        let new_report = store_b.outputs_dir().join("dispatch_tasks_1.log");
        assert!(new_report.is_file());
        assert!(
            msgs_b[0]
                .content
                .as_deref()
                .unwrap()
                .contains(&format!("{}（总长 9000 字节", new_report.display()))
        );
        let opts_b = build_agent_options(
            &Config::default(),
            &dir_b,
            &store_b,
            DEFAULT_LIMITS,
            AgentMode::Build,
            epoch_b,
        );
        let agent_b = Agent::new(
            test_client(),
            ToolBox::new(dir_b.clone()).unwrap(),
            opts_b,
            Some(store_b),
            msgs_b,
        );
        let read_out = agent_b
            .subagent_env()
            .tools
            .execute_sync_read(
                "read_file",
                &serde_json::json!({ "path": new_report.to_string_lossy() }).to_string(),
                &|_| true,
                &CancellationToken::new(),
            )
            .unwrap();
        assert!(read_out.contains("REAL_OVERFLOW_REPORT"), "{read_out}");

        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn cross_dir_resume_rejects_nested_missing_and_symlink_archive_refs() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_resume_fork_nested_{nanos}"));
        let dir_a = base.join("dir_a");
        let dir_b = base.join("dir_b");
        let sessions_dir = base.join("sessions");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        // 用例 1：主消息只引用 1.jsonl，但 1.jsonl 内部 JSON 工具结果引用缺失的 bash_1.log
        let mut store_miss =
            SessionStore::create(sessions_dir.clone(), "sess_nmiss".into(), &dir_a, "mock").unwrap();
        std::fs::create_dir_all(store_miss.subagents_dir()).unwrap();
        let missing_log = store_miss.outputs_dir().join("bash_1.log");
        let trace_miss = store_miss.subagents_dir().join("1.jsonl");
        let line_miss = serde_json::json!({
            "type": "tool_result",
            "output": format!("完整输出见 {}（总长 9000 字节）\nnext line", missing_log.display()),
        });
        std::fs::write(&trace_miss, format!("{line_miss}\n")).unwrap();
        append_test_msg(
            &mut store_miss,
            crate::llm::Message::assistant(format!("trace: {}", trace_miss.display())),
        );
        drop(store_miss);

        let err_miss = resolve_resume_session(Some("sess_nmiss"), &sessions_dir, &dir_b, "mock")
            .unwrap_err();
        assert!(
            err_miss.to_string().contains("跨目录 fork 校验失败"),
            "unexpected error: {err_miss:#}"
        );
        let entries_after_miss: Vec<String> = std::fs::read_dir(&sessions_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries_after_miss.len(), 2, "{entries_after_miss:?}");

        // 用例 2：1.jsonl 内部 JSON 工具结果引用的是被跳过的软链接 bash_1.log
        #[cfg(unix)]
        {
            let outside = base.join("outside.log");
            std::fs::write(&outside, "EXTERNAL\n").unwrap();
            let mut store_sym =
                SessionStore::create(sessions_dir.clone(), "sess_nsym".into(), &dir_a, "mock")
                    .unwrap();
            std::fs::create_dir_all(store_sym.subagents_dir()).unwrap();
            std::fs::create_dir_all(store_sym.outputs_dir()).unwrap();
            let sym_log = store_sym.outputs_dir().join("bash_1.log");
            std::os::unix::fs::symlink(&outside, &sym_log).unwrap();
            let trace_sym = store_sym.subagents_dir().join("1.jsonl");
            let line_sym = serde_json::json!({
                "type": "tool_result",
                "output": format!("full_report: {}\n", sym_log.display()),
            });
            std::fs::write(&trace_sym, format!("{line_sym}\n")).unwrap();
            append_test_msg(
                &mut store_sym,
                crate::llm::Message::assistant(format!("trace: {}", trace_sym.display())),
            );
            drop(store_sym);

            let err_sym = resolve_resume_session(Some("sess_nsym"), &sessions_dir, &dir_b, "mock")
                .unwrap_err();
            assert!(
                err_sym.to_string().contains("跨目录 fork 校验失败"),
                "unexpected error: {err_sym:#}"
            );
            let entries_after_sym: Vec<String> = std::fs::read_dir(&sessions_dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            assert_eq!(entries_after_sym.len(), 5, "{entries_after_sym:?}");
        }

        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn cross_dir_resume_cleans_staging_on_parent_dir_escape_and_copy_failure() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_resume_fork_copyfail_{nanos}"));
        let dir_a = base.join("dir_a");
        let dir_b = base.join("dir_b");
        let sessions_dir = base.join("sessions");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        // 非法上级路径 `..` 逃逸引用必须拒绝且不发布分叉
        let mut store_esc =
            SessionStore::create(sessions_dir.clone(), "sess_esc".into(), &dir_a, "mock").unwrap();
        let esc_sub_dir = store_esc.subagents_dir();
        append_test_msg(
            &mut store_esc,
            crate::llm::Message::assistant(format!(
                "trace: {}/../sess_esc.jsonl",
                esc_sub_dir.display()
            )),
        );
        drop(store_esc);
        let err_esc = resolve_resume_session(Some("sess_esc"), &sessions_dir, &dir_b, "mock")
            .unwrap_err();
        assert!(err_esc.to_string().contains("非法上级路径"), "{err_esc:#}");
        let entries_esc: Vec<String> = std::fs::read_dir(&sessions_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries_esc, vec!["sess_esc.jsonl".to_string()]);

        // 源归档文件读取/复制失败时同样不得发布分叉或残留暂存目录（非 root 用户验证 chmod 000）
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let store_cf =
                SessionStore::create(sessions_dir.clone(), "sess_cf".into(), &dir_a, "mock")
                    .unwrap();
            std::fs::create_dir_all(store_cf.subagents_dir()).unwrap();
            let unreadable = store_cf.subagents_dir().join("1.jsonl");
            drop(store_cf);
            std::fs::write(&unreadable, "data\n").unwrap();
            std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();
            let actually_unreadable = std::fs::read(&unreadable).is_err();
            if actually_unreadable {
                let err_cf =
                    resolve_resume_session(Some("sess_cf"), &sessions_dir, &dir_b, "mock")
                        .unwrap_err();
                assert!(
                    err_cf.to_string().contains("Permission denied")
                        || err_cf.to_string().contains("os error 13"),
                    "unexpected copy failure error: {err_cf:#}"
                );
                let entries_cf: Vec<String> = std::fs::read_dir(&sessions_dir)
                    .unwrap()
                    .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                    .collect();
                assert_eq!(entries_cf.len(), 3, "{entries_cf:?}");
            }
            let _ = std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o600));
        }

        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn local_stream_state_handles_split_utf8_invalid_bytes_and_long_lines() {
        let mut state = LocalStreamState::new();
        let mut emitted = Vec::new();
        let mut captured = String::new();
        let mut emit = |chunk: &str, nl: bool| emitted.push((chunk.to_string(), nl));
        let mut cap = |chunk: &str| captured.push_str(chunk);

        // "中" = [0xE4, 0xB8, 0xAD]，拆成两块并夹杂非法字节 0xFF
        state.push_bytes(&[0xE4, 0xB8], &mut emit, &mut cap);
        state.push_bytes(&[0xAD, 0xFF, b'\n'], &mut emit, &mut cap);
        // 超过 4 KiB 的无换行输出会分块实时刷出
        let long = vec![b'a'; LOCAL_STREAM_CHUNK_BYTES + 10];
        state.push_bytes(&long, &mut emit, &mut cap);
        state.finish(&mut emit, &mut cap);

        assert_eq!(emitted[0], ("中\u{FFFD}".to_string(), true));
        assert_eq!(emitted[1].0.len(), LOCAL_STREAM_CHUNK_BYTES);
        assert!(!emitted[1].1);
        assert_eq!(emitted[2].0.len(), 10);
        assert!(!emitted[2].1);
        assert!(captured.starts_with("中\u{FFFD}\n"));

        // 低速无换行输出在未达 4 KiB 且未 finish() 时即刻以 newline=false 刷出；未闭合 ANSI 转义安全暂存
        let mut live_state = LocalStreamState::new();
        let mut live_emitted = Vec::new();
        let mut live_cap = String::new();
        live_state.push_bytes(
            b"ready> \x1b[32",
            &mut |chunk, nl| live_emitted.push((chunk.to_string(), nl)),
            &mut |chunk| live_cap.push_str(chunk),
        );
        assert_eq!(live_emitted, vec![("ready> ".to_string(), false)]);
        live_state.push_bytes(
            b"mok",
            &mut |chunk, nl| live_emitted.push((chunk.to_string(), nl)),
            &mut |chunk| live_cap.push_str(chunk),
        );
        assert_eq!(
            live_emitted,
            vec![
                ("ready> ".to_string(), false),
                ("ok".to_string(), false),
            ]
        );
        assert_eq!(live_cap, "ready> ok");
        assert!(!live_cap.contains('\x1b'));
    }

    #[test]
    fn workflow_events_clear_unit_progress_before_gate_and_next_stage() {
        let screen = Screen::new(false);
        screen.init_live_for_test();
        let active_run_id = std::sync::Mutex::new(None);

        handle_workflow_event(
            &screen,
            false,
            &active_run_id,
            WorkflowEvent::UnitProgress {
                stage_id: "architect",
                summary: "单元 arch 完成",
            },
        );
        assert_eq!(
            screen.active_progress_for_test().as_deref(),
            Some("工作流 architect · 单元 arch 完成")
        );

        handle_workflow_event(
            &screen,
            false,
            &active_run_id,
            WorkflowEvent::StageCompleted {
                stage_id: "architect",
                ok: true,
                artifact_path: None,
            },
        );
        handle_workflow_event(
            &screen,
            false,
            &active_run_id,
            WorkflowEvent::StageGatePrompt {
                stage_id: "architect",
                title: "架构设计",
                artifact_preview: "plan",
            },
        );
        assert_eq!(
            screen.active_progress_for_test().as_deref(),
            Some("等待门禁 architect · 架构设计")
        );

        handle_workflow_event(
            &screen,
            false,
            &active_run_id,
            WorkflowEvent::StageStarted {
                stage_id: "implement",
                title: "实现",
                index: 2,
                total: 4,
            },
        );
        assert_eq!(
            screen.active_progress_for_test().as_deref(),
            Some("工作流 3/4 · implement")
        );
    }

    #[test]
    fn workflow_inbox_restore_and_rebuild_preserves_runtime_model_state() {
        let pending_state = WorkflowRunState::new("r1", "dev", WorkflowTier::Fast, "t", vec![]);
        let mut failed_state = pending_state.clone();
        failed_state.status = UnitStatus::Failed;
        let mut done_state = pending_state.clone();
        done_state.status = UnitStatus::Completed;

        assert!(should_restore_inbox_after_workflow(&Ok(pending_state), false));
        assert!(should_restore_inbox_after_workflow(&Ok(failed_state), false));
        assert!(should_restore_inbox_after_workflow(&Ok(done_state.clone()), true));
        assert!(should_restore_inbox_after_workflow(
            &Err(anyhow::anyhow!("boom")),
            false
        ));
        assert!(!should_restore_inbox_after_workflow(&Ok(done_state), false));

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_rebuild_state_{nanos}"));
        let work = base.join("work");
        let sessions = base.join("sessions");
        std::fs::create_dir_all(&work).unwrap();
        let store1 = SessionStore::create(sessions.clone(), "s1".into(), &work, "m1").unwrap();
        let store2 = SessionStore::create(sessions, "s2".into(), &work, "m1").unwrap();

        let cfg = Config::default();
        let opts1 = build_agent_options(&cfg, &work, &store1, DEFAULT_LIMITS, AgentMode::Build, Some(0));
        let mcp_handle = opts1.mcp.clone();
        let mut agent = Agent::new(
            test_client(),
            ToolBox::new(work.clone()).unwrap(),
            opts1,
            Some(store1),
            Vec::new(),
        );
        let new_limits = ModelLimits {
            context_window: 256_000,
            max_output: Some(8_192),
        };
        agent.switch_model(
            crate::llm::LlmTarget {
                endpoint: "https://example.test/v1/chat/completions".to_string(),
                api_key: "sk-switched".to_string(),
                model: "switched-model".to_string(),
                reasoning_effort: Some("high".to_string()),
            },
            new_limits,
        );
        agent.set_reasoning_effort(Some("low".to_string()));
        let inbox = Inbox::default();
        rebuild_agent_in_place(
            &mut agent,
            &cfg,
            &work,
            store2,
            Vec::new(),
            Some(0),
            None,
            None,
            &mcp_handle,
            &inbox,
            AgentRoleRegistry::load(&work),
        )
        .unwrap();

        assert_eq!(agent.model_limits(), new_limits);
        assert_eq!(agent.client().active_target().model, "switched-model");
        assert_eq!(agent.client().active_target().reasoning_effort.as_deref(), Some("low"));
        assert_eq!(agent.active_connection().api_key, "sk-switched");

        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn role_trust_policy_reuses_approval_and_caches_decline_without_reprompt() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_role_trust_policy_{nanos}"));
        let work = base.join("work");
        let hac_home = base.join("hac_home");
        let trust_path = hac_home.join("trust.json");
        std::fs::create_dir_all(work.join(".happycode/agents")).unwrap();
        std::fs::create_dir_all(&hac_home).unwrap();
        std::fs::write(
            work.join(".happycode/agents/custom-ro.md"),
            "---\nread_only: true\nisolation: read-only\ntools: [read_file]\n---\n仅只读检查。\n",
        )
        .unwrap();

        // 拒绝一次后，后续重建不再重复弹窗
        let mut declined = false;
        let mut decline_prompts = 0usize;
        for _ in 0..2 {
            let mut prompt_fn = |_: TrustPrompt<'_>| {
                decline_prompts += 1;
                false
            };
            let reg = AgentRoleRegistry::load_in_with_trust(&work, &hac_home, &trust_path, |p| {
                approve_project_roles_prompt(p, true, false, &mut declined, &mut prompt_fn)
            });
            assert!(reg.get("custom-ro").is_none());
        }
        assert!(declined);
        assert_eq!(decline_prompts, 1);

        // 批准一次后持久化到 TrustStore，二次加载直接复用不再弹窗
        let mut approved_declined = false;
        let mut approve_prompts = 0usize;
        let first = AgentRoleRegistry::load_in_with_trust(&work, &hac_home, &trust_path, |p| {
            let mut prompt_fn = |_: TrustPrompt<'_>| {
                approve_prompts += 1;
                true
            };
            approve_project_roles_prompt(p, true, false, &mut approved_declined, &mut prompt_fn)
        });
        assert!(first.get("custom-ro").is_some());
        assert_eq!(approve_prompts, 1);
        assert!(!approved_declined);

        let second = AgentRoleRegistry::load_in_with_trust(&work, &hac_home, &trust_path, |p| {
            let mut prompt_fn = |_: TrustPrompt<'_>| {
                approve_prompts += 1;
                false
            };
            approve_project_roles_prompt(p, true, false, &mut approved_declined, &mut prompt_fn)
        });
        assert!(second.get("custom-ro").is_some());
        assert_eq!(approve_prompts, 1);

        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn resolve_workflow_run_avoids_guessing_when_selector_unavailable() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("hac_resolve_wf_test_{nanos}"));
        let store = WorkflowStore::new(dir.clone());

        let mut failed = WorkflowRunState::new(
            "wf-failed",
            "dev",
            WorkflowTier::Fast,
            "修复登录",
            Vec::new(),
        );
        failed.status = UnitStatus::Failed;
        let pending = WorkflowRunState::new(
            "wf-pending",
            "dev",
            WorkflowTier::Standard,
            "重构配置",
            Vec::new(),
        );
        store.save(&failed).unwrap();
        store.save(&pending).unwrap();

        // 显式指定 run_id 仍直接加载
        assert_eq!(
            resolve_workflow_run(&store, Some("wf-pending"), false, false, 80, false)
                .unwrap()
                .map(|r| r.run_id),
            Some("wf-pending".to_string())
        );
        // 唯一匹配候选（仅 1 个失败工作流）仍自动返回
        assert_eq!(
            resolve_workflow_run(&store, None, true, false, 80, false)
                .unwrap()
                .map(|r| r.run_id),
            Some("wf-failed".to_string())
        );
        // 多个候选且选择器不可用时返回 None，阻止误执行第一项
        assert!(
            resolve_workflow_run(&store, None, false, false, 80, false)
                .unwrap()
                .is_none()
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn resolve_rewind_scope_checks_existence_before_scope_prompt() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_rewind_exists_{nanos}"));
        let work = base.join("work");
        let sessions = base.join("sessions");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::write(work.join("seed.txt"), "hello\n").unwrap();

        let store = SessionStore::create(sessions, "s_rw".into(), &work, "m1").unwrap();
        let mut cp_store =
            crate::checkpoint::CheckpointStore::open(work.clone(), store.checkpoints_dir())
                .unwrap();
        let protect_id = cp_store
            .capture(
                crate::checkpoint::CheckpointTrigger::PreWaveMerge,
                "protect",
                0,
            )
            .unwrap()
            .id;

        let cfg = Config::default();
        let opts =
            build_agent_options(&cfg, &work, &store, DEFAULT_LIMITS, AgentMode::Build, Some(0));
        let agent = Agent::new(
            test_client(),
            ToolBox::new(work.clone()).unwrap(),
            opts,
            Some(store),
            Vec::new(),
        );

        // 不存在的快照 ID：无论是否传入 scope，均直接报未找到，不进入 --files 提示
        assert_eq!(
            resolve_rewind_target_and_scope(&agent, "cp-missing", None, false, false),
            RewindScopeResolution::Fail("未找到指定快照：cp-missing".to_string())
        );
        assert_eq!(
            resolve_rewind_target_and_scope(
                &agent,
                "cp-missing",
                Some(RewindScope::FilesOnly),
                false,
                false
            ),
            RewindScopeResolution::Fail("未找到指定快照：cp-missing".to_string())
        );

        // 真实存在的仅文件保护快照：无 scope 时才进入 --files 提示，显式 --files 时放行
        assert_eq!(
            resolve_rewind_target_and_scope(&agent, &protect_id, None, false, false),
            RewindScopeResolution::Fail("该快照仅支持文件回滚，请显式指定 --files".to_string())
        );
        assert_eq!(
            resolve_rewind_target_and_scope(
                &agent,
                &protect_id,
                Some(RewindScope::FilesOnly),
                false,
                false
            ),
            RewindScopeResolution::Selected(RewindScope::FilesOnly)
        );

        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn parses_case_insensitive_and_tab_separated_builtins_and_deliverable_prompt() {
        let commands = CommandRegistry::default();
        assert_eq!(Command::parse("/HELP"), Ok(Some(Command::Help)));
        assert_eq!(Command::parse("/CLEAR"), Ok(Some(Command::Clear)));
        assert_eq!(
            Command::parse("/MODE\tplan"),
            Ok(Some(Command::Mode(Some(AgentMode::Plan))))
        );
        assert_eq!(
            Command::parse("/MODEL\tpro"),
            Ok(Some(Command::Model("pro".to_string())))
        );
        assert_eq!(
            Command::parse("/EFFORT\thigh"),
            Ok(Some(Command::Effort("high".to_string())))
        );
        assert_eq!(
            Command::parse("/CONFIG\tsend\tqueue"),
            Ok(Some(Command::Config(Some(ConfigSetting::Send(SendMode::Queue)))))
        );
        assert_eq!(
            Command::parse("/COMPACT\t保留测试"),
            Ok(Some(Command::Compact("保留测试".to_string())))
        );
        assert_eq!(Command::parse("EXIT"), Ok(Some(Command::Exit)));
        assert_eq!(Command::parse("QUIT"), Ok(Some(Command::Exit)));
        assert_eq!(Command::parse("/QUIT"), Ok(Some(Command::Exit)));
        assert_eq!(Command::parse("/EXIT"), Ok(Some(Command::Exit)));

        let now = |line| deliverable_prompt(line, SendMode::Now, &commands);
        for local in [
            "/HELP",
            "/CLEAR",
            "/MODE\tplan",
            "/MODEL\tpro",
            "/Effort\thigh",
            "/CONFIG\tsend\tqueue",
            "EXIT",
            "exit  ",
            "Quit",
            "/QUIT",
            "/quit\t",
            "/EXIT",
        ] {
            assert_eq!(now(local), None, "{local} 不应被直接送达模型");
        }
        assert_eq!(now("/usr/bin\t是什么").as_deref(), Some("/usr/bin\t是什么"));
    }

    #[test]
    fn parse_workflow_args_preserves_multiline_goal_and_list_structure() {
        let parsed = parse_workflow_args(
            "dev --tier=standard\n实现登录功能：\n- 表单校验\n  - 邮箱格式\n- 会话持久化\n\n请补充单测\n",
        )
        .unwrap();
        let expected_goal = "实现登录功能：\n- 表单校验\n  - 邮箱格式\n- 会话持久化\n\n请补充单测";
        assert_eq!(
            parsed,
            WorkflowCommand::Start {
                name: "dev".to_string(),
                tier: WorkflowTier::Standard,
                goal: expected_goal.to_string(),
            }
        );

        let parsed_space = parse_workflow_args("dev --tier\tparallel\n1. 第一步\n2. 第二步").unwrap();
        assert_eq!(
            parsed_space,
            WorkflowCommand::Start {
                name: "dev".to_string(),
                tier: WorkflowTier::Parallel,
                goal: "1. 第一步\n2. 第二步".to_string(),
            }
        );

        // 任务正文中的 `--tier` 不得被误解析为工作流参数
        let parsed_inline_flag =
            parse_workflow_args("dev 排查 --tier 报错\n- 复现步骤\n- 补充回归测试").unwrap();
        let goal_with_list = match parsed_inline_flag {
            WorkflowCommand::Start { name, tier, goal } => {
                assert_eq!(name, "dev");
                assert_eq!(tier, WorkflowTier::Auto);
                goal
            }
            other => panic!("expected Start, got {other:?}"),
        };
        assert_eq!(goal_with_list, "排查 --tier 报错\n- 复现步骤\n- 补充回归测试");
        assert_eq!(
            crate::orchestrator::classify_tier(&goal_with_list, WorkflowTier::Auto),
            crate::orchestrator::classify_tier(
                "排查 --tier 报错\n- 复现步骤\n- 补充回归测试",
                WorkflowTier::Auto
            )
        );
        assert!(parse_workflow_args("dev --tier parallel\n   \n").is_err());
        assert!(parse_workflow_args("dev --tier=").is_err());
    }

    struct MockWorkflowLlm {
        reply: String,
        seen_user_messages: Arc<std::sync::Mutex<Vec<Vec<String>>>>,
        mid_turn_push: Option<(Inbox, String)>,
    }

    impl LlmClient for MockWorkflowLlm {
        async fn chat_stream(
            &self,
            _session_id: &str,
            messages: &[crate::llm::Message],
            _tools: &[crate::llm::ToolDefinition],
            _cancel: &CancellationToken,
            on_delta: &mut (impl FnMut(crate::llm::StreamDelta<'_>) + Send),
        ) -> Result<crate::llm::ChatOutcome> {
            let users: Vec<String> = messages
                .iter()
                .filter(|m| m.role == "user")
                .filter_map(|m| m.content.clone())
                .collect();
            self.seen_user_messages.lock().unwrap().push(users);
            if let Some((inbox, line)) = &self.mid_turn_push {
                let mut input_box = InputBox::new(Default::default(), AgentMode::Build, false).unwrap();
                accept_line(
                    &mut input_box,
                    inbox,
                    line.clone(),
                    SendMode::Queue,
                    &CommandRegistry::default(),
                );
            }
            on_delta(crate::llm::StreamDelta::Text(&self.reply));
            Ok(crate::llm::ChatOutcome {
                cut: None,
                message: crate::llm::Message::assistant(self.reply.clone()),
                usage: None,
            })
        }

        async fn chat_once(
            &self,
            _session_id: &str,
            _messages: &[crate::llm::Message],
            _cancel: &CancellationToken,
        ) -> Result<crate::llm::ChatOutcome> {
            Ok(crate::llm::ChatOutcome {
                cut: None,
                message: crate::llm::Message::assistant(self.reply.clone()),
                usage: None,
            })
        }
    }

    #[tokio::test]
    async fn workflow_op_isolates_inbox_and_restores_draft_on_gate_pause() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_wf_inbox_iso_{nanos}"));
        let work = base.join("work");
        let sessions = base.join("sessions");
        std::fs::create_dir_all(&work).unwrap();

        let make_def = |require_approval: bool| crate::workflow::WorkflowDef {
            name: "iso".to_string(),
            description: "隔离测试".to_string(),
            default_tier: WorkflowTier::Fast,
            tiers: std::collections::BTreeMap::from([(
                "fast".to_string(),
                vec!["implement".to_string()],
            )]),
            stages: vec![crate::workflow::WorkflowStageDef {
                id: "implement".to_string(),
                title: "实现".to_string(),
                kind: crate::workflow::WorkflowStageKind::MainTurn,
                role: None,
                require_approval,
                input_artifacts: Vec::new(),
                optional_input_artifacts: Vec::new(),
                output_artifact: Some("implementation.md".to_string()),
                prompt_template: "执行阶段：{{task}}".to_string(),
            }],
            source_path: None,
        };

        let run_case = |require_approval: bool, sub: &str| {
            let work = work.clone();
            let sessions = sessions.clone();
            let def = make_def(require_approval);
            let sub = sub.to_string();
            async move {
                let store = SessionStore::create(sessions, format!("s_wf_{sub}"), &work, "mock")
                    .unwrap();
                let wf_store = WorkflowStore::new(store.workflows_dir());
                let inbox = Inbox::default();
                let mut input_box = InputBox::new(Default::default(), AgentMode::Build, false).unwrap();
                let commands = CommandRegistry::default();
                // 预存一条 SendMode::Now 可直达消息 + 一条工作流期间以 SendMode::Queue 入队的跟进消息
                inbox.push("预存立刻消息".to_string(), Some("预存立刻消息".to_string()));
                accept_line(
                    &mut input_box,
                    &inbox,
                    "队列跟进消息".to_string(),
                    SendMode::Queue,
                    &commands,
                );

                let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
                let client = MockWorkflowLlm {
                    reply: format!("干净实现-{sub}"),
                    seen_user_messages: Arc::clone(&seen),
                    mid_turn_push: Some((inbox.clone(), "运行中跟进消息".to_string())),
                };
                let cfg = Config::default();
                let opts = build_agent_options(
                    &cfg,
                    &work,
                    &store,
                    DEFAULT_LIMITS,
                    AgentMode::Build,
                    Some(0),
                );
                let mut agent = Agent::new(
                    client,
                    ToolBox::new(work.clone()).unwrap(),
                    opts,
                    Some(store),
                    Vec::new(),
                );
                agent.set_inbox(inbox.clone());
                let screen = Screen::new(false);
                screen.init_live_for_test();

                let res = run_workflow_op_with_gate(
                    WorkflowOp::Start {
                        goal: "实现隔离",
                        tier: WorkflowTier::Fast,
                    },
                    &def,
                    &mut agent,
                    &wf_store,
                    &screen,
                    false,
                    CancellationToken::new(),
                    |_, _| crate::orchestrator::GateDecision::Abort,
                )
                .await;
                (res, seen, inbox, wf_store)
            }
        };

        // 1. 完成态：implementation.md 不受预存或运行中跟进消息污染，且 inbox 保留全部待处理消息
        let (done_res, done_seen, done_inbox, wf_store) = run_case(false, "ok").await;
        let done_state = done_res.unwrap();
        assert_eq!(done_state.status, UnitStatus::Completed);
        assert!(!should_restore_inbox_after_workflow(&Ok(done_state.clone()), false));
        {
            let recorded = done_seen.lock().unwrap();
            assert_eq!(recorded.len(), 1, "隔离轮次不应因 inbox.has_ready() 续跑");
            let joined = recorded[0].join("\n");
            assert!(joined.contains("实现隔离"), "{joined}");
            assert!(!joined.contains("预存立刻消息"), "{joined}");
            assert!(!joined.contains("队列跟进消息"), "{joined}");
            assert!(!joined.contains("运行中跟进消息"), "{joined}");
        }
        let impl_artifact = std::fs::read_to_string(
            wf_store
                .artifacts_dir(&done_state.run_id)
                .unwrap()
                .join("implementation.md"),
        )
        .unwrap();
        assert!(impl_artifact.contains("干净实现-ok"), "{impl_artifact}");
        assert!(!impl_artifact.contains("预存立刻消息"), "{impl_artifact}");
        assert!(!impl_artifact.contains("队列跟进消息"), "{impl_artifact}");
        assert!(!impl_artifact.contains("运行中跟进消息"), "{impl_artifact}");
        assert!(done_inbox.has_ready());
        assert_eq!(
            done_inbox.drain(),
            ["预存立刻消息", "队列跟进消息", "运行中跟进消息"]
        );

        // 2. 门禁暂停态：should_restore_inbox_after_workflow 为 true，inbox.drain() 完整恢复至 Draft
        let (paused_res, paused_seen, paused_inbox, _) = run_case(true, "paused").await;
        let paused_state = paused_res.as_ref().unwrap();
        assert_eq!(paused_state.status, UnitStatus::Pending);
        assert_eq!(paused_seen.lock().unwrap().len(), 1);
        assert!(should_restore_inbox_after_workflow(&paused_res, false));
        let mut held = VecDeque::new();
        let mut draft = Draft::from("原有草稿".to_string());
        hold_unsent(None, &mut held, &paused_inbox, &mut draft);
        assert_eq!(held.len(), 1);
        let restored = Draft::returned(held.pop_front().unwrap());
        assert_eq!(
            restored.split().0,
            "预存立刻消息\n队列跟进消息\n运行中跟进消息\n原有草稿"
        );
        assert!(paused_inbox.drain().is_empty());

        std::fs::remove_dir_all(base).unwrap();
    }
}
