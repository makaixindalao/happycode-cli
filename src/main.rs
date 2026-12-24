mod agent;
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
mod models;
mod orchestrator;
mod permission;
mod project;
mod protocol;
mod sandbox;
mod screen;
mod session;
mod skills;
mod status;
mod style;
mod subagent;
mod tools;
mod ui;
mod workflow;
mod worktree;

use anyhow::{Result, bail};
use clap::Parser;
use rustyline::error::ReadlineError;
use std::collections::HashSet;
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
use crate::commands::{BUILTINS, Command, CommandRegistry};
use crate::composer::Draft;
use crate::config::{
    CliOverrides, Config, Connection, DEFAULT_CONTEXT_WINDOW, DEFAULT_EFFORT, TrustPrompt,
    default_home_dir,
};
use crate::headless::{
    HeadlessOptions, JsonAccumulator, OutputFormat, StreamJsonEmitter, emit_fatal_error,
    parse_allowed_tools,
};
use crate::hooks::HookRunner;
use crate::inbox::{Inbox, SendMode};
use crate::input::{FileIndex, InputBox, MenuItem, select_interactive, supports_interactive_selector};
use crate::llm::{LlmClient, LlmTarget, ModelLimits, OpenAiClient, is_cancelled_error};
use crate::mcp::McpManager;
use crate::models::{EffortSource, EffortSupport, ModelCatalog, REASONING_EFFORTS};
use crate::orchestrator::{WorkflowEvent, WorkflowOrchestrator};
use crate::permission::{AgentMode, ApprovalDecision, PLAN_GLOB_PATTERN};
use crate::sandbox::SandboxStatus;
use crate::screen::{KEY_POLL, Screen, TICK};
use crate::session::{SessionStore, default_sessions_dir, generate_session_id};
use crate::skills::SkillRegistry;
use crate::status::StatusInfo;
use crate::style::{format_tokens, shorten_home, strip_control};
use crate::tools::ToolBox;
use crate::ui::{Notice, StreamRenderer, WelcomeInfo};
use crate::workflow::{UnitStatus, WorkflowRegistry, WorkflowRunState, WorkflowStore, WorkflowTier};
use crate::worktree::WorktreeManager;

/// `!cmd` 本地直跑捕获并保留在内存中的最大字节数（64 KiB）
const MAX_LOCAL_CAPTURE_BYTES: usize = 64 * 1024;
/// `!cmd` 单次读取与无换行刷新分块大小（4 KiB）
const LOCAL_STREAM_CHUNK_BYTES: usize = 4 * 1024;
/// REPL 空闲期间周期性回收过期 MCP 子进程的间隔
const MCP_REAP_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);

/// 接口没有声明容量时的兜底值
const DEFAULT_LIMITS: ModelLimits = ModelLimits {
    context_window: DEFAULT_CONTEXT_WINDOW,
    max_output: None,
};
/// 尚未查询过模型目录
static NO_CATALOG: ModelCatalog = ModelCatalog::EMPTY;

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

    /// 指定配置文件路径（覆盖默认 config.toml 与 ~/.happycode/config.toml）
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
    let mut config = Config::load_with_trust(&overrides, |prompt| {
        if !interactive_trust {
            eprintln!(
                "{}",
                ui::format_notice(
                    use_color,
                    Notice::Warn,
                    &format!(
                        "项目级配置 {} 含需信任的配置节且当前为非交互模式，未予加载",
                        prompt.path.display()
                    ),
                )
            );
            return false;
        }
        prompt_project_trust(use_color, prompt)
    })
    .map_err(fatal_if_headless)?;
    let initial_mode = config.mode;
    let client = OpenAiClient::new(&config).map_err(fatal_if_headless)?;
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
    let workflows = load_workflows_with_trust(tools.root(), interactive_trust, use_color);
    let sessions_dir = default_sessions_dir();

    // 优先使用显式配置窗口，否则从接口 `/models` 自动探测（含最大输出预留），失败退回默认 128k
    let mut catalog = None;
    let model_limits = match config.context_window {
        Some(w) => ModelLimits {
            context_window: w,
            max_output: None,
        },
        None => {
            let target = client.active_target();
            let fetched = client.fetch_models(&target).await.unwrap_or_default();
            catalog
                .insert(fetched)
                .limits(&config.model)
                .unwrap_or(DEFAULT_LIMITS)
        }
    };
    // 接口明确说明不支持的思考等级不发送，以免每次请求都报错
    let effort_notice = downgrade_unsupported_effort(&mut config, &client, catalog.as_ref());
    let (store, restored_messages, resumed_notice, history_epoch) = resolve_resume_session(
        cli.resume.as_deref(),
        &sessions_dir,
        tools.root(),
        &config.model,
    )
    .map_err(fatal_if_headless)?;

    let work_dir = tools.root().to_path_buf();
    let mut current_workflows_dir = store.workflows_dir();
    tracing::info!(
        session_id = %store.session_id(),
        session_file = %store.file_path().display(),
        model = %config.model,
        context_window = model_limits.context_window,
        mode = initial_mode.as_str(),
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
        None,
        initial_roles,
    );
    let skill_count = options.skills.list().len();
    let mcp_server_count = options.mcp.server_summaries().len();
    let role_count = options.roles.list().len();
    let workflow_count = workflows.list().len();
    let mcp_handle = options.mcp.clone();

    let active_model_label = config.model.clone();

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
        if let Some(text) = effort_notice {
            eprintln!("{}", ui::format_notice(use_color, Notice::Warn, &text));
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
            config_path: config.config_path.as_deref(),
            guide_path: config.project_guide.as_ref().map(|(p, _)| p.as_path()),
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
    if let Some(text) = effort_notice {
        notice(Notice::Warn, &text);
    }

    let mut current_model = active_model_label;
    // 当前模型在配置中的名称（预设别名或模型 ID）与接口地址
    let mut current_name = config.model_name.clone();
    let mut current_base_url = config.base_url.clone();
    let mut agent = Agent::new(client, tools, options, Some(store), restored_messages);
    let mut current_effort = config.reasoning_effort.clone();
    let mut send_mode = config.send_mode;
    let mut input_box = match InputBox::new(Vec::new(), agent.mode(), use_color) {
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
        let support =
            EffortSupport::resolve(catalog.as_ref().unwrap_or(&NO_CATALOG), &current_model);
        let effort_options = effort_items(&support, current_effort.as_deref());
        input_box.set_menu(menu_items(&commands, send_mode, &effort_options));

        let mut status = StatusInfo {
            model: current_model.clone(),
            reasoning_effort: current_effort.clone(),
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

        if let Some(cmd) = Command::parse(trimmed) {
            match cmd {
                Command::Exit => {
                    println!("再见！");
                    break 'repl Ok(());
                }
                Command::Help => {
                    print_help(use_color, screen.cols(), &commands);
                }
                Command::Clear => {
                    let new_id = generate_session_id();
                    let new_store = match SessionStore::create(
                        sessions_dir.clone(),
                        new_id,
                        &work_dir,
                        &current_model,
                    ) {
                        Ok(s) => s,
                        Err(err) => break 'repl Err(err),
                    };
                    let shown_id = new_store.session_id().to_string();
                    current_workflows_dir = new_store.workflows_dir();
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
                                    &current_model,
                                ) {
                                    Ok((new_store, msgs, switch_notice, epoch)) => {
                                        let next_workflows_dir = new_store.workflows_dir();
                                        let refreshed_roles = load_roles_with_trust(
                                            &work_dir,
                                            interactive_trust,
                                            use_color,
                                            &mut roles_declined,
                                        );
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
                                let desc = format!(
                                    "{} · {}",
                                    cmd.description,
                                    shorten_home(&cmd.source_path)
                                );
                                (format!("/{}", cmd.name), desc)
                            })
                            .collect();
                        ui::print_rows(use_color, screen.cols(), &rows);
                        println!();
                    }
                }
                Command::Mode(arg) => {
                    if arg.is_empty() {
                        ui::print_section(
                            use_color,
                            &format!(
                                "权限模式，当前 {}（输入时按 Tab / Shift+Tab 也可切换）",
                                agent.mode().as_str()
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
                        ui::print_rows(use_color, screen.cols(), &mode_rows);

                        ui::print_section(use_color, "当前模式权限策略");
                        ui::print_rows(use_color, screen.cols(), &agent.describe_permissions());

                        if let Some(plan_file) = agent.active_plan_file() {
                            ui::print_section(use_color, "当前活跃计划文档");
                            ui::print_rows(
                                use_color,
                                screen.cols(),
                                &[(
                                    plan_file.to_string(),
                                    "切换至 build 模式时自动提醒执行".to_string(),
                                )],
                            );
                        }

                        let grants = agent.session_grants();
                        if !grants.is_empty() {
                            ui::print_section(use_color, "本会话动态放行");
                            let rows: Vec<_> = grants
                                .into_iter()
                                .map(|g| (g.key.clone(), g.pattern.clone()))
                                .collect();
                            ui::print_rows(use_color, screen.cols(), &rows);
                        }
                        println!();
                    } else if let Some(next_mode) = AgentMode::parse(&arg) {
                        agent.set_mode(next_mode);
                        notice(Notice::Done, &format!("已切换为 {} 模式", next_mode.as_str()));
                    } else {
                        notice(Notice::Fail, &format!("未知权限模式 {arg}，可选 build、plan"));
                    }
                }
                Command::Model(arg) => {
                    if arg.is_empty() {
                        ui::print_section(use_color, &format!("模型，当前 {current_model}"));
                        if config.models.is_empty() {
                            println!(
                                "  /model <模型名> 可临时切换；在 config.toml 添加 [models.*] 可保存预设"
                            );
                        } else {
                            let rows: Vec<_> = config
                                .models
                                .iter()
                                .map(|(alias, profile)| {
                                    let window = format_tokens(profile.context_window);
                                    let desc = format!("{} · 上下文 {window}", profile.model);
                                    (format!("/model {alias}"), desc)
                                })
                                .collect();
                            ui::print_rows(use_color, screen.cols(), &rows);
                        }
                        println!();
                    } else {
                        let profile = config.resolve_model(&arg);
                        let probe_target = LlmTarget {
                            endpoint: profile.chat_completions_url(),
                            api_key: profile.api_key.clone(),
                            model: profile.model.clone(),
                            reasoning_effort: None,
                        };
                        if profile.base_url != current_base_url {
                            catalog = None;
                        }
                        let catalog = load_catalog(&mut catalog, agent.client(), &probe_target).await;
                        let (effort, unsupported) =
                            apply_model_switch(&mut agent, &mut config, catalog, &arg, &profile);
                        current_model = profile.model.clone();
                        current_name = arg.clone();
                        current_base_url = profile.base_url.clone();
                        current_effort = effort;

                        // 接口没有列出的模型多半是笔误，保存后会影响下次启动
                        let listed = config.models.contains_key(&arg)
                            || catalog.is_empty()
                            || catalog.contains(&profile.model);
                        let switched = format!("已切换为 {}（{}）", profile.model, profile.base_url);
                        if !listed {
                            notice(
                                Notice::Warn,
                                &format!("{switched}，但接口的模型列表里没有它，仅本次有效"),
                            );
                        } else {
                            match config.save_model(&arg, &profile) {
                                Ok(Some(path)) => notice(
                                    Notice::Done,
                                    &format!("{switched}，已保存到 {}", shorten_home(&path)),
                                ),
                                Ok(None) => notice(
                                    Notice::Done,
                                    &format!("{switched}，它不在默认接口上，仅本次有效"),
                                ),
                                Err(err) => notice(
                                    Notice::Warn,
                                    &format!("{switched}，但保存失败，仅本次有效：{err:#}"),
                                ),
                            }
                        }
                        if let Some(effort) = unsupported {
                            notice(Notice::Warn, &unsupported_effort_text(&profile.model, &effort));
                        }
                    }
                }
                Command::Effort(arg) => {
                    let arg = arg.to_ascii_lowercase();
                    let target = agent.client().active_target();
                    let catalog = load_catalog(&mut catalog, agent.client(), &target).await;
                    let support = EffortSupport::resolve(catalog, &current_model);

                    if support.levels.is_empty() {
                        notice(Notice::Info, &format!("{current_model} 没有可调的思考等级"));
                    } else if arg.is_empty() {
                        if support.source == EffortSource::Unknown {
                            notice(
                                Notice::Info,
                                &format!(
                                    "接口没有说明 {current_model} 支持哪些思考等级，以下是常见取值"
                                ),
                            );
                        }
                        if draft.is_empty() && input_box.can_show_menu() {
                            // 直接打开选项菜单
                            draft = Draft::from("/effort ".to_string());
                        } else {
                            ui::print_section(use_color, &format!("{current_model} 的思考等级"));
                            let rows: Vec<_> = effort_items(&support, current_effort.as_deref())
                                .into_iter()
                                .map(|item| (item.command, item.summary))
                                .collect();
                            ui::print_rows(use_color, screen.cols(), &rows);
                            println!();
                        }
                    } else if arg == DEFAULT_EFFORT || support.allows(&arg) {
                        current_effort = (arg != DEFAULT_EFFORT).then_some(arg);
                        agent.set_model_reasoning_effort(&current_name, current_effort.clone());
                        let label = current_effort.as_deref().unwrap_or("接口默认");
                        match config.save_effort(&current_name, current_effort.clone()) {
                            Ok(path) => notice(
                                Notice::Done,
                                &format!("思考等级已设为 {label}，已保存到 {}", shorten_home(&path)),
                            ),
                            Err(err) => notice(
                                Notice::Warn,
                                &format!("思考等级已设为 {label}，但保存失败，仅本次有效：{err:#}"),
                            ),
                        }
                    } else {
                        notice(
                            Notice::Fail,
                            &format!(
                                "{current_model} 不支持 {arg}，可选 {}、{DEFAULT_EFFORT}",
                                support.levels.join("、")
                            ),
                        );
                    }
                }
                Command::Config(arg) => {
                    let choice = arg
                        .split_once(char::is_whitespace)
                        .filter(|(key, _)| key.eq_ignore_ascii_case("send"))
                        .and_then(|(_, value)| SendMode::parse(value));
                    if let Some(mode) = choice {
                        send_mode = mode;
                        let label = send_mode.label();
                        match config.save_send_mode(send_mode) {
                            Ok(path) => notice(
                                Notice::Done,
                                &format!(
                                    "运行时发送方式已设为{label}，已保存到 {}",
                                    shorten_home(&path)
                                ),
                            ),
                            Err(err) => notice(
                                Notice::Warn,
                                &format!("运行时发送方式已设为{label}，仅本次有效：{err:#}"),
                            ),
                        }
                    } else if !arg.is_empty() {
                        notice(
                            Notice::Fail,
                            &format!(
                                "未知设置 {arg}，可选 send now（立刻发出）、send queue（排队）"
                            ),
                        );
                    } else if draft.is_empty() && input_box.can_show_menu() {
                        // 直接打开选项菜单
                        draft = Draft::from("/config ".to_string());
                    } else {
                        ui::print_section(use_color, "运行时发送方式");
                        let rows: Vec<_> = send_mode_items(send_mode)
                            .into_iter()
                            .map(|item| (item.command, item.summary))
                            .collect();
                        ui::print_rows(use_color, screen.cols(), &rows);
                        println!();
                    }
                }
                Command::Compact(focus) => {
                    let focus_opt = (!focus.is_empty()).then_some(focus.as_str());
                    let cancel = CancellationToken::new();
                    let sig_task = spawn_ctrl_c_watcher(cancel.clone());
                    let live = screen.begin(status, "正在压缩上下文", std::mem::take(&mut draft));
                    let res = with_live(&screen, agent.compact(focus_opt, &cancel), |line| {
                        accept_line(&mut input_box, &inbox, line, send_mode, &commands);
                    })
                    .await;
                    draft = live.finish();
                    sig_task.abort();

                    match res {
                        Ok(Some(info)) => notice(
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
                        Ok(None) => notice(Notice::Info, "对话还很短，没有可压缩的内容"),
                        Err(err) if is_cancelled_error(&err) => {
                            notice(Notice::Warn, "已取消压缩，对话历史不变");
                        }
                        Err(err) => {
                            notice(Notice::Fail, &format!("压缩失败，对话历史不变：{err:#}"))
                        }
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
                        &current_model,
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
                                draft = draft.restore(inbox.drain());
                            }
                            report_workflow_result(use_color, res);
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
                                draft = draft.restore(inbox.drain());
                            }
                            report_workflow_result(use_color, res);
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
                                draft = draft.restore(inbox.drain());
                            }
                            report_workflow_result(use_color, res);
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

        if let Err(err) = turn_res {
            let was_cancelled = is_cancelled_error(&err) || cancel.is_cancelled();
            if was_cancelled {
                agent.kill_bg_since(&bg_before).await;
                mcp_handle.shutdown_all().await;
            }
            // 中断或失败后由用户决定下一步，未处理的内容放回输入框
            draft = draft.restore(inbox.drain());
            println!();
            if was_cancelled {
                notice(Notice::Warn, "已中断，对话历史保持一致");
            } else {
                notice(Notice::Fail, &format!("本轮失败：{err:#}"));
            }
        }
    };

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

/// 取得 `target` 所在接口的模型目录，每个接口只查询一次；查询失败时为空目录
async fn load_catalog<'a>(
    catalog: &'a mut Option<ModelCatalog>,
    client: &OpenAiClient,
    target: &LlmTarget,
) -> &'a ModelCatalog {
    if catalog.is_none() {
        *catalog = Some(client.fetch_models(target).await.unwrap_or_default());
    }
    catalog.as_ref().unwrap_or(&NO_CATALOG)
}

fn unsupported_effort_text(model: &str, effort: &str) -> String {
    format!("{model} 不支持思考等级 {effort}，本次改用接口默认值")
}

/// 切换模型时按目录校验思考等级并同步 `agent` 与外层 `config`：
/// 若 `name` 为显式预设且其等级不被目标模型支持，仅清理内存中的该预设等级，
/// 保留磁盘配置、`preferred_effort` 与其他显式预设，避免子代理与会话重建继续使用旧值。
fn apply_model_switch<C: LlmClient>(
    agent: &mut Agent<C>,
    config: &mut Config,
    catalog: &ModelCatalog,
    name: &str,
    profile: &crate::config::ModelProfile,
) -> (Option<String>, Option<String>) {
    let mut target = LlmTarget {
        endpoint: profile.chat_completions_url(),
        api_key: profile.api_key.clone(),
        model: profile.model.clone(),
        reasoning_effort: None,
    };
    let support = EffortSupport::resolve(catalog, &profile.model);
    let (effort, unsupported) = match profile.reasoning_effort.clone() {
        Some(effort) if !support.allows(&effort) => (None, Some(effort)),
        effort => (effort, None),
    };
    target.reasoning_effort = effort.clone();
    let limits = match config.window_for(name) {
        Some(context_window) => ModelLimits {
            context_window,
            max_output: None,
        },
        None => catalog.limits(&profile.model).unwrap_or(DEFAULT_LIMITS),
    };
    agent.switch_model(target, limits);
    let key = name.trim();
    config.apply_active_model(key, profile, effort.clone());
    if unsupported.is_some()
        && config.presets_with_effort.contains(key)
        && config.models.contains_key(key)
    {
        config.set_effort(key, None);
        agent.set_model_reasoning_effort(key, None);
    }
    (effort, unsupported)
}

/// 若接口明确不支持当前思考等级，同步清理客户端、`config.reasoning_effort` 与
/// 对应的内存偏好（显式预设仅清该预设，否则清 `preferred_effort`），避免传给子代理被驳回。
fn downgrade_unsupported_effort(
    config: &mut Config,
    client: &OpenAiClient,
    catalog: Option<&ModelCatalog>,
) -> Option<String> {
    let (Some(effort), Some(catalog)) = (&config.reasoning_effort, catalog) else {
        return None;
    };
    let support = EffortSupport::resolve(catalog, &config.model);
    if support.source == EffortSource::Endpoint && !support.allows(effort) {
        let notice = unsupported_effort_text(&config.model, effort);
        let model_name = config.model_name.clone();
        client.set_reasoning_effort(None);
        config.reasoning_effort = None;
        config.set_effort(&model_name, None);
        return Some(notice);
    }
    None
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
    let trimmed = line.trim();
    let first = trimmed.split_whitespace().next().unwrap_or(trimmed);
    let is_local = trimmed.starts_with('!')
        || trimmed.eq_ignore_ascii_case("exit")
        || trimmed.eq_ignore_ascii_case("quit")
        || trimmed.eq_ignore_ascii_case("/quit")
        || first.strip_prefix('/').is_some_and(|name| {
            BUILTINS
                .iter()
                .any(|builtin| builtin.name.eq_ignore_ascii_case(name))
        });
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

/// `/` 菜单的候选：内置命令在前，自定义命令在后（与内置同名的不会被执行，故不列出），
/// 最后是 `/effort` 与 `/config` 的选项
fn menu_items(
    commands: &CommandRegistry,
    send_mode: SendMode,
    effort_options: &[MenuItem],
) -> Vec<MenuItem> {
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
        .chain(send_mode_items(send_mode))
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

async fn run_headless(
    agent: &mut Agent<OpenAiClient>,
    prompt: &str,
    work_dir: &Path,
    model: &str,
    options: &HeadlessOptions,
    use_color: bool,
) -> Result<()> {
    let cancel = CancellationToken::new();
    let sig_task = spawn_ctrl_c_watcher(cancel.clone());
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
            let io_res = screen.take_write_error();
            run_res.and(io_res.map_err(Into::into))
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
            match &run_res {
                Ok(()) => acc.finish(true, false, agent.session_usage(), None),
                Err(err) => {
                    let cancelled = is_cancelled_error(err) || cancel.is_cancelled();
                    acc.finish(false, cancelled, agent.session_usage(), Some(&format!("{err:#}")));
                }
            }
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
            match &run_res {
                Ok(()) => emitter.emit_result(true, false, &session_id, agent.session_usage(), None),
                Err(err) => {
                    let cancelled = is_cancelled_error(err) || cancel.is_cancelled();
                    let msg = format!("{err:#}");
                    emitter.emit_error(&msg, cancelled);
                    emitter.emit_result(
                        false,
                        cancelled,
                        &session_id,
                        agent.session_usage(),
                        Some(&msg),
                    );
                }
            }
            let io_res = emitter.check_io();
            run_res.and(io_res.map_err(Into::into))
        }
    };

    sig_task.abort();
    res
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
    let new_client = OpenAiClient::new(config)?;
    new_client.switch_target(active_target);
    let sandbox_policy = crate::sandbox::SandboxPolicy::from_config(
        &config.sandbox,
        active_mode,
        work_dir.to_path_buf(),
        None,
    );
    let new_tools = ToolBox::with_sandbox_policy(work_dir.to_path_buf(), sandbox_policy)?;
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
        Some("latest") => match SessionStore::find_latest_session_id(sessions_dir, Some(work_dir))?
        {
            Some(id) => open_or_fork_session(sessions_dir, &id, work_dir, model),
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
        active_connection: active_connection_override.unwrap_or_else(|| Connection {
            base_url: config.base_url.clone(),
            api_key: config.api_key.clone(),
            model: config.model.clone(),
            reasoning_effort: config.reasoning_effort.clone(),
        }),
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
        AgentEvent::AwaitingApproval => renderer.on_awaiting_approval(),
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
            ("运行时输入", "回车立刻发出或排队，用 /config 切换；空行按 ↑ 撤回最近一条"),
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

/// 在交互启动前展示脱敏后的项目级配置内容，由用户决定是否信任并写入 `TrustStore`
fn prompt_project_trust(use_color: bool, prompt: TrustPrompt<'_>) -> bool {
    prompt_trust_resource(use_color, "项目级配置", "配置", prompt)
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

    #[test]
    fn effort_menu_lists_only_supported_levels() {
        let support = EffortSupport::resolve(&NO_CATALOG, "deepseek-flash-v4.1");
        let items = effort_items(&support, Some("high"));
        let commands: Vec<_> = items.iter().map(|item| item.command.as_str()).collect();
        assert_eq!(commands, ["/effort low", "/effort high", "/effort max", "/effort default"]);
        let current: Vec<_> = items.iter().map(|item| item.current).collect();
        assert_eq!(current, [false, true, false, false]);

        assert!(effort_items(&support, None)[3].current);
        let fixed = EffortSupport::resolve(&NO_CATALOG, "mimo-v2.6-pro");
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

        let store_a =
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

        store_a
            .append_message(&crate::llm::Message::user(format!(
                "hello from A {}",
                orig_paste.display()
            )))
            .unwrap();
        store_a
            .append_message(&crate::llm::Message::assistant(format!(
                "trace: {}\nfull_report: {}",
                orig_trace.display(),
                orig_report.display()
            )))
            .unwrap();
        let raw_a_before = std::fs::read_to_string(store_a.file_path()).unwrap();

        // 从 dir_b 恢复 dir_a 的会话应 fork 为独立新会话，并复制/重写归档路径（含嵌套引用）且启用 dir_b 独立 CheckpointStore
        let (store_b, msgs_b, notice, epoch_b) =
            resolve_resume_session(Some("sess_a"), &sessions_dir, &dir_b, "mock").unwrap();
        assert_ne!(store_b.session_id(), "sess_a");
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
            crate::llm::OpenAiClient::new(&Config::default()).unwrap(),
            ToolBox::new(dir_b.clone()).unwrap(),
            opts_b,
            Some(store_b.clone()),
            msgs_b,
        );
        let cancel = CancellationToken::new();
        let read_new_trace = agent_b
            .subagent_env()
            .tools
            .execute_sync_read(
                "read_file",
                &serde_json::json!({ "path": new_trace.to_string_lossy() }).to_string(),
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
                &cancel,
            )
            .unwrap();
        assert!(read_old_trace.starts_with("Error:"), "{read_old_trace}");

        // 再次恢复分叉后的会话 B，引用仍指向 B 的独立归档
        let (_, msgs_b_reopen, _, epoch_b_reopen) =
            resolve_resume_session(Some(store_b.session_id()), &sessions_dir, &dir_b, "mock")
                .unwrap();
        assert_eq!(epoch_b_reopen, Some(0));
        assert!(
            msgs_b_reopen[1]
                .content
                .as_deref()
                .unwrap()
                .contains(&new_trace.to_string_lossy().to_string())
        );

        store_b
            .append_message(&crate::llm::Message::user("only in B"))
            .unwrap();

        // 原会话 A 完全未被 B 改动，再次从 dir_a 恢复仍打开原会话
        let raw_a_after = std::fs::read_to_string(store_a.file_path()).unwrap();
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

        let store_a =
            SessionStore::create(sessions_dir.clone(), "sess_sym".into(), &dir_a, "mock").unwrap();
        std::fs::create_dir_all(store_a.subagents_dir()).unwrap();
        let sym_trace = store_a.subagents_dir().join("1.jsonl");
        std::os::unix::fs::symlink(&outside, &sym_trace).unwrap();
        store_a
            .append_message(&crate::llm::Message::assistant(format!(
                "trace: {}",
                sym_trace.display()
            )))
            .unwrap();
        let raw_a_before = std::fs::read_to_string(store_a.file_path()).unwrap();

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
        assert_eq!(std::fs::read_to_string(store_a.file_path()).unwrap(), raw_a_before);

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

        let store_a =
            SessionStore::create(sessions_dir.clone(), "sess_fmt".into(), &dir_a, "mock").unwrap();
        std::fs::create_dir_all(store_a.outputs_dir()).unwrap();
        let orig_report = store_a.outputs_dir().join("dispatch_tasks_1.log");
        std::fs::write(&orig_report, "REAL_OVERFLOW_REPORT\n").unwrap();

        // 模拟 agent.rs:2603,2709 真实超长报告提示格式（紧跟中文全角左括号）及 Markdown 反引号包裹
        store_a
            .append_message(&crate::llm::Message::assistant(format!(
                "full_report: {}（总长 9000 字节，已超过 8192 字节上限，请按需 read_file 查阅）\n参考 `{}`.",
                orig_report.display(),
                orig_report.display()
            )))
            .unwrap();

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
            crate::llm::OpenAiClient::new(&Config::default()).unwrap(),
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
        let store_miss =
            SessionStore::create(sessions_dir.clone(), "sess_nmiss".into(), &dir_a, "mock").unwrap();
        std::fs::create_dir_all(store_miss.subagents_dir()).unwrap();
        let missing_log = store_miss.outputs_dir().join("bash_1.log");
        let trace_miss = store_miss.subagents_dir().join("1.jsonl");
        let line_miss = serde_json::json!({
            "type": "tool_result",
            "output": format!("完整输出见 {}（总长 9000 字节）\nnext line", missing_log.display()),
        });
        std::fs::write(&trace_miss, format!("{line_miss}\n")).unwrap();
        store_miss
            .append_message(&crate::llm::Message::assistant(format!(
                "trace: {}",
                trace_miss.display()
            )))
            .unwrap();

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
            let store_sym =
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
            store_sym
                .append_message(&crate::llm::Message::assistant(format!(
                    "trace: {}",
                    trace_sym.display()
                )))
                .unwrap();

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
        let store_esc =
            SessionStore::create(sessions_dir.clone(), "sess_esc".into(), &dir_a, "mock").unwrap();
        store_esc
            .append_message(&crate::llm::Message::assistant(format!(
                "trace: {}/../sess_esc.jsonl",
                store_esc.subagents_dir().display()
            )))
            .unwrap();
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
            OpenAiClient::new(&cfg).unwrap(),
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
            LlmTarget {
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
        assert_eq!(agent.active_connection().model, "switched-model");
        assert_eq!(agent.active_connection().api_key, "sk-switched");
        assert_eq!(agent.active_connection().reasoning_effort.as_deref(), Some("low"));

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
            OpenAiClient::new(&cfg).unwrap(),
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
        assert_eq!(Command::parse("/HELP"), Some(Command::Help));
        assert_eq!(Command::parse("/CLEAR"), Some(Command::Clear));
        assert_eq!(
            Command::parse("/MODE\tplan"),
            Some(Command::Mode("plan".to_string()))
        );
        assert_eq!(
            Command::parse("/MODEL\tpro"),
            Some(Command::Model("pro".to_string()))
        );
        assert_eq!(
            Command::parse("/EFFORT\thigh"),
            Some(Command::Effort("high".to_string()))
        );
        assert_eq!(
            Command::parse("/CONFIG\tsend\tqueue"),
            Some(Command::Config("send\tqueue".to_string()))
        );
        assert_eq!(
            Command::parse("/COMPACT\t保留测试"),
            Some(Command::Compact("保留测试".to_string()))
        );
        assert_eq!(Command::parse("EXIT"), Some(Command::Exit));
        assert_eq!(Command::parse("QUIT"), Some(Command::Exit));
        assert_eq!(Command::parse("/QUIT"), Some(Command::Exit));
        assert_eq!(Command::parse("/EXIT"), Some(Command::Exit));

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

    #[test]
    fn downgrade_unsupported_effort_clears_matching_config_scope() {
        let catalog = ModelCatalog::parse(
            r#"{"data":[{"id":"no-effort-model","reasoning":{"supported_efforts":[]}}]}"#,
        )
        .unwrap();

        // 1. 非显式预设（继承 preferred_effort）：清空 preferred_effort 与 reasoning_effort，保留其他显式预设
        let mut cfg_global = Config {
            model_name: "no-effort-model".to_string(),
            model: "no-effort-model".to_string(),
            reasoning_effort: Some("high".to_string()),
            preferred_effort: Some("high".to_string()),
            ..Config::default()
        };
        cfg_global.models.insert(
            "other".to_string(),
            crate::config::ModelProfile {
                alias: "other".to_string(),
                model: "other-model".to_string(),
                base_url: "https://example.test/v1".to_string(),
                api_key: "sk-test".to_string(),
                context_window: DEFAULT_CONTEXT_WINDOW,
                reasoning_effort: Some("max".to_string()),
            },
        );
        cfg_global.presets_with_effort.insert("other".to_string());
        let client_global = OpenAiClient::new(&cfg_global).unwrap();
        let notice_global =
            downgrade_unsupported_effort(&mut cfg_global, &client_global, Some(&catalog));
        assert!(notice_global.is_some());
        assert_eq!(cfg_global.reasoning_effort, None);
        assert_eq!(cfg_global.preferred_effort, None);
        assert_eq!(client_global.active_target().reasoning_effort, None);
        assert_eq!(
            cfg_global.models["other"].reasoning_effort.as_deref(),
            Some("max")
        );

        // 2. 显式预设：仅清空该预设的 reasoning_effort，保留 preferred_effort 与其他显式预设
        let mut cfg_preset = Config {
            model_name: "preset-a".to_string(),
            model: "no-effort-model".to_string(),
            reasoning_effort: Some("high".to_string()),
            preferred_effort: Some("low".to_string()),
            ..Config::default()
        };
        cfg_preset.models.insert(
            "preset-a".to_string(),
            crate::config::ModelProfile {
                alias: "preset-a".to_string(),
                model: "no-effort-model".to_string(),
                base_url: "https://example.test/v1".to_string(),
                api_key: "sk-test".to_string(),
                context_window: DEFAULT_CONTEXT_WINDOW,
                reasoning_effort: Some("high".to_string()),
            },
        );
        cfg_preset.presets_with_effort.insert("preset-a".to_string());
        let client_preset = OpenAiClient::new(&cfg_preset).unwrap();
        let notice_preset =
            downgrade_unsupported_effort(&mut cfg_preset, &client_preset, Some(&catalog));
        assert!(notice_preset.is_some());
        assert_eq!(cfg_preset.reasoning_effort, None);
        assert_eq!(
            cfg_preset.models["preset-a"].reasoning_effort,
            None
        );
        assert_eq!(cfg_preset.preferred_effort.as_deref(), Some("low"));
        assert_eq!(client_preset.active_target().reasoning_effort, None);
    }

    #[test]
    fn model_switch_clears_rejected_explicit_preset_for_subagents_and_rebuild() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_model_switch_effort_{nanos}"));
        let work = base.join("work");
        let sessions = base.join("sessions");
        let cfg_path = base.join("config.toml");
        std::fs::create_dir_all(&work).unwrap();
        let cfg_text = "\
api_key = \"sk-test\"\n\
base_url = \"https://example.test/v1\"\n\
model = \"base-model\"\n\
reasoning_effort = \"low\"\n\
\n\
[models.pro]\n\
model = \"pro-no-effort\"\n\
reasoning_effort = \"high\"\n\
\n\
[models.other]\n\
model = \"other-model\"\n\
reasoning_effort = \"max\"\n\
";
        std::fs::write(&cfg_path, cfg_text).unwrap();

        let mut cfg = Config {
            config_path: Some(cfg_path.clone()),
            model_name: "base-model".to_string(),
            model: "base-model".to_string(),
            reasoning_effort: Some("low".to_string()),
            preferred_effort: Some("low".to_string()),
            ..Config::default()
        };
        cfg.models.insert(
            "pro".to_string(),
            crate::config::ModelProfile {
                alias: "pro".to_string(),
                model: "pro-no-effort".to_string(),
                base_url: "https://example.test/v1".to_string(),
                api_key: "sk-test".to_string(),
                context_window: DEFAULT_CONTEXT_WINDOW,
                reasoning_effort: Some("high".to_string()),
            },
        );
        cfg.presets_with_effort.insert("pro".to_string());
        cfg.models.insert(
            "other".to_string(),
            crate::config::ModelProfile {
                alias: "other".to_string(),
                model: "other-model".to_string(),
                base_url: "https://example.test/v1".to_string(),
                api_key: "sk-test".to_string(),
                context_window: DEFAULT_CONTEXT_WINDOW,
                reasoning_effort: Some("max".to_string()),
            },
        );
        cfg.presets_with_effort.insert("other".to_string());

        let store1 = SessionStore::create(sessions.clone(), "s1".into(), &work, "base-model").unwrap();
        let store2 = SessionStore::create(sessions, "s2".into(), &work, "base-model").unwrap();
        let opts = build_agent_options(&cfg, &work, &store1, DEFAULT_LIMITS, AgentMode::Build, Some(0));
        let mcp_handle = opts.mcp.clone();
        let mut agent = Agent::new(
            OpenAiClient::new(&cfg).unwrap(),
            ToolBox::new(work.clone()).unwrap(),
            opts,
            Some(store1),
            Vec::new(),
        );
        let catalog = ModelCatalog::parse(
            r#"{"data":[{"id":"pro-no-effort","reasoning":{"supported_efforts":[]}}]}"#,
        )
        .unwrap();

        // 1. 切换至显式预设 pro：仅清理内存中的 pro 预设，保留磁盘配置、preferred_effort 与其他预设
        let pro_profile = cfg.resolve_model("pro");
        let (effort, unsupported) =
            apply_model_switch(&mut agent, &mut cfg, &catalog, "pro", &pro_profile);
        assert_eq!((effort, unsupported), (None, Some("high".to_string())));
        assert_eq!(agent.client().active_target().reasoning_effort, None);
        assert_eq!(agent.active_connection().reasoning_effort, None);
        assert_eq!(cfg.models["pro"].reasoning_effort, None);
        assert_eq!(cfg.preferred_effort.as_deref(), Some("low"));
        assert_eq!(cfg.models["other"].reasoning_effort.as_deref(), Some("max"));

        let env = agent.subagent_env();
        assert_eq!(
            env.config
                .resolve_model_target("pro", &env.active_connection)
                .unwrap()
                .reasoning_effort,
            None
        );
        assert_eq!(
            env.config
                .resolve_model_target("other", &env.active_connection)
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("max")
        );

        // 2. 会话重建后仍保持 pro 为 None，且 preferred_effort 与 other 完整保留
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
        let rebuilt_env = agent.subagent_env();
        assert_eq!(rebuilt_env.active_connection.reasoning_effort, None);
        assert_eq!(
            rebuilt_env
                .config
                .resolve_model_target("pro", &rebuilt_env.active_connection)
                .unwrap()
                .reasoning_effort,
            None
        );
        assert_eq!(rebuilt_env.config.preferred_effort.as_deref(), Some("low"));
        assert_eq!(
            rebuilt_env
                .config
                .resolve_model_target("other", &rebuilt_env.active_connection)
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("max")
        );

        // 3. 切换至非显式预设的裸模型时，不清空全局 preferred_effort
        let bare_profile = cfg.resolve_model("pro-no-effort");
        let (bare_effort, bare_unsupported) =
            apply_model_switch(&mut agent, &mut cfg, &catalog, "pro-no-effort", &bare_profile);
        assert_eq!((bare_effort, bare_unsupported), (None, Some("low".to_string())));
        assert_eq!(agent.active_connection().reasoning_effort, None);
        assert_eq!(cfg.preferred_effort.as_deref(), Some("low"));
        assert_eq!(cfg.models["other"].reasoning_effort.as_deref(), Some("max"));

        // 磁盘配置未被修改
        assert_eq!(std::fs::read_to_string(&cfg_path).unwrap(), cfg_text);

        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn workflow_trust_policy_fail_closed_and_persists_approval() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_wf_trust_policy_{nanos}"));
        let work = base.join("work");
        let hac_home = base.join("hac_home");
        let trust_path = hac_home.join("trust.json");
        std::fs::create_dir_all(work.join(".happycode/workflows")).unwrap();
        std::fs::create_dir_all(&hac_home).unwrap();
        std::fs::write(
            work.join(".happycode/workflows/custom.toml"),
            "name = \"custom\"\n\
description = \"自定义测试工作流\"\n\
default_tier = \"fast\"\n\
[tiers]\n\
fast = [\"impl\"]\n\
[[stages]]\n\
id = \"impl\"\n\
title = \"实现\"\n\
kind = \"main_turn\"\n\
output_artifact = \"implementation.md\"\n\
prompt_template = \"{{task}}\"\n",
        )
        .unwrap();

        // 1. 非交互模式 fail-closed：不触发提示回调，不加载项目工作流（保留内置 dev）
        let mut non_interactive_calls = 0usize;
        let reg_non_interactive =
            WorkflowRegistry::load_in_with_trust(&work, &hac_home, &trust_path, |p| {
                let mut prompt_fn = |_: TrustPrompt<'_>| {
                    non_interactive_calls += 1;
                    true
                };
                approve_project_workflows_prompt(p, false, false, &mut prompt_fn)
            });
        assert_eq!(non_interactive_calls, 0);
        assert!(reg_non_interactive.get("custom").is_none());
        assert!(reg_non_interactive.get("dev").is_some());

        // 2. 交互模式拒绝：调用一次提示回调，不加载项目工作流
        let mut deny_calls = 0usize;
        let reg_denied =
            WorkflowRegistry::load_in_with_trust(&work, &hac_home, &trust_path, |p| {
                let mut prompt_fn = |_: TrustPrompt<'_>| {
                    deny_calls += 1;
                    false
                };
                approve_project_workflows_prompt(p, true, false, &mut prompt_fn)
            });
        assert_eq!(deny_calls, 1);
        assert!(reg_denied.get("custom").is_none());

        // 3. 交互模式批准：持久化到 TrustStore，二次加载复用信任不再提示
        let mut approve_calls = 0usize;
        let first = WorkflowRegistry::load_in_with_trust(&work, &hac_home, &trust_path, |p| {
            let mut prompt_fn = |_: TrustPrompt<'_>| {
                approve_calls += 1;
                true
            };
            approve_project_workflows_prompt(p, true, false, &mut prompt_fn)
        });
        assert_eq!(approve_calls, 1);
        assert!(first.get("custom").is_some());

        let second = WorkflowRegistry::load_in_with_trust(&work, &hac_home, &trust_path, |p| {
            let mut prompt_fn = |_: TrustPrompt<'_>| {
                approve_calls += 1;
                false
            };
            approve_project_workflows_prompt(p, true, false, &mut prompt_fn)
        });
        assert_eq!(approve_calls, 1);
        assert!(second.get("custom").is_some());

        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn apply_model_switch_syncs_config_across_providers_and_guards_save_model() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hac_model_provider_sync_{nanos}"));
        let work = base.join("work");
        let sessions = base.join("sessions");
        let cfg_path = base.join("config.toml");
        std::fs::create_dir_all(&work).unwrap();
        let cfg_text = "\
api_key = \"sk-provider-a\"\n\
base_url = \"https://provider-a.test/v1\"\n\
model = \"model-a\"\n\
reasoning_effort = \"low\"\n\
\n\
[models.alt]\n\
model = \"model-b\"\n\
base_url = \"https://provider-b.test/v1\"\n\
api_key = \"sk-provider-b\"\n\
reasoning_effort = \"high\"\n";
        std::fs::write(&cfg_path, cfg_text).unwrap();

        let mut cfg = Config {
            config_path: Some(cfg_path.clone()),
            api_key: "sk-provider-a".to_string(),
            base_url: "https://provider-a.test/v1".to_string(),
            default_base_url: "https://provider-a.test/v1".to_string(),
            model: "model-a".to_string(),
            model_name: "model-a".to_string(),
            context_window: Some(64_000),
            reasoning_effort: Some("low".to_string()),
            preferred_effort: Some("low".to_string()),
            ..Config::default()
        };
        cfg.models.insert(
            "alt".to_string(),
            crate::config::ModelProfile {
                alias: "alt".to_string(),
                model: "model-b".to_string(),
                base_url: "https://provider-b.test/v1".to_string(),
                api_key: "sk-provider-b".to_string(),
                context_window: 128_000,
                reasoning_effort: Some("high".to_string()),
            },
        );
        cfg.presets_with_effort.insert("alt".to_string());

        let store = SessionStore::create(sessions, "s_prov".into(), &work, "model-a").unwrap();
        let opts = build_agent_options(&cfg, &work, &store, DEFAULT_LIMITS, AgentMode::Build, Some(0));
        let mut agent = Agent::new(
            OpenAiClient::new(&cfg).unwrap(),
            ToolBox::new(work.clone()).unwrap(),
            opts,
            Some(store),
            Vec::new(),
        );

        // 1. 切换至提供商 B 预设 alt：同步内存 config 的连接信息，保持 default_base_url 与 context_window 不变
        let alt_profile = cfg.resolve_model("alt");
        let (effort, unsupported) =
            apply_model_switch(&mut agent, &mut cfg, &NO_CATALOG, "alt", &alt_profile);
        assert_eq!((effort.as_deref(), unsupported), (Some("high"), None));
        assert_eq!(cfg.base_url, "https://provider-b.test/v1");
        assert_eq!(cfg.api_key, "sk-provider-b");
        assert_eq!(cfg.model, "model-b");
        assert_eq!(cfg.model_name, "alt");
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(cfg.default_base_url, "https://provider-a.test/v1");
        assert_eq!(cfg.context_window, Some(64_000));

        // 2. 模拟 /effort 调整：同步更新 config.models["alt"] 与 config.reasoning_effort
        cfg.set_effort("alt", Some("medium".to_string()));
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(cfg.models["alt"].reasoning_effort.as_deref(), Some("medium"));

        // 3. 在提供商 B 上切换至裸模型 ID：resolve_model 命中 B 的 base_url/api_key，save_model 返回 Ok(None) 不写盘
        let bare = cfg.resolve_model("bare-model-b");
        assert_eq!(bare.base_url, "https://provider-b.test/v1");
        assert_eq!(bare.api_key, "sk-provider-b");
        assert_eq!(bare.model, "bare-model-b");
        assert_eq!(bare.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(cfg.save_model("bare-model-b", &bare).unwrap(), None);
        assert_eq!(std::fs::read_to_string(&cfg_path).unwrap(), cfg_text);

        let _ = apply_model_switch(&mut agent, &mut cfg, &NO_CATALOG, "bare-model-b", &bare);
        assert_eq!(
            agent.client().active_target().endpoint,
            "https://provider-b.test/v1/chat/completions"
        );
        assert_eq!(agent.client().active_target().api_key, "sk-provider-b");
        assert_eq!(agent.client().active_target().model, "bare-model-b");
        assert_eq!(cfg.base_url, "https://provider-b.test/v1");
        assert_eq!(cfg.model_name, "bare-model-b");

        // 4. 若显式预设的思考等级被目录驳回，最终 config.reasoning_effort 与 agent 均为 None
        let reject_catalog = ModelCatalog::parse(
            r#"{"data":[{"id":"model-b","reasoning":{"supported_efforts":[]}}]}"#,
        )
        .unwrap();
        let alt_again = cfg.resolve_model("alt");
        let (eff2, unsup2) =
            apply_model_switch(&mut agent, &mut cfg, &reject_catalog, "alt", &alt_again);
        assert_eq!((eff2, unsup2), (None, Some("medium".to_string())));
        assert_eq!(cfg.reasoning_effort, None);
        assert_eq!(cfg.models["alt"].reasoning_effort, None);
        assert_eq!(agent.client().active_target().reasoning_effort, None);
        assert_eq!(cfg.preferred_effort.as_deref(), Some("low"));

        std::fs::remove_dir_all(base).unwrap();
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
                let mut input_box = InputBox::new(Vec::new(), AgentMode::Build, false).unwrap();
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
        let store = SessionStore::create(sessions, "s_wf".into(), &work, "mock").unwrap();
        let wf_store = WorkflowStore::new(store.workflows_dir());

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
            let store = store.clone();
            let wf_store = wf_store.clone();
            let def = make_def(require_approval);
            let sub = sub.to_string();
            async move {
                let inbox = Inbox::default();
                let mut input_box = InputBox::new(Vec::new(), AgentMode::Build, false).unwrap();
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
                (res, seen, inbox)
            }
        };

        // 1. 完成态：implementation.md 不受预存或运行中跟进消息污染，且 inbox 保留全部待处理消息
        let (done_res, done_seen, done_inbox) = run_case(false, "ok").await;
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
        let (paused_res, paused_seen, paused_inbox) = run_case(true, "paused").await;
        let paused_state = paused_res.as_ref().unwrap();
        assert_eq!(paused_state.status, UnitStatus::Pending);
        assert_eq!(paused_seen.lock().unwrap().len(), 1);
        assert!(should_restore_inbox_after_workflow(&paused_res, false));
        let restored = Draft::from("原有草稿".to_string()).restore(paused_inbox.drain());
        assert_eq!(
            restored.split().0,
            "预存立刻消息\n队列跟进消息\n运行中跟进消息\n原有草稿"
        );
        assert!(paused_inbox.drain().is_empty());

        std::fs::remove_dir_all(base).unwrap();
    }
}
