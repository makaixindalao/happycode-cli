#![forbid(unsafe_code)]

mod agent;
mod agents;
mod anthropic;
mod atomic_file;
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
mod repl;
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
use std::io::{self, IsTerminal, Read};
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

use crate::agent::Agent;
use crate::commands::CommandRegistry;
use crate::config::{CliOverrides, Config};
use crate::headless::{
    HeadlessOptions, JsonAccumulator, OutputFormat, StreamJsonEmitter, emit_fatal_error,
    handle_headless_approval, parse_allowed_tools,
};
use crate::llm::{LlmClient, OpenAiClient, is_cancelled_error};
use crate::mcp::McpManager;
use crate::memory::MemoryStore;
use crate::permission::AgentMode;
use crate::repl::{
    ReplApp, ReplInit, ResolvedSession, build_agent_options_with, dispatch_event,
    expand_if_custom_command, format_memory_welcome, load_commands_with_trust,
    load_roles_with_trust, load_skills_with_trust, load_workflows_with_trust, open_or_fork_session,
    unsupported_effort_text, warn_if_lost,
};
use crate::sandbox::SandboxStatus;
use crate::screen::Screen;
use crate::session::{SessionStore, default_sessions_dir, generate_session_id};
use crate::switcher::ModelSwitcher;
use crate::tools::ToolBox;
use crate::ui::{Notice, StreamRenderer, WelcomeInfo};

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

    /// 无头模式自动放行命中 `ask` 规则的工具调用（仍严格遵守 `deny` 规则）
    #[arg(short = 'y', long = "yes", alias = "auto-approve")]
    yes: bool,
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
        yes: cli.yes,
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
    let commands = load_commands_with_trust(tools.root(), interactive_trust, use_color);
    notices.extend(commands.notices.iter().cloned());
    let workflows = load_workflows_with_trust(tools.root(), interactive_trust, use_color);
    let sessions_dir = default_sessions_dir();

    let (models, activation) = ModelSwitcher::start(&client, profile).await;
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
    let session_id = store.session_id().to_string();
    let workflows_dir = store.workflows_dir();
    tracing::info!(
        session_id = %session_id,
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
    let mut skills_declined = false;
    let initial_skills = load_skills_with_trust(
        tools.root(),
        interactive_trust,
        use_color,
        &mut skills_declined,
    );
    notices.extend(initial_skills.notices.iter().cloned());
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
        initial_skills,
    );
    let skill_count = options.skills.list().len();
    let mcp_server_count = options.mcp.server_summaries().len();
    let role_count = options.roles.list().len();
    let workflow_count = workflows.list().len();
    let mcp_handle = options.mcp.clone();
    let active_model_label = models.active().model.clone();
    let agent = Agent::new(client, tools, options, Some(store), restored_messages);

    if let Some(prompt_arg) = cli.prompt {
        return run_headless_entry(
            agent,
            mcp_handle,
            &prompt_arg,
            &commands,
            &work_dir,
            &active_model_label,
            &headless_opts,
            &sandbox_status,
            &notices,
            use_color,
        )
        .await;
    }

    let screen = Screen::new(use_color);
    let sandbox_detail = Some(ui::format_sandbox_detail(agent.sandbox_policy()));
    ui::print_welcome(
        &WelcomeInfo {
            version: env!("CARGO_PKG_VERSION"),
            work_dir: &work_dir,
            session_id: &session_id,
            config_paths: config.config_paths().collect(),
            guide_path: config.project_guide.as_ref().map(|(p, _)| p.as_path()),
            memory_summary: Some(memory_summary),
            resumed_notice: resumed_notice.as_deref(),
            custom_command_count: commands.list().len(),
            log_dir: log_dir.as_deref(),
            sandbox_status: Some(&sandbox_status),
            sandbox_detail,
            skill_count,
            mcp_server_count,
            role_count,
            workflow_count,
        },
        screen.cols(),
        use_color,
    );

    if let SandboxStatus::Degraded { reason } = &sandbox_status {
        ui::print_notice(
            use_color,
            Notice::Warn,
            &format!("OS 进程沙箱已降级：{reason}"),
        );
    }
    for text in &notices {
        ui::print_notice(use_color, Notice::Warn, text);
    }

    let repl = match ReplApp::new(ReplInit {
        config,
        models,
        agent,
        work_dir,
        sessions_dir,
        workflows_dir,
        commands,
        workflows,
        mcp_handle: mcp_handle.clone(),
        screen,
        use_color,
        interactive_trust,
        roles_declined,
        skills_declined,
        max_turns: cli.max_turns,
        allowed_tools,
    }) {
        Ok(app) => app,
        Err(err) => {
            mcp_handle.shutdown_all().await;
            return Err(err);
        }
    };
    repl.run().await
}

#[allow(clippy::too_many_arguments)]
async fn run_headless_entry(
    mut agent: Agent<OpenAiClient>,
    mcp_handle: McpManager,
    prompt_arg: &str,
    commands: &CommandRegistry,
    work_dir: &Path,
    active_model_label: &str,
    headless_opts: &HeadlessOptions,
    sandbox_status: &SandboxStatus,
    notices: &[String],
    use_color: bool,
) -> Result<()> {
    if let SandboxStatus::Degraded { reason } = sandbox_status {
        eprintln!(
            "{}",
            ui::format_notice(
                use_color,
                Notice::Warn,
                &format!("OS 进程沙箱已降级：{reason}"),
            )
        );
    }
    for text in notices {
        eprintln!("{}", ui::format_notice(use_color, Notice::Warn, text));
    }
    let full_prompt = match compose_headless_prompt(prompt_arg, commands) {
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
        work_dir,
        active_model_label,
        headless_opts,
        use_color,
    )
    .await;
    drop(agent);
    mcp_handle.shutdown_all().await;
    res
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
    let approve_color = use_color && options.format == OutputFormat::Text;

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
                    |req| handle_headless_approval(options.yes, approve_color, &req),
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
                    |req| handle_headless_approval(options.yes, approve_color, &req),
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
                    |req| handle_headless_approval(options.yes, approve_color, &req),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::AgentRoleRegistry;
    use crate::checkpoint::RewindScope;
    use crate::commands::{Command, ConfigSetting};
    use crate::composer::Draft;
    use crate::config::DEFAULT_CONTEXT_WINDOW;
    use crate::inbox::{Inbox, SendMode};
    use crate::input::InputBox;
    use crate::llm::{LlmClient, ModelLimits};
    use crate::memory::MemoryRecallMode;
    use crate::models::{EffortSupport, ModelCatalog};
    use crate::orchestrator::WorkflowEvent;
    use crate::project::TrustPrompt;
    use crate::repl::*;
    use crate::skills::SkillRegistry;
    use crate::workflow::{UnitStatus, WorkflowRunState, WorkflowStore, WorkflowTier};
    use std::collections::VecDeque;
    use std::sync::Arc;

    const DEFAULT_LIMITS: ModelLimits = ModelLimits {
        context_window: DEFAULT_CONTEXT_WINDOW,
        max_output: None,
    };

    fn test_client() -> OpenAiClient {
        OpenAiClient::new(crate::llm::LlmTarget {
            endpoint: "https://example.test/v1/chat/completions".to_string(),
            api_key: "sk-test".to_string(),
            model: "test-model".to_string(),
            reasoning_effort: None,
            protocol: crate::protocol::ApiProtocol::OpenAi,
            max_output: None,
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
                for allow_net in [false, true] {
                    let rows = setting_rows(send, recall, allow_net);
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
                    assert_eq!(setting_at(rows.len(), 0), None);
                }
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
        assert!(!cli.yes);

        assert!(Cli::try_parse_from(["hac", "-p", "ok", "--yes"]).unwrap().yes);
        assert!(Cli::try_parse_from(["hac", "-p", "ok", "-y"]).unwrap().yes);
        assert!(
            Cli::try_parse_from(["hac", "-p", "ok", "--auto-approve"])
                .unwrap()
                .yes
        );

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
                protocol: crate::protocol::ApiProtocol::OpenAi,
                max_output: None,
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
            SkillRegistry::default(),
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
