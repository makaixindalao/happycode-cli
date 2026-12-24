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
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use crate::agent::{Agent, AgentEvent, AgentOptions};
use crate::agents::AgentRoleRegistry;
use crate::checkpoint::CheckpointStore;
use crate::commands::{BUILTINS, Command, CommandRegistry};
use crate::composer::Draft;
use crate::config::{
    CliOverrides, Config, Connection, DEFAULT_CONTEXT_WINDOW, DEFAULT_EFFORT, TrustPrompt,
    default_home_dir,
};
use crate::hooks::HookRunner;
use crate::inbox::{Inbox, SendMode};
use crate::input::{InputBox, MenuItem};
use crate::llm::{LlmClient, LlmTarget, ModelLimits, OpenAiClient, is_cancelled_error};
use crate::mcp::McpManager;
use crate::models::{EffortSource, EffortSupport, ModelCatalog, REASONING_EFFORTS};
use crate::permission::{AgentMode, ApprovalDecision, PLAN_GLOB_PATTERN};
use crate::screen::{KEY_POLL, Screen, TICK};
use crate::session::{SessionStore, default_sessions_dir, generate_session_id};
use crate::skills::SkillRegistry;
use crate::status::StatusInfo;
use crate::style::{format_tokens, shorten_home};
use crate::tools::ToolBox;
use crate::ui::{Notice, StreamRenderer, WelcomeInfo};
use crate::worktree::WorktreeManager;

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
    let cli_mode = match cli.mode.as_deref() {
        Some(raw) => Some(AgentMode::parse(raw).ok_or_else(|| {
            anyhow::anyhow!("无效的权限模式 `{raw}`，可选值：build、plan")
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
        cli.prompt.is_none() && io::stdin().is_terminal() && io::stdout().is_terminal();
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
    })?;
    let initial_mode = config.mode;
    let client = OpenAiClient::new(&config)?;
    let initial_sandbox_policy = crate::sandbox::SandboxPolicy::from_config(
        &config.sandbox,
        initial_mode,
        config.work_dir.clone(),
        None,
    );
    let tools = ToolBox::with_sandbox_policy(config.work_dir.clone(), initial_sandbox_policy)?;
    let commands = CommandRegistry::load(tools.root());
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
    let mut effort_notice = None;
    if let (Some(effort), Some(catalog)) = (&config.reasoning_effort, &catalog) {
        let support = EffortSupport::resolve(catalog, &config.model);
        if support.source == EffortSource::Endpoint && !support.allows(effort) {
            effort_notice = Some(unsupported_effort_text(&config.model, effort));
            client.set_reasoning_effort(None);
            config.reasoning_effort = None;
        }
    }
    let (store, restored_messages, resumed_notice, history_epoch) = resolve_resume_session(
        cli.resume.as_deref(),
        &sessions_dir,
        tools.root(),
        &config.model,
    )?;

    let work_dir = tools.root().to_path_buf();
    tracing::info!(
        session_id = %store.session_id(),
        session_file = %store.file_path().display(),
        model = %config.model,
        context_window = model_limits.context_window,
        mode = initial_mode.as_str(),
        "hac 会话已就绪"
    );
    let options = build_agent_options(
        &config,
        tools.root(),
        &store,
        model_limits,
        initial_mode,
        history_epoch,
    );

    let active_model_label = config.model.clone();

    // 若传入 `-p` 参数，进入无头单次执行模式（支持拼接管道 stdin）
    if let Some(prompt_arg) = cli.prompt {
        let mut agent = Agent::new(client, tools, options, Some(store), restored_messages);
        let full_prompt = compose_headless_prompt(&prompt_arg, &commands)?;
        if let Some(text) = effort_notice {
            eprintln!("{}", ui::format_notice(use_color, Notice::Warn, &text));
        }
        return run_headless(&mut agent, &full_prompt, use_color).await;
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
        },
        screen.cols(),
        use_color,
    );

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
    let mut input_box = InputBox::new(Vec::new(), agent.mode(), use_color)?;
    // 运行期间发出的内容：可立刻送达的由 Agent 取走，其余在两轮之间按顺序处理
    let inbox = screen.inbox();
    agent.set_inbox(inbox.clone());
    let mut draft = Draft::default();

    loop {
        let support =
            EffortSupport::resolve(catalog.as_ref().unwrap_or(&NO_CATALOG), &current_model);
        let effort_options = effort_items(&support, current_effort.as_deref());
        input_box.set_menu(menu_items(&commands, send_mode, &effort_options));

        let mut status = StatusInfo {
            model: current_model.clone(),
            reasoning_effort: current_effort.clone(),
            used_tokens: agent.estimated_context_tokens(),
            context_window: agent.context_window(),
            cache_hit_pct: None,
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
                break;
            }
            Err(err) => return Err(err.into()),
        };

        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }
        // 运行期间发出的内容在发出时已记入历史
        if !from_queue {
            input_box.add_history(trimmed);
        }

        if matches!(trimmed, "/exit" | "/quit" | "exit" | "quit") {
            println!("再见！");
            break;
        }

        if trimmed == "/clear" {
            let new_id = generate_session_id();
            let new_store =
                SessionStore::create(sessions_dir.clone(), new_id, &work_dir, &current_model)?;
            let shown_id = new_store.session_id().to_string();
            agent.clear_history(Some(new_store));
            notice(Notice::Done, &format!("已开启新会话 {shown_id}"));
            continue;
        }

        if trimmed == "/sessions" {
            let list = SessionStore::list_sessions(&sessions_dir, Some(&work_dir), 10)?;
            if list.is_empty() {
                notice(Notice::Info, "当前目录还没有历史会话，发送第一条消息后会自动保存");
            } else {
                ui::print_section(use_color, "最近会话，用 hac --resume <ID> 恢复");
                let rows: Vec<_> = list
                    .into_iter()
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
                        (item.session_id, desc)
                    })
                    .collect();
                ui::print_rows(use_color, screen.cols(), &rows);
                println!();
            }
            continue;
        }

        if trimmed == "/commands" {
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
            continue;
        }

        if trimmed == "/mode" || trimmed.starts_with("/mode ") {
            let arg = trimmed.strip_prefix("/mode").unwrap_or("").trim();
            if arg.is_empty() {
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
                        .map(|g| (g.key.clone(), g.pattern.clone()))
                        .collect();
                    ui::print_rows(use_color, screen.cols(), &rows);
                }
                println!();
            } else if let Some(next_mode) = AgentMode::parse(arg) {
                agent.set_mode(next_mode);
                notice(Notice::Done, &format!("已切换为 {} 模式", next_mode.as_str()));
            } else {
                notice(Notice::Fail, &format!("未知权限模式 {arg}，可选 build、plan"));
            }
            continue;
        }

        if trimmed == "/model" || trimmed.starts_with("/model ") {
            let arg = trimmed.strip_prefix("/model").unwrap_or("").trim();
            if arg.is_empty() {
                ui::print_section(use_color, &format!("模型，当前 {current_model}"));
                if config.models.is_empty() {
                    println!("  /model <模型名> 可临时切换；在 config.toml 添加 [models.*] 可保存预设");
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
                let profile = config.resolve_model(arg);
                let mut target = LlmTarget {
                    endpoint: profile.chat_completions_url(),
                    api_key: profile.api_key.clone(),
                    model: profile.model.clone(),
                    reasoning_effort: None,
                };
                if profile.base_url != current_base_url {
                    catalog = None;
                }
                let catalog = load_catalog(&mut catalog, agent.client(), &target).await;

                // 新模型不支持原来的思考等级时改用接口默认值，不改动已保存的等级
                let support = EffortSupport::resolve(catalog, &profile.model);
                let (effort, unsupported) = match profile.reasoning_effort.clone() {
                    Some(effort) if !support.allows(&effort) => (None, Some(effort)),
                    effort => (effort, None),
                };
                target.reasoning_effort = effort.clone();
                let limits = match config.window_for(arg) {
                    Some(context_window) => ModelLimits {
                        context_window,
                        max_output: None,
                    },
                    None => catalog.limits(&profile.model).unwrap_or(DEFAULT_LIMITS),
                };
                agent.switch_model(target, limits);
                current_model = profile.model.clone();
                current_name = arg.to_string();
                current_base_url = profile.base_url.clone();
                current_effort = effort;

                // 接口没有列出的模型多半是笔误，保存后会影响下次启动
                let listed = config.models.contains_key(arg)
                    || catalog.is_empty()
                    || catalog.contains(&profile.model);
                let switched = format!("已切换为 {}（{}）", profile.model, profile.base_url);
                if !listed {
                    notice(
                        Notice::Warn,
                        &format!("{switched}，但接口的模型列表里没有它，仅本次有效"),
                    );
                } else {
                    match config.save_model(arg, &profile) {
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
            continue;
        }

        if trimmed == "/effort" || trimmed.starts_with("/effort ") {
            let arg = trimmed
                .strip_prefix("/effort")
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let target = agent.client().active_target();
            let catalog = load_catalog(&mut catalog, agent.client(), &target).await;
            let support = EffortSupport::resolve(catalog, &current_model);

            if support.levels.is_empty() {
                notice(Notice::Info, &format!("{current_model} 没有可调的思考等级"));
            } else if arg.is_empty() {
                if support.source == EffortSource::Unknown {
                    notice(
                        Notice::Info,
                        &format!("接口没有说明 {current_model} 支持哪些思考等级，以下是常见取值"),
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
                agent.set_reasoning_effort(current_effort.clone());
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
            continue;
        }

        if trimmed == "/config" || trimmed.starts_with("/config ") {
            let arg = trimmed.strip_prefix("/config").unwrap_or("").trim();
            let choice = arg.strip_prefix("send ").and_then(SendMode::parse);
            if let Some(mode) = choice {
                send_mode = mode;
                let label = send_mode.label();
                match config.save_send_mode(send_mode) {
                    Ok(path) => notice(
                        Notice::Done,
                        &format!("运行时发送方式已设为{label}，已保存到 {}", shorten_home(&path)),
                    ),
                    Err(err) => notice(
                        Notice::Warn,
                        &format!("运行时发送方式已设为{label}，仅本次有效：{err:#}"),
                    ),
                }
            } else if !arg.is_empty() {
                notice(
                    Notice::Fail,
                    &format!("未知设置 {arg}，可选 send now（立刻发出）、send queue（排队）"),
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
            continue;
        }

        if trimmed == "/help" {
            print_help(use_color, screen.cols(), &commands);
            continue;
        }

        if trimmed == "/compact" || trimmed.starts_with("/compact ") {
            let focus = trimmed.strip_prefix("/compact").unwrap_or("").trim();
            let focus_opt = if focus.is_empty() { None } else { Some(focus) };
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
                Err(err) => notice(Notice::Fail, &format!("压缩失败，对话历史不变：{err:#}")),
            }
            continue;
        }

        if let Some(cmd) = Command::parse(trimmed) {
            match cmd {
                Command::Rewind(arg) => {
                    let msg = if arg.is_empty() {
                        "/rewind 暂未接入，将在后续模块启用".to_string()
                    } else {
                        format!("/rewind {arg} 暂未接入，将在后续模块启用")
                    };
                    notice(Notice::Info, &msg);
                    continue;
                }
                Command::Fork(arg) => {
                    let msg = if arg.is_empty() {
                        "/fork 暂未接入，将在后续模块启用".to_string()
                    } else {
                        format!("/fork {arg} 暂未接入，将在后续模块启用")
                    };
                    notice(Notice::Info, &msg);
                    continue;
                }
                Command::Workflow(arg) => {
                    let msg = if arg.is_empty() {
                        "/workflow 暂未接入，将在后续模块启用".to_string()
                    } else {
                        format!("/workflow {arg} 暂未接入，将在后续模块启用")
                    };
                    notice(Notice::Info, &msg);
                    continue;
                }
                Command::Skills => {
                    notice(Notice::Info, "/skills 暂未接入，将在后续模块启用");
                    continue;
                }
                Command::Mcp => {
                    notice(Notice::Info, "/mcp 暂未接入，将在后续模块启用");
                    continue;
                }
                Command::Agents => {
                    notice(Notice::Info, "/agents 暂未接入，将在后续模块启用");
                    continue;
                }
                Command::Help
                | Command::Model(_)
                | Command::Effort(_)
                | Command::Mode(_)
                | Command::Compact(_)
                | Command::Config(_)
                | Command::Commands
                | Command::Sessions
                | Command::Clear
                | Command::Exit => {}
            }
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
        let sig_task = spawn_ctrl_c_watcher(cancel.clone());
        let live = screen.begin(status, "思考中", std::mem::take(&mut draft));
        let mut renderer = StreamRenderer::new(screen.clone(), use_color, false);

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

        if let Err(err) = turn_res {
            // 中断或失败后由用户决定下一步，未处理的内容放回输入框
            draft = draft.restore(inbox.drain());
            println!();
            if is_cancelled_error(&err) || cancel.is_cancelled() {
                notice(Notice::Warn, "已中断，对话历史保持一致");
            } else {
                notice(Notice::Fail, &format!("本轮失败：{err:#}"));
            }
        }
    }

    Ok(())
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

/// 运行期间发出的一行能否直接送达模型：内置命令须在两轮之间执行，其余取决于发送方式
fn deliverable_prompt(line: &str, mode: SendMode, commands: &CommandRegistry) -> Option<String> {
    let first = line.split_whitespace().next().unwrap_or(line);
    let is_local = matches!(line, "exit" | "quit" | "/quit")
        || first
            .strip_prefix('/')
            .is_some_and(|name| BUILTINS.iter().any(|builtin| builtin.name == name));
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
    use_color: bool,
) -> Result<()> {
    let cancel = CancellationToken::new();
    let sig_task = spawn_ctrl_c_watcher(cancel.clone());
    let mut renderer = StreamRenderer::new(Screen::new(use_color), use_color, true);

    let res = agent
        .run_turn(
            prompt,
            &cancel,
            |event| dispatch_event(&mut renderer, event),
            |_| {
                // 无头模式无法交互确认：命中 `ask` 权限规则时保守拒绝
                ApprovalDecision::Deny
            },
        )
        .await;

    sig_task.abort();
    renderer.finish_if_open();
    res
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

    // 跨目录恢复时先暂存并改写全部归档（含报告与轨迹内部的嵌套引用），校验无缺失引用后再发布新 `.jsonl`，
    // 任一环节失败则清理暂存目录并返回错误，避免生成指向缺失/错误文件的分叉会话。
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
        (store.pastes_dir(), new_pastes.clone()),
        (store.subagents_dir(), new_subagents.clone()),
        (store.outputs_dir(), new_outputs.clone()),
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

    let forked = SessionStore::fork(
        sessions_dir.to_path_buf(),
        new_id.clone(),
        work_dir,
        model,
        &rewritten_msgs,
    )?;
    cleanup.disarm();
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

fn build_agent_options(
    config: &Config,
    work_dir: &Path,
    store: &SessionStore,
    model_limits: ModelLimits,
    mode: AgentMode,
    history_epoch: Option<u64>,
) -> AgentOptions {
    let skills = SkillRegistry::discover(work_dir);
    for notice in &skills.notices {
        tracing::warn!(%notice, "技能发现提示");
    }
    let mcp = McpManager::new(config.mcp.clone(), work_dir.to_path_buf());
    let hooks = HookRunner::new(&config.hooks, work_dir);
    let roles = AgentRoleRegistry::load(work_dir);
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
    let worktrees_dir = default_home_dir()
        .join("worktrees")
        .join(store.session_id());
    let worktrees = WorktreeManager::detect(work_dir, worktrees_dir);

    AgentOptions {
        model_limits,
        mode,
        permission: config.permission.clone(),
        sandbox: config.sandbox.clone(),
        project_guide: config.project_guide.clone(),
        session_id: Some(store.session_id().to_string()),
        config: Arc::new(config.clone()),
        active_connection: Connection {
            base_url: config.base_url.clone(),
            api_key: config.api_key.clone(),
            model: config.model.clone(),
            reasoning_effort: config.reasoning_effort.clone(),
        },
        skills,
        mcp,
        hooks,
        roles,
        checkpoints,
        worktrees,
        subagents_dir: Some(store.subagents_dir()),
        history_epoch,
        max_turns: None,
        allowed_tools: None,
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
        AgentEvent::LlmRetry(notice) => {
            tracing::warn!(
                attempt = notice.attempt,
                max_attempts = notice.max_attempts,
                delay_ms = notice.delay_ms,
                reason = notice.reason,
                "LLM 请求重试中"
            );
        }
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
            tracing::debug!(checkpoint_id = id, label, "已创建自动快照");
        }
        AgentEvent::HookBlocked { event, reason } => {
            tracing::warn!(hook_event = event.as_str(), reason, "生命周期钩子阻断");
        }
        AgentEvent::HookFeedback { event, preview } => {
            tracing::debug!(hook_event = event.as_str(), preview, "生命周期钩子反馈");
        }
        AgentEvent::ParallelProgress { label } => {
            tracing::debug!(label, "并行执行进度");
        }
        AgentEvent::WorkflowStage { stage, detail } => {
            tracing::debug!(stage, detail, "工作流阶段变化");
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
            ("只读", "list_dir  read_file  find_files  grep  bg_status"),
            ("写入与命令", "write_file  edit_file  bash  bash_bg  bg_kill"),
            ("子代理", "spawn_subagent"),
        ]),
    );

    ui::print_section(use_color, "启动参数");
    ui::print_rows(
        use_color,
        cols,
        &rows(&[
            ("hac -p <任务>", "执行一次后退出，可接管道输入"),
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
    let reason = if prompt.changed {
        "内容自上次信任后已变更，需重新确认"
    } else {
        "包含需信任的配置节，首次加载需确认"
    };
    println!(
        "\n{}\n  路径：{}\n",
        ui::format_notice(use_color, Notice::Warn, &format!("项目级配置{reason}")),
        prompt.path.display()
    );
    for line in prompt.preview.lines() {
        println!("    {line}");
    }
    print!("\n  是否信任并应用该配置？[y/N]: ");
    if io::stdout().flush().is_err() {
        return false;
    }
    let mut answer = String::new();
    let approved = io::stdin().read_line(&mut answer).is_ok()
        && matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes");
    if !approved {
        ui::print_notice(use_color, Notice::Warn, "未信任该项目级配置，将不应用它");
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
        for local in ["/clear", "/mode plan", "/config send queue", "exit", "/quit"] {
            assert_eq!(now(local), None, "{local}");
        }
        assert_eq!(deliverable_prompt("顺便", SendMode::Queue, &commands), None);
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
}
