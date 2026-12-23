mod agent;
mod atomic_file;
mod commands;
mod compact;
mod composer;
mod config;
mod config_file;
mod history;
mod inbox;
mod input;
mod llm;
mod logging;
mod memory;
mod models;
mod permission;
mod project;
mod screen;
mod session;
mod shell;
mod status;
mod style;
mod switcher;
mod tools;
mod ui;

use anyhow::{Result, bail};
use clap::Parser;
use rustyline::error::ReadlineError;
use std::collections::VecDeque;
use std::io::{self, IsTerminal, Read};
use std::path::PathBuf;
use std::pin::pin;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use crate::agent::{Agent, AgentEvent, AgentOptions};
use crate::commands::{BUILTINS, Command, CommandRegistry, ConfigSetting, group_unsent};
use crate::composer::Draft;
use crate::config::{CliOverrides, Config, DEFAULT_EFFORT, Saved};
use crate::inbox::{Inbox, SendMode};
use crate::input::{InputBox, MenuItem};
use crate::llm::{LlmClient, OpenAiClient, is_cancelled_error};
use crate::memory::{MemoryRecallMode, MemorySourceKind, MemoryStore};
use crate::models::{EffortSource, EffortSupport, REASONING_EFFORTS};
use crate::permission::{AgentMode, ApprovalDecision, PLAN_GLOB_PATTERN};
use crate::screen::{KEY_POLL, Screen, TICK};
use crate::session::{SessionStore, default_sessions_dir, generate_session_id};
use crate::status::StatusInfo;
use crate::style::{format_tokens, shorten_home};
use crate::switcher::{Activation, Listing, ModelSwitcher};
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
    let interactive =
        cli.prompt.is_none() && io::stdin().is_terminal() && io::stdout().is_terminal();
    let mut config = Config::load(&overrides, &mut |request| {
        interactive.then(|| ui::confirm_project_config(use_color, request))
    })?;
    let mut notices = std::mem::take(&mut config.notices);
    let profile = config.initial_model().map_err(|err| match notices.is_empty() {
        true => err,
        false => err.context(notices.join("\n")),
    })?;
    let initial_mode = config.mode;
    let client = OpenAiClient::new(profile.target())?;
    let tools = ToolBox::new(config.work_dir.clone())?;
    let commands = CommandRegistry::load(tools.root());
    notices.extend(commands.notices.iter().cloned());
    let sessions_dir = default_sessions_dir();

    let (mut models, activation) = ModelSwitcher::start(&client, profile).await;
    client.switch_target(activation.target);
    let model_limits = activation.limits;
    if let Some(effort) = &activation.dropped_effort {
        notices.push(unsupported_effort_text(&models.active().model, effort));
    }
    let (store, restored_messages, resumed_notice) = match cli.resume.as_deref() {
        Some("latest") => match SessionStore::open_latest(&sessions_dir, tools.root())? {
            Some((store, msgs, skipped)) => {
                let (id, count) = (store.session_id(), msgs.len());
                let skipped = match skipped {
                    0 => String::new(),
                    _ => format!("；更近的 {skipped} 个会话正在别的 hac 里使用"),
                };
                let text = format!("已恢复最近会话 {id}（{count} 条活跃消息）{skipped}");
                (store, msgs, Some(text))
            }
            None => bail!(
                "当前目录 {} 下暂无可恢复的历史会话，请先不带 --resume 启动一次会话。",
                tools.root().display()
            ),
        },
        Some(target_id) => {
            let (store, _meta, msgs) =
                SessionStore::open_existing(sessions_dir.clone(), target_id)?;
            let count = msgs.len();
            (
                store,
                msgs,
                Some(format!("已恢复会话 {target_id}（{count} 条活跃消息）")),
            )
        }
        None => {
            let id = generate_session_id();
            let store =
                SessionStore::create(sessions_dir.clone(), id, tools.root(), &models.active().model)?;
            (store, Vec::new(), None)
        }
    };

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
    tracing::info!(
        session_id = %store.session_id(),
        session_file = %store.file_path().display(),
        model = %models.active().model,
        context_window = model_limits.context_window,
        mode = initial_mode.as_str(),
        memory_dir = %memory_store.primary_dir().display(),
        memory_recall = config.memory_recall.as_str(),
        "hac 会话已就绪"
    );
    let options = AgentOptions {
        model_limits,
        mode: initial_mode,
        permission: config.permission.clone(),
        project_guide: config.project_guide.clone(),
        memory: Some(memory_store),
        session_id: Some(store.session_id().to_string()),
    };

    // 若传入 `-p` 参数，进入无头单次执行模式（支持拼接管道 stdin）
    if let Some(prompt_arg) = cli.prompt {
        let mut agent = Agent::new(client, tools, options, Some(store), restored_messages);
        let full_prompt = compose_headless_prompt(&prompt_arg, &commands)?;
        for text in &notices {
            eprintln!("{}", ui::format_notice(use_color, Notice::Warn, text));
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
            config_paths: config.config_paths().collect(),
            guide_path: config.project_guide.as_ref().map(|(p, _)| p.as_path()),
            memory_summary: Some(memory_summary),
            resumed_notice: resumed_notice.as_deref(),
            custom_command_count: commands.list().len(),
            log_dir: log_dir.as_deref(),
        },
        screen.cols(),
        use_color,
    );

    for text in &notices {
        notice(Notice::Warn, text);
    }

    let mut agent = Agent::new(client, tools, options, Some(store), restored_messages);
    let mut send_mode = config.send_mode;
    let mut recall_mode = config.memory_recall;
    let mut input_box = InputBox::new(Vec::new(), agent.mode(), use_color)?;
    // 运行期间发出的内容：可立刻送达的由 Agent 取走，其余在两轮之间按顺序处理
    let inbox = screen.inbox();
    agent.set_inbox(inbox.clone());
    let mut draft = Draft::default();
    // 任务没有正常结束时暂停下来的内容，逐条放回输入框，由用户决定是否发出
    let mut held = VecDeque::new();

    loop {
        // 还有暂停的内容没处理完时，后来发出的也排在它们后面
        if !held.is_empty() {
            hold_unsent(None, &mut held, &inbox, &mut draft);
        }
        while draft.is_empty() && let Some(next) = held.pop_front() {
            draft = Draft::returned(next);
        }
        let effort_options = effort_items(&models.known_efforts(), models.effort());
        input_box.set_menu(menu_items(&commands, send_mode, recall_mode, &effort_options));

        let mut status = StatusInfo {
            model: models.active().model.clone(),
            reasoning_effort: models.effort().map(str::to_string),
            used_tokens: agent.estimated_context_tokens(),
            context_window: agent.context_window(),
            mode: agent.mode(),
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
                    break;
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
                    warn_if_lost(&mut agent, use_color);
                    agent.clear_history(Some(new_store));
                    notice(Notice::Done, &format!("已开启新会话 {shown_id}"));
                }
                Command::Sessions => {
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
                Command::Config(Some(ConfigSetting::Send(mode))) => {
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
                }
                Command::Config(Some(ConfigSetting::Recall(mode))) => {
                    recall_mode = mode;
                    agent.set_memory_recall_mode(recall_mode);
                    let label = recall_mode.label();
                    match config.save_memory_recall(recall_mode) {
                        Ok(path) => notice(
                            Notice::Done,
                            &format!("记忆召回方式已设为{label}，已保存到 {}", shorten_home(&path)),
                        ),
                        Err(err) => notice(
                            Notice::Warn,
                            &format!("记忆召回方式已设为{label}，仅本次有效：{err:#}"),
                        ),
                    }
                }
                Command::Config(None) if draft.is_empty() && input_box.can_show_menu() => {
                    // 直接打开选项菜单
                    draft = Draft::from("/config ".to_string());
                }
                Command::Config(None) => {
                    ui::print_section(use_color, "运行时发送方式");
                    let rows: Vec<_> = send_mode_items(send_mode)
                        .into_iter()
                        .map(|item| (item.command, item.summary))
                        .collect();
                    ui::print_rows(use_color, screen.cols(), &rows);
                    ui::print_section(use_color, "跨会话记忆自动召回");
                    let recall_rows: Vec<_> = recall_mode_items(recall_mode)
                        .into_iter()
                        .map(|item| (item.command, item.summary))
                        .collect();
                    ui::print_rows(use_color, screen.cols(), &recall_rows);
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
                    if let Some(text) = unsaved_text(&agent) {
                        notice(Notice::Warn, &text);
                    }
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

        match turn_res {
            Ok(None) => {}
            Ok(Some(cut)) => {
                notice(Notice::Warn, &format!("回答{cut}，没有说完；可以输入「继续」"));
            }
            Err(err) => {
                hold_unsent(None, &mut held, &inbox, &mut draft);
                println!();
                if is_cancelled_error(&err) || cancel.is_cancelled() {
                    notice(Notice::Warn, "已中断，已完成的操作仍然有效并保留在对话里");
                } else {
                    notice(Notice::Fail, &format!("本轮失败：{err:#}"));
                }
            }
        }
        if let Some(text) = unsaved_text(&agent) {
            notice(Notice::Warn, &text);
        }
    }

    warn_if_lost(&mut agent, use_color);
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

/// 运行期间发出的一行能否直接送达模型：内置命令须在两轮之间执行，其余取决于发送方式
fn deliverable_prompt(line: &str, mode: SendMode, commands: &CommandRegistry) -> Option<String> {
    let is_local = Command::parse(line) != Ok(None);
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
        ("召回策略".to_string(), format!("{recall_desc} · 用 /config recall 切换")),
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
/// 最后是 `/effort` 与 `/config` 的选项
fn menu_items(
    commands: &CommandRegistry,
    send_mode: SendMode,
    recall_mode: MemoryRecallMode,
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
        .chain(recall_mode_items(recall_mode))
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
    let screen = Screen::new(use_color);
    let mut renderer = StreamRenderer::new(screen.clone(), use_color, true);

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

    renderer.finish_if_open();
    // 等它真正结束，释放其中的后台命令句柄，否则退出时不会清理后台命令
    sig_task.abort();
    let _ = sig_task.await;
    warn_if_lost(agent, use_color);
    // 调用方靠退出码判断结果能不能用，输出不完整不能算成功
    if let Some(cut) = res? {
        bail!("回答{cut}，输出不完整");
    }
    if let Some(err) = screen.take_write_error() {
        return Err(anyhow::Error::new(err).context("回答没有全部写出"));
    }
    Ok(())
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

fn expand_if_custom_command(input: &str, commands: &CommandRegistry) -> Option<String> {
    let without_slash = input.strip_prefix('/')?;
    let mut parts = without_slash.splitn(2, char::is_whitespace);
    let name = parts.next()?.trim();
    let args = parts.next().unwrap_or("").trim();
    commands.expand(name, args)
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
        for local in ["/clear", "/mode plan", "/config send queue", "exit", "/quit"] {
            assert_eq!(now(local), None, "{local}");
        }
        assert_eq!(deliverable_prompt("顺便", SendMode::Queue, &commands), None);
    }
}
