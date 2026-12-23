mod agent;
mod commands;
mod compact;
mod config;
mod llm;
mod logging;
mod session;
mod tools;
mod ui;

use anyhow::{Result, bail};
use clap::Parser;
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use std::io::{self, IsTerminal, Read};
use std::path::PathBuf;
use tokio_util::sync::CancellationToken;

use crate::agent::{Agent, AgentEvent, AgentOptions};
use crate::commands::CommandRegistry;
use crate::config::{CliOverrides, Config, DEFAULT_CONTEXT_WINDOW};
use crate::llm::{LlmTarget, ModelLimits, OpenAiClient, is_cancelled_error};
use crate::session::{SessionStore, default_sessions_dir, generate_session_id};
use crate::tools::{AgentMode, ToolBox};
use crate::ui::{ApprovalDecision, StreamRenderer, WelcomeInfo};

/// 极简 Rust 命令行 Coding Agent（全局命令 `hac`）
#[derive(Parser, Debug)]
#[command(name = "hac", version, about = "极简 Rust 命令行 Coding Agent")]
struct Cli {
    /// 无头单次执行模式：执行一条任务（可配合管道 stdin 输入）后直接退出
    #[arg(short = 'p', long)]
    prompt: Option<String>,

    /// 工作模式：auto（默认自动执行）、plan（只读规划）、ask（写入与命令前审批）
    #[arg(long, default_value = "auto")]
    mode: String,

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
        eprintln!("\n[错误] {err:#}");
        std::process::exit(1);
    }
}

async fn run(log_dir: Option<PathBuf>) -> Result<()> {
    let cli = Cli::parse();
    let initial_mode = AgentMode::parse(&cli.mode).ok_or_else(|| {
        anyhow::anyhow!(
            "无效的工作模式 `{}`，可选值：auto、plan、ask",
            cli.mode
        )
    })?;

    let overrides = CliOverrides {
        config: cli.config,
        model: cli.model,
        base_url: cli.base_url,
    };

    let config = Config::load(&overrides)?;
    let client = OpenAiClient::new(&config)?;
    let tools = ToolBox::new(config.work_dir.clone())?;
    let commands = CommandRegistry::load(tools.root());
    let sessions_dir = default_sessions_dir();

    // 优先使用显式配置窗口，否则从接口 `/models` 自动探测（含最大输出预留），失败退回默认 128k
    let model_limits = match config.context_window {
        Some(w) => ModelLimits {
            context_window: w,
            max_output: None,
        },
        None => client.fetch_model_limits().await.unwrap_or(ModelLimits {
            context_window: DEFAULT_CONTEXT_WINDOW,
            max_output: None,
        }),
    };
    let context_window = model_limits.context_window;

    let (store, restored_messages, resumed_notice) = match cli.resume.as_deref() {
        Some("latest") => {
            match SessionStore::find_latest_session_id(&sessions_dir, Some(tools.root()))? {
                Some(id) => {
                    let (store, _meta, msgs) =
                        SessionStore::open_existing(sessions_dir.clone(), &id)?;
                    let count = msgs.len();
                    (
                        store,
                        msgs,
                        Some(format!("已恢复最近会话 {id}（{count} 条活跃消息）")),
                    )
                }
                None => bail!(
                    "当前目录 {} 下暂无可恢复的历史会话，请先不带 --resume 启动一次会话。",
                    tools.root().display()
                ),
            }
        }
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
                SessionStore::create(sessions_dir.clone(), id, tools.root(), &config.model)?;
            (store, Vec::new(), None)
        }
    };

    let work_dir = tools.root().to_path_buf();
    tracing::info!(
        session_id = %store.session_id(),
        session_file = %store.file_path().display(),
        model = %config.model,
        context_window = model_limits.context_window,
        mode = initial_mode.as_str(),
        "hac 会话已就绪"
    );
    let options = AgentOptions {
        model_limits,
        mode: initial_mode,
        project_guide: config.project_guide.clone(),
        session_id: Some(store.session_id().to_string()),
    };

    let active_model_label = config.model.clone();
    let use_color = ui::should_use_color();

    // 若传入 `-p` 参数，进入无头单次执行模式（支持拼接管道 stdin）
    if let Some(prompt_arg) = cli.prompt {
        let mut agent = Agent::new(client, tools, options, Some(store), restored_messages);
        let full_prompt = compose_headless_prompt(&prompt_arg, &commands)?;
        return run_headless(&mut agent, &full_prompt, use_color).await;
    }

    ui::print_welcome(
        &WelcomeInfo {
            version: env!("CARGO_PKG_VERSION"),
            model: &active_model_label,
            context_window,
            mode: initial_mode,
            work_dir: &work_dir,
            session_id: store.session_id(),
            config_path: config.config_path.as_deref(),
            guide_path: config.project_guide.as_ref().map(|(p, _)| p.as_path()),
            resumed_notice: resumed_notice.as_deref(),
            custom_command_count: commands.list().len(),
            log_dir: log_dir.as_deref(),
        },
        use_color,
    );

    let mut current_model = active_model_label;
    let mut agent = Agent::new(client, tools, options, Some(store), restored_messages);
    let mut rl = DefaultEditor::new()?;

    loop {
        let input = match rl.readline(ui::format_prompt(agent.mode())) {
            Ok(line) => line,
            Err(ReadlineError::Interrupted) => {
                println!("^C");
                continue;
            }
            Err(ReadlineError::Eof) => {
                println!("再见！");
                break;
            }
            Err(err) => return Err(err.into()),
        };

        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(trimmed);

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
            println!("(已开启新会话：{shown_id})\n");
            continue;
        }

        if trimmed == "/sessions" {
            let list = SessionStore::list_sessions(&sessions_dir, Some(&work_dir), 10)?;
            if list.is_empty() {
                println!("(当前目录暂无已保存会话；发送第一条消息后将自动写入 ~/.happycode/sessions/)\n");
            } else {
                println!("当前目录最近会话（使用 `hac --resume <ID>` 恢复）：");
                for item in list {
                    let mark = if item.session_id == agent.session_id() {
                        "*"
                    } else {
                        " "
                    };
                    let preview = if item.preview.is_empty() {
                        "(暂无对话)".to_string()
                    } else {
                        item.preview
                    };
                    println!(
                        " {mark} {}  [{} 条消息]  {}",
                        item.session_id, item.message_count, preview
                    );
                }
                println!();
            }
            continue;
        }

        if trimmed == "/commands" {
            let list = commands.list();
            if list.is_empty() {
                println!(
                    "(尚未发现自定义命令；可在 `.happycode/commands/<名称>.md` 或 `~/.happycode/commands/<名称>.md` 新建模板，支持 `$ARGUMENTS` 占位符)\n"
                );
            } else {
                println!("可用自定义快捷命令：");
                for cmd in list {
                    println!(
                        "  /{:<14} {}  ({})",
                        cmd.name,
                        cmd.description,
                        ui::shorten_home(&cmd.source_path)
                    );
                }
                println!();
            }
            continue;
        }

        if trimmed == "/mode" || trimmed.starts_with("/mode ") {
            let arg = trimmed.strip_prefix("/mode").unwrap_or("").trim();
            if arg.is_empty() {
                println!(
                    "当前工作模式：{}（可选：`/mode auto` 自动执行 | `/mode plan` 只读规划 | `/mode ask` 写入与命令前审批）\n",
                    agent.mode().as_str()
                );
            } else if let Some(next_mode) = AgentMode::parse(arg) {
                agent.set_mode(next_mode);
                println!("已切换工作模式为：{}\n", next_mode.as_str());
            } else {
                println!("未知模式 `{arg}`，可选值：auto、plan、ask\n");
            }
            continue;
        }

        if trimmed == "/model" || trimmed.starts_with("/model ") {
            let arg = trimmed.strip_prefix("/model").unwrap_or("").trim();
            if arg.is_empty() {
                println!(
                    "当前模型：{current_model}（窗口预算 {}）",
                    ui::format_tokens(agent.context_window())
                );
                if config.models.is_empty() {
                    println!(
                        "未在 config.toml 配置 `[models.*]` 预设；可直接输入 `/model <模型名>` 临时切换。\n"
                    );
                } else {
                    println!("已配置模型预设（使用 `/model <别名或模型名>` 热切换）：");
                    for (alias, profile) in &config.models {
                        println!(
                            "  {:<12} -> {}  (窗口 {})",
                            alias,
                            profile.model,
                            ui::format_tokens(profile.context_window)
                        );
                    }
                    println!();
                }
            } else {
                let profile = config.resolve_model(arg);
                let target = LlmTarget {
                    endpoint: profile.chat_completions_url(),
                    api_key: profile.api_key.clone(),
                    model: profile.model.clone(),
                };
                agent.switch_model(
                    target,
                    ModelLimits {
                        context_window: profile.context_window,
                        max_output: None,
                    },
                );
                current_model = profile.model.clone();
                println!(
                    "已热切换模型为：{}（接口 {}，窗口预算 {}，保留当前会话历史）\n",
                    profile.model,
                    profile.base_url,
                    ui::format_tokens(profile.context_window)
                );
            }
            continue;
        }

        if trimmed == "/help" {
            print_help(&agent, &current_model, &commands);
            continue;
        }

        if trimmed == "/compact" || trimmed.starts_with("/compact ") {
            let focus = trimmed.strip_prefix("/compact").unwrap_or("").trim();
            let focus_opt = if focus.is_empty() { None } else { Some(focus) };
            println!("\n… 正在压缩上下文（按 Ctrl+C 可取消）");

            let cancel = CancellationToken::new();
            let sig_task = spawn_ctrl_c_watcher(cancel.clone());
            let res = agent.compact(focus_opt, &cancel).await;
            sig_task.abort();

            match res {
                Ok(Some(info)) => {
                    println!(
                        "[压缩完成] 已摘要 {} 条旧消息，保留 {} 条近期消息；估算上下文 {} -> {}（已读 {} / 已改 {} 文件）\n",
                        info.summarized_count,
                        info.kept_count,
                        ui::format_tokens(info.before_tokens),
                        ui::format_tokens(info.after_tokens),
                        info.read_files.len(),
                        info.modified_files.len(),
                    );
                }
                Ok(None) => {
                    println!("(当前对话较短，暂无可压缩的历史内容)\n");
                }
                Err(err) if is_cancelled_error(&err) => {
                    println!("[已取消压缩，原对话历史保持不变]\n");
                }
                Err(err) => {
                    eprintln!("[压缩失败] {err:#}（原对话历史保持不变）\n");
                }
            }
            continue;
        }

        // 检查是否命中 `.happycode/commands/*.md` 自定义快捷命令
        let prompt_to_send = if let Some(expanded) = expand_if_custom_command(trimmed, &commands) {
            println!("  (已展开自定义命令 `{}`)", trimmed.split_whitespace().next().unwrap_or(trimmed));
            expanded
        } else {
            trimmed.to_string()
        };

        let cancel = CancellationToken::new();
        let sig_task = spawn_ctrl_c_watcher(cancel.clone());
        let mut renderer = StreamRenderer::new(use_color, false);

        let turn_res = agent
            .run_turn(
                &prompt_to_send,
                &cancel,
                |event| dispatch_event(&mut renderer, event),
                |req| ui::prompt_approval(req.name, req.preview),
            )
            .await;

        sig_task.abort();
        renderer.finish_if_open();

        if let Err(err) = turn_res {
            if is_cancelled_error(&err) || cancel.is_cancelled() {
                println!("\n[已中断当前执行，对话历史已保持一致]\n");
            } else {
                eprintln!("\n[本轮失败] {err:#}\n");
            }
        }
    }

    Ok(())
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
    let mut renderer = StreamRenderer::new(use_color, true);

    let res = agent
        .run_turn(
            prompt,
            &cancel,
            |event| dispatch_event(&mut renderer, event),
            |_| {
                // 无头模式无法交互确认：若用户显式传了 `--mode ask` 则保守拒绝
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
        AgentEvent::ModeChanged(mode) => renderer.on_mode_changed(mode),
        AgentEvent::AwaitingApproval => renderer.finish_if_open(),
        AgentEvent::AssistantDone => renderer.on_assistant_done(),
    }
}

fn print_help(agent: &Agent<OpenAiClient>, current_model: &str, commands: &CommandRegistry) {
    println!("内置命令：");
    println!("  /mode [auto|plan|ask]  查看或切换工作模式（当前：{}）", agent.mode().as_str());
    println!("  /model [别名|模型名]    查看预设或热切换模型（当前：{current_model}）");
    println!("  /compact [重点]        手动压缩上下文（保留用户意图原话与文件追踪）");
    println!("  /sessions              查看当前目录历史会话");
    println!("  /commands              查看 `.happycode/commands/*.md` 自定义快捷命令");
    println!("  /clear                 清空上下文并开启新会话");
    println!("  /exit                  退出程序");
    println!("启动参数：");
    println!("  hac -p \"任务\"          无头单次执行（支持管道输入，例如 `git diff | hac -p \"review\"`）");
    println!("  hac --mode plan        以只读规划模式启动（可选 auto / plan / ask）");
    println!("  hac --resume [ID]      恢复最近或指定历史会话");
    println!("  hac -m <模型> -c <配置> 临时覆盖模型或配置文件");
    println!("内置工具：list_dir / read_file / find_files / grep / write_file / edit_file / bash / bash_bg / bg_status / bg_kill / spawn_subagent");
    if !commands.is_empty() {
        let names: Vec<String> = commands
            .list()
            .into_iter()
            .map(|c| format!("/{}", c.name))
            .collect();
        println!("已加载自定义命令：{}", names.join("  "));
    }
    println!(
        "当前估算上下文：{} / {}\n",
        ui::format_tokens(agent.estimated_context_tokens()),
        ui::format_tokens(agent.context_window())
    );
}

fn spawn_ctrl_c_watcher(cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel.cancel();
        }
    })
}
