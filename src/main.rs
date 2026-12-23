mod agent;
mod compact;
mod config;
mod llm;
mod session;
mod tools;

use anyhow::{Result, bail};
use clap::Parser;
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use std::io::{self, Write};
use std::path::PathBuf;
use tokio_util::sync::CancellationToken;

use crate::agent::{Agent, AgentEvent, AgentOptions};
use crate::config::{CliOverrides, Config, DEFAULT_CONTEXT_WINDOW};
use crate::llm::{ModelLimits, OpenAiClient, is_cancelled_error};
use crate::session::{SessionStore, default_sessions_dir, generate_session_id};
use crate::tools::ToolBox;

/// 极简 Rust 命令行 Coding Agent
#[derive(Parser, Debug)]
#[command(name = "happycode", version, about = "极简 Rust 命令行 Coding Agent")]
struct Cli {
    /// 指定配置文件路径（覆盖默认 config.toml）
    #[arg(short = 'c', long)]
    config: Option<PathBuf>,

    /// 覆盖使用的模型名称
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
    if let Err(err) = run().await {
        eprintln!("\n[错误] {err:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let cli = Cli::parse();
    let overrides = CliOverrides {
        config: cli.config,
        model: cli.model,
        base_url: cli.base_url,
    };

    let config = Config::load(&overrides)?;
    let client = OpenAiClient::new(&config)?;
    let (limits, limits_source) = resolve_model_limits(config.context_window, &client).await;
    let compact_at = compact::auto_compact_threshold(limits);
    let tools = ToolBox::new(config.work_dir.clone())?;
    let sessions_dir = default_sessions_dir();

    // 根据是否传入 --resume 决定打开已有会话还是创建全新 `.jsonl` 会话
    let (store, restored_messages, resumed_notice) = match cli.resume.as_deref() {
        Some("latest") => {
            match SessionStore::find_latest_session_id(&sessions_dir, Some(tools.root()))? {
                Some(id) => {
                    let (store, _meta, msgs) = SessionStore::open_existing(sessions_dir.clone(), &id)?;
                    let count = msgs.len();
                    (store, msgs, Some(format!("已恢复最近会话 {id}（{count} 条活跃消息）")))
                }
                None => bail!(
                    "当前目录 {} 下暂无可恢复的历史会话，请直接不带 --resume 启动新会话。",
                    tools.root().display()
                ),
            }
        }
        Some(target_id) => {
            let (store, _meta, msgs) = SessionStore::open_existing(sessions_dir.clone(), target_id)?;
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

    let session_file = store.file_path().to_path_buf();
    let options = AgentOptions {
        limits,
        project_guide: config.project_guide.clone(),
        session_id: Some(store.session_id().to_string()),
    };

    println!("==========================================");
    println!(" HappyCode (M3 Auto 模式：流式 / 搜索 / 持久化 / 压缩)");
    if let Some(path) = &config.config_path {
        println!(" 配置: {}", path.display());
    }
    println!(" 模型: {}", config.model);
    println!(
        " 窗口: {} ({limits_source})，约 {} 时自动压缩",
        format_tokens(limits.context_window),
        format_tokens(compact_at)
    );
    println!(" 接口: {}", config.chat_completions_url());
    println!(" 目录: {}", tools.root().display());
    if let Some((guide_path, _)) = &config.project_guide {
        println!(" 规范: 已自动加载 {}", guide_path.display());
    }
    println!(" 会话: {} ({})", store.session_id(), session_file.display());
    if let Some(notice) = resumed_notice {
        println!(" 恢复: {notice}");
    }
    println!(" 命令: /help 帮助 | /compact 压缩 | /sessions 历史 | /clear 新会话 | /exit 退出");
    println!(" 提示: 执行中按 Ctrl+C 可随时打断当前轮次而不退出程序");
    println!("==========================================\n");

    let work_dir = tools.root().to_path_buf();
    let mut agent = Agent::new(client, tools, options, Some(store), restored_messages);
    let mut rl = DefaultEditor::new()?;

    loop {
        let input = match rl.readline("你 > ") {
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

        if trimmed == "/exit" || trimmed == "/quit" || trimmed == "exit" || trimmed == "quit" {
            println!("再见！");
            break;
        }

        if trimmed == "/clear" {
            let new_id = generate_session_id();
            let new_store =
                SessionStore::create(sessions_dir.clone(), new_id, &work_dir, &config.model)?;
            let shown_id = new_store.session_id().to_string();
            agent.clear_history(Some(new_store));
            println!("(已开启新会话：{shown_id})\n");
            continue;
        }

        if trimmed == "/sessions" {
            let list = SessionStore::list_sessions(&sessions_dir, Some(&work_dir), 10)?;
            if list.is_empty() {
                println!("(当前目录暂无已保存会话)\n");
            } else {
                println!("当前目录最近会话（使用 `happycode --resume <ID>` 恢复）：");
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

        if trimmed == "/help" {
            println!("内置命令：");
            println!("  /compact [重点]  手动压缩早期上下文（保留用户意图原话与文件改动追踪）");
            println!("  /sessions        查看当前目录最近保存的会话列表");
            println!("  /clear           清空上下文并创建新会话");
            println!("  /exit            退出程序");
            println!("启动参数：");
            println!("  --resume [ID]    恢复最近或指定历史会话");
            println!("  -m <model>       临时切换模型   -c <path>  指定配置文件");
            println!(
                "可用工具（Auto 自动执行）：list_dir、read_file、find_files、grep、write_file、edit_file、bash"
            );
            println!(
                "当前估算上下文：{} / {}（约 {} 时自动压缩）\n",
                format_tokens(agent.estimated_context_tokens()),
                format_tokens(limits.context_window),
                format_tokens(compact_at)
            );
            continue;
        }

        if trimmed == "/compact" || trimmed.starts_with("/compact ") {
            let focus = trimmed.strip_prefix("/compact").unwrap_or("").trim();
            let focus_opt = if focus.is_empty() { None } else { Some(focus) };
            println!("\n[正在压缩上下文（按 Ctrl+C 可取消）...]");

            let cancel = CancellationToken::new();
            let sig_task = spawn_ctrl_c_watcher(cancel.clone());
            let res = agent.compact(focus_opt, &cancel).await;
            sig_task.abort();

            match res {
                Ok(Some(info)) => {
                    println!(
                        "[压缩完成] 已摘要 {} 条旧消息，保留 {} 条近期消息；估算上下文 {} -> {}（已读文件 {} 个，已改文件 {} 个）\n",
                        info.summarized_count,
                        info.kept_count,
                        format_tokens(info.before_tokens),
                        format_tokens(info.after_tokens),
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

        let cancel = CancellationToken::new();
        let sig_task = spawn_ctrl_c_watcher(cancel.clone());
        let mut renderer = StreamRenderer::default();

        let turn_res = agent
            .run_turn(trimmed, &cancel, |event| renderer.render(event))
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

/// 确定模型容量及其来源说明，优先级：用户显式配置 > 接口 `/models` > 内置默认值。
/// 获取失败不影响启动，仅在来源中注明原因
async fn resolve_model_limits(
    configured: Option<u64>,
    client: &OpenAiClient,
) -> (ModelLimits, String) {
    if let Some(context_window) = configured {
        let limits = ModelLimits {
            context_window,
            max_output: None,
        };
        return (limits, "手动配置".to_string());
    }

    match client.fetch_model_limits().await {
        Ok(limits) => (limits, "API".to_string()),
        Err(err) => {
            let limits = ModelLimits {
                context_window: DEFAULT_CONTEXT_WINDOW,
                max_output: None,
            };
            (limits, format!("默认值，自动获取失败：{err}"))
        }
    }
}

/// 在本轮执行期间监听 Ctrl+C，触发 CancellationToken 而不杀进程
fn spawn_ctrl_c_watcher(cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel.cancel();
        }
    })
}

/// 【交互层】流式终端渲染器：管理思考过程（淡灰）与正文打字机状态
#[derive(Default)]
struct StreamRenderer {
    in_reasoning: bool,
    in_text: bool,
}

impl StreamRenderer {
    fn render(&mut self, event: AgentEvent<'_>) {
        match event {
            AgentEvent::Thinking { step } => {
                self.close_streams();
                if step == 1 {
                    println!("\n[思考中...]");
                } else {
                    println!("[继续思考 (第 {step} 步)...]");
                }
            }
            AgentEvent::ReasoningDelta(chunk) => {
                if self.in_text {
                    println!();
                    self.in_text = false;
                }
                if !self.in_reasoning {
                    print!("\x1b[90m[推理] ");
                    self.in_reasoning = true;
                }
                print!("{chunk}");
                let _ = io::stdout().flush();
            }
            AgentEvent::TextDelta(chunk) => {
                if self.in_reasoning {
                    println!("\x1b[0m");
                    self.in_reasoning = false;
                }
                if !self.in_text {
                    println!("\nAgent >");
                    self.in_text = true;
                }
                print!("{chunk}");
                let _ = io::stdout().flush();
            }
            AgentEvent::ToolCall { name, arguments } => {
                self.close_streams();
                println!("  -> 调用工具 {name}({})", compact_inline(arguments, 140));
            }
            AgentEvent::ToolResult { name, output } => {
                self.close_streams();
                match name {
                    "edit_file" => {
                        println!("  <- {name} 返回：");
                        for line in output.lines() {
                            println!("     {line}");
                        }
                    }
                    "bash" | "grep" | "find_files" => {
                        println!("  <- {name} 返回：");
                        let lines: Vec<&str> = output.lines().collect();
                        for line in lines.iter().take(8) {
                            println!("     {line}");
                        }
                        if lines.len() > 8 {
                            println!("     ... (共 {} 行，其余已折叠)", lines.len());
                        }
                    }
                    _ => {
                        println!("  <- {name} 返回：{}", preview_output(output));
                    }
                }
            }
            AgentEvent::TurnUsage {
                usage,
                context_window,
            } => {
                self.close_streams();
                let pct = usage
                    .prompt_tokens
                    .saturating_mul(100)
                    .checked_div(context_window)
                    .unwrap_or(0);
                if usage.cached_tokens > 0 {
                    println!(
                        "\x1b[90m[tokens: 输入 {} (缓存 {}) | 输出 {} | 窗口 {}/{} ({pct}%)]\x1b[0m",
                        format_tokens(usage.prompt_tokens),
                        format_tokens(usage.cached_tokens),
                        format_tokens(usage.completion_tokens),
                        format_tokens(usage.prompt_tokens),
                        format_tokens(context_window),
                    );
                } else {
                    println!(
                        "\x1b[90m[tokens: 输入 {} | 输出 {} | 窗口 {}/{} ({pct}%)]\x1b[0m",
                        format_tokens(usage.prompt_tokens),
                        format_tokens(usage.completion_tokens),
                        format_tokens(usage.prompt_tokens),
                        format_tokens(context_window),
                    );
                }
            }
            AgentEvent::AutoPruned {
                pruned_count,
                saved_chars,
            } => {
                self.close_streams();
                println!(
                    "\x1b[90m[自动瘦身] 已折叠 {pruned_count} 条早期大工具输出（节省约 {saved_chars} 字符）\x1b[0m"
                );
            }
            AgentEvent::AutoCompacted {
                before_tokens,
                after_tokens,
                summarized_count,
                kept_count,
            } => {
                self.close_streams();
                println!(
                    "\x1b[90m[自动压缩] 已摘要 {summarized_count} 条旧消息、保留 {kept_count} 条近期消息（{} -> {}）\x1b[0m",
                    format_tokens(before_tokens),
                    format_tokens(after_tokens),
                );
            }
            AgentEvent::PasteArchived {
                path,
                line_count,
                char_count,
            } => {
                self.close_streams();
                println!(
                    "\x1b[90m[大粘贴已归档] 共 {line_count} 行 / {char_count} 字符 -> {}（压缩后仍可按需回读）\x1b[0m",
                    path.display()
                );
            }
            AgentEvent::AssistantDone => {
                self.close_streams();
                println!();
            }
        }
    }

    fn close_streams(&mut self) {
        if self.in_reasoning {
            println!("\x1b[0m");
            self.in_reasoning = false;
        }
        if self.in_text {
            println!();
            self.in_text = false;
        }
    }

    fn finish_if_open(&mut self) {
        self.close_streams();
    }
}

fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn compact_inline(text: &str, max_bytes: usize) -> String {
    let single_line = text.replace('\n', "\\n");
    if single_line.len() <= max_bytes {
        return single_line;
    }
    let cut = single_line.floor_char_boundary(max_bytes);
    format!("{}...", &single_line[..cut])
}

/// 工具返回可能很长，在终端只打印精简摘要，完整内容会直接发给模型
fn preview_output(output: &str) -> String {
    let lines: Vec<&str> = output.lines().collect();
    if lines.is_empty() {
        return "(空)".to_string();
    }

    let first = compact_inline(lines[0].trim(), 80);
    if lines.len() == 1 {
        first
    } else {
        format!("共 {} 行（首行：{first}）", lines.len())
    }
}
