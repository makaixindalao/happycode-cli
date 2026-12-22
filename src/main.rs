mod agent;
mod config;
mod llm;
mod tools;

use anyhow::Result;
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;

use crate::agent::{Agent, AgentEvent};
use crate::config::Config;
use crate::llm::OpenAiClient;
use crate::tools::ToolBox;

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("\n[错误] {err:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let config = Config::load()?;
    let client = OpenAiClient::new(&config)?;
    let tools = ToolBox::new(config.work_dir.clone())?;

    println!("==========================================");
    println!(" HappyCode (M2 Auto 模式：读 / 写 / 改 / 跑命令)");
    if let Some(path) = &config.config_path {
        println!(" 配置: {}", path.display());
    }
    println!(" 模型: {}", config.model);
    println!(" 接口: {}", config.chat_completions_url());
    println!(" 目录: {}", tools.root().display());
    println!(" 命令: /help 帮助 | /clear 清空对话 | /exit 退出");
    println!("==========================================\n");

    let mut agent = Agent::new(client, tools);
    let mut rl = DefaultEditor::new()?;

    loop {
        // 使用 rustyline 处理终端输入：原生支持中文/Emoji 宽字符退格、折行、上下键翻历史与跨平台
        let input = match rl.readline("你 > ") {
            Ok(line) => line,
            Err(ReadlineError::Interrupted) => {
                // Ctrl+C：放弃当前行，继续下一轮输入
                println!("^C");
                continue;
            }
            Err(ReadlineError::Eof) => {
                // Ctrl+D 或标准输入结束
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

        match trimmed {
            "/exit" | "/quit" | "exit" | "quit" => {
                println!("再见！");
                break;
            }
            "/clear" => {
                agent.clear_history();
                println!("(已清空对话历史)\n");
                continue;
            }
            "/help" => {
                println!("内置命令：");
                println!("  /clear  清空当前会话历史");
                println!("  /exit   退出程序");
                println!("可用工具（Auto 自动执行）：list_dir、read_file、write_file、edit_file、bash\n");
                continue;
            }
            _ => {}
        }

        if let Err(err) = agent.run_turn(trimmed, render_event).await {
            eprintln!("\n[本轮失败] {err:#}\n");
        }
    }

    Ok(())
}

/// 【交互层】把编排层发出的事件渲染到终端
fn render_event(event: AgentEvent<'_>) {
    match event {
        AgentEvent::Thinking { step } => {
            if step == 1 {
                println!("\n[思考中...]");
            } else {
                println!("[继续思考 (第 {step} 步)...]");
            }
        }
        AgentEvent::ToolCall { name, arguments } => {
            println!("  -> 调用工具 {name}({})", compact_inline(arguments, 140));
        }
        AgentEvent::ToolResult { name, output } => match name {
            "edit_file" => {
                println!("  <- {name} 返回：");
                for line in output.lines() {
                    println!("     {line}");
                }
            }
            "bash" => {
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
        },
        AgentEvent::AssistantMessage(text) => {
            println!("\nAgent >\n{text}\n");
        }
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
