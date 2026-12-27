use serde_json::Value;
use std::env;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::time::Instant;
use unicode_width::UnicodeWidthStr;

use crate::config_file::SandboxMode;
use crate::hooks::HookEvent;
use crate::llm::{RetryNotice, SessionUsageStats, Usage};
use crate::memory::RecalledMemory;
use crate::orchestrator::GateDecision;
use crate::permission::ApprovalDecision;
use crate::project::Unconfirmed;
use crate::sandbox::{SandboxPolicy, SandboxStatus};
use crate::screen::Screen;
use crate::style::{
    ACCENT, ACCENT_STRONG, CODE, DANGER, MUTED, PROMPT, RESET, STRONG, SUCCESS, WARNING, fit,
    format_elapsed, format_tokens, pad, paint, shorten_home, strip_control,
};

/// 工具输出在终端里最多预览的行数（完整输出仍原样返回给模型）
const PREVIEW_LINES: usize = 8;
/// 注入对话上下文的 `!cmd` 本地输出上限（16 KiB，按 UTF-8 字符边界安全截断）
const MAX_LOCAL_OUTPUT_CONTEXT_BYTES: usize = 16 * 1024;
/// 门禁确认展示产物预览的最大行数
const MAX_GATE_PREVIEW_LINES: usize = 40;

/// 自动探测当前 stdout 是否启用终端 ANSI 配色（尊重 `NO_COLOR` 与非 TTY 重定向）
pub fn should_use_color() -> bool {
    io::stdout().is_terminal() && env::var_os("NO_COLOR").is_none()
}

/// 命令反馈与运行提示的语气；每种都有独立符号，不依赖颜色区分
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Notice {
    Info,
    Done,
    Warn,
    Fail,
}

pub fn format_notice(use_color: bool, kind: Notice, text: &str) -> String {
    let (role, mark) = match kind {
        Notice::Info => (MUTED, "·"),
        Notice::Done => (SUCCESS, "✓"),
        Notice::Warn => (WARNING, "!"),
        Notice::Fail => (DANGER, "✗"),
    };
    format!("  {} {text}", paint(use_color, role, mark))
}

/// 打印一条命令反馈，并与后续内容隔开一行
pub fn print_notice(use_color: bool, kind: Notice, text: &str) {
    println!("{}\n", format_notice(use_color, kind, text));
}

/// 打印两列对齐的清单；放不下时截断说明列，避免折行破坏对齐
pub fn print_rows(use_color: bool, cols: usize, rows: &[(String, String)]) {
    let name_cols = rows.iter().map(|(name, _)| name.width()).max().unwrap_or(0);
    for (name, desc) in rows {
        println!(
            "  {}  {}",
            paint(use_color, STRONG, &pad(name, name_cols)),
            fit(desc, cols.saturating_sub(name_cols + 5))
        );
    }
}

pub fn print_section(use_color: bool, title: &str) {
    println!("\n  {}", paint(use_color, MUTED, title));
}

/// 欢迎面板渲染数据（模型、上下文与模式由状态栏常驻展示，此处不重复）
pub struct WelcomeInfo<'a> {
    pub version: &'a str,
    pub work_dir: &'a Path,
    pub session_id: &'a str,
    pub config_paths: Vec<&'a Path>,
    pub guide_path: Option<&'a Path>,
    pub memory_summary: Option<String>,
    pub resumed_notice: Option<&'a str>,
    pub custom_command_count: usize,
    pub log_dir: Option<&'a Path>,
    pub sandbox_status: Option<&'a SandboxStatus>,
    pub sandbox_detail: Option<String>,
    pub skill_count: usize,
    pub mcp_server_count: usize,
    pub role_count: usize,
    pub workflow_count: usize,
}

/// 将生效中的 `SandboxPolicy` 格式化为欢迎页展示摘要（如 `workspace-write · 禁外网`）
pub fn format_sandbox_detail(policy: &SandboxPolicy) -> String {
    let mode = match policy.mode {
        SandboxMode::WorkspaceWrite => "workspace-write",
        SandboxMode::ReadOnly => "read-only",
        SandboxMode::Off => "off",
    };
    let net = if policy.needs_unshare_net() {
        "禁外网"
    } else {
        "允许联网"
    };
    format!("{mode} · {net}")
}

fn format_sandbox_welcome_label(
    sandbox: &SandboxStatus,
    detail: Option<&str>,
    use_color: bool,
) -> String {
    match sandbox {
        SandboxStatus::Active { backend } => match detail {
            Some(detail) if !detail.is_empty() => format!("已启用（{backend} · {detail}）"),
            _ => format!("已启用（{backend}）"),
        },
        SandboxStatus::Disabled => "已显式关闭（off）".to_string(),
        SandboxStatus::Degraded { reason } => {
            format!("{} 已降级：{reason}", paint(use_color, WARNING, "!"))
        }
    }
}

/// 打印欢迎面板：品牌一行、环境信息对齐成列、最后给出上手提示
pub fn print_welcome(info: &WelcomeInfo<'_>, cols: usize, use_color: bool) {
    println!(
        "\n  {} {}\n",
        paint(use_color, ACCENT_STRONG, "hac"),
        paint(use_color, MUTED, &format!("v{}", info.version))
    );

    let mut rows = vec![
        ("目录", shorten_home(info.work_dir)),
        ("会话", info.session_id.to_string()),
    ];
    if let Some(sandbox) = info.sandbox_status {
        rows.push((
            "沙箱",
            format_sandbox_welcome_label(sandbox, info.sandbox_detail.as_deref(), use_color),
        ));
    }
    if info.skill_count + info.mcp_server_count + info.role_count + info.workflow_count > 0 {
        rows.push((
            "扩展",
            format!(
                "{} 技能 · {} MCP · {} 角色 · {} 工作流",
                info.skill_count, info.mcp_server_count, info.role_count, info.workflow_count
            ),
        ));
    }
    if let Some(guide) = info.guide_path {
        rows.push(("规范", shorten_home(guide)));
    }
    if let Some(memory) = &info.memory_summary {
        rows.push(("记忆", memory.clone()));
    }
    if info.custom_command_count > 0 {
        rows.push(("命令", format!("{} 个自定义命令", info.custom_command_count)));
    }
    if !info.config_paths.is_empty() {
        let paths: Vec<_> = info.config_paths.iter().map(|path| shorten_home(path)).collect();
        rows.push(("配置", paths.join(" + ")));
    }
    if let Some(logs) = info.log_dir {
        rows.push(("日志", shorten_home(logs)));
    }
    for (label, value) in rows {
        println!(
            "  {}  {}",
            paint(use_color, MUTED, label),
            fit(&value, cols.saturating_sub(9))
        );
    }

    let tip = "输入 / 命令 · @ 引用文件 · !cmd 本地直跑 · Tab 切换 build/plan · Ctrl+G 外部编辑器";
    println!(
        "\n  {}\n",
        paint(use_color, MUTED, &fit(tip, cols.saturating_sub(3)))
    );
    if let Some(resumed) = info.resumed_notice {
        print_notice(use_color, Notice::Done, resumed);
    }
}

/// 询问是否信任项目自带的配置。内容可能来自陌生人，逐行清理后原样展示，不只给结论
pub fn confirm_project_config(use_color: bool, request: &Unconfirmed<'_>) -> bool {
    const MAX_LINES: usize = 40;
    let reason = if request.changed {
        "的内容与上次确认时不同"
    } else {
        "是项目自带的配置，还没有确认过"
    };
    println!(
        "\n{}",
        format_notice(use_color, Notice::Warn, &format!("{} {reason}", shorten_home(request.path)))
    );
    println!("    它决定密钥发往哪个地址、哪些操作不用询问，请只信任你了解的项目：\n");
    if request.replaces_permission {
        println!("    其中的权限规则会取代你自己配置的全部权限规则。\n");
    }
    let review = strip_control(&request.review);
    let total = review.lines().count();
    for line in review.lines().take(MAX_LINES) {
        println!("    {}", paint(use_color, MUTED, line));
    }
    if total > MAX_LINES {
        let more = format!("还有 {} 行没有显示，请先打开文件查看", total - MAX_LINES);
        println!("{}", format_notice(use_color, Notice::Warn, &more));
    }
    print!(
        "\n{}{}{}",
        paint(use_color, WARNING, PROMPT),
        paint(use_color, STRONG, "信任并使用这份配置？"),
        paint(use_color, MUTED, " y 信任 · n 本次不使用（默认） ")
    );
    let _ = io::stdout().flush();
    let mut answer = String::new();
    let read = io::stdin().read_line(&mut answer);
    println!();
    read.is_ok() && matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

/// 不经输入框、直接写进正文的用户提问，外观与输入框提交后一致
pub fn format_user_input(use_color: bool, text: &str) -> String {
    let mark = paint(use_color, ACCENT_STRONG, PROMPT);
    let lines: Vec<_> = strip_control(text)
        .lines()
        .map(|line| paint(use_color, STRONG, line))
        .collect();
    format!("{mark}{}", lines.join("\n  "))
}

/// 解析用户在终端审批提示下输入的决策
///
/// 不是有效回答时返回 `None`：用户可能正在输入别的内容时恰好弹出审批
pub fn parse_approval_input(input: &str) -> Option<ApprovalDecision> {
    match input.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => Some(ApprovalDecision::AllowOnce),
        "a" | "always" => Some(ApprovalDecision::AllowAlways),
        "" | "n" | "no" => Some(ApprovalDecision::Deny),
        _ => None,
    }
}

/// 触发 `ask` 权限规则时展示待执行内容，并在底栏里等待用户确认（中断或输入结束视为拒绝）
pub fn prompt_approval(
    screen: &mut Screen,
    use_color: bool,
    tool_name: &str,
    preview: &str,
    grant_key: &str,
    grant_pattern: &str,
    cancelled: impl Fn() -> bool,
) -> ApprovalDecision {
    let is_diff = matches!(tool_name, "edit_file" | "write_file");
    let preview = strip_control(preview);
    if is_diff {
        for line in diff_body(preview.lines(), use_color) {
            let _ = writeln!(screen, "    {line}");
        }
    } else {
        for line in preview.lines() {
            let _ = writeln!(screen, "    {line}");
        }
    }

    let question = format!("允许执行 {tool_name}？");
    let grant_label = format!("{grant_key}({})", fit(grant_pattern, 28));
    let full = format!(" y 允许一次 · a 本会话放行 {grant_label} · n 拒绝（默认） ");
    let medium = " y 允许一次 · a 本会话放行 · n 拒绝（默认） ";
    let short = " y / a 放行 / n ";
    // 预留提示符与几列输入空间，避免用户键入时折行
    let cols = screen.cols();
    let options = if cols >= question.width() + full.width() + 8 {
        full.as_str()
    } else if cols >= question.width() + medium.width() + 8 {
        medium
    } else {
        short
    };
    let prompt = format!(
        "{}{}{}",
        paint(use_color, WARNING, "❯ "),
        paint(use_color, STRONG, &question),
        paint(use_color, MUTED, options)
    );
    loop {
        let Some(answer) = screen.ask(&prompt, &cancelled) else {
            return ApprovalDecision::Deny;
        };
        match parse_approval_input(&answer) {
            Some(decision) => return decision,
            // 误入的文字放回输入行，重新提问
            None if screen.keep_typed(&answer) => {}
            None => return ApprovalDecision::Deny,
        }
    }
}

/// 解析 Workflow 阶段人工确认门禁输入（空回车默认安全暂停 `Abort`）
pub fn parse_gate_input(input: &str) -> Option<GateDecision> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Some(GateDecision::Abort);
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "p" | "proceed" | "y" | "yes" => return Some(GateDecision::Proceed),
        "a" | "abort" | "n" | "no" => return Some(GateDecision::Abort),
        "m" | "modify" => return Some(GateDecision::Modify(String::new())),
        _ => {}
    }
    for prefix in ["m ", "modify "] {
        if lower.starts_with(prefix) {
            let note = trimmed[prefix.len()..].trim().to_string();
            return Some(GateDecision::Modify(note));
        }
    }
    None
}

/// 在底栏交互展示 Workflow 阶段产物预览并等待门禁裁决（非 TTY 或取消时安全暂停 `Abort`）
pub fn prompt_workflow_gate(
    screen: &mut Screen,
    use_color: bool,
    stage_id: &str,
    title: &str,
    artifact_preview: &str,
    cancelled: impl Fn() -> bool,
) -> GateDecision {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return GateDecision::Abort;
    }

    let _ = writeln!(
        screen,
        "\n  {} {}",
        paint(use_color, WARNING, "◆ 阶段门禁"),
        paint(use_color, STRONG, &format!("{stage_id} · {title}"))
    );
    let clean = strip_control(artifact_preview);
    let lines: Vec<&str> = clean.lines().collect();
    if lines.is_empty() {
        let _ = writeln!(screen, "    {}", paint(use_color, MUTED, "(无产物预览)"));
    } else {
        let room = screen.cols().saturating_sub(6);
        for line in lines.iter().take(MAX_GATE_PREVIEW_LINES) {
            let _ = writeln!(screen, "    {}", fit(line, room));
        }
        let folded = lines.len().saturating_sub(MAX_GATE_PREVIEW_LINES);
        if folded > 0 {
            let _ = writeln!(
                screen,
                "    {}",
                paint(use_color, MUTED, &format!("… 其余 {folded} 行已省略"))
            );
        }
    }
    let _ = screen.flush();

    let prompt = format!(
        "{}{}{}",
        paint(use_color, WARNING, "❯ "),
        paint(use_color, STRONG, "确认进入下一阶段？"),
        paint(use_color, MUTED, " p/y 放行 · m [意见] 补充并放行 · a/n 暂停（默认） ")
    );
    loop {
        let Some(answer) = screen.ask(&prompt, &cancelled) else {
            return GateDecision::Abort;
        };
        match parse_gate_input(&answer) {
            Some(GateDecision::Modify(note)) if note.is_empty() => {
                let note_prompt = format!("{} ", paint(use_color, ACCENT, "补充意见>"));
                let Some(extra) = screen.ask(&note_prompt, &cancelled) else {
                    return GateDecision::Abort;
                };
                return GateDecision::Modify(extra.trim().to_string());
            }
            Some(decision) => return decision,
            None => {}
        }
    }
}

/// 渲染 `!cmd` 本地命令的标题行
pub fn print_local_command_header(use_color: bool, cols: usize, command: &str) {
    let detail = fit(&format!("!{command}"), cols.saturating_sub(5));
    println!(
        "\n{} {}",
        paint(use_color, ACCENT, "▸"),
        paint(use_color, STRONG, &detail)
    );
}

/// 渲染 `!cmd` 本地命令的结束状态行
pub fn print_local_command_status(use_color: bool, exit_code: Option<i32>, cancelled: bool) {
    let connector = paint(use_color, MUTED, "└");
    let status = if cancelled {
        paint(use_color, WARNING, "! 已中断")
    } else {
        match exit_code {
            Some(0) => paint(use_color, SUCCESS, "✓ exit 0"),
            Some(code) => paint(use_color, DANGER, &format!("✗ exit {code}")),
            None => paint(use_color, DANGER, "✗ exited by signal"),
        }
    };
    println!("  {connector} {status}");
}

/// 将 `!cmd` 本地执行结果包装为 `<local-command-output>` 注入上下文（超长时按 UTF-8 边界安全截断）
pub fn format_local_command_context(
    command: &str,
    output: &str,
    exit_code: Option<i32>,
    cancelled: bool,
) -> String {
    let clean = strip_control(output);
    let body = if clean.len() > MAX_LOCAL_OUTPUT_CONTEXT_BYTES {
        let cut = clean.floor_char_boundary(MAX_LOCAL_OUTPUT_CONTEXT_BYTES);
        format!("{}\n... (输出已截断，仅保留前 {} 字节)", &clean[..cut], cut)
    } else {
        clean
    };
    let status_line = if cancelled {
        "status: cancelled".to_string()
    } else {
        match exit_code {
            Some(code) => format!("exit_code: {code}"),
            None => "exit_code: signal".to_string(),
        }
    };
    let trimmed_body = body.trim_end_matches('\n');
    if trimmed_body.is_empty() {
        format!("<local-command-output>\n$ {command}\n{status_line}\n</local-command-output>")
    } else {
        format!(
            "<local-command-output>\n$ {command}\n{status_line}\n{trimmed_body}\n</local-command-output>"
        )
    }
}

/// 单键提示是否将 `!cmd` 输出注入对话上下文（TTY 下无需回车；非 TTY 安全默认否）
pub fn prompt_inject_local_output(use_color: bool) -> bool {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return false;
    }
    print!(
        "  {} ",
        paint(use_color, MUTED, "将上述输出加入对话上下文？[y/N]")
    );
    if io::stdout().flush().is_err() {
        return false;
    }
    let yes = read_single_yes_key();
    println!("{}", if yes { "y" } else { "n" });
    yes
}

#[cfg(unix)]
fn read_single_yes_key() -> bool {
    use rustix::termios::{LocalModes, OptionalActions, SpecialCodeIndex};
    struct RawGuard(rustix::termios::Termios);
    impl Drop for RawGuard {
        fn drop(&mut self) {
            let _ = rustix::termios::tcsetattr(io::stdin(), OptionalActions::Now, &self.0);
        }
    }
    let Ok(orig) = rustix::termios::tcgetattr(io::stdin()) else {
        return false;
    };
    let mut raw = orig.clone();
    raw.local_modes
        .remove(LocalModes::ECHO | LocalModes::ICANON | LocalModes::ISIG);
    raw.special_codes[SpecialCodeIndex::VMIN] = 1;
    raw.special_codes[SpecialCodeIndex::VTIME] = 0;
    let _guard = RawGuard(orig);
    if rustix::termios::tcsetattr(io::stdin(), OptionalActions::Now, &raw).is_err() {
        return false;
    }
    let mut buf = [0u8; 1];
    match rustix::io::read(io::stdin(), &mut buf) {
        Ok(1) => matches!(buf[0], b'y' | b'Y'),
        _ => false,
    }
}

#[cfg(not(unix))]
fn read_single_yes_key() -> bool {
    let mut line = String::new();
    io::stdin().read_line(&mut line).is_ok()
        && matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

/// 逐行渲染 diff；开头的 `---` / `+++` 文件名与调用标题重复，略去
fn diff_body<'a>(
    lines: impl Iterator<Item = &'a str>,
    use_color: bool,
) -> impl Iterator<Item = String> {
    lines
        .enumerate()
        .filter(|(at, line)| *at > 1 || !(line.starts_with("--- ") || line.starts_with("+++ ")))
        .map(move |(_, line)| {
            if use_color {
                colorize_diff_line(line)
            } else {
                line.to_string()
            }
        })
}

/// 为 Unified Diff 单行附加终端 ANSI 配色
pub fn colorize_diff_line(line: &str) -> String {
    let role = if line.starts_with("--- ") || line.starts_with("+++ ") {
        STRONG
    } else if line.starts_with("@@") {
        MUTED
    } else if line.starts_with('+') {
        SUCCESS
    } else if line.starts_with('-') {
        DANGER
    } else {
        return line.to_string();
    };
    paint(true, role, line)
}

/// 将工具 JSON 参数提炼为高扫读性的一行摘要（避免原始 JSON 噪音）
pub fn summarize_tool_args(name: &str, arguments_json: &str) -> String {
    let Ok(val) = serde_json::from_str::<Value>(arguments_json) else {
        return fit(arguments_json, 100);
    };

    match name {
        "read_file" => {
            let path = val.get("path").and_then(Value::as_str).unwrap_or("");
            let start = val.get("start_line").and_then(Value::as_u64);
            let end = val.get("end_line").and_then(Value::as_u64);
            match (start, end) {
                (Some(s), Some(e)) => format!("{path}  L{s}-{e}"),
                (Some(s), None) => format!("{path}  L{s}-"),
                _ => path.to_string(),
            }
        }
        "list_dir" => val
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(".")
            .to_string(),
        "write_file" | "edit_file" => val
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        "find_files" => {
            let pat = val.get("pattern").and_then(Value::as_str).unwrap_or("");
            match val.get("path").and_then(Value::as_str) {
                Some(p) if !p.is_empty() && p != "." => format!("{pat}  in {p}"),
                _ => pat.to_string(),
            }
        }
        "grep" => {
            let pat = val.get("pattern").and_then(Value::as_str).unwrap_or("");
            match val.get("path").and_then(Value::as_str) {
                Some(p) if !p.is_empty() && p != "." => format!("\"{pat}\"  in {p}"),
                _ => format!("\"{pat}\""),
            }
        }
        "bash" | "bash_bg" => fit(
            val.get("command").and_then(Value::as_str).unwrap_or(""),
            110,
        ),
        "bg_status" => val
            .get("task_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("all")
            .to_string(),
        "bg_kill" => val
            .get("task_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        "spawn_subagent" => {
            let role = val
                .get("role")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("research");
            let prompt_preview = fit(
                val.get("prompt").and_then(Value::as_str).unwrap_or(""),
                90,
            );
            format!("[{role}] {prompt_preview}")
        }
        "dispatch_tasks" => {
            let count = val
                .get("tasks")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            format!("{count} 个并行单元")
        }
        "load_skill" => val
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        "mcp_list_tools" => val
            .get("server")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("all")
            .to_string(),
        "mcp_tool_schema" | "mcp_call" => {
            let server = val.get("server").and_then(Value::as_str).unwrap_or("");
            let tool = val.get("tool").and_then(Value::as_str).unwrap_or("");
            if server.is_empty() {
                tool.to_string()
            } else {
                format!("{server}::{tool}")
            }
        }
        _ => fit(arguments_json, 100),
    }
}

/// 生成工具输出的精简终端预览摘要（完整输出仍原样返回给模型）
pub fn preview_output(output: &str) -> String {
    let mut lines = output.lines();
    let Some(first) = lines.next() else {
        return "(空)".to_string();
    };
    match lines.count() {
        0 => first.trim().to_string(),
        rest => format!("共 {} 行 · {}", rest + 1, first.trim()),
    }
}

/// 流式 Markdown 行内解析状态
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum LineState {
    #[default]
    LineStart,
    Body,
    HeadingLine,
    OpenFenceLine,
    ClosingFenceRest,
    CodeLine,
}

/// 正文区的内容分组：同组紧邻，异组之间空一行
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    Reasoning,
    Text,
    Tools,
    Notice,
    User,
}

/// 【交互层】流式终端渲染器：
/// - 交互模式：图标占第 0 列、内容从第 2 列起的统一网格，配合常驻底栏展示当前动作
/// - 无头 `-p` 模式：正文纯净输出到 `stdout`，轻量步骤状态输出到 `stderr`，天然适配管道重定向
pub struct StreamRenderer {
    out: Screen,
    use_color: bool,
    headless: bool,
    last_block: Option<Block>,
    /// 正在流式输出的段落（仅 `Reasoning` / `Text`）
    open: Option<Block>,
    /// 尚未写出的换行：段落结尾多余的空行会被丢弃，使组间距保持一致
    held_newlines: usize,
    started: Instant,
    steps: usize,
    turn_usage: SessionUsageStats,
    session_usage: Option<SessionUsageStats>,
    /// 当前是否处于重试退避显示态（用于在恢复流式输出或工具调用时精确清理倒计时与进度）
    retry_active: bool,
    /// 审批时已展示过完整 diff，结果里不再重复
    diff_previewed: bool,
    /// 暂存的子代理调用摘要：正常启动时由子代理事件给出标题，仅在未能启动时才需要补上
    pending_spawn: Option<String>,
    active_subagents: usize,
    in_code_block: bool,
    in_inline_code: bool,
    in_heading: bool,
    in_bold: bool,
    /// 已读到但尚未判定含义的连续 `*` 个数
    stars: usize,
    line_state: LineState,
    line_buf: String,
}

impl StreamRenderer {
    pub fn new(out: Screen, use_color: bool, headless: bool) -> Self {
        Self {
            out,
            use_color,
            headless,
            last_block: None,
            open: None,
            held_newlines: 0,
            started: Instant::now(),
            steps: 0,
            turn_usage: SessionUsageStats::default(),
            session_usage: None,
            retry_active: false,
            diff_previewed: false,
            pending_spawn: None,
            active_subagents: 0,
            in_code_block: false,
            in_inline_code: false,
            in_heading: false,
            in_bold: false,
            stars: 0,
            line_state: LineState::LineStart,
            line_buf: String::new(),
        }
    }

    /// 流式渲染一段 Markdown 正文分片到指定输出流并即时刷新
    pub fn render_markdown_chunk(&mut self, chunk: &str, out: &mut impl Write) {
        if !self.use_color {
            let _ = out.write_all(chunk.as_bytes());
            let _ = out.flush();
            return;
        }
        for ch in chunk.chars() {
            self.push_markdown_char(ch, out);
        }
        let _ = out.flush();
    }

    /// 冲刷尚未输出的行首缓冲并关闭任何未闭合的 Markdown ANSI 样式
    pub fn finish_markdown(&mut self, out: &mut impl Write) {
        let _ = out.write_all(self.line_buf.as_bytes());
        self.line_buf.clear();
        self.resolve_stars(' ', out);
        if self.use_color && self.has_open_ansi() {
            let _ = out.write_all(RESET.as_bytes());
        }
        let _ = out.flush();
        self.in_code_block = false;
        self.in_inline_code = false;
        self.in_heading = false;
        self.in_bold = false;
        self.line_state = LineState::LineStart;
    }

    /// 预置本轮开始前的会话累计用量，随后每次 `on_usage` 会同步累加至会话与本轮统计
    pub fn seed_session_usage(&mut self, stats: &SessionUsageStats) {
        self.session_usage = Some(stats.clone());
    }

    fn clear_retry_state(&mut self) {
        if self.retry_active {
            self.retry_active = false;
            self.out.set_retry_countdown(None);
            self.out.set_progress(None);
        }
    }

    pub fn on_thinking(&mut self, step: usize) {
        self.close_streams();
        self.clear_retry_state();
        self.out.set_progress(None);
        self.steps = step;
        if self.headless {
            if step > 1 {
                eprintln!("[step {step}]");
            }
            return;
        }
        let label = if step == 1 {
            "思考中".to_string()
        } else {
            format!("思考中 · 第 {step} 步")
        };
        self.out.set_activity(&label);
        // 没有底栏可用时，仍留一行文字说明正在等待模型
        if !self.out.is_live() {
            self.line(Block::Notice, &format_notice(self.use_color, Notice::Info, &label));
        }
        let _ = self.out.flush();
    }

    pub fn on_reasoning_delta(&mut self, chunk: &str) {
        self.clear_retry_state();
        if self.headless {
            return;
        }
        self.push_prose(Block::Reasoning, chunk);
    }

    pub fn on_text_delta(&mut self, chunk: &str) {
        self.clear_retry_state();
        if self.headless {
            if !chunk.is_empty() {
                self.open = Some(Block::Text);
                let mut out = self.out.clone();
                self.render_markdown_chunk(chunk, &mut out);
            }
            return;
        }
        self.push_prose(Block::Text, chunk);
    }

    /// 流式写出一段推理或正文；首尾换行被吸收，段落间距统一由 `start_block` 负责
    fn push_prose(&mut self, block: Block, chunk: &str) {
        let clean = strip_control(chunk);
        let mut text = clean.as_str();
        if self.open != Some(block) {
            text = text.trim_start_matches('\n');
            if text.is_empty() {
                return;
            }
            self.close_streams();
            self.start_block(block);
            self.open = Some(block);
            if block == Block::Reasoning {
                let label = paint(self.use_color, MUTED, "▹ 思考  ");
                let _ = write!(self.out, "{label}");
                self.out.set_activity(&format!("思考中 · 第 {} 步", self.steps.max(1)));
            } else {
                self.out.set_activity("正在回复");
            }
        }

        let body = text.trim_end_matches('\n');
        if body.is_empty() {
            self.held_newlines += text.len();
            return;
        }
        let ready = format!("{}{body}", "\n".repeat(self.held_newlines));
        self.held_newlines = text.len() - body.len();
        let mut out = self.out.clone();
        if block == Block::Reasoning {
            let _ = write!(out, "{}", paint(self.use_color, MUTED, &ready));
            let _ = out.flush();
        } else {
            self.render_markdown_chunk(&ready, &mut out);
        }
    }

    pub fn on_tool_call(&mut self, name: &str, arguments: &str) {
        self.close_streams();
        self.clear_retry_state();
        let summary = summarize_tool_args(name, arguments);
        if self.headless {
            eprintln!("▸ {name}  {summary}");
            return;
        }
        self.out.set_activity(&format!("正在执行 {name}"));
        if name == "spawn_subagent" {
            self.pending_spawn = Some(summary);
        } else {
            self.action(name, &summary);
        }
        let _ = self.out.flush();
    }

    fn show_pending_spawn(&mut self) {
        if let Some(summary) = self.pending_spawn.take() {
            self.action("spawn_subagent", &summary);
        }
    }

    pub fn on_awaiting_approval(&mut self) {
        self.close_streams();
        self.show_pending_spawn();
        self.diff_previewed = true;
    }

    pub fn on_tool_result(&mut self, name: &str, output: &str) {
        self.close_streams();
        let diff_previewed = std::mem::take(&mut self.diff_previewed);
        if self.headless {
            if output.starts_with("Error:") {
                eprintln!("  └ {output}");
            }
            return;
        }

        self.show_pending_spawn();
        let output = strip_control(output);
        let mut lines = output.lines();
        if let Some(error) = output.strip_prefix("Error:") {
            // 错误完整显示，不按宽度截断
            let connector = paint(self.use_color, MUTED, "└");
            for (at, text) in error.trim().lines().enumerate() {
                let line = if at == 0 {
                    let text = paint(self.use_color, DANGER, &format!("✗ {text}"));
                    format!("  {connector} {text}")
                } else {
                    format!("    {}", paint(self.use_color, DANGER, text))
                };
                self.line(Block::Tools, &line);
            }
            let _ = self.out.flush();
            return;
        }

        match name {
            "edit_file" => {
                let first = lines.next().unwrap_or("已修改").trim_end_matches('：');
                self.outcome(SUCCESS, &format!("✓ {first}"));
                if !diff_previewed {
                    for line in diff_body(lines, self.use_color) {
                        self.line(Block::Tools, &format!("    {line}"));
                    }
                }
            }
            "bash" => {
                let first = lines.next().unwrap_or("");
                let code = first.strip_prefix("exit_code: ").unwrap_or(first);
                if code == "0" {
                    self.outcome(SUCCESS, "✓ exit 0");
                } else {
                    self.outcome(DANGER, &format!("✗ exit {code}"));
                }
                self.preview(lines.collect());
            }
            "grep" | "find_files" if !output.starts_with("未找到") => {
                let lines: Vec<&str> = lines.collect();
                self.outcome(MUTED, &format!("命中 {} 行", lines.len()));
                self.preview(lines);
            }
            "bg_status" => {
                self.outcome(MUTED, lines.next().unwrap_or("(空)"));
                self.preview(lines.collect());
            }
            "spawn_subagent" => {
                let first = lines.map(str::trim).find(|l| !l.is_empty());
                let summary = format!(
                    "共 {} 字符 · {}",
                    output.chars().count(),
                    first.unwrap_or("(空)")
                );
                self.outcome(MUTED, &summary);
            }
            _ => self.outcome(MUTED, &preview_output(&output)),
        }
        let _ = self.out.flush();
    }

    /// 渲染子代理启动事件
    pub fn on_subagent_start(&mut self, id: usize, role: &str, prompt: &str) {
        self.close_streams();
        if self.headless {
            eprintln!("  ▸ [subagent #{id} · {role}] {}", fit(prompt, 90));
            return;
        }
        self.pending_spawn = None;
        self.active_subagents += 1;
        self.show_subagent_activity();
        self.action(&format!("子代理 #{id} · {role}"), prompt);
        let _ = self.out.flush();
    }

    fn show_subagent_activity(&self) {
        if self.active_subagents > 0 {
            let activity = format!("{} 个子代理工作中", self.active_subagents);
            self.out.set_activity(&activity);
        }
    }

    /// 渲染子代理单步工具调用进度
    pub fn on_subagent_step(&mut self, id: usize, tool_name: &str, arguments: &str) {
        self.close_streams();
        let summary = summarize_tool_args(tool_name, arguments);
        if self.headless {
            eprintln!("    · [#{id}] {tool_name} {summary}");
            return;
        }
        let text = fit(
            &format!("· #{id} {tool_name}  {summary}"),
            self.out.cols().saturating_sub(5),
        );
        let line = format!("    {}", paint(self.use_color, MUTED, &text));
        self.line(Block::Tools, &line);
        let _ = self.out.flush();
    }

    /// 渲染子代理结束状态与耗时摘要
    pub fn on_subagent_done(
        &mut self,
        id: usize,
        role: &str,
        steps: usize,
        elapsed_ms: u64,
        ok: bool,
    ) {
        self.close_streams();
        if self.headless {
            let secs = format!("{:.1}s", elapsed_ms as f64 / 1000.0);
            let status = if ok { "ok" } else { "failed" };
            eprintln!("  └ [subagent #{id} · {role}] {status} ({steps} steps · {secs})");
            return;
        }
        let (color, mark) = if ok {
            (SUCCESS, "✓ 完成")
        } else {
            (DANGER, "✗ 失败")
        };
        self.active_subagents = self.active_subagents.saturating_sub(1);
        self.show_subagent_activity();
        let elapsed = format_elapsed(elapsed_ms);
        self.outcome(color, &format!("{mark} #{id} · {steps} 步 · {elapsed}"));
        let _ = self.out.flush();
    }

    pub fn on_usage(&mut self, usage: &Usage, context_window: u64) {
        self.turn_usage.record(usage);
        if let Some(session) = &mut self.session_usage {
            session.record(usage);
        }
        let stats = self.session_usage.as_ref().unwrap_or(&self.turn_usage);
        let hit_pct = stats.cache_hit_rate().map(|r| (r * 100.0).round() as u64);
        self.out.update_status(|status| {
            status.used_tokens = usage.prompt_tokens;
            status.context_window = context_window;
            status.cache_hit_pct = hit_pct;
        });
    }

    pub fn on_llm_retry(&mut self, notice: RetryNotice<'_>) {
        self.close_streams();
        let secs = (notice.delay_ms as f64 / 1000.0).max(0.1);
        let reason = fit(notice.reason, 40);
        let progress = format!(
            "重试 {}/{} · {:.1}s",
            notice.attempt, notice.max_attempts, secs
        );
        self.retry_active = true;
        self.out.set_activity(&progress);
        self.out
            .set_retry_countdown(Some((notice.attempt, notice.max_attempts, notice.delay_ms)));
        self.out.set_progress(Some(progress));
        self.notice(
            Notice::Warn,
            &format!(
                "LLM 请求重试 {}/{}，{secs:.1}s 后退避重试（{reason}）",
                notice.attempt, notice.max_attempts
            ),
        );
    }

    pub fn on_checkpoint_created(&mut self, id: &str, label: &str) {
        self.notice(Notice::Info, &format!("已创建快照 {id} · {label}"));
    }

    pub fn on_hook_blocked(&mut self, event: HookEvent, reason: &str) {
        self.notice(
            Notice::Fail,
            &format!("Hook({}) 已阻断：{reason}", event.as_str()),
        );
    }

    pub fn on_hook_feedback(&mut self, event: HookEvent, preview: &str) {
        self.notice(
            Notice::Info,
            &format!("Hook({}) 反馈：{preview}", event.as_str()),
        );
    }

    pub fn on_parallel_progress(&mut self, label: &str) {
        if self.headless {
            eprintln!("  · {label}");
            return;
        }
        self.out.set_activity(label);
        self.out.set_progress(Some(label.to_string()));
    }

    #[cfg(test)]
    pub fn on_workflow_stage(&mut self, stage: &str, detail: &str) {
        let label = if detail.trim().is_empty() {
            format!("工作流 {stage}")
        } else {
            format!("工作流 {stage} · {detail}")
        };
        if self.headless {
            eprintln!("[{label}]");
            return;
        }
        self.out.set_activity(&label);
        self.out.set_stage_progress(Some(label.clone()));
        self.notice(Notice::Info, &label);
    }

    pub fn on_auto_pruned(&mut self, pruned_count: usize, saved_chars: usize) {
        self.notice(
            Notice::Info,
            &format!("已折叠 {pruned_count} 条早期工具输出，节省约 {saved_chars} 字符"),
        );
    }

    pub fn on_auto_compacted(
        &mut self,
        before_tokens: u64,
        after_tokens: u64,
        summarized_count: usize,
        kept_count: usize,
    ) {
        self.out
            .update_status(|status| status.used_tokens = after_tokens);
        self.notice(
            Notice::Warn,
            &format!(
                "上下文已自动压缩 {} → {}：摘要 {summarized_count} 条旧消息，保留 {kept_count} 条",
                format_tokens(before_tokens),
                format_tokens(after_tokens),
            ),
        );
    }

    pub fn on_paste_archived(&mut self, path: &Path, line_count: usize, char_count: usize) {
        self.notice(
            Notice::Info,
            &format!(
                "大段粘贴已归档（{line_count} 行 / {char_count} 字符）{}",
                shorten_home(path)
            ),
        );
    }

    pub fn on_permission_granted(&mut self, key: &str, pattern: &str) {
        self.notice(Notice::Done, &format!("本会话已放行 {key}({pattern})"));
    }

    pub fn on_memory_recalled(&mut self, items: &[RecalledMemory]) {
        if items.is_empty() {
            return;
        }
        let labels: Vec<String> = items
            .iter()
            .map(|item| format!("{} [{}]", item.name, item.source.label()))
            .collect();
        self.notice(
            Notice::Info,
            &format!("已按需召回 {} 条记忆：{}", items.len(), labels.join("、")),
        );
    }

    pub fn on_images_attached(&mut self, paths: &[String]) {
        if paths.is_empty() {
            return;
        }
        let clean: Vec<String> = paths.iter().map(|p| strip_control(p)).collect();
        self.notice(Notice::Info, &format!("已附带图片：{}", clean.join("、")));
    }

    pub fn on_image_skipped(&mut self, path: &str, reason: &str) {
        self.notice(
            Notice::Warn,
            &format!(
                "已跳过图片 @{}：{}",
                strip_control(path),
                strip_control(reason)
            ),
        );
    }

    /// 用户在本轮进行中发出的内容，写在模型看到它的位置
    pub fn on_follow_up(&mut self, text: &str) {
        self.close_streams();
        if !self.headless {
            let line = format_user_input(self.use_color, text);
            self.line(Block::User, &line);
            let _ = self.out.flush();
        }
    }

    /// 本轮正常结束：用一行汇总代替逐步的用量输出，展示累计 Token 与缓存命中率
    pub fn on_assistant_done(&mut self) {
        self.close_streams();
        self.clear_retry_state();
        self.out.set_progress(None);
        if self.headless {
            return;
        }
        let elapsed = format_elapsed(self.started.elapsed().as_millis() as u64);
        let mut parts = vec![format!("{} 步", self.steps), elapsed];
        let stats = self.session_usage.as_ref().unwrap_or(&self.turn_usage);
        if stats.requests > 0 {
            parts.push(format!(
                "本轮 {}/{}",
                format_tokens(self.turn_usage.prompt_tokens),
                format_tokens(self.turn_usage.completion_tokens)
            ));
            let cache_source = if self.turn_usage.prompt_tokens > 0 {
                &self.turn_usage
            } else {
                stats
            };
            if let Some(hit) = cache_source.cache_hit_rate() {
                let pct = (hit * 100.0).round() as u64;
                if cache_source.cached_tokens > 0 || cache_source.cache_write_tokens > 0 {
                    let detail = match cache_source.cache_read_write_ratio() {
                        Some(ratio) if cache_source.cached_tokens > 0 => format!(
                            "读{}/写{} · {ratio:.1}x",
                            format_tokens(cache_source.cached_tokens),
                            format_tokens(cache_source.cache_write_tokens),
                        ),
                        _ => format!(
                            "读{}/写{}",
                            format_tokens(cache_source.cached_tokens),
                            format_tokens(cache_source.cache_write_tokens),
                        ),
                    };
                    parts.push(format!("缓存 {pct}% ({detail})"));
                }
            }
            if stats.requests > self.turn_usage.requests {
                let session_suffix = stats
                    .cache_hit_rate()
                    .map(|r| format!(" · 会话缓存 {}%", (r * 100.0).round() as u64))
                    .unwrap_or_default();
                parts.push(format!(
                    "累计 {}{session_suffix}",
                    format_tokens(stats.total_tokens)
                ));
            }
        }
        let summary = format!("  {}", paint(self.use_color, MUTED, &parts.join(" · ")));
        self.start_block(Block::Notice);
        let _ = writeln!(self.out, "{summary}\n");
        let _ = self.out.flush();
    }

    pub fn finish_if_open(&mut self) {
        self.close_streams();
        self.clear_retry_state();
        self.out.set_progress(None);
    }

    /// 与上一组内容不同类时空一行
    fn start_block(&mut self, block: Block) {
        if self.last_block != Some(block) {
            let _ = writeln!(self.out);
            self.last_block = Some(block);
        }
    }

    fn line(&mut self, block: Block, text: &str) {
        self.start_block(block);
        let _ = writeln!(self.out, "{text}");
    }

    /// 任务进行中的提示
    pub fn notice(&mut self, kind: Notice, text: &str) {
        self.close_streams();
        let line = format_notice(self.use_color, kind, text);
        if self.headless {
            eprintln!("{line}");
        } else {
            self.line(Block::Notice, &line);
            let _ = self.out.flush();
        }
    }

    /// `▸ 名称  参数`：一次工具或子代理调用的标题行
    fn action(&mut self, name: &str, detail: &str) {
        let room = self.out.cols().saturating_sub(name.width() + 5);
        let line = format!(
            "{} {}  {}",
            paint(self.use_color, ACCENT, "▸"),
            paint(self.use_color, STRONG, name),
            paint(self.use_color, MUTED, &fit(detail, room))
        );
        self.line(Block::Tools, &line);
    }

    /// `  └ 结果`：隶属于上一条调用的结果行
    fn outcome(&mut self, role: &str, text: &str) {
        let text = fit(text, self.out.cols().saturating_sub(5));
        let line = format!(
            "  {} {}",
            paint(self.use_color, MUTED, "└"),
            paint(self.use_color, role, &text)
        );
        self.line(Block::Tools, &line);
    }

    /// 弱化显示前若干行输出，其余折叠
    fn preview(&mut self, lines: Vec<&str>) {
        let room = self.out.cols().saturating_sub(5);
        let folded = lines.len().saturating_sub(PREVIEW_LINES);
        for line in lines.iter().take(PREVIEW_LINES) {
            let line = format!("    {}", paint(self.use_color, MUTED, &fit(line, room)));
            self.line(Block::Tools, &line);
        }
        if folded > 0 {
            let text = format!("… 其余 {folded} 行已折叠");
            let line = format!("    {}", paint(self.use_color, MUTED, &text));
            self.line(Block::Tools, &line);
        }
    }

    fn close_streams(&mut self) {
        self.held_newlines = 0;
        let Some(block) = self.open.take() else {
            return;
        };
        let mut out = self.out.clone();
        if block == Block::Text {
            self.finish_markdown(&mut out);
        }
        let _ = writeln!(out);
        let _ = out.flush();
    }

    fn has_open_ansi(&self) -> bool {
        self.in_heading
            || self.in_inline_code
            || self.in_bold
            || self.line_state == LineState::OpenFenceLine
    }

    fn push_markdown_char(&mut self, ch: char, out: &mut impl Write) {
        match self.line_state {
            LineState::LineStart => self.push_line_start_char(ch, out),
            LineState::Body => self.push_body_char(ch, out),
            // 标题整行已加粗，其中的 `**` 不再重复标记
            LineState::HeadingLine if ch == '*' => self.stars += 1,
            LineState::HeadingLine | LineState::OpenFenceLine => {
                if self.stars == 2 {
                    self.stars = 0;
                }
                self.resolve_stars(' ', out);
                if ch == '\n' {
                    let _ = writeln!(out, "{RESET}");
                    self.in_heading = false;
                    self.line_state = LineState::LineStart;
                } else {
                    let _ = write!(out, "{ch}");
                }
            }
            LineState::CodeLine | LineState::ClosingFenceRest => {
                let _ = write!(out, "{ch}");
                if ch == '\n' {
                    self.line_state = LineState::LineStart;
                }
            }
        }
    }

    fn push_line_start_char(&mut self, ch: char, out: &mut impl Write) {
        if self.in_code_block {
            if ch == '`' {
                self.line_buf.push('`');
                if self.line_buf.len() == 3 {
                    self.line_buf.clear();
                    self.in_code_block = false;
                    self.line_state = LineState::ClosingFenceRest;
                    let _ = write!(out, "{MUTED}```{RESET}");
                }
            } else {
                let _ = write!(out, "{}{ch}", self.line_buf);
                self.line_buf.clear();
                if ch != '\n' {
                    self.line_state = LineState::CodeLine;
                }
            }
            return;
        }

        if self.line_buf.is_empty() {
            match ch {
                '#' | '`' => self.line_buf.push(ch),
                _ => {
                    self.line_state = LineState::Body;
                    self.push_body_char(ch, out);
                }
            }
        } else if self.line_buf.starts_with('#') {
            if ch == '#' && self.line_buf.len() < 6 {
                self.line_buf.push('#');
            } else if ch == ' ' {
                let _ = write!(out, "{STRONG}{} ", self.line_buf);
                self.line_buf.clear();
                self.in_heading = true;
                self.line_state = LineState::HeadingLine;
            } else {
                let _ = out.write_all(self.line_buf.as_bytes());
                self.line_buf.clear();
                self.line_state = LineState::Body;
                self.push_body_char(ch, out);
            }
        } else if ch == '`' {
            self.line_buf.push('`');
            if self.line_buf.len() == 3 {
                self.line_buf.clear();
                self.in_code_block = true;
                self.line_state = LineState::OpenFenceLine;
                let _ = write!(out, "{MUTED}```");
            }
        } else if ch == '\n' {
            let _ = writeln!(out, "{}", self.line_buf);
            self.line_buf.clear();
        } else if self.line_buf.len() == 1 {
            self.line_buf.clear();
            self.in_inline_code = true;
            self.line_state = LineState::Body;
            let _ = write!(out, "{CODE}`{ch}");
        } else {
            let _ = write!(out, "{}{ch}", self.line_buf);
            self.line_buf.clear();
            self.line_state = LineState::Body;
        }
    }

    fn push_body_char(&mut self, ch: char, out: &mut impl Write) {
        if ch == '*' && !self.in_inline_code {
            self.stars += 1;
            return;
        }
        self.resolve_stars(ch, out);
        match ch {
            '\n' => {
                if self.in_inline_code || self.in_bold {
                    let _ = out.write_all(RESET.as_bytes());
                    self.in_inline_code = false;
                    self.in_bold = false;
                }
                let _ = out.write_all(b"\n");
                self.line_state = LineState::LineStart;
            }
            '`' if self.in_inline_code => {
                let _ = write!(out, "`{RESET}");
                self.in_inline_code = false;
                if self.in_bold {
                    let _ = out.write_all(STRONG.as_bytes());
                }
            }
            '`' => {
                let _ = write!(out, "{CODE}`");
                self.in_inline_code = true;
            }
            _ => {
                let _ = write!(out, "{ch}");
            }
        }
    }

    /// 恰好两个 `*` 时切换加粗：开启要求后面紧跟文字，因此 `2 ** 3` 之类的写法保持原样
    fn resolve_stars(&mut self, next: char, out: &mut impl Write) {
        match std::mem::take(&mut self.stars) {
            0 => {}
            2 if self.in_bold => {
                self.in_bold = false;
                let _ = out.write_all(RESET.as_bytes());
            }
            2 if !next.is_whitespace() => {
                self.in_bold = true;
                let _ = out.write_all(STRONG.as_bytes());
            }
            count => {
                let _ = out.write_all("*".repeat(count).as_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colorize_diff_line_formats_all_line_kinds() {
        assert_eq!(
            colorize_diff_line("--- a/src/ui.rs"),
            "\x1b[1m--- a/src/ui.rs\x1b[0m"
        );
        assert_eq!(
            colorize_diff_line("+++ b/src/ui.rs"),
            "\x1b[1m+++ b/src/ui.rs\x1b[0m"
        );
        assert_eq!(
            colorize_diff_line("@@ -1,3 +1,4 @@"),
            "\x1b[2m@@ -1,3 +1,4 @@\x1b[0m"
        );
        assert_eq!(
            colorize_diff_line("+let added = true;"),
            "\x1b[32m+let added = true;\x1b[0m"
        );
        assert_eq!(
            colorize_diff_line("-let removed = false;"),
            "\x1b[31m-let removed = false;\x1b[0m"
        );
        assert_eq!(colorize_diff_line(" plain"), " plain");
    }

    #[test]
    fn parse_approval_input_recognizes_decisions() {
        assert_eq!(parse_approval_input("y"), Some(ApprovalDecision::AllowOnce));
        assert_eq!(parse_approval_input("YES"), Some(ApprovalDecision::AllowOnce));
        assert_eq!(parse_approval_input("a"), Some(ApprovalDecision::AllowAlways));
        assert_eq!(parse_approval_input("ALWAYS"), Some(ApprovalDecision::AllowAlways));
        assert_eq!(parse_approval_input("n"), Some(ApprovalDecision::Deny));
        assert_eq!(parse_approval_input(""), Some(ApprovalDecision::Deny));
        assert_eq!(parse_approval_input("顺便看下测试"), None);
    }

    #[test]
    fn summarize_tool_args_extracts_clean_human_labels() {
        assert_eq!(
            summarize_tool_args("read_file", r#"{"path":"src/main.rs","start_line":1,"end_line":20}"#),
            "src/main.rs  L1-20"
        );
        assert_eq!(
            summarize_tool_args("bash", r#"{"command":"cargo test"}"#),
            "cargo test"
        );
        assert_eq!(
            summarize_tool_args("grep", r#"{"pattern":"AgentMode","path":"src"}"#),
            "\"AgentMode\"  in src"
        );
        assert_eq!(
            summarize_tool_args("bash_bg", r#"{"command":"cargo watch -x test"}"#),
            "cargo watch -x test"
        );
        assert_eq!(
            summarize_tool_args("bg_status", r#"{"task_id":"bg-1"}"#),
            "bg-1"
        );
        assert_eq!(summarize_tool_args("bg_status", r#"{}"#), "all");
        assert_eq!(
            summarize_tool_args("bg_kill", r#"{"task_id":"bg-1"}"#),
            "bg-1"
        );
        assert_eq!(
            summarize_tool_args(
                "spawn_subagent",
                r#"{"role":"review","prompt":"check error handling"}"#
            ),
            "[review] check error handling"
        );
        assert_eq!(
            summarize_tool_args("spawn_subagent", r#"{"prompt":"inspect ui module"}"#),
            "[research] inspect ui module"
        );
    }

    #[test]
    fn stream_renderer_highlights_markdown_and_respects_no_color() {
        let chunks = [
            "#",
            " Title\nRun `",
            "cargo test`.\n```rust\n",
            "fn main() {}\n```",
        ];

        let mut colored = StreamRenderer::new(Screen::new(true), true, false);
        let mut out = Vec::new();
        for chunk in chunks {
            colored.render_markdown_chunk(chunk, &mut out);
        }
        colored.finish_markdown(&mut out);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            concat!(
                "\x1b[1m# Title\x1b[0m\n",
                "Run \x1b[36m`cargo test`\x1b[0m.\n",
                "\x1b[2m```rust\x1b[0m\n",
                "fn main() {}\n",
                "\x1b[2m```\x1b[0m",
            )
        );

        let mut plain = StreamRenderer::new(Screen::new(false), false, true);
        let mut plain_out = Vec::new();
        for chunk in chunks {
            plain.render_markdown_chunk(chunk, &mut plain_out);
        }
        plain.finish_markdown(&mut plain_out);
        assert_eq!(
            String::from_utf8(plain_out).unwrap(),
            "# Title\nRun `cargo test`.\n```rust\nfn main() {}\n```"
        );
    }

    fn render(chunks: &[&str]) -> String {
        let mut renderer = StreamRenderer::new(Screen::new(true), true, false);
        let mut out = Vec::new();
        for chunk in chunks {
            renderer.render_markdown_chunk(chunk, &mut out);
        }
        renderer.finish_markdown(&mut out);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn markdown_bold_survives_chunk_boundaries_and_nesting() {
        assert_eq!(render(&["**结", "论*", "*：好"]), "\x1b[1m结论\x1b[0m：好");
        assert_eq!(
            render(&["**用 `x` 吧**。"]),
            "\x1b[1m用 \x1b[36m`x`\x1b[0m\x1b[1m 吧\x1b[0m。"
        );
        // 列表符号、乘方与未闭合标记保持原样或在行尾收束
        assert_eq!(render(&["* 项\n2 ** 3 * 4"]), "* 项\n2 ** 3 * 4");
        assert_eq!(render(&["**未闭合\n下一行"]), "\x1b[1m未闭合\x1b[0m\n下一行");
        assert_eq!(render(&["结尾**"]), "结尾**");
        assert_eq!(render(&["**结尾**"]), "\x1b[1m结尾\x1b[0m");
        assert_eq!(render(&["## **标题**\n"]), "\x1b[1m## 标题\x1b[0m\n");
    }

    #[test]
    fn notices_carry_a_distinct_mark_without_color() {
        let marks: Vec<String> = [Notice::Info, Notice::Done, Notice::Warn, Notice::Fail]
            .map(|kind| format_notice(false, kind, "x"))
            .to_vec();
        assert_eq!(marks, ["  · x", "  ✓ x", "  ! x", "  ✗ x"]);
        assert_eq!(preview_output(""), "(空)");
        assert_eq!(preview_output("a\nb"), "共 2 行 · a");
    }

    #[test]
    fn parses_workflow_gate_inputs_and_formats_local_context() {
        assert_eq!(parse_gate_input(""), Some(GateDecision::Abort));
        assert_eq!(parse_gate_input("p"), Some(GateDecision::Proceed));
        assert_eq!(parse_gate_input("YES"), Some(GateDecision::Proceed));
        assert_eq!(parse_gate_input("a"), Some(GateDecision::Abort));
        assert_eq!(parse_gate_input("n"), Some(GateDecision::Abort));
        assert_eq!(
            parse_gate_input("m"),
            Some(GateDecision::Modify(String::new()))
        );
        assert_eq!(
            parse_gate_input("m 补充边界测试"),
            Some(GateDecision::Modify("补充边界测试".to_string()))
        );
        assert_eq!(
            parse_gate_input("modify keep it minimal"),
            Some(GateDecision::Modify("keep it minimal".to_string()))
        );
        assert_eq!(parse_gate_input("???"), None);

        let ctx = format_local_command_context("echo hi", "\x1b[32mhi\x1b[0m\n", Some(0), false);
        assert_eq!(
            ctx,
            "<local-command-output>\n$ echo hi\nexit_code: 0\nhi\n</local-command-output>"
        );
        let cancelled = format_local_command_context("sleep 10", "", None, true);
        assert_eq!(
            cancelled,
            "<local-command-output>\n$ sleep 10\nstatus: cancelled\n</local-command-output>"
        );
        // 超长输出安全按 UTF-8 边界截断
        let huge = "中".repeat(MAX_LOCAL_OUTPUT_CONTEXT_BYTES);
        let huge_ctx = format_local_command_context("cat huge", &huge, Some(0), false);
        assert!(huge_ctx.contains("输出已截断"));
        assert!(huge_ctx.ends_with("</local-command-output>"));
    }

    #[test]
    fn summarize_tool_args_handles_new_tools() {
        assert_eq!(
            summarize_tool_args("load_skill", r#"{"name":"rust-review"}"#),
            "rust-review"
        );
        assert_eq!(summarize_tool_args("mcp_list_tools", r#"{}"#), "all");
        assert_eq!(
            summarize_tool_args("mcp_list_tools", r#"{"server":"fs"}"#),
            "fs"
        );
        assert_eq!(
            summarize_tool_args("mcp_call", r#"{"server":"fs","tool":"read"}"#),
            "fs::read"
        );
        assert_eq!(
            summarize_tool_args("dispatch_tasks", r#"{"tasks":[{},{}]}"#),
            "2 个并行单元"
        );
    }

    #[test]
    fn stream_renderer_tracks_turn_usage_and_workflow_progress() {
        let screen = Screen::new(false);
        let mut renderer = StreamRenderer::new(screen.clone(), false, false);
        renderer.on_workflow_stage("plan", "生成 DAG");
        renderer.on_llm_retry(RetryNotice {
            attempt: 1,
            max_attempts: 3,
            delay_ms: 1500,
            reason: "429",
        });
        assert!(renderer.retry_active);
        // 重试恢复输出正文时立即清理重试状态，不再残留过期倒计时或文案
        renderer.on_text_delta("ok");
        assert!(!renderer.retry_active);
        renderer.on_thinking(1);
        renderer.on_usage(
            &Usage {
                prompt_tokens: 100,
                completion_tokens: 20,
                total_tokens: 120,
                cached_tokens: 50,
                cache_write_tokens: 50,
            },
            1000,
        );
        assert_eq!(renderer.turn_usage.requests, 1);
        assert_eq!(renderer.turn_usage.cache_hit_rate(), Some(0.5));
        assert_eq!(renderer.turn_usage.cache_read_write_ratio(), Some(1.0));
        renderer.on_images_attached(&["assets/ok.png".to_string()]);
        renderer.on_image_skipped("assets/bad.png", "超过 5 MiB");
        let _ = screen;
    }

    #[test]
    fn sandbox_welcome_detail_surfaces_mode_and_network_policy() {
        let work = Path::new("/tmp/repo").to_path_buf();
        let offline = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: work.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };
        let online = SandboxPolicy {
            allow_network: true,
            ..offline.clone()
        };
        let readonly = SandboxPolicy {
            mode: SandboxMode::ReadOnly,
            allow_network: true,
            ..offline.clone()
        };

        assert_eq!(format_sandbox_detail(&offline), "workspace-write · 禁外网");
        assert_eq!(format_sandbox_detail(&online), "workspace-write · 允许联网");
        assert_eq!(format_sandbox_detail(&readonly), "read-only · 禁外网");

        let active = SandboxStatus::Active {
            backend: "seatbelt",
        };
        assert_eq!(
            format_sandbox_welcome_label(&active, Some(&format_sandbox_detail(&offline)), false),
            "已启用（seatbelt · workspace-write · 禁外网）"
        );
        assert_eq!(
            format_sandbox_welcome_label(&active, Some(&format_sandbox_detail(&online)), false),
            "已启用（seatbelt · workspace-write · 允许联网）"
        );
        assert_eq!(
            format_sandbox_welcome_label(&SandboxStatus::Disabled, None, false),
            "已显式关闭（off）"
        );
    }
}
