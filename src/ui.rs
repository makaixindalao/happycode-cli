use serde_json::Value;
use std::env;
use std::io::{self, IsTerminal, Write};
use std::path::Path;

use crate::llm::Usage;
use crate::tools::AgentMode;

/// Ask 模式下工具执行的审批决定
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    AllowOnce,
    AllowSessionAuto,
    Deny,
}

/// 自动探测当前 stdout 是否启用终端 ANSI 配色（尊重 `NO_COLOR` 与非 TTY 重定向）
pub fn should_use_color() -> bool {
    io::stdout().is_terminal() && env::var_os("NO_COLOR").is_none()
}

/// 欢迎面板渲染数据
pub struct WelcomeInfo<'a> {
    pub version: &'a str,
    pub model: &'a str,
    pub context_window: u64,
    pub mode: AgentMode,
    pub work_dir: &'a Path,
    pub session_id: &'a str,
    pub config_path: Option<&'a Path>,
    pub guide_path: Option<&'a Path>,
    pub resumed_notice: Option<&'a str>,
    pub custom_command_count: usize,
    pub log_dir: Option<&'a Path>,
}

/// 打印极简、克制、高扫读效率的欢迎顶栏（Operate 模式：无冗余边框噪音，状态一眼可见）
pub fn print_welcome(info: &WelcomeInfo<'_>, use_color: bool) {
    let brand = style_if(use_color, "\x1b[1;36m", "hac");
    let ver = style_if(use_color, "\x1b[2m", &format!("v{}", info.version));
    let sep = style_if(use_color, "\x1b[2m", "·");
    let model = style_if(use_color, "\x1b[1m", info.model);
    let win = style_if(
        use_color,
        "\x1b[2m",
        &format!("({})", format_tokens(info.context_window)),
    );
    let mode_badge = format_mode_badge(info.mode, use_color);

    println!();
    println!(" {brand} {ver}  {sep}  {model} {win}  {sep}  {mode_badge}");

    let dir_short = shorten_home(info.work_dir);
    let meta_line = format!(
        "{dir_short}  ·  会话 {}  ·  /help 查看命令  ·  Ctrl+C 中断当前轮",
        info.session_id
    );
    println!(" {}", style_if(use_color, "\x1b[2m", &meta_line));

    let mut extras = Vec::new();
    if let Some(cfg) = info.config_path {
        extras.push(format!("配置 {}", shorten_home(cfg)));
    }
    if let Some(guide) = info.guide_path {
        extras.push(format!("规范 {}", shorten_home(guide)));
    }
    if info.custom_command_count > 0 {
        extras.push(format!("自定义命令 {} 个", info.custom_command_count));
    }
    if let Some(logs) = info.log_dir {
        extras.push(format!("日志 {}", shorten_home(logs)));
    }
    if !extras.is_empty() {
        println!(" {}", style_if(use_color, "\x1b[2m", &extras.join("  ·  ")));
    }

    if let Some(resumed) = info.resumed_notice {
        println!(" {}", style_if(use_color, "\x1b[32m", resumed));
    }

    let rule = "────────────────────────────────────────────────────────────────";
    println!(" {}\n", style_if(use_color, "\x1b[2m", rule));
}

/// 生成动态输入提示符（纯文本确保 rustyline 跨终端光标宽度 100% 精确，模式状态一眼可辨）
pub fn format_prompt(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::Auto => "hac › ",
        AgentMode::Plan => "hac [plan] › ",
        AgentMode::Ask => "hac [ask] › ",
    }
}

/// 渲染语义化模式徽标
pub fn format_mode_badge(mode: AgentMode, use_color: bool) -> String {
    match mode {
        AgentMode::Auto => style_if(use_color, "\x1b[36m", "auto"),
        AgentMode::Plan => style_if(use_color, "\x1b[1;33m", "plan · 只读"),
        AgentMode::Ask => style_if(use_color, "\x1b[33m", "ask · 审批"),
    }
}

/// 将用户主目录前缀折叠为 `~`，降低长路径视觉噪音
pub fn shorten_home(path: &Path) -> String {
    if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        let home_path = Path::new(&home);
        if let Ok(rel) = path.strip_prefix(home_path) {
            if rel.as_os_str().is_empty() {
                return "~".to_string();
            }
            return format!("~/{}", rel.display());
        }
    }
    path.display().to_string()
}

/// 解析用户在终端审批提示下输入的决策
pub fn parse_approval_input(input: &str) -> ApprovalDecision {
    match input.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => ApprovalDecision::AllowOnce,
        "a" | "auto" => ApprovalDecision::AllowSessionAuto,
        _ => ApprovalDecision::Deny,
    }
}

/// 在 Ask 模式下向终端展示待执行工具的清晰预览并等待用户确认
pub fn prompt_approval(tool_name: &str, preview: &str) -> ApprovalDecision {
    let use_color = should_use_color();
    let top_rule = format!("── 审批确认 · {tool_name} ──────────────────────────────────");
    let bot_rule = "──────────────────────────────────────────────────────────";

    println!();
    println!(" {}", style_if(use_color, "\x1b[33m", &top_rule));
    if tool_name == "edit_file" || tool_name == "write_file" {
        print_diff_colored_with(preview, use_color);
    } else {
        for line in preview.lines() {
            println!("   {}", style_if(use_color, "\x1b[36m", line));
        }
    }
    println!(" {}", style_if(use_color, "\x1b[2m", bot_rule));

    let prompt_text = " 允许执行？[y] 允许一次  [a] 切为 Auto  [n] 拒绝 (默认 n) › ";
    print!("{}", style_if(use_color, "\x1b[33m", prompt_text));
    let _ = io::stdout().flush();

    let mut input = String::new();
    match io::stdin().read_line(&mut input) {
        Ok(0) | Err(_) => ApprovalDecision::Deny,
        Ok(_) => parse_approval_input(&input),
    }
}

/// 为 Unified Diff 单行附加终端 ANSI 配色
pub fn colorize_diff_line(line: &str) -> String {
    if line.starts_with("--- ") || line.starts_with("+++ ") {
        format!("\x1b[1m{line}\x1b[0m")
    } else if line.starts_with("@@") {
        format!("\x1b[36m{line}\x1b[0m")
    } else if line.starts_with('+') {
        format!("\x1b[32m{line}\x1b[0m")
    } else if line.starts_with('-') {
        format!("\x1b[31m{line}\x1b[0m")
    } else {
        line.to_string()
    }
}

fn print_diff_colored_with(diff: &str, use_color: bool) {
    for line in diff.lines() {
        if use_color {
            println!("     {}", colorize_diff_line(line));
        } else {
            println!("     {line}");
        }
    }
}

/// 将 Token 数量格式化为紧凑可读字符串（如 `1.2k`、`1.50M`）
pub fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

/// 将文本压缩为单行并在 UTF-8 字符边界处安全截断
pub fn compact_inline(text: &str, max_bytes: usize) -> String {
    let single_line = text.replace('\n', "\\n");
    if single_line.len() <= max_bytes {
        return single_line;
    }
    let cut = single_line.floor_char_boundary(max_bytes);
    format!("{}...", &single_line[..cut])
}

/// 将工具 JSON 参数提炼为高扫读性的一行摘要（避免原始 JSON 噪音）
pub fn summarize_tool_args(name: &str, arguments_json: &str) -> String {
    let Ok(val) = serde_json::from_str::<Value>(arguments_json) else {
        return compact_inline(arguments_json, 100);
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
        "bash" | "bash_bg" => compact_inline(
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
            let prompt_preview = compact_inline(
                val.get("prompt").and_then(Value::as_str).unwrap_or(""),
                90,
            );
            format!("[{role}] {prompt_preview}")
        }
        _ => compact_inline(arguments_json, 100),
    }
}

/// 生成工具输出的精简终端预览摘要（完整输出仍原样返回给模型）
pub fn preview_output(output: &str) -> String {
    let lines: Vec<&str> = output.lines().collect();
    if lines.is_empty() {
        return "(空)".to_string();
    }

    let first = compact_inline(lines[0].trim(), 80);
    if lines.len() == 1 {
        first
    } else {
        format!("共 {} 行 · {first}", lines.len())
    }
}

fn style_if(use_color: bool, ansi: &str, text: &str) -> String {
    if use_color {
        format!("{ansi}{text}\x1b[0m")
    } else {
        text.to_string()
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

/// 【交互层】流式终端渲染器：
/// - 交互模式：克制单主色 + 自适应深浅终端 `dim` + 流式 Markdown 高亮 + 红绿 Unified Diff
/// - 无头 `-p` 模式：正文纯净输出到 `stdout`，轻量步骤状态输出到 `stderr`，天然适配管道重定向
pub struct StreamRenderer {
    use_color: bool,
    headless: bool,
    in_reasoning: bool,
    in_text: bool,
    in_code_block: bool,
    in_inline_code: bool,
    in_heading: bool,
    line_state: LineState,
    line_buf: String,
}

impl Default for StreamRenderer {
    fn default() -> Self {
        Self::new(should_use_color(), false)
    }
}

impl StreamRenderer {
    pub fn new(use_color: bool, headless: bool) -> Self {
        Self {
            use_color,
            headless,
            in_reasoning: false,
            in_text: false,
            in_code_block: false,
            in_inline_code: false,
            in_heading: false,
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
        if !self.line_buf.is_empty() {
            if self.use_color && self.in_code_block {
                let _ = write!(out, "\x1b[36m{}\x1b[0m", self.line_buf);
            } else {
                let _ = out.write_all(self.line_buf.as_bytes());
            }
            self.line_buf.clear();
        }
        if self.use_color && self.has_open_ansi() {
            let _ = out.write_all(b"\x1b[0m");
        }
        let _ = out.flush();
        self.in_code_block = false;
        self.in_inline_code = false;
        self.in_heading = false;
        self.line_state = LineState::LineStart;
    }

    pub fn on_thinking(&mut self, step: usize) {
        self.close_streams();
        if self.headless {
            if step > 1 {
                eprintln!("[step {step}]");
            }
            return;
        }
        if step == 1 {
            println!("\n{}", style_if(self.use_color, "\x1b[2m", "… 思考中"));
        } else {
            println!(
                "{}",
                style_if(self.use_color, "\x1b[2m", &format!("… 第 {step} 步"))
            );
        }
    }

    pub fn on_reasoning_delta(&mut self, chunk: &str) {
        if chunk.is_empty() || self.headless {
            return;
        }
        if self.in_text {
            {
                let mut stdout = io::stdout().lock();
                self.finish_markdown(&mut stdout);
            }
            println!();
            self.in_text = false;
        }
        if !self.in_reasoning {
            if self.use_color {
                print!("\x1b[2m[推理] ");
            } else {
                print!("[推理] ");
            }
            self.in_reasoning = true;
        }
        print!("{chunk}");
        let _ = io::stdout().flush();
    }

    pub fn on_text_delta(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if self.in_reasoning {
            if self.use_color {
                println!("\x1b[0m");
            } else {
                println!();
            }
            self.in_reasoning = false;
        }
        if !self.in_text {
            if !self.headless {
                println!();
            }
            self.in_text = true;
        }
        let mut stdout = io::stdout().lock();
        self.render_markdown_chunk(chunk, &mut stdout);
    }

    pub fn on_tool_call(&mut self, name: &str, arguments: &str) {
        self.close_streams();
        let summary = summarize_tool_args(name, arguments);
        if self.headless {
            eprintln!("▸ {name}  {summary}");
            return;
        }
        let arrow = style_if(self.use_color, "\x1b[36m", "▸");
        let tool = style_if(self.use_color, "\x1b[1m", name);
        let arg = style_if(self.use_color, "\x1b[2m", &summary);
        println!("  {arrow} {tool}  {arg}");
    }

    pub fn on_tool_result(&mut self, name: &str, output: &str) {
        self.close_streams();
        if self.headless {
            if output.starts_with("Error:") {
                eprintln!("  └ {output}");
            }
            return;
        }

        let connector = style_if(self.use_color, "\x1b[2m", "└");
        if output.starts_with("Error:") {
            println!("  {connector} {}", style_if(self.use_color, "\x1b[31m", output));
            return;
        }

        match name {
            "edit_file" => {
                let mut lines = output.lines();
                if let Some(first) = lines.next() {
                    println!("  {connector} {}", style_if(self.use_color, "\x1b[32m", first));
                }
                let rest: Vec<&str> = lines.collect();
                if !rest.is_empty() {
                    print_diff_colored_with(&rest.join("\n"), self.use_color);
                }
            }
            "bash" => {
                let lines: Vec<&str> = output.lines().collect();
                if let Some(first) = lines.first() {
                    let badge = if *first == "exit_code: 0" {
                        style_if(self.use_color, "\x1b[32m", "✓ exit 0")
                    } else {
                        style_if(self.use_color, "\x1b[31m", &format!("✗ {first}"))
                    };
                    println!("  {connector} {badge}");
                }
                let body = &lines[1.min(lines.len())..];
                for line in body.iter().take(8) {
                    println!("     {}", style_if(self.use_color, "\x1b[2m", line));
                }
                if body.len() > 8 {
                    let fold = format!("… 其余 {} 行已折叠", body.len() - 8);
                    println!("     {}", style_if(self.use_color, "\x1b[2m", &fold));
                }
            }
            "grep" | "find_files" => {
                let lines: Vec<&str> = output.lines().collect();
                let header = format!("命中 {} 行", lines.len());
                println!("  {connector} {}", style_if(self.use_color, "\x1b[2m", &header));
                for line in lines.iter().take(8) {
                    println!("     {}", style_if(self.use_color, "\x1b[2m", line));
                }
                if lines.len() > 8 {
                    let fold = format!("… 其余 {} 行已折叠", lines.len() - 8);
                    println!("     {}", style_if(self.use_color, "\x1b[2m", &fold));
                }
            }
            "bg_status" => {
                let lines: Vec<&str> = output.lines().collect();
                if let Some((first, rest)) = lines.split_first() {
                    println!("  {connector} {}", style_if(self.use_color, "\x1b[2m", first));
                    for line in rest.iter().take(9) {
                        println!("     {}", style_if(self.use_color, "\x1b[2m", line));
                    }
                    if rest.len() > 9 {
                        let fold = format!("… 其余 {} 行已折叠", rest.len() - 9);
                        println!("     {}", style_if(self.use_color, "\x1b[2m", &fold));
                    }
                } else {
                    println!("  {connector} {}", style_if(self.use_color, "\x1b[2m", "(空)"));
                }
            }
            "spawn_subagent" => {
                let summary = if output.lines().count() > 1 {
                    let first = output
                        .lines()
                        .map(str::trim)
                        .find(|l| !l.is_empty())
                        .map(|l| compact_inline(l, 80))
                        .unwrap_or_else(|| "(空)".to_string());
                    let char_count = output.chars().count();
                    format!("{first} · 共 {char_count} 字符")
                } else {
                    preview_output(output)
                };
                println!(
                    "  {connector} {}",
                    style_if(self.use_color, "\x1b[2m", &summary)
                );
            }
            _ => {
                println!(
                    "  {connector} {}",
                    style_if(self.use_color, "\x1b[2m", &preview_output(output))
                );
            }
        }
    }

    /// 渲染子代理启动事件
    pub fn on_subagent_start(&mut self, id: usize, role: &str, prompt: &str) {
        self.close_streams();
        let prompt_preview = compact_inline(prompt, 90);
        if self.headless {
            eprintln!("  ▸ [subagent #{id} · {role}] {prompt_preview}");
            return;
        }
        let arrow = style_if(self.use_color, "\x1b[36m", "▸");
        let badge = style_if(
            self.use_color,
            "\x1b[1m",
            &format!("[子代理 #{id} · {role}]"),
        );
        let desc = style_if(self.use_color, "\x1b[2m", &prompt_preview);
        println!("  {arrow} {badge}  {desc}");
    }

    /// 渲染子代理单步工具调用进度
    pub fn on_subagent_step(&mut self, id: usize, tool_name: &str, arguments: &str) {
        self.close_streams();
        let summary = summarize_tool_args(tool_name, arguments);
        if self.headless {
            eprintln!("    · [#{id}] {tool_name} {summary}");
            return;
        }
        let line = format!("    · [#{id}] {tool_name}  {summary}");
        println!("{}", style_if(self.use_color, "\x1b[2m", &line));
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
        let secs = format!("{:.1}s", elapsed_ms as f64 / 1000.0);
        if self.headless {
            let status = if ok { "ok" } else { "failed" };
            eprintln!("  └ [subagent #{id} · {role}] {status} ({steps} steps · {secs})");
            return;
        }
        let connector = style_if(self.use_color, "\x1b[2m", "└");
        let (mark, state_label) = if ok {
            (style_if(self.use_color, "\x1b[32m", "✓"), "完成")
        } else {
            (style_if(self.use_color, "\x1b[31m", "✗"), "失败")
        };
        let meta = style_if(
            self.use_color,
            "\x1b[2m",
            &format!("[子代理 #{id} · {role}] {state_label}（{steps} 步 · {secs}）"),
        );
        println!("  {connector} {mark} {meta}");
    }

    pub fn on_usage(&mut self, usage: &Usage, context_window: u64) {
        self.close_streams();
        if self.headless {
            return;
        }
        let pct = usage
            .prompt_tokens
            .saturating_mul(100)
            .checked_div(context_window)
            .unwrap_or(0);

        let text = if usage.cached_tokens > 0 {
            format!(
                "  tokens {}/{} ({pct}%) · cached {} · out {}",
                format_tokens(usage.prompt_tokens),
                format_tokens(context_window),
                format_tokens(usage.cached_tokens),
                format_tokens(usage.completion_tokens),
            )
        } else {
            format!(
                "  tokens {}/{} ({pct}%) · out {}",
                format_tokens(usage.prompt_tokens),
                format_tokens(context_window),
                format_tokens(usage.completion_tokens),
            )
        };

        let ansi = if pct >= 80 {
            "\x1b[31m"
        } else if pct >= 60 {
            "\x1b[33m"
        } else {
            "\x1b[2m"
        };
        println!("{}", style_if(self.use_color, ansi, &text));
    }

    pub fn on_auto_pruned(&mut self, pruned_count: usize, saved_chars: usize) {
        self.close_streams();
        let msg = format!(
            "  [自动瘦身] 已折叠 {pruned_count} 条早期大工具输出（节省约 {saved_chars} 字符）"
        );
        if self.headless {
            eprintln!("{msg}");
        } else {
            println!("{}", style_if(self.use_color, "\x1b[2m", &msg));
        }
    }

    pub fn on_auto_compacted(
        &mut self,
        before_tokens: u64,
        after_tokens: u64,
        summarized_count: usize,
        kept_count: usize,
    ) {
        self.close_streams();
        let msg = format!(
            "  [自动压缩] 已摘要 {summarized_count} 条旧消息、保留 {kept_count} 条近期消息（{} -> {}）",
            format_tokens(before_tokens),
            format_tokens(after_tokens),
        );
        if self.headless {
            eprintln!("{msg}");
        } else {
            println!("{}", style_if(self.use_color, "\x1b[33m", &msg));
        }
    }

    pub fn on_paste_archived(&mut self, path: &Path, line_count: usize, char_count: usize) {
        self.close_streams();
        let msg = format!(
            "  [大粘贴已归档] {line_count} 行 / {char_count} 字符 -> {}",
            shorten_home(path)
        );
        if self.headless {
            eprintln!("{msg}");
        } else {
            println!("{}", style_if(self.use_color, "\x1b[2m", &msg));
        }
    }

    pub fn on_mode_changed(&mut self, mode: AgentMode) {
        self.close_streams();
        if !self.headless {
            println!(
                "  {}",
                style_if(
                    self.use_color,
                    "\x1b[36m",
                    &format!("[模式切换] 当前已切换为 {}", mode.as_str())
                )
            );
        }
    }

    pub fn on_assistant_done(&mut self) {
        self.close_streams();
        if !self.headless {
            println!();
        }
    }

    pub fn finish_if_open(&mut self) {
        self.close_streams();
    }

    fn close_streams(&mut self) {
        if self.in_reasoning {
            if self.use_color {
                println!("\x1b[0m");
            } else {
                println!();
            }
            self.in_reasoning = false;
        }
        if self.in_text {
            {
                let mut stdout = io::stdout().lock();
                self.finish_markdown(&mut stdout);
            }
            println!();
            self.in_text = false;
        }
    }

    fn has_open_ansi(&self) -> bool {
        self.in_heading
            || self.in_inline_code
            || matches!(
                self.line_state,
                LineState::OpenFenceLine | LineState::CodeLine
            )
    }

    fn push_markdown_char(&mut self, ch: char, out: &mut impl Write) {
        match self.line_state {
            LineState::LineStart => self.push_line_start_char(ch, out),
            LineState::Body => self.push_body_char(ch, out),
            LineState::HeadingLine => {
                if ch == '\n' {
                    let _ = out.write_all(b"\x1b[0m\n");
                    self.in_heading = false;
                    self.line_state = LineState::LineStart;
                } else {
                    let _ = write!(out, "{ch}");
                }
            }
            LineState::OpenFenceLine | LineState::CodeLine => {
                if ch == '\n' {
                    let _ = out.write_all(b"\x1b[0m\n");
                    self.line_state = LineState::LineStart;
                } else {
                    let _ = write!(out, "{ch}");
                }
            }
            LineState::ClosingFenceRest => {
                if ch == '\n' {
                    let _ = out.write_all(b"\n");
                    self.line_state = LineState::LineStart;
                } else {
                    let _ = write!(out, "{ch}");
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
                    let _ = out.write_all(b"\x1b[2m```\x1b[0m");
                }
            } else if ch == '\n' {
                if !self.line_buf.is_empty() {
                    let _ = writeln!(out, "\x1b[36m{}\x1b[0m", self.line_buf);
                    self.line_buf.clear();
                } else {
                    let _ = out.write_all(b"\n");
                }
            } else {
                let _ = write!(out, "\x1b[36m{}{ch}", self.line_buf);
                self.line_buf.clear();
                self.line_state = LineState::CodeLine;
            }
            return;
        }

        if self.line_buf.is_empty() {
            match ch {
                '#' | '`' => self.line_buf.push(ch),
                '\n' => {
                    let _ = out.write_all(b"\n");
                }
                _ => {
                    let _ = write!(out, "{ch}");
                    self.line_state = LineState::Body;
                }
            }
        } else if self.line_buf.starts_with('#') {
            if ch == '#' && self.line_buf.len() < 6 {
                self.line_buf.push('#');
            } else if ch == ' ' {
                let _ = write!(out, "\x1b[1;36m{} ", self.line_buf);
                self.line_buf.clear();
                self.in_heading = true;
                self.line_state = LineState::HeadingLine;
            } else if ch == '\n' {
                let _ = writeln!(out, "{}", self.line_buf);
                self.line_buf.clear();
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
                let _ = out.write_all(b"\x1b[2m```");
            }
        } else if ch == '\n' {
            let _ = writeln!(out, "{}", self.line_buf);
            self.line_buf.clear();
        } else if self.line_buf.len() == 1 {
            self.line_buf.clear();
            self.in_inline_code = true;
            self.line_state = LineState::Body;
            let _ = write!(out, "\x1b[33m`{ch}");
        } else {
            let _ = write!(out, "{}{ch}", self.line_buf);
            self.line_buf.clear();
            self.line_state = LineState::Body;
        }
    }

    fn push_body_char(&mut self, ch: char, out: &mut impl Write) {
        match ch {
            '\n' => {
                if self.in_inline_code {
                    let _ = out.write_all(b"\x1b[0m\n");
                    self.in_inline_code = false;
                } else {
                    let _ = out.write_all(b"\n");
                }
                self.line_state = LineState::LineStart;
            }
            '`' => {
                if self.in_inline_code {
                    let _ = out.write_all(b"`\x1b[0m");
                    self.in_inline_code = false;
                } else {
                    let _ = out.write_all(b"\x1b[33m`");
                    self.in_inline_code = true;
                }
            }
            _ => {
                let _ = write!(out, "{ch}");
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
            "\x1b[36m@@ -1,3 +1,4 @@\x1b[0m"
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
        assert_eq!(parse_approval_input("y"), ApprovalDecision::AllowOnce);
        assert_eq!(parse_approval_input("YES"), ApprovalDecision::AllowOnce);
        assert_eq!(
            parse_approval_input("a"),
            ApprovalDecision::AllowSessionAuto
        );
        assert_eq!(
            parse_approval_input("auto"),
            ApprovalDecision::AllowSessionAuto
        );
        assert_eq!(parse_approval_input("n"), ApprovalDecision::Deny);
        assert_eq!(parse_approval_input(""), ApprovalDecision::Deny);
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

        let mut colored = StreamRenderer::new(true, false);
        let mut out = Vec::new();
        for chunk in chunks {
            colored.render_markdown_chunk(chunk, &mut out);
        }
        colored.finish_markdown(&mut out);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            concat!(
                "\x1b[1;36m# Title\x1b[0m\n",
                "Run \x1b[33m`cargo test`\x1b[0m.\n",
                "\x1b[2m```rust\x1b[0m\n",
                "\x1b[36mfn main() {}\x1b[0m\n",
                "\x1b[2m```\x1b[0m",
            )
        );

        let mut plain = StreamRenderer::new(false, true);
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

    #[test]
    fn formatting_helpers_and_prompts_work() {
        assert_eq!(format_tokens(42), "42");
        assert_eq!(format_tokens(1_500), "1.5k");
        assert_eq!(format_tokens(1_250_000), "1.25M");
        assert_eq!(format_prompt(AgentMode::Auto), "hac › ");
        assert_eq!(format_prompt(AgentMode::Plan), "hac [plan] › ");
        assert_eq!(format_prompt(AgentMode::Ask), "hac [ask] › ");
    }
}
