//! 交互层：无头单次执行模式与结构化输出（`text` / `json` / `stream-json`）。

use anyhow::{Result, bail};
use clap::ValueEnum;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use crate::agent::{AgentEvent, ToolApprovalRequest};
use crate::llm::SessionUsageStats;
use crate::permission::ApprovalDecision;
use crate::style::strip_control;
use crate::ui::{Notice, format_notice, preview_output, summarize_tool_args};

/// 无头模式输出格式（对应 `--output-format`）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum OutputFormat {
    /// 纯文本流式输出到 stdout，步骤进度输出到 stderr
    #[default]
    Text,
    /// 整轮结束后向 stdout 输出单个规范 JSON 对象
    Json,
    /// 实时按行输出标准 NDJSON 事件流到 stdout（每行即刻 flush）
    StreamJson,
}

/// 无头模式运行参数
#[derive(Debug, Clone, Default)]
pub struct HeadlessOptions {
    pub format: OutputFormat,
    pub max_turns: Option<usize>,
    pub allowed_tools: Option<HashSet<String>>,
    pub yes: bool,
}

/// 生成非交互模式（`-p`）下工具命中 `ask` 规则被拒绝时的清晰提示
pub fn format_headless_ask_denied(tool_name: &str, grant_key: &str, grant_pattern: &str) -> String {
    let tool = sanitize_machine_text(tool_name);
    let key = sanitize_machine_text(grant_key);
    let pattern = sanitize_machine_text(grant_pattern);
    format!(
        "非交互模式（-p）下工具 {tool}（{key}: {pattern}）命中 ask 规则已拒绝；\
         如需自动放行 ask 规则请传入 --yes（或 --auto-approve），或在 config.toml 的 [permission] 中配置放行规则"
    )
}

/// 无头 `-p` 模式的工具审批回调：
/// - `yes == true` 时放行命中 `ask` 规则的调用（`deny` 规则此前已被权限引擎硬拦截，不受影响）；
/// - `yes == false` 时拒绝并在 stderr 打印明确提示。
pub fn handle_headless_approval(
    yes: bool,
    use_color: bool,
    req: &ToolApprovalRequest<'_>,
) -> ApprovalDecision {
    if yes {
        return ApprovalDecision::AllowOnce;
    }
    let msg = format_headless_ask_denied(req.name, req.grant_key, req.grant_pattern);
    eprintln!("{}", format_notice(use_color, Notice::Warn, &msg));
    ApprovalDecision::Deny
}

/// 解析 `--allowed-tools`（支持逗号分隔与重复传入）
pub fn parse_allowed_tools(values: &[String]) -> Result<Option<HashSet<String>>> {
    if values.is_empty() {
        return Ok(None);
    }
    let mut allowed = HashSet::new();
    for raw in values {
        for part in raw.split(',') {
            let name = part.trim();
            if !name.is_empty() {
                allowed.insert(name.to_string());
            }
        }
    }
    if allowed.is_empty() {
        bail!("`--allowed-tools` 至少需要包含一个有效工具名称");
    }
    Ok(Some(allowed))
}

/// 剥离 ANSI 转义序列与危险控制字符，保证机器可读输出零 ANSI 污染
fn sanitize_machine_text(text: &str) -> String {
    strip_control(text)
}

/// 统一工具结果成功判定：除 `Error:` 前缀外，`bash` 需首行为 `exit_code: 0`（非零与信号终止均判失败）
pub(crate) fn is_tool_output_ok(name: &str, clean_output: &str) -> bool {
    if clean_output.starts_with("Error:") {
        return false;
    }
    if name == "bash" {
        let first = clean_output.lines().next().unwrap_or("").trim();
        return first
            .strip_prefix("exit_code:")
            .is_some_and(|code| code.trim() == "0");
    }
    true
}

fn cache_hit_pct(usage: &SessionUsageStats) -> Option<u64> {
    usage.cache_hit_rate().map(|r| (r * 100.0).round() as u64)
}

fn cache_read_write_ratio(usage: &SessionUsageStats) -> Option<f64> {
    usage
        .cache_read_write_ratio()
        .map(|r| (r * 100.0).round() / 100.0)
}

fn status_label(ok: bool, cancelled: bool) -> &'static str {
    if ok {
        "ok"
    } else if cancelled {
        "cancelled"
    } else {
        "error"
    }
}

fn sorted_allowed_tools(allowed_tools: Option<&HashSet<String>>) -> Option<Vec<String>> {
    allowed_tools.map(|set| {
        let mut items: Vec<String> = set.iter().cloned().collect();
        items.sort();
        items
    })
}

/// NDJSON 流式事件发射器：将 `AgentEvent` 实时输出为一行一个标准 JSON 对象并立即 flush。
pub struct StreamJsonEmitter<W: Write = io::Stdout> {
    writer: W,
    started: Instant,
    usage: SessionUsageStats,
    write_error: Option<io::Error>,
}

impl StreamJsonEmitter<io::Stdout> {
    pub fn new() -> Self {
        Self::with_writer(io::stdout())
    }
}

impl Default for StreamJsonEmitter<io::Stdout> {
    fn default() -> Self {
        Self::new()
    }
}

impl<W: Write> StreamJsonEmitter<W> {
    pub fn with_writer(writer: W) -> Self {
        Self {
            writer,
            started: Instant::now(),
            usage: SessionUsageStats::default(),
            write_error: None,
        }
    }

    #[cfg(test)]
    pub fn into_writer(self) -> W {
        self.writer
    }

    /// 检查流式写入过程中是否出现 I/O 错误（如管道提前关闭）
    pub fn check_io(&mut self) -> io::Result<()> {
        match self.write_error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn emit_value(&mut self, value: Value) {
        if self.write_error.is_some() {
            return;
        }
        let Ok(line) = serde_json::to_string(&value) else {
            return;
        };
        if let Err(err) = self
            .writer
            .write_all(line.as_bytes())
            .and_then(|()| self.writer.write_all(b"\n"))
            .and_then(|()| self.writer.flush())
        {
            self.write_error = Some(err);
        }
    }

    /// 输出会话初始化事件 `type: "init"`
    pub fn emit_init(
        &mut self,
        session_id: &str,
        model: &str,
        mode: &str,
        work_dir: &Path,
        options: &HeadlessOptions,
    ) {
        self.emit_value(json!({
            "type": "init",
            "session_id": session_id,
            "model": model,
            "mode": mode,
            "work_dir": work_dir.display().to_string(),
            "max_turns": options.max_turns,
            "allowed_tools": sorted_allowed_tools(options.allowed_tools.as_ref()),
            "yes": options.yes,
        }));
    }

    /// 消费单条 `AgentEvent` 并立即发射对应的 NDJSON 行
    pub fn on_event(&mut self, event: AgentEvent<'_>) {
        match event {
            AgentEvent::Thinking { step } => {
                self.emit_value(json!({
                    "type": "thinking",
                    "step": step,
                }));
            }
            AgentEvent::ReasoningDelta(chunk) => {
                let text = sanitize_machine_text(chunk);
                if !text.is_empty() {
                    self.emit_value(json!({
                        "type": "reasoning_delta",
                        "text": text,
                    }));
                }
            }
            AgentEvent::TextDelta(chunk) => {
                let text = sanitize_machine_text(chunk);
                if !text.is_empty() {
                    self.emit_value(json!({
                        "type": "text_delta",
                        "text": text,
                    }));
                }
            }
            AgentEvent::ToolCall { name, arguments } => {
                let clean_args = sanitize_machine_text(arguments);
                self.emit_value(json!({
                    "type": "tool_call",
                    "name": name,
                    "arguments": clean_args,
                    "summary": sanitize_machine_text(&summarize_tool_args(name, arguments)),
                }));
            }
            AgentEvent::ToolResult { name, output } => {
                let clean = sanitize_machine_text(output);
                let ok = is_tool_output_ok(name, &clean);
                self.emit_value(json!({
                    "type": "tool_result",
                    "name": name,
                    "ok": ok,
                    "output": clean,
                }));
            }
            AgentEvent::SubagentStart { id, role, prompt } => {
                self.emit_value(json!({
                    "type": "subagent_start",
                    "id": id,
                    "role": role,
                    "prompt": sanitize_machine_text(prompt),
                }));
            }
            AgentEvent::SubagentStep {
                id,
                tool_name,
                arguments,
            } => {
                self.emit_value(json!({
                    "type": "subagent_step",
                    "id": id,
                    "tool_name": tool_name,
                    "arguments": sanitize_machine_text(arguments),
                }));
            }
            AgentEvent::SubagentDone {
                id,
                role,
                steps,
                elapsed_ms,
                ok,
            } => {
                self.emit_value(json!({
                    "type": "subagent_done",
                    "id": id,
                    "role": role,
                    "steps": steps,
                    "elapsed_ms": elapsed_ms,
                    "ok": ok,
                }));
            }
            AgentEvent::LlmRetry(notice) => {
                self.emit_value(json!({
                    "type": "retry",
                    "attempt": notice.attempt,
                    "max_attempts": notice.max_attempts,
                    "delay_ms": notice.delay_ms,
                    "reason": sanitize_machine_text(notice.reason),
                }));
            }
            AgentEvent::CheckpointCreated { id, label } => {
                self.emit_value(json!({
                    "type": "checkpoint",
                    "id": id,
                    "label": sanitize_machine_text(label),
                }));
            }
            AgentEvent::HookBlocked { event, reason } => {
                self.emit_value(json!({
                    "type": "hook",
                    "event": event.as_str(),
                    "blocked": true,
                    "reason": sanitize_machine_text(reason),
                }));
            }
            AgentEvent::HookFeedback { event, preview } => {
                self.emit_value(json!({
                    "type": "hook",
                    "event": event.as_str(),
                    "blocked": false,
                    "preview": sanitize_machine_text(preview),
                }));
            }
            AgentEvent::TurnUsage {
                usage,
                context_window,
            } => {
                self.usage.record(usage);
                self.emit_value(json!({
                    "type": "usage",
                    "usage": usage,
                    "context_window": context_window,
                    "session_usage": &self.usage,
                    "cache_hit_pct": cache_hit_pct(&self.usage),
                    "cache_read_write_ratio": cache_read_write_ratio(&self.usage),
                }));
            }
            AgentEvent::ImagesAttached { paths } => {
                let clean: Vec<String> = paths
                    .iter()
                    .map(|path| sanitize_machine_text(path))
                    .collect();
                self.emit_value(json!({
                    "type": "images_attached",
                    "paths": clean,
                }));
            }
            AgentEvent::ImageSkipped { path, reason } => {
                self.emit_value(json!({
                    "type": "image_skipped",
                    "path": sanitize_machine_text(path),
                    "reason": sanitize_machine_text(reason),
                }));
            }
            AgentEvent::AutoPruned { .. }
            | AgentEvent::AutoCompacted { .. }
            | AgentEvent::ParallelProgress { .. }
            | AgentEvent::PasteArchived { .. }
            | AgentEvent::PermissionGranted { .. }
            | AgentEvent::MemoryRecalled { .. }
            | AgentEvent::AnswerCut(_)
            | AgentEvent::AwaitingApproval
            | AgentEvent::FollowUp { .. }
            | AgentEvent::AssistantDone => {}
        }
    }

    /// 输出错误事件 `type: "error"`
    pub fn emit_error(&mut self, message: &str, cancelled: bool) {
        self.emit_value(json!({
            "type": "error",
            "cancelled": cancelled,
            "message": sanitize_machine_text(message),
        }));
    }

    /// 输出终止汇总事件 `type: "result"`
    pub fn emit_result(
        &mut self,
        ok: bool,
        cancelled: bool,
        session_id: &str,
        usage: &SessionUsageStats,
        error: Option<&str>,
    ) {
        self.emit_value(json!({
            "type": "result",
            "ok": ok,
            "status": status_label(ok, cancelled),
            "session_id": session_id,
            "duration_ms": self.started.elapsed().as_millis() as u64,
            "usage": usage,
            "cache_hit_pct": cache_hit_pct(usage),
            "cache_read_write_ratio": cache_read_write_ratio(usage),
            "error": error.map(sanitize_machine_text),
        }));
    }
}

/// 单次 JSON 摘要中的工具调用条目
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ToolCallSummary {
    pub name: String,
    pub summary: String,
    pub ok: bool,
    pub output_preview: String,
}

/// 单次 JSON 摘要中的子代理条目
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SubagentSummary {
    pub id: usize,
    pub role: String,
    pub steps: usize,
    pub elapsed_ms: u64,
    pub ok: bool,
}

/// 单次 JSON 摘要中的 Checkpoint 条目
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CheckpointEntry {
    pub id: String,
    pub label: String,
}

/// 单次 JSON 摘要中的 Hook 条目
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct HookEntry {
    pub event: String,
    pub blocked: bool,
    pub detail: String,
}

/// `--output-format json` 累加器：收集整轮文本、工具摘要、累计用量与结束状态，退出前输出单个规范 JSON 对象。
pub struct JsonAccumulator {
    session_id: String,
    model: String,
    mode: String,
    started: Instant,
    steps: usize,
    text: String,
    need_text_separator: bool,
    pending_calls: VecDeque<(String, String)>,
    tools: Vec<ToolCallSummary>,
    subagents: Vec<SubagentSummary>,
    checkpoints: Vec<CheckpointEntry>,
    hooks: Vec<HookEntry>,
    retries: u32,
    usage: SessionUsageStats,
    ok: bool,
    cancelled: bool,
    error: Option<String>,
}

impl JsonAccumulator {
    pub fn new(
        session_id: impl Into<String>,
        model: impl Into<String>,
        mode: impl Into<String>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            model: model.into(),
            mode: mode.into(),
            started: Instant::now(),
            steps: 0,
            text: String::new(),
            need_text_separator: false,
            pending_calls: VecDeque::new(),
            tools: Vec::new(),
            subagents: Vec::new(),
            checkpoints: Vec::new(),
            hooks: Vec::new(),
            retries: 0,
            usage: SessionUsageStats::default(),
            ok: false,
            cancelled: false,
            error: None,
        }
    }

    pub fn on_event(&mut self, event: AgentEvent<'_>) {
        match event {
            AgentEvent::Thinking { step } => {
                self.steps = step;
            }
            AgentEvent::TextDelta(chunk) => {
                let clean = sanitize_machine_text(chunk);
                if clean.is_empty() {
                    return;
                }
                if self.need_text_separator {
                    if !self.text.is_empty() && !self.text.ends_with('\n') {
                        self.text.push_str("\n\n");
                    }
                    self.need_text_separator = false;
                }
                self.text.push_str(&clean);
            }
            AgentEvent::ToolCall { name, arguments } => {
                if !self.text.is_empty() {
                    self.need_text_separator = true;
                }
                let summary = sanitize_machine_text(&summarize_tool_args(name, arguments));
                self.pending_calls.push_back((name.to_string(), summary));
            }
            AgentEvent::ToolResult { name, output } => {
                let clean = sanitize_machine_text(output);
                let ok = is_tool_output_ok(name, &clean);
                let summary = self.pop_pending_summary(name);
                let output_preview = sanitize_machine_text(&preview_output(&clean));
                self.tools.push(ToolCallSummary {
                    name: name.to_string(),
                    summary,
                    ok,
                    output_preview,
                });
            }
            AgentEvent::SubagentDone {
                id,
                role,
                steps,
                elapsed_ms,
                ok,
            } => {
                self.subagents.push(SubagentSummary {
                    id,
                    role: role.to_string(),
                    steps,
                    elapsed_ms,
                    ok,
                });
            }
            AgentEvent::LlmRetry(_) => {
                self.retries = self.retries.saturating_add(1);
            }
            AgentEvent::CheckpointCreated { id, label } => {
                self.checkpoints.push(CheckpointEntry {
                    id: id.to_string(),
                    label: sanitize_machine_text(label),
                });
            }
            AgentEvent::HookBlocked { event, reason } => {
                self.hooks.push(HookEntry {
                    event: event.as_str().to_string(),
                    blocked: true,
                    detail: sanitize_machine_text(reason),
                });
            }
            AgentEvent::HookFeedback { event, preview } => {
                self.hooks.push(HookEntry {
                    event: event.as_str().to_string(),
                    blocked: false,
                    detail: sanitize_machine_text(preview),
                });
            }
            AgentEvent::TurnUsage { usage, .. } => {
                self.usage.record(usage);
            }
            AgentEvent::ReasoningDelta(_)
            | AgentEvent::SubagentStart { .. }
            | AgentEvent::SubagentStep { .. }
            | AgentEvent::ImagesAttached { .. }
            | AgentEvent::ImageSkipped { .. }
            | AgentEvent::AutoPruned { .. }
            | AgentEvent::AutoCompacted { .. }
            | AgentEvent::ParallelProgress { .. }
            | AgentEvent::PasteArchived { .. }
            | AgentEvent::PermissionGranted { .. }
            | AgentEvent::MemoryRecalled { .. }
            | AgentEvent::AnswerCut(_)
            | AgentEvent::AwaitingApproval
            | AgentEvent::FollowUp { .. }
            | AgentEvent::AssistantDone => {}
        }
    }

    fn pop_pending_summary(&mut self, name: &str) -> String {
        if let Some(pos) = self.pending_calls.iter().position(|(n, _)| n == name)
            && let Some((_, summary)) = self.pending_calls.remove(pos)
        {
            return summary;
        }
        String::new()
    }

    /// 写入整轮结束状态及会话权威累计用量；若仍有已发起但未收到结果的工具调用（如取消中断），显式保留记录
    pub fn finish(
        &mut self,
        ok: bool,
        cancelled: bool,
        usage: &SessionUsageStats,
        error: Option<&str>,
    ) {
        let pending_note = if cancelled {
            "(已取消，未完成)"
        } else {
            "(未完成)"
        };
        while let Some((name, summary)) = self.pending_calls.pop_front() {
            self.tools.push(ToolCallSummary {
                name,
                summary,
                ok: false,
                output_preview: pending_note.to_string(),
            });
        }
        self.ok = ok;
        self.cancelled = cancelled;
        self.usage = usage.clone();
        self.error = error.map(sanitize_machine_text);
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "type": "result",
            "ok": self.ok,
            "status": status_label(self.ok, self.cancelled),
            "session_id": self.session_id,
            "model": self.model,
            "mode": self.mode,
            "text": self.text,
            "steps": self.steps,
            "duration_ms": self.started.elapsed().as_millis() as u64,
            "tools": self.tools,
            "subagents": self.subagents,
            "checkpoints": self.checkpoints,
            "hooks": self.hooks,
            "retries": self.retries,
            "usage": self.usage,
            "cache_hit_pct": cache_hit_pct(&self.usage),
            "cache_read_write_ratio": cache_read_write_ratio(&self.usage),
            "error": self.error,
        })
    }

    /// 将规范 JSON 对象写入目标输出流并立即 flush
    pub fn write_to(&self, writer: &mut impl Write) -> io::Result<()> {
        let encoded = serde_json::to_string_pretty(&self.to_json_value())
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        writer.write_all(encoded.as_bytes())?;
        writer.write_all(b"\n")?;
        writer.flush()
    }

    pub fn emit_stdout(&self) -> io::Result<()> {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        self.write_to(&mut lock)
    }
}

/// 在进入 Agent 主循环前即失败时，按机器格式向 stdout 输出完整错误终态
pub fn emit_fatal_error(format: OutputFormat, session_id: &str, message: &str) {
    match format {
        OutputFormat::Text => {}
        OutputFormat::Json => {
            let mut acc = JsonAccumulator::new(session_id, "", "");
            acc.finish(false, false, &SessionUsageStats::default(), Some(message));
            let _ = acc.emit_stdout();
        }
        OutputFormat::StreamJson => {
            let mut emitter = StreamJsonEmitter::new();
            emitter.emit_error(message, false);
            emitter.emit_result(
                false,
                false,
                session_id,
                &SessionUsageStats::default(),
                Some(message),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::HookEvent;
    use crate::llm::{RetryNotice, Usage};
    use std::path::PathBuf;

    #[test]
    fn parses_allowed_tools_from_commas_and_repeated_flags() {
        assert_eq!(parse_allowed_tools(&[]).unwrap(), None);
        let parsed = parse_allowed_tools(&[
            "read_file, grep".to_string(),
            "bash".to_string(),
            "read_file,".to_string(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(parsed.len(), 3);
        assert!(parsed.contains("read_file"));
        assert!(parsed.contains("grep"));
        assert!(parsed.contains("bash"));

        assert!(parse_allowed_tools(&[" , ".to_string()]).is_err());
    }

    #[test]
    fn stream_json_emitter_outputs_valid_ndjson_for_all_event_types_without_ansi() {
        let mut emitter = StreamJsonEmitter::with_writer(Vec::<u8>::new());
        let opts = HeadlessOptions {
            format: OutputFormat::StreamJson,
            max_turns: Some(5),
            allowed_tools: Some(["read_file".to_string(), "bash".to_string()].into()),
            yes: false,
        };
        emitter.emit_init("sess-1", "deepseek-chat", "build", Path::new("/tmp/repo"), &opts);
        emitter.on_event(AgentEvent::Thinking { step: 1 });
        emitter.on_event(AgentEvent::ReasoningDelta("\x1b[2m思考中\x1b[0m"));
        emitter.on_event(AgentEvent::TextDelta("\x1b[32m你好\x1b[0m"));
        emitter.on_event(AgentEvent::ToolCall {
            name: "read_file",
            arguments: r#"{"path":"src/main.rs"}"#,
        });
        emitter.on_event(AgentEvent::ToolResult {
            name: "read_file",
            output: "\x1b[31mfn main() {}\x1b[0m",
        });
        emitter.on_event(AgentEvent::SubagentStart {
            id: 1,
            role: "research",
            prompt: "查找配置",
        });
        emitter.on_event(AgentEvent::SubagentStep {
            id: 1,
            tool_name: "grep",
            arguments: r#"{"pattern":"Sandbox"}"#,
        });
        emitter.on_event(AgentEvent::SubagentDone {
            id: 1,
            role: "research",
            steps: 2,
            elapsed_ms: 120,
            ok: true,
        });
        emitter.on_event(AgentEvent::LlmRetry(RetryNotice {
            attempt: 1,
            max_attempts: 3,
            delay_ms: 500,
            reason: "429 rate limit",
        }));
        emitter.on_event(AgentEvent::CheckpointCreated {
            id: "cp-0001",
            label: "turn start",
        });
        emitter.on_event(AgentEvent::HookBlocked {
            event: HookEvent::PreToolUse,
            reason: "禁止危险命令",
        });
        emitter.on_event(AgentEvent::HookFeedback {
            event: HookEvent::PostToolUse,
            preview: "lint ok",
        });
        let usage = Usage {
            prompt_tokens: 100,
            completion_tokens: 40,
            total_tokens: 140,
            cached_tokens: 60,
            cache_write_tokens: 40,
        };
        emitter.on_event(AgentEvent::TurnUsage {
            usage: &usage,
            context_window: 100_000,
        });
        emitter.emit_error("boom\x1b[31m!", false);
        let mut total_usage = SessionUsageStats::default();
        total_usage.record(&usage);
        emitter.emit_result(false, false, "sess-1", &total_usage, Some("boom"));
        emitter.check_io().unwrap();

        let raw = String::from_utf8(emitter.into_writer()).unwrap();
        assert!(!raw.contains('\x1b'), "NDJSON 输出不应含 ANSI 转义序列: {raw}");

        let types: Vec<String> = raw
            .lines()
            .map(|line| {
                let v: Value = serde_json::from_str(line).expect("每行必须是合法 JSON");
                v["type"].as_str().unwrap().to_string()
            })
            .collect();

        assert_eq!(
            types,
            vec![
                "init",
                "thinking",
                "reasoning_delta",
                "text_delta",
                "tool_call",
                "tool_result",
                "subagent_start",
                "subagent_step",
                "subagent_done",
                "retry",
                "checkpoint",
                "hook",
                "hook",
                "usage",
                "error",
                "result",
            ]
        );
        let first: Value = serde_json::from_str(raw.lines().next().unwrap()).unwrap();
        assert_eq!(first["allowed_tools"], json!(["bash", "read_file"]));
        let last: Value = serde_json::from_str(raw.lines().last().unwrap()).unwrap();
        assert_eq!(last["ok"], json!(false));
        assert_eq!(last["status"], json!("error"));
        assert_eq!(last["cache_hit_pct"], json!(60));
    }

    #[test]
    fn json_accumulator_pairs_parallel_tools_and_emits_single_object() {
        let mut acc = JsonAccumulator::new("sess-j", "deepseek-pro", "plan");
        acc.on_event(AgentEvent::Thinking { step: 1 });
        acc.on_event(AgentEvent::TextDelta("先查看文件"));
        // 并发两个只读工具：ToolCall 先连续发出，随后 ToolResult 按序返回
        acc.on_event(AgentEvent::ToolCall {
            name: "read_file",
            arguments: r#"{"path":"a.rs"}"#,
        });
        acc.on_event(AgentEvent::ToolCall {
            name: "grep",
            arguments: r#"{"pattern":"TODO"}"#,
        });
        acc.on_event(AgentEvent::ToolResult {
            name: "read_file",
            output: "fn a() {}\n",
        });
        acc.on_event(AgentEvent::ToolResult {
            name: "grep",
            output: "Error: denied",
        });
        acc.on_event(AgentEvent::Thinking { step: 2 });
        acc.on_event(AgentEvent::TextDelta("结论如下"));
        acc.on_event(AgentEvent::LlmRetry(RetryNotice {
            attempt: 1,
            max_attempts: 3,
            delay_ms: 200,
            reason: "503",
        }));
        acc.on_event(AgentEvent::CheckpointCreated {
            id: "cp-1",
            label: "pre-edit",
        });
        acc.on_event(AgentEvent::HookFeedback {
            event: HookEvent::PostToolUse,
            preview: "ok",
        });

        let mut stats = SessionUsageStats::default();
        stats.record(&Usage {
            prompt_tokens: 200,
            completion_tokens: 50,
            total_tokens: 250,
            cached_tokens: 100,
            cache_write_tokens: 100,
        });
        acc.finish(true, false, &stats, None);

        let mut buf = Vec::new();
        acc.write_to(&mut buf).unwrap();
        let raw = String::from_utf8(buf).unwrap();
        assert!(!raw.contains('\x1b'));
        let parsed: Value = serde_json::from_str(&raw).expect("应为单个合法 JSON 对象");
        assert_eq!(parsed["ok"], json!(true));
        assert_eq!(parsed["status"], json!("ok"));
        assert_eq!(parsed["steps"], json!(2));
        assert_eq!(parsed["text"], json!("先查看文件\n\n结论如下"));
        assert_eq!(parsed["tools"][0]["summary"], json!("a.rs"));
        assert_eq!(parsed["tools"][0]["ok"], json!(true));
        assert_eq!(parsed["tools"][1]["summary"], json!("\"TODO\""));
        assert_eq!(parsed["tools"][1]["ok"], json!(false));
        assert_eq!(parsed["retries"], json!(1));
        assert_eq!(parsed["cache_hit_pct"], json!(50));
        assert_eq!(parsed["usage"]["total_tokens"], json!(250));
        assert_eq!(parsed["checkpoints"][0]["id"], json!("cp-1"));
        assert_eq!(parsed["hooks"][0]["blocked"], json!(false));

        // 确认 OutputFormat 支持 cli kebab-case 解析
        assert_eq!(
            OutputFormat::from_str("stream-json", false).unwrap(),
            OutputFormat::StreamJson
        );
        let _ = PathBuf::from(".");
    }

    #[test]
    fn bash_tool_ok_checks_exit_code_and_cancelled_calls_are_kept() {
        assert!(is_tool_output_ok("bash", "exit_code: 0\nok"));
        assert!(!is_tool_output_ok("bash", "exit_code: 1\nboom"));
        assert!(!is_tool_output_ok("bash", "exit_code: (被信号终止)\n"));
        assert!(!is_tool_output_ok("read_file", "Error: denied"));
        assert!(is_tool_output_ok("read_file", "fn main() {}"));

        let mut emitter = StreamJsonEmitter::with_writer(Vec::<u8>::new());
        emitter.on_event(AgentEvent::ToolResult {
            name: "bash",
            output: "exit_code: 2\nfailed",
        });
        emitter.on_event(AgentEvent::ToolResult {
            name: "bash",
            output: "exit_code: (被信号终止)\n",
        });
        let raw = String::from_utf8(emitter.into_writer()).unwrap();
        let vals: Vec<Value> = raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(vals[0]["ok"], json!(false));
        assert_eq!(vals[1]["ok"], json!(false));

        let mut acc = JsonAccumulator::new("sess-c", "mock", "build");
        acc.on_event(AgentEvent::ToolCall {
            name: "bash",
            arguments: r#"{"command":"sleep 10"}"#,
        });
        acc.on_event(AgentEvent::ToolCall {
            name: "read_file",
            arguments: r#"{"path":"a.rs"}"#,
        });
        acc.finish(false, true, &SessionUsageStats::default(), Some("cancelled"));
        let out = acc.to_json_value();
        assert_eq!(out["status"], json!("cancelled"));
        assert_eq!(out["tools"].as_array().unwrap().len(), 2);
        assert_eq!(out["tools"][0]["name"], json!("bash"));
        assert_eq!(out["tools"][0]["ok"], json!(false));
        assert_eq!(out["tools"][0]["output_preview"], json!("(已取消，未完成)"));
        assert_eq!(out["tools"][1]["name"], json!("read_file"));
        assert_eq!(out["tools"][1]["ok"], json!(false));
    }

    #[test]
    fn headless_handles_image_events_and_auto_approve_flag() {
        let mut emitter = StreamJsonEmitter::with_writer(Vec::<u8>::new());
        let attached = vec!["assets/ok.png".to_string()];
        emitter.on_event(AgentEvent::ImagesAttached { paths: &attached });
        emitter.on_event(AgentEvent::ImageSkipped {
            path: "assets/\x1b[31mbig.png\x1b[0m",
            reason: "超过 5 MiB",
        });
        let raw = String::from_utf8(emitter.into_writer()).unwrap();
        assert!(!raw.contains('\x1b'));
        let events: Vec<Value> = raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(events[0]["type"], json!("images_attached"));
        assert_eq!(events[0]["paths"], json!(["assets/ok.png"]));
        assert_eq!(events[1]["type"], json!("image_skipped"));
        assert_eq!(events[1]["path"], json!("assets/big.png"));
        assert_eq!(events[1]["reason"], json!("超过 5 MiB"));

        let mut acc = JsonAccumulator::new("sess-img", "mock", "build");
        acc.on_event(AgentEvent::ImagesAttached { paths: &attached });
        acc.on_event(AgentEvent::ImageSkipped {
            path: "assets/big.png",
            reason: "超过 5 MiB",
        });

        let req = ToolApprovalRequest {
            name: "bash",
            preview: "执行命令：cargo test",
            grant_key: "bash",
            grant_pattern: "cargo test",
        };
        assert_eq!(
            handle_headless_approval(true, false, &req),
            ApprovalDecision::AllowOnce
        );
        assert_eq!(
            handle_headless_approval(false, false, &req),
            ApprovalDecision::Deny
        );
        let msg = format_headless_ask_denied("bash", "bash", "\x1b[31mrm -rf\x1b[0m");
        assert!(!msg.contains('\x1b'));
        assert!(msg.contains("--yes"));
        assert!(msg.contains("--auto-approve"));
        assert!(msg.contains("ask"));
    }
}
