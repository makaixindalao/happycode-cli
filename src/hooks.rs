//! 基础设施层：工具调用与结束阶段的确定性本地命令生命周期钩子引擎。

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;

use crate::config_file::{FileHookRule, FileHooksConfig};

/// 钩子超时与流采集上限
const DEFAULT_HOOK_TIMEOUT_SECS: u64 = 30;
const MIN_HOOK_TIMEOUT_SECS: u64 = 1;
const MAX_HOOK_TIMEOUT_SECS: u64 = 120;
const MAX_STREAM_CAPTURE_BYTES: usize = 32 * 1024;
const PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(1);
const TRUNCATION_NOTICE: &str = "\n... (输出超过 32KB 采集上限已截断)";
#[cfg(windows)]
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

/// 生命周期钩子事件类型
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    PreToolUse,
    PostToolUse,
    Stop,
}

impl HookEvent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PreToolUse => "pre_tool_use",
            Self::PostToolUse => "post_tool_use",
            Self::Stop => "stop",
        }
    }
}

/// 通过 stdin 传给钩子子进程的标准 JSON 上下文
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookInput {
    pub event: HookEvent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    pub work_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_arguments: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_text: Option<String>,
}

/// 单次钩子执行或同事件多条钩子聚合后的判定结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookOutcome {
    Allow,
    Block(String),
    Feedback(String),
}

/// 区分业务反馈与非严格执行告警的详细执行结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookRunResult {
    pub outcome: HookOutcome,
    /// 仅包含由钩子业务输出产生的反馈（不含非严格退出码/超时/执行异常告警）
    pub actionable_feedback: Option<String>,
}

#[derive(Default)]
struct StreamCapture {
    bytes: Vec<u8>,
    truncated: bool,
}

impl StreamCapture {
    fn snapshot(&self) -> (Vec<u8>, bool) {
        (self.bytes.clone(), self.truncated)
    }
}

#[derive(Debug)]
enum HookMatcher {
    All,
    Exact(Vec<String>),
    Regex(Regex),
}

impl HookMatcher {
    fn compile(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "*" {
            return Some(Self::All);
        }

        let segments: Vec<&str> = trimmed.split('|').map(str::trim).collect();
        if !segments.is_empty() && segments.iter().all(|seg| is_exact_tool_name(seg)) {
            return Some(Self::Exact(
                segments.into_iter().map(str::to_string).collect(),
            ));
        }

        match Regex::new(trimmed) {
            Ok(re) => Some(Self::Regex(re)),
            Err(err) => {
                tracing::warn!(matcher = %raw, error = %err, "钩子 matcher 正则无效，已忽略该规则");
                None
            }
        }
    }

    fn matches(&self, event: HookEvent, tool_name: Option<&str>) -> bool {
        if event == HookEvent::Stop {
            return true;
        }
        match self {
            Self::All => true,
            Self::Exact(names) => tool_name.is_some_and(|name| names.iter().any(|n| n == name)),
            Self::Regex(re) => tool_name.is_some_and(|name| re.is_match(name)),
        }
    }
}

#[derive(Debug)]
struct CompiledHookRule {
    matcher: HookMatcher,
    command: String,
    timeout_secs: u64,
    strict: bool,
}

/// 确定性本地命令钩子执行器（编译后的规则经 `Arc` 共享，支持低开销 `Clone`）
#[derive(Debug, Clone)]
pub struct HookRunner {
    work_dir: PathBuf,
    pre_tool_use: Arc<[CompiledHookRule]>,
    post_tool_use: Arc<[CompiledHookRule]>,
    stop: Arc<[CompiledHookRule]>,
}

impl HookRunner {
    /// 根据配置与工作目录构造钩子执行器，预先编译正则匹配器并钳制超时范围。
    pub fn new(config: &FileHooksConfig, work_dir: impl Into<PathBuf>) -> Self {
        Self {
            work_dir: work_dir.into(),
            pre_tool_use: compile_rules(HookEvent::PreToolUse, &config.pre_tool_use),
            post_tool_use: compile_rules(HookEvent::PostToolUse, &config.post_tool_use),
            stop: compile_rules(HookEvent::Stop, &config.stop),
        }
    }

    /// 复用已编译规则并派生绑定到指定工作目录的新执行器（用于 Git Worktree 物理隔离）。
    pub fn with_work_dir(&self, work_dir: impl Into<PathBuf>) -> Self {
        Self {
            work_dir: work_dir.into(),
            pre_tool_use: Arc::clone(&self.pre_tool_use),
            post_tool_use: Arc::clone(&self.post_tool_use),
            stop: Arc::clone(&self.stop),
        }
    }

    /// 是否未配置任何可执行钩子规则
    pub fn is_empty(&self) -> bool {
        self.pre_tool_use.is_empty() && self.post_tool_use.is_empty() && self.stop.is_empty()
    }

    /// 指定事件下是否存在至少一条已编译规则
    pub fn has_hooks_for(&self, event: HookEvent) -> bool {
        !self.rules_for(event).is_empty()
    }

    /// 按配置顺序执行命中当前事件的全部钩子，合并 `Feedback`，遇任一 `Block` 立即短路返回。
    pub async fn run(&self, input: &HookInput, cancel: &CancellationToken) -> HookOutcome {
        self.run_detailed(input, cancel).await.outcome
    }

    /// 执行命中钩子并单独返回业务反馈 `actionable_feedback`，便于 `Stop` 钩子忽略非严格执行告警以免触发多余续跑。
    pub async fn run_detailed(
        &self,
        input: &HookInput,
        cancel: &CancellationToken,
    ) -> HookRunResult {
        let rules = self.rules_for(input.event);
        let matched: Vec<&CompiledHookRule> = rules
            .iter()
            .filter(|rule| rule.matcher.matches(input.event, input.tool_name.as_deref()))
            .collect();
        if matched.is_empty() {
            return HookRunResult {
                outcome: HookOutcome::Allow,
                actionable_feedback: None,
            };
        }

        let payload: Arc<[u8]> = match serde_json::to_vec(input) {
            Ok(bytes) => bytes.into(),
            Err(err) => {
                tracing::warn!(
                    event = %input.event.as_str(),
                    error = %err,
                    "序列化 HookInput 失败，已跳过本轮钩子"
                );
                return HookRunResult {
                    outcome: HookOutcome::Allow,
                    actionable_feedback: None,
                };
            }
        };

        let mut feedbacks = Vec::new();
        let mut actionable = Vec::new();
        for rule in matched {
            if cancel.is_cancelled() {
                return HookRunResult {
                    outcome: HookOutcome::Block("钩子执行已取消".to_string()),
                    actionable_feedback: None,
                };
            }

            let single = self
                .run_single(input.event, rule, Arc::clone(&payload), cancel)
                .await;
            match single.outcome {
                HookOutcome::Allow => {}
                HookOutcome::Feedback(msg) => {
                    let trimmed = msg.trim();
                    if !trimmed.is_empty() {
                        feedbacks.push(trimmed.to_string());
                    }
                    if let Some(fb) = single.actionable_feedback {
                        let trimmed_fb = fb.trim();
                        if !trimmed_fb.is_empty() {
                            actionable.push(trimmed_fb.to_string());
                        }
                    }
                }
                HookOutcome::Block(reason) => {
                    return HookRunResult {
                        outcome: HookOutcome::Block(reason),
                        actionable_feedback: None,
                    };
                }
            }
        }

        let outcome = if feedbacks.is_empty() {
            HookOutcome::Allow
        } else {
            HookOutcome::Feedback(feedbacks.join("\n\n"))
        };
        let actionable_feedback = (!actionable.is_empty()).then(|| actionable.join("\n\n"));
        HookRunResult {
            outcome,
            actionable_feedback,
        }
    }

    fn rules_for(&self, event: HookEvent) -> &[CompiledHookRule] {
        match event {
            HookEvent::PreToolUse => &self.pre_tool_use,
            HookEvent::PostToolUse => &self.post_tool_use,
            HookEvent::Stop => &self.stop,
        }
    }

    async fn run_single(
        &self,
        event: HookEvent,
        rule: &CompiledHookRule,
        payload: Arc<[u8]>,
        cancel: &CancellationToken,
    ) -> HookRunResult {
        // 独立进程组，便于超时或取消时可靠清理整个子进程树；
        // Windows 通过保持存活的包装进程承载脚本执行，避免脚本提前退出后 taskkill /T 丢失后代。
        #[cfg(unix)]
        let (mut cmd, _win_files, exit_file): (Command, (), Option<PathBuf>) = {
            let mut cmd = build_shell_command(&rule.command);
            cmd.process_group(0);
            (cmd, (), None)
        };
        #[cfg(windows)]
        let (mut cmd, _win_files, exit_file) = match prepare_windows_wrapper(&rule.command) {
            Ok((mut cmd, files)) => {
                let exit_file = files.exit_file.clone();
                cmd.creation_flags(CREATE_NEW_PROCESS_GROUP);
                (cmd, Some(files), Some(exit_file))
            }
            Err(err) => {
                let msg = format!("准备 Windows 钩子包装脚本失败：{err}");
                return handle_hook_failure_result(event, rule, msg);
            }
        };

        cmd.current_dir(&self.work_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => {
                let msg = format!("启动钩子命令失败：{err}");
                return handle_hook_failure_result(event, rule, msg);
            }
        };

        let pid = child.id();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(rule.timeout_secs);
        // 并发写入 stdin 后立即关闭管道，避免大 payload 在子进程不读 stdin 时产生死锁
        let stdin_task = child.stdin.take().map(|mut stdin| {
            tokio::spawn(async move {
                let _ = stdin.write_all(&payload).await;
                let _ = stdin.flush().await;
                drop(stdin);
            })
        });
        let stdout_capture = Arc::new(Mutex::new(StreamCapture::default()));
        let stderr_capture = Arc::new(Mutex::new(StreamCapture::default()));
        let stdout_task = child.stdout.take().map(|pipe| {
            let cap = Arc::clone(&stdout_capture);
            tokio::spawn(read_stream_capped(pipe, MAX_STREAM_CAPTURE_BYTES, cap))
        });
        let stderr_task = child.stderr.take().map(|pipe| {
            let cap = Arc::clone(&stderr_capture);
            tokio::spawn(read_stream_capped(pipe, MAX_STREAM_CAPTURE_BYTES, cap))
        });
        let stdout_abort = stdout_task.as_ref().map(tokio::task::JoinHandle::abort_handle);
        let stderr_abort = stderr_task.as_ref().map(tokio::task::JoinHandle::abort_handle);

        // 阶段 1：等待父进程退出（或 Windows 包装进程上报实际脚本退出码），统一受截止时间与 cancel 控制
        let exit_code: Option<i32> = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                terminate_process_tree(pid, Some(&mut child)).await;
                abort_task(stdin_task);
                abort_handle(&stdout_abort);
                abort_handle(&stderr_abort);
                return HookRunResult {
                    outcome: HookOutcome::Block("钩子执行已取消".to_string()),
                    actionable_feedback: None,
                };
            }
            _ = tokio::time::sleep_until(deadline) => {
                terminate_process_tree(pid, Some(&mut child)).await;
                abort_task(stdin_task);
                abort_handle(&stdout_abort);
                abort_handle(&stderr_abort);
                let msg = format!("钩子执行超过 {} 秒已强制终止", rule.timeout_secs);
                return handle_hook_failure_result(event, rule, msg);
            }
            code = wait_exit_code_file(exit_file.as_deref()) => {
                // 包装进程仍存活作为进程树根，此处整树终止以清理提前退出脚本留下的后代并释放管道写端
                terminate_process_tree(pid, Some(&mut child)).await;
                code
            }
            wait_res = child.wait() => {
                match wait_res {
                    Ok(status) => status.code(),
                    Err(err) => {
                        abort_task(stdin_task);
                        abort_handle(&stdout_abort);
                        abort_handle(&stderr_abort);
                        let msg = format!("等待钩子退出失败：{err}");
                        return handle_hook_failure_result(event, rule, msg);
                    }
                }
            }
        };

        abort_task(stdin_task);

        // 阶段 2：父进程退出后并发排空管道，仍受同一截止时间、PIPE_DRAIN_TIMEOUT 与 cancel 控制；
        // 若后台子进程继承了管道，则清理残留进程组并保留已采集输出。
        let drain_deadline = deadline.min(tokio::time::Instant::now() + PIPE_DRAIN_TIMEOUT);
        let mut cancelled_during_drain = false;
        let mut drain_timed_out = false;
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                cancelled_during_drain = true;
            }
            _ = async {
                tokio::join!(wait_task(stdout_task), wait_task(stderr_task));
            } => {}
            _ = tokio::time::sleep_until(drain_deadline) => {
                drain_timed_out = true;
            }
        }

        let unfinished = is_handle_unfinished(&stdout_abort) || is_handle_unfinished(&stderr_abort);
        if cancelled_during_drain {
            if unfinished {
                terminate_process_tree(pid, None).await;
            }
            abort_handle(&stdout_abort);
            abort_handle(&stderr_abort);
            return HookRunResult {
                outcome: HookOutcome::Block("钩子执行已取消".to_string()),
                actionable_feedback: None,
            };
        }

        let mut timed_out_during_drain = false;
        if drain_timed_out {
            let hit_overall_deadline = tokio::time::Instant::now() >= deadline;
            tracing::warn!(
                event = %event.as_str(),
                command = %rule.command,
                "钩子父进程退出后管道仍未关闭，清理残留进程组并保留已采集输出"
            );
            terminate_process_tree(pid, None).await;
            abort_handle(&stdout_abort);
            abort_handle(&stderr_abort);
            timed_out_during_drain = hit_overall_deadline;
        }

        let (stdout_bytes, stdout_capped) = snapshot_capture(&stdout_capture);
        let (stderr_bytes, stderr_capped) = snapshot_capture(&stderr_capture);

        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);

        let result = interpret_hook_status_result(
            event,
            rule,
            exit_code,
            &stdout,
            stdout_capped,
            &stderr,
            stderr_capped,
        );
        if timed_out_during_drain {
            if matches!(result.outcome, HookOutcome::Block(_)) {
                return result;
            }
            let msg = format!("钩子执行超过 {} 秒已强制终止", rule.timeout_secs);
            let timeout_res = handle_hook_failure_result(event, rule, msg);
            return match (result.outcome, timeout_res.outcome) {
                (HookOutcome::Feedback(prev), HookOutcome::Feedback(warn)) => HookRunResult {
                    outcome: HookOutcome::Feedback(format!("{prev}\n\n{warn}")),
                    actionable_feedback: result.actionable_feedback,
                },
                (_, other) => HookRunResult {
                    outcome: other,
                    actionable_feedback: None,
                },
            };
        }
        result
    }
}

fn compile_rules(event: HookEvent, rules: &[FileHookRule]) -> Arc<[CompiledHookRule]> {
    let mut compiled = Vec::with_capacity(rules.len());
    for rule in rules {
        let command = rule.command.trim();
        if command.is_empty() {
            tracing::warn!(
                event = %event.as_str(),
                matcher = %rule.matcher,
                "钩子命令为空，已忽略该规则"
            );
            continue;
        }
        let matcher = if event == HookEvent::Stop {
            HookMatcher::All
        } else {
            let Some(matcher) = HookMatcher::compile(&rule.matcher) else {
                continue;
            };
            matcher
        };
        compiled.push(CompiledHookRule {
            matcher,
            command: command.to_string(),
            timeout_secs: clamp_timeout_secs(rule.timeout_secs),
            strict: rule.strict,
        });
    }
    compiled.into()
}

fn clamp_timeout_secs(timeout_secs: Option<u64>) -> u64 {
    timeout_secs
        .unwrap_or(DEFAULT_HOOK_TIMEOUT_SECS)
        .clamp(MIN_HOOK_TIMEOUT_SECS, MAX_HOOK_TIMEOUT_SECS)
}

fn is_exact_tool_name(segment: &str) -> bool {
    !segment.is_empty()
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn interpret_hook_status_result(
    event: HookEvent,
    rule: &CompiledHookRule,
    exit_code: Option<i32>,
    stdout: &str,
    stdout_capped: bool,
    stderr: &str,
    stderr_capped: bool,
) -> HookRunResult {
    match exit_code {
        Some(0) => {
            let outcome = interpret_exit_zero(event, stdout, stdout_capped);
            let actionable_feedback = match &outcome {
                HookOutcome::Feedback(fb) => Some(fb.clone()),
                _ => None,
            };
            HookRunResult {
                outcome,
                actionable_feedback,
            }
        }
        Some(2) => {
            let reason = format_stream_output(stderr, stderr_capped)
                .or_else(|| format_stream_output(stdout, stdout_capped))
                .unwrap_or_else(|| {
                    format!(
                        "钩子 ({}) 以退出码 2 阻断：{}",
                        event.as_str(),
                        rule.command
                    )
                });
            HookRunResult {
                outcome: HookOutcome::Block(reason),
                actionable_feedback: None,
            }
        }
        Some(code) => {
            let detail = format_stream_output(stderr, stderr_capped)
                .or_else(|| format_stream_output(stdout, stdout_capped));
            let msg = match detail {
                Some(text) => format!("钩子执行失败（exit_code: {code}）：{text}"),
                None => format!("钩子执行失败（exit_code: {code}）"),
            };
            handle_hook_failure_result(event, rule, msg)
        }
        None => {
            let detail = format_stream_output(stderr, stderr_capped)
                .or_else(|| format_stream_output(stdout, stdout_capped));
            let msg = match detail {
                Some(text) => format!("钩子进程被信号终止：{text}"),
                None => "钩子进程被信号终止".to_string(),
            };
            handle_hook_failure_result(event, rule, msg)
        }
    }
}

fn interpret_exit_zero(event: HookEvent, stdout: &str, stdout_capped: bool) -> HookOutcome {
    let trimmed = stdout.trim_start_matches('\u{FEFF}').trim();
    if trimmed.is_empty() {
        return HookOutcome::Allow;
    }

    if !stdout_capped && let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(obj) = value.as_object() {
            let is_block = obj
                .get("decision")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|d| d.trim().eq_ignore_ascii_case("block"));
            if is_block {
                let reason = obj
                    .get("reason")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        format!("钩子 ({}) 返回 decision=block 阻断执行", event.as_str())
                    });
                return HookOutcome::Block(reason);
            }
            if let Some(feedback) = obj
                .get("feedback")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return HookOutcome::Feedback(feedback.to_string());
            }
        }
        return HookOutcome::Allow;
    }

    if event == HookEvent::PostToolUse {
        let content = if stdout_capped {
            format!("{trimmed}{TRUNCATION_NOTICE}")
        } else {
            trimmed.to_string()
        };
        HookOutcome::Feedback(content)
    } else {
        HookOutcome::Allow
    }
}

fn handle_hook_failure_result(
    event: HookEvent,
    rule: &CompiledHookRule,
    message: String,
) -> HookRunResult {
    tracing::warn!(
        event = %event.as_str(),
        command = %rule.command,
        strict = rule.strict,
        "{message}"
    );
    if rule.strict {
        HookRunResult {
            outcome: HookOutcome::Block(message),
            actionable_feedback: None,
        }
    } else {
        HookRunResult {
            outcome: HookOutcome::Feedback(format!("[hook 告警] {message}")),
            actionable_feedback: None,
        }
    }
}

fn format_stream_output(raw: &str, capped: bool) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if capped {
        Some(format!("{trimmed}{TRUNCATION_NOTICE}"))
    } else {
        Some(trimmed.to_string())
    }
}

fn abort_task<T>(task: Option<tokio::task::JoinHandle<T>>) {
    if let Some(handle) = task {
        handle.abort();
    }
}

fn abort_handle(handle: &Option<tokio::task::AbortHandle>) {
    if let Some(handle) = handle {
        handle.abort();
    }
}

fn is_handle_unfinished(handle: &Option<tokio::task::AbortHandle>) -> bool {
    handle.as_ref().is_some_and(|h| !h.is_finished())
}

async fn wait_task(task: Option<tokio::task::JoinHandle<()>>) {
    if let Some(handle) = task {
        let _ = handle.await;
    }
}

fn snapshot_capture(capture: &Mutex<StreamCapture>) -> (Vec<u8>, bool) {
    capture
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .snapshot()
}

#[cfg(unix)]
fn build_shell_command(command: &str) -> Command {
    let mut cmd = Command::new("/bin/bash");
    cmd.arg("-c").arg(command);
    cmd
}

#[cfg(any(windows, test))]
fn escape_ps_single_quoted(value: &str) -> String {
    value.replace('\'', "''")
}

/// 构造带 UTF-8 BOM 与末尾执行哨兵的 PowerShell 钩子脚本（跨平台纯函数以便在 Unix 下编译测试）。
/// 保留用户命令直接位于文件开头，避免破坏 `using namespace` / `using module` / `#Requires` / `param(...)` 等脚本头。
#[cfg(any(windows, test))]
fn build_windows_hook_script(command: &str) -> String {
    let separator = if command.ends_with('\n') { "" } else { "\n" };
    format!(
        "\u{FEFF}{command}{separator}\
         $global:__hc_last_ok = $?\n\
         $global:__hc_reached_end = $true\n"
    )
}

/// 构造 Windows 保活包装脚本：统一无 BOM UTF-8 流编码、避免 Out-Default 80 列折行，
/// 并结合末尾哨兵与 PowerShell 引擎调用 `& hook.ps1` 后的原生 `$?` / `$LASTEXITCODE`
/// 准确区分正常结束、提前 `return`、无参/`exit 0` 与任意静态/动态路径触发的非零 `exit`。
#[cfg(any(windows, test))]
fn build_windows_wrapper_script(hook_ps1: &str, exit_tmp: &str, exit_file: &str) -> String {
    let hook_esc = escape_ps_single_quoted(hook_ps1);
    let tmp_esc = escape_ps_single_quoted(exit_tmp);
    let exit_esc = escape_ps_single_quoted(exit_file);
    format!(
        "\u{FEFF}$__hc_utf8 = New-Object System.Text.UTF8Encoding($false)\n\
         [Console]::InputEncoding = $__hc_utf8\n\
         [Console]::OutputEncoding = $__hc_utf8\n\
         $OutputEncoding = $__hc_utf8\n\
         $global:LASTEXITCODE = 0\n\
         $global:__hc_reached_end = $false\n\
         $global:__hc_last_ok = $true\n\
         $__hc_code = 0\n\
         try {{\n\
             & '{hook_esc}' | ForEach-Object {{\n\
                 if ($_ -is [string]) {{\n\
                     [Console]::Out.WriteLine($_)\n\
                 }} elseif ($null -ne $_) {{\n\
                     [Console]::Out.Write(($_ | Out-String -Width 4096))\n\
                 }}\n\
             }}\n\
             $__hc_call_ok = $?\n\
             if ($global:__hc_reached_end) {{\n\
                 $__hc_ok = $global:__hc_last_ok\n\
             }} else {{\n\
                 $__hc_ok = $__hc_call_ok\n\
             }}\n\
             if (-not $__hc_ok) {{\n\
                 if ($global:LASTEXITCODE -is [int] -and $global:LASTEXITCODE -ne 0) {{\n\
                     $__hc_code = [int]$global:LASTEXITCODE\n\
                 }} else {{\n\
                     $__hc_code = 1\n\
                 }}\n\
             }} else {{\n\
                 $__hc_code = 0\n\
             }}\n\
         }} catch {{\n\
             [Console]::Error.WriteLine($_.ToString())\n\
             $__hc_code = 1\n\
         }}\n\
         [Console]::Out.Flush()\n\
         [Console]::Error.Flush()\n\
         [System.IO.File]::WriteAllText('{tmp_esc}', $__hc_code.ToString(), $__hc_utf8)\n\
         [System.IO.File]::Move('{tmp_esc}', '{exit_esc}')\n\
         Start-Sleep -Seconds 180\n"
    )
}

#[cfg(windows)]
struct WindowsHookFiles {
    dir: PathBuf,
    exit_file: PathBuf,
}

#[cfg(windows)]
impl Drop for WindowsHookFiles {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[cfg(windows)]
fn prepare_windows_wrapper(command: &str) -> std::io::Result<(Command, WindowsHookFiles)> {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static WIN_HOOK_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = WIN_HOOK_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "happycode_hook_win_{}_{nanos}_{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir)?;

    let hook_ps1 = dir.join("hook.ps1");
    let wrapper_ps1 = dir.join("wrapper.ps1");
    let exit_tmp = dir.join("exit.tmp");
    let exit_file = dir.join("exit.code");

    std::fs::write(&hook_ps1, build_windows_hook_script(command))?;
    let wrapper_script = build_windows_wrapper_script(
        &hook_ps1.to_string_lossy(),
        &exit_tmp.to_string_lossy(),
        &exit_file.to_string_lossy(),
    );
    std::fs::write(&wrapper_ps1, wrapper_script)?;

    let mut cmd = Command::new("powershell");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
    ])
    .arg(&wrapper_ps1);

    Ok((cmd, WindowsHookFiles { dir, exit_file }))
}

async fn wait_exit_code_file(path: Option<&Path>) -> Option<i32> {
    let Some(path) = path else {
        return std::future::pending().await;
    };
    loop {
        if let Ok(content) = std::fs::read_to_string(path)
            && let Ok(code) = content.trim().parse::<i32>()
        {
            return Some(code);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[cfg(unix)]
async fn kill_process_group(pid: u32) {
    kill_process_group_with_candidates(pid, &["/bin/kill", "/usr/bin/kill", "kill"]).await;
}

#[cfg(unix)]
async fn kill_process_group_with_candidates(pid: u32, candidates: &[&str]) {
    let pgid = format!("-{pid}");
    let mut last_err: Option<String> = None;
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    let kill_args: &[&str] = &["-9", &pgid];
    #[cfg(not(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    )))]
    let kill_args: &[&str] = &["-9", "--", &pgid];

    for bin in candidates {
        match Command::new(bin)
            .env("LC_ALL", "C")
            .args(kill_args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .await
        {
            Ok(output) => {
                if log_unix_kill_result(bin, pid, &output, true) {
                    return;
                }
                let stderr = String::from_utf8_lossy(&output.stderr);
                last_err = Some(format!(
                    "{bin}: exit {:?} ({})",
                    output.status.code(),
                    stderr.trim()
                ));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                last_err = Some(format!("{bin}: {err}"));
            }
            Err(err) => {
                last_err = Some(format!("{bin}: {err}"));
                tracing::warn!(pid, bin, error = %err, "调用进程组终止命令失败，尝试回退方案");
            }
        }
    }

    // 回退：使用 /bin/bash 内建 kill，避免 PATH 缺少独立 kill 或外部候选命令失败时遗留进程树
    match Command::new("/bin/bash")
        .env("LC_ALL", "C")
        .args(["-c", &format!("kill -9 -- -{pid}")])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .await
    {
        Ok(output) => {
            let _ = log_unix_kill_result("/bin/bash -c kill", pid, &output, false);
        }
        Err(err) => {
            tracing::warn!(
                pid,
                previous = last_err.as_deref().unwrap_or("none"),
                error = %err,
                "终止钩子进程组失败：所有同平台清理方式均无法启动"
            );
        }
    }
}

#[cfg(unix)]
fn log_unix_kill_result(
    bin: &str,
    pid: u32,
    output: &std::process::Output,
    will_retry: bool,
) -> bool {
    if output.status.success() {
        return true;
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let detail = stderr.trim();
    if detail.to_ascii_lowercase().contains("no such process") {
        tracing::debug!(pid, bin, detail, "目标钩子进程组已退出");
        return true;
    }
    if will_retry {
        tracing::warn!(
            pid,
            bin,
            status = ?output.status.code(),
            detail,
            "终止钩子进程组返回非零状态，继续尝试回退方案"
        );
    } else {
        tracing::warn!(
            pid,
            bin,
            status = ?output.status.code(),
            detail,
            "终止钩子进程组返回非零状态"
        );
    }
    false
}

#[cfg(windows)]
async fn kill_process_group(pid: u32) {
    let mut candidates = Vec::with_capacity(2);
    if let Some(root) = std::env::var_os("SystemRoot") {
        candidates.push(PathBuf::from(root).join("System32").join("taskkill.exe"));
    }
    candidates.push(PathBuf::from("taskkill"));

    let pid_arg = pid.to_string();
    let mut last_err: Option<String> = None;

    for bin in candidates {
        match Command::new(&bin)
            .args(["/T", "/F", "/PID", &pid_arg])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .await
        {
            Ok(output) => {
                if output.status.success() {
                    return;
                }
                let stderr = String::from_utf8_lossy(&output.stderr);
                let detail = stderr.trim();
                if output.status.code() == Some(128) {
                    // 包装进程正常情况下保持存活；若仍返回 128 说明根 PID 已先退出，须告警提示无法确认后代是否清理
                    tracing::warn!(
                        pid,
                        bin = %bin.display(),
                        status = ?output.status.code(),
                        detail,
                        "taskkill 终止钩子进程树返回非零状态"
                    );
                    return;
                }
                last_err = Some(format!(
                    "{}: exit {:?} ({detail})",
                    bin.display(),
                    output.status.code()
                ));
                tracing::warn!(
                    pid,
                    bin = %bin.display(),
                    status = ?output.status.code(),
                    detail,
                    "taskkill 终止钩子进程树返回非零状态，继续尝试回退候选"
                );
            }
            Err(err) => {
                last_err = Some(format!("{}: {err}", bin.display()));
            }
        }
    }

    tracing::warn!(
        pid,
        error = last_err.as_deref().unwrap_or("unknown"),
        "终止钩子进程树失败：无法启动 taskkill"
    );
}

async fn terminate_process_tree(pid: Option<u32>, child: Option<&mut Child>) {
    if let Some(pid) = pid {
        kill_process_group(pid).await;
    }
    if let Some(child) = child {
        if let Err(err) = child.kill().await
            && err.kind() != std::io::ErrorKind::InvalidInput
        {
            tracing::warn!(pid, error = %err, "终止钩子直接子进程失败");
        }
        let _ = tokio::time::timeout(PIPE_DRAIN_TIMEOUT, child.wait()).await;
    }
}

/// 边读边限制内存占用并持续排空管道；写入共享缓冲区，确保异常中止时仍保留已采集内容。
async fn read_stream_capped<R: AsyncRead + Unpin>(
    mut reader: R,
    limit: usize,
    capture: Arc<Mutex<StreamCapture>>,
) {
    let mut buf = [0u8; 4096];

    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let mut guard = capture.lock().unwrap_or_else(PoisonError::into_inner);
                if guard.bytes.len() < limit {
                    let remaining = limit - guard.bytes.len();
                    let take = n.min(remaining);
                    guard.bytes.extend_from_slice(&buf[..take]);
                    if take < n {
                        guard.truncated = true;
                    }
                } else {
                    guard.truncated = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("系统时间异常")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "happycode_hooks_{label}_{}_{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("创建临时目录失败");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn rule(matcher: &str, command: &str, timeout_secs: Option<u64>, strict: bool) -> FileHookRule {
        FileHookRule {
            matcher: matcher.to_string(),
            command: command.to_string(),
            timeout_secs,
            strict,
        }
    }

    fn sample_input(event: HookEvent, work_dir: &Path, tool_name: Option<&str>) -> HookInput {
        HookInput {
            event,
            session_id: Some("sess-1".to_string()),
            mode: Some("build".to_string()),
            work_dir: work_dir.to_string_lossy().into_owned(),
            tool_name: tool_name.map(str::to_string),
            tool_target: Some("src/lib.rs".to_string()),
            tool_arguments: Some(serde_json::json!({ "path": "src/lib.rs" })),
            tool_output: None,
            assistant_text: None,
        }
    }

    #[cfg(unix)]
    async fn wait_for_pid_file(path: &Path) -> u32 {
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if let Ok(content) = std::fs::read_to_string(path)
                && let Ok(pid) = content.trim().parse::<u32>()
            {
                return pid;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        panic!("等待子进程 PID 文件超时：{}", path.display());
    }

    #[cfg(unix)]
    async fn wait_for_process_exit(pid: u32) -> bool {
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let output = match Command::new("/bin/kill")
                .env("LC_ALL", "C")
                .args(["-0", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .output()
                .await
            {
                Ok(output) => output,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => Command::new("kill")
                    .env("LC_ALL", "C")
                    .args(["-0", &pid.to_string()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .output()
                    .await
                    .unwrap_or_else(|fallback_err| {
                        panic!("探测进程存活失败：/bin/kill ({err}) 与 kill ({fallback_err}) 均无法启动")
                    }),
                Err(err) => panic!("探测进程存活失败：无法启动 /bin/kill：{err}"),
            };

            if output.status.success() {
                tokio::time::sleep(Duration::from_millis(20)).await;
                continue;
            }

            let stderr = String::from_utf8_lossy(&output.stderr);
            if stderr.to_ascii_lowercase().contains("no such process") {
                return true;
            }
            panic!(
                "探测进程 {pid} 存活返回异常状态 {:?}：{}",
                output.status.code(),
                stderr.trim()
            );
        }
        false
    }

    #[cfg(windows)]
    async fn wait_for_pid_file(path: &Path) -> u32 {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Ok(content) = std::fs::read_to_string(path)
                && let Ok(pid) = content.trim().parse::<u32>()
            {
                return pid;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("等待子进程 PID 文件超时：{}", path.display());
    }

    #[cfg(windows)]
    async fn wait_for_process_exit(pid: u32) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        let probe = format!(
            "if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ exit 0 }} else {{ exit 2 }}"
        );
        while Instant::now() < deadline {
            let output = Command::new("powershell")
                .args(["-NoProfile", "-Command", &probe])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .output()
                .await
                .unwrap_or_else(|err| panic!("探测 Windows 进程存活失败：{err}"));
            match output.status.code() {
                Some(0) => tokio::time::sleep(Duration::from_millis(30)).await,
                Some(2) => return true,
                other => {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    panic!("探测 Windows 进程 {pid} 存活返回异常状态 {other:?}：{}", stderr.trim());
                }
            }
        }
        false
    }

    #[test]
    fn clamp_timeout_secs_enforces_bounds() {
        assert_eq!(clamp_timeout_secs(None), 30);
        assert_eq!(clamp_timeout_secs(Some(0)), 1);
        assert_eq!(clamp_timeout_secs(Some(1)), 1);
        assert_eq!(clamp_timeout_secs(Some(15)), 15);
        assert_eq!(clamp_timeout_secs(Some(120)), 120);
        assert_eq!(clamp_timeout_secs(Some(999)), 120);
    }

    #[test]
    fn matcher_supports_wildcard_exact_list_regex_and_stop_override() {
        let all = HookMatcher::compile("*").unwrap();
        assert!(all.matches(HookEvent::PreToolUse, Some("bash")));
        assert!(all.matches(HookEvent::PreToolUse, None));

        let empty = HookMatcher::compile("  ").unwrap();
        assert!(empty.matches(HookEvent::PreToolUse, Some("read_file")));

        let list = HookMatcher::compile("edit_file | write_file").unwrap();
        assert!(list.matches(HookEvent::PreToolUse, Some("edit_file")));
        assert!(list.matches(HookEvent::PostToolUse, Some("write_file")));
        assert!(!list.matches(HookEvent::PreToolUse, Some("edit_file_extra")));
        assert!(!list.matches(HookEvent::PreToolUse, Some("pre_edit_file")));
        assert!(!list.matches(HookEvent::PreToolUse, Some("read_file")));
        assert!(!list.matches(HookEvent::PreToolUse, None));
        assert!(list.matches(HookEvent::Stop, None));

        let re = HookMatcher::compile("^(mcp_|bg_).*").unwrap();
        assert!(re.matches(HookEvent::PreToolUse, Some("mcp_call")));
        assert!(re.matches(HookEvent::PostToolUse, Some("bg_status")));
        assert!(!re.matches(HookEvent::PreToolUse, Some("bash")));

        let mixed_regex = HookMatcher::compile("bash|bg_.*").unwrap();
        assert!(mixed_regex.matches(HookEvent::PreToolUse, Some("bash")));
        assert!(mixed_regex.matches(HookEvent::PreToolUse, Some("bg_kill")));
        assert!(!mixed_regex.matches(HookEvent::PreToolUse, Some("read_file")));

        assert!(HookMatcher::compile("[unclosed").is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pre_tool_use_allows_and_passes_compact_json_on_stdin() {
        let dir = TempDir::new("pre_allow");
        let cfg = FileHooksConfig {
            pre_tool_use: vec![
                rule("*", "cat > stdin.json && pwd > cwd.txt", None, false),
                rule("*", "echo 'plain debug output'", None, false),
                rule("*", r#"echo '{"decision":"allow"}'"#, None, false),
            ],
            ..Default::default()
        };
        let runner = HookRunner::new(&cfg, dir.path());
        let cloned = runner.clone();
        assert!(!cloned.is_empty());
        assert!(cloned.has_hooks_for(HookEvent::PreToolUse));
        assert!(!cloned.has_hooks_for(HookEvent::PostToolUse));

        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("edit_file"));
        let outcome = cloned.run(&input, &CancellationToken::new()).await;
        assert_eq!(outcome, HookOutcome::Allow);

        let raw_stdin = std::fs::read_to_string(dir.path().join("stdin.json")).unwrap();
        assert!(!raw_stdin.contains('\n'), "stdin 应为紧凑单行 JSON");
        let parsed: serde_json::Value = serde_json::from_str(&raw_stdin).unwrap();
        assert_eq!(parsed["event"], "pre_tool_use");
        assert_eq!(parsed["session_id"], "sess-1");
        assert_eq!(parsed["mode"], "build");
        assert_eq!(parsed["tool_name"], "edit_file");
        assert_eq!(parsed["tool_target"], "src/lib.rs");
        assert_eq!(parsed["tool_arguments"]["path"], "src/lib.rs");
        assert!(parsed.get("tool_output").is_none());
        assert!(parsed.get("assistant_text").is_none());

        let cwd = std::fs::read_to_string(dir.path().join("cwd.txt")).unwrap();
        assert_eq!(
            std::fs::canonicalize(cwd.trim()).unwrap(),
            std::fs::canonicalize(dir.path()).unwrap()
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pre_tool_use_exit_2_blocks_and_short_circuits() {
        let dir = TempDir::new("exit2");
        let cfg = FileHooksConfig {
            pre_tool_use: vec![
                rule("bash", "echo '危险命令已拒绝' >&2; exit 2", None, false),
                rule("*", "touch should_not_exist", None, false),
            ],
            ..Default::default()
        };
        let runner = HookRunner::new(&cfg, dir.path());
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));
        assert_eq!(
            runner.run(&input, &CancellationToken::new()).await,
            HookOutcome::Block("危险命令已拒绝".to_string())
        );
        assert!(!dir.path().join("should_not_exist").exists());

        // stderr 为空时回退 stdout
        let cfg_stdout = FileHooksConfig {
            pre_tool_use: vec![rule("*", "echo 'stdout 阻断原因'; exit 2", None, false)],
            ..Default::default()
        };
        assert_eq!(
            HookRunner::new(&cfg_stdout, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Block("stdout 阻断原因".to_string())
        );

        // stderr 与 stdout 均空时给出默认提示
        let cfg_empty = FileHooksConfig {
            pre_tool_use: vec![rule("*", "exit 2", None, false)],
            ..Default::default()
        };
        match HookRunner::new(&cfg_empty, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Block(reason) => assert!(reason.contains("退出码 2")),
            other => panic!("期望 Block，实际 {other:?}"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pre_tool_use_json_decision_block_short_circuits() {
        let dir = TempDir::new("json_block");
        let cfg = FileHooksConfig {
            pre_tool_use: vec![
                rule(
                    "edit_file|write_file",
                    r#"printf '{"decision":"block","reason":"禁止修改生成文件"}'"#,
                    None,
                    false,
                ),
                rule("*", "touch skipped.marker", None, false),
            ],
            ..Default::default()
        };
        let runner = HookRunner::new(&cfg, dir.path());
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("write_file"));
        assert_eq!(
            runner.run(&input, &CancellationToken::new()).await,
            HookOutcome::Block("禁止修改生成文件".to_string())
        );
        assert!(!dir.path().join("skipped.marker").exists());

        // reason 缺失时仍须返回 Block
        let cfg_no_reason = FileHooksConfig {
            pre_tool_use: vec![rule("*", r#"printf '{"decision":"block"}'"#, None, false)],
            ..Default::default()
        };
        match HookRunner::new(&cfg_no_reason, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Block(reason) => assert!(reason.contains("decision=block")),
            other => panic!("期望 Block，实际 {other:?}"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn post_tool_use_collects_and_merges_feedback() {
        let dir = TempDir::new("post_feedback");
        let cfg = FileHooksConfig {
            post_tool_use: vec![
                rule(
                    "edit_file|write_file",
                    "printf 'Diff in src/lib.rs at line 3\\n'",
                    None,
                    false,
                ),
                rule(
                    "edit_file",
                    r#"printf '{"feedback":"cargo clippy: unused import"}'"#,
                    None,
                    false,
                ),
                rule("*", r#"printf '{"ok":true}'"#, None, false),
                rule("read_file", "echo 'should not match'", None, false),
            ],
            ..Default::default()
        };
        let runner = HookRunner::new(&cfg, dir.path());
        let mut input = sample_input(HookEvent::PostToolUse, dir.path(), Some("edit_file"));
        input.tool_output = Some("ok".to_string());

        assert_eq!(
            runner.run(&input, &CancellationToken::new()).await,
            HookOutcome::Feedback(
                "Diff in src/lib.rs at line 3\n\ncargo clippy: unused import".to_string()
            )
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn post_tool_use_block_overrides_previous_feedback_and_stops() {
        let dir = TempDir::new("post_block");
        let cfg = FileHooksConfig {
            post_tool_use: vec![
                rule("*", "echo 'warning: fmt mismatch'", None, false),
                rule("*", "echo 'fatal lint' >&2; exit 2", None, false),
                rule("*", "touch after_block.marker", None, false),
            ],
            ..Default::default()
        };
        let runner = HookRunner::new(&cfg, dir.path());
        let input = sample_input(HookEvent::PostToolUse, dir.path(), Some("edit_file"));
        assert_eq!(
            runner.run(&input, &CancellationToken::new()).await,
            HookOutcome::Block("fatal lint".to_string())
        );
        assert!(!dir.path().join("after_block.marker").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stop_event_ignores_matcher_and_supports_block_and_allow() {
        let dir = TempDir::new("stop");
        let cfg_block = FileHooksConfig {
            stop: vec![rule(
                "bash",
                r#"cat > stop_in.json; printf '{"decision":"block","reason":"请先运行 cargo test"}'"#,
                None,
                false,
            )],
            ..Default::default()
        };
        let mut input = sample_input(HookEvent::Stop, dir.path(), None);
        input.tool_target = None;
        input.tool_arguments = None;
        input.assistant_text = Some("已完成改动".to_string());

        assert_eq!(
            HookRunner::new(&cfg_block, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Block("请先运行 cargo test".to_string())
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("stop_in.json")).unwrap())
                .unwrap();
        assert_eq!(parsed["event"], "stop");
        assert_eq!(parsed["assistant_text"], "已完成改动");

        let cfg_allow = FileHooksConfig {
            stop: vec![rule("[not-a-regex", "echo 'ignored plain text'", None, false)],
            ..Default::default()
        };
        assert_eq!(
            HookRunner::new(&cfg_allow, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Allow
        );

        let cfg_exit2 = FileHooksConfig {
            stop: vec![rule("*", "echo '未通过验收' >&2; exit 2", None, false)],
            ..Default::default()
        };
        assert_eq!(
            HookRunner::new(&cfg_exit2, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Block("未通过验收".to_string())
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn matcher_filters_rules_in_runner() {
        let dir = TempDir::new("matcher_filter");
        let cfg = FileHooksConfig {
            pre_tool_use: vec![
                rule("edit_file|write_file", "echo 'matched list' >&2; exit 2", None, false),
                rule("^mcp_.*", "echo 'matched regex' >&2; exit 2", None, false),
                rule("[invalid", "echo 'invalid regex' >&2; exit 2", None, true),
            ],
            ..Default::default()
        };
        let runner = HookRunner::new(&cfg, dir.path());

        let read_in = sample_input(HookEvent::PreToolUse, dir.path(), Some("read_file"));
        assert_eq!(
            runner.run(&read_in, &CancellationToken::new()).await,
            HookOutcome::Allow
        );

        let extra_in = sample_input(HookEvent::PreToolUse, dir.path(), Some("edit_file_extra"));
        assert_eq!(
            runner.run(&extra_in, &CancellationToken::new()).await,
            HookOutcome::Allow
        );

        let mcp_in = sample_input(HookEvent::PreToolUse, dir.path(), Some("mcp_call"));
        assert_eq!(
            runner.run(&mcp_in, &CancellationToken::new()).await,
            HookOutcome::Block("matched regex".to_string())
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn non_zero_exit_respects_strict_flag() {
        let dir = TempDir::new("strict");
        let cfg_non_strict = FileHooksConfig {
            pre_tool_use: vec![
                rule("*", "echo 'minor error' >&2; exit 1", None, false),
                rule("*", r#"printf '{"feedback":"continued"}'"#, None, false),
            ],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));
        match HookRunner::new(&cfg_non_strict, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Feedback(msg) => {
                assert!(msg.contains("exit_code: 1"));
                assert!(msg.contains("minor error"));
                assert!(msg.contains("continued"));
            }
            other => panic!("期望非阻断 Feedback，实际 {other:?}"),
        }

        let cfg_strict = FileHooksConfig {
            pre_tool_use: vec![
                rule("*", "echo 'strict failure' >&2; exit 1", None, true),
                rule("*", "touch strict_skipped.marker", None, false),
            ],
            ..Default::default()
        };
        match HookRunner::new(&cfg_strict, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Block(msg) => {
                assert!(msg.contains("exit_code: 1"));
                assert!(msg.contains("strict failure"));
            }
            other => panic!("期望 Block，实际 {other:?}"),
        }
        assert!(!dir.path().join("strict_skipped.marker").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_kills_process_tree_and_respects_strict() {
        let dir = TempDir::new("timeout");
        let pid_file = dir.path().join("child.pid");
        let marker = dir.path().join("late.marker");
        let cmd = format!(
            "(sleep 10; touch '{}') & echo $! > '{}' ; wait",
            marker.display(),
            pid_file.display()
        );

        let cfg_non_strict = FileHooksConfig {
            pre_tool_use: vec![rule("*", &cmd, Some(0), false)],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));
        let start = Instant::now();
        let outcome = HookRunner::new(&cfg_non_strict, dir.path())
            .run(&input, &CancellationToken::new())
            .await;
        assert!(start.elapsed() < Duration::from_secs(4));
        match outcome {
            HookOutcome::Feedback(msg) => assert!(msg.contains("超过 1 秒")),
            other => panic!("期望非严格超时告警 Feedback，实际 {other:?}"),
        }
        let pid = wait_for_pid_file(&pid_file).await;
        assert!(wait_for_process_exit(pid).await, "超时后子进程树仍存活");
        assert!(!marker.exists());

        let _ = std::fs::remove_file(&pid_file);
        let cfg_strict = FileHooksConfig {
            pre_tool_use: vec![rule("*", &cmd, Some(1), true)],
            ..Default::default()
        };
        match HookRunner::new(&cfg_strict, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Block(msg) => assert!(msg.contains("超过 1 秒")),
            other => panic!("期望严格超时 Block，实际 {other:?}"),
        }
        let pid2 = wait_for_pid_file(&pid_file).await;
        assert!(wait_for_process_exit(pid2).await, "严格超时后子进程树仍存活");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancellation_token_kills_process_tree_and_stops_chain() {
        let dir = TempDir::new("cancel");
        let pid_file = dir.path().join("child.pid");
        let marker = dir.path().join("after_cancel.marker");
        let cmd = format!(
            "sleep 20 & echo $! > '{}'; wait",
            pid_file.display()
        );
        let cfg = FileHooksConfig {
            pre_tool_use: vec![
                rule("*", &cmd, Some(30), false),
                rule("*", &format!("touch '{}'", marker.display()), None, false),
            ],
            ..Default::default()
        };
        let runner = HookRunner::new(&cfg, dir.path());
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        let pid_file_wait = pid_file.clone();

        tokio::spawn(async move {
            let _ = wait_for_pid_file(&pid_file_wait).await;
            cancel_trigger.cancel();
        });

        let start = Instant::now();
        let outcome = runner.run(&input, &cancel).await;
        assert!(start.elapsed() < Duration::from_secs(3));
        assert_eq!(outcome, HookOutcome::Block("钩子执行已取消".to_string()));

        let pid = wait_for_pid_file(&pid_file).await;
        assert!(wait_for_process_exit(pid).await, "取消后子进程树仍存活");
        assert!(!marker.exists());
    }

    #[test]
    fn exit_zero_json_parsing_handles_mixed_field_types() {
        let mixed_block = r#"{"decision":"block","reason":"禁止修改","feedback":["lint"]}"#;
        for event in [
            HookEvent::PreToolUse,
            HookEvent::PostToolUse,
            HookEvent::Stop,
        ] {
            assert_eq!(
                interpret_exit_zero(event, mixed_block, false),
                HookOutcome::Block("禁止修改".to_string())
            );
        }

        match interpret_exit_zero(
            HookEvent::PreToolUse,
            r#"{"decision":"block","reason":123}"#,
            false,
        ) {
            HookOutcome::Block(reason) => assert!(reason.contains("decision=block")),
            other => panic!("期望 Block，实际 {other:?}"),
        }

        assert_eq!(
            interpret_exit_zero(
                HookEvent::PreToolUse,
                r#"{"decision":["unexpected"],"feedback":"请检查格式"}"#,
                false
            ),
            HookOutcome::Feedback("请检查格式".to_string())
        );

        for json_payload in [
            r#"{"decision":"allow","feedback":["lint"]}"#,
            r#"{"ok":true}"#,
            r#"["lint1","lint2"]"#,
            "123",
            "true",
            "null",
        ] {
            assert_eq!(
                interpret_exit_zero(HookEvent::PostToolUse, json_payload, false),
                HookOutcome::Allow,
                "合法 JSON 不应回退为 PostToolUse 纯文本：{json_payload}"
            );
        }

        assert_eq!(
            interpret_exit_zero(
                HookEvent::PostToolUse,
                "Diff in src/lib.rs at line 3",
                false
            ),
            HookOutcome::Feedback("Diff in src/lib.rs at line 3".to_string())
        );
        assert_eq!(
            interpret_exit_zero(
                HookEvent::PreToolUse,
                "Diff in src/lib.rs at line 3",
                false
            ),
            HookOutcome::Allow
        );
        match interpret_exit_zero(HookEvent::PostToolUse, r#"{"decision":"block"#, true) {
            HookOutcome::Feedback(msg) => assert!(msg.contains("超过 32KB 采集上限已截断")),
            other => panic!("期望带截断提示的 Feedback，实际 {other:?}"),
        }

        assert_eq!(
            interpret_exit_zero(
                HookEvent::PreToolUse,
                "\u{FEFF}{\"decision\":\"block\",\"reason\":\"BOM 阻断\"}",
                false
            ),
            HookOutcome::Block("BOM 阻断".to_string())
        );
    }

    #[test]
    fn windows_scripts_preserve_exit_semantics_utf8_and_escaping() {
        let hook_using =
            build_windows_hook_script("using namespace System.IO\nWrite-Output 'ok' # trailing comment");
        assert!(hook_using.starts_with(
            "\u{FEFF}using namespace System.IO\nWrite-Output 'ok' # trailing comment\n"
        ));
        assert!(!hook_using.contains("& {"));
        assert!(
            hook_using.ends_with("$global:__hc_last_ok = $?\n$global:__hc_reached_end = $true\n")
        );

        let hook_newline = build_windows_hook_script("Write-Output 'ok'\n");
        assert!(hook_newline.starts_with("\u{FEFF}Write-Output 'ok'\n$global:__hc_last_ok = $?"));

        let hook_early_return = build_windows_hook_script(
            "using namespace System.IO\ncmd /c \"exit 1\"\nWrite-Output '{\"decision\":\"block\"}'\nreturn",
        );
        assert!(hook_early_return.starts_with("\u{FEFF}using namespace System.IO\n"));
        let sentinel_pos = hook_early_return
            .find("$global:__hc_last_ok = $?")
            .expect("应包含 $__hc_last_ok 哨兵");
        let reached_pos = hook_early_return
            .find("$global:__hc_reached_end = $true")
            .expect("应包含 $__hc_reached_end 哨兵");
        let return_pos = hook_early_return.find("return").expect("应保留 return 语句");
        assert!(return_pos < sentinel_pos);
        assert!(sentinel_pos < reached_pos);

        let wrapper = build_windows_wrapper_script(
            r"C:\Users\O'Brien\hook.ps1",
            r"C:\tmp\e'1.tmp",
            r"C:\tmp\e'1.code",
        );
        assert!(wrapper.starts_with('\u{FEFF}'));
        assert!(wrapper.contains("New-Object System.Text.UTF8Encoding($false)"));
        assert!(!wrapper.contains("[System.Text.Encoding]::UTF8"));
        assert!(!wrapper.contains("| Out-Default"));
        assert!(!wrapper.contains("$input |"));
        assert!(!wrapper.contains("powershell.exe"));
        assert!(!wrapper.contains("Parser"));
        assert!(!wrapper.contains("ExitStatementAst"));
        assert!(!wrapper.contains(".run.ps1"));
        assert!(wrapper.contains("& 'C:\\Users\\O''Brien\\hook.ps1' | ForEach-Object"));
        assert!(wrapper.contains("[Console]::Out.WriteLine($_)"));
        assert!(wrapper.contains("Out-String -Width 4096"));
        assert!(wrapper.contains("$__hc_call_ok = $?"));
        assert!(wrapper.contains("$__hc_ok = $global:__hc_last_ok"));
        assert!(wrapper.contains("$__hc_ok = $__hc_call_ok"));
        assert!(wrapper.contains("$global:__hc_reached_end"));
        assert!(wrapper.contains("$global:__hc_last_ok"));
        assert!(wrapper.contains("$global:LASTEXITCODE"));
        assert!(wrapper.contains(
            "[System.IO.File]::WriteAllText('C:\\tmp\\e''1.tmp', $__hc_code.ToString(), $__hc_utf8)"
        ));
        assert!(wrapper.contains("[System.IO.File]::Move('C:\\tmp\\e''1.tmp', 'C:\\tmp\\e''1.code')"));
        assert!(wrapper.contains("Start-Sleep -Seconds 180"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn parent_exit_with_inherited_pipe_preserves_json_block_and_kills_descendant() {
        let dir = TempDir::new("early_exit_block");
        let pid_file = dir.path().join("child.pid");
        let cmd = format!(
            "sleep 15 & echo $! > '{}'; printf '{{\"decision\":\"block\",\"reason\":\"保留阻断原因\"}}'; exit 0",
            pid_file.display()
        );

        for (event, timeout_secs) in [(HookEvent::PreToolUse, 5), (HookEvent::Stop, 1)] {
            let _ = std::fs::remove_file(&pid_file);
            let cfg = match event {
                HookEvent::PreToolUse => FileHooksConfig {
                    pre_tool_use: vec![rule("*", &cmd, Some(timeout_secs), false)],
                    ..Default::default()
                },
                HookEvent::Stop => FileHooksConfig {
                    stop: vec![rule("*", &cmd, Some(timeout_secs), false)],
                    ..Default::default()
                },
                HookEvent::PostToolUse => unreachable!(),
            };
            let input = sample_input(event, dir.path(), Some("edit_file"));
            let start = Instant::now();
            let outcome = HookRunner::new(&cfg, dir.path())
                .run(&input, &CancellationToken::new())
                .await;
            assert!(start.elapsed() < Duration::from_secs(4));
            assert_eq!(outcome, HookOutcome::Block("保留阻断原因".to_string()));
            let pid = wait_for_pid_file(&pid_file).await;
            assert!(
                wait_for_process_exit(pid).await,
                "父 Shell 提前退出后仍遗留后台进程 ({event:?})"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn parent_exit_with_inherited_pipe_cancel_kills_descendant() {
        let dir = TempDir::new("early_exit_cancel");
        let pid_file = dir.path().join("child.pid");
        let cmd = format!("sleep 20 & echo $! > '{}'; exit 0", pid_file.display());
        let cfg = FileHooksConfig {
            pre_tool_use: vec![rule("*", &cmd, Some(30), false)],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        let pid_file_wait = pid_file.clone();

        tokio::spawn(async move {
            let _ = wait_for_pid_file(&pid_file_wait).await;
            // 等待父 Shell 退出并进入阶段 2 管道收尾后再触发取消
            tokio::time::sleep(Duration::from_millis(80)).await;
            cancel_trigger.cancel();
        });

        let start = Instant::now();
        let outcome = HookRunner::new(&cfg, dir.path()).run(&input, &cancel).await;
        assert!(start.elapsed() < Duration::from_secs(2));
        assert_eq!(outcome, HookOutcome::Block("钩子执行已取消".to_string()));

        let pid = wait_for_pid_file(&pid_file).await;
        assert!(
            wait_for_process_exit(pid).await,
            "管道收尾阶段取消后后台子进程仍存活"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kill_process_group_falls_back_when_candidates_missing() {
        let mut cmd = build_shell_command("sleep 20");
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .kill_on_drop(true);
        let mut child = cmd.spawn().expect("启动测试进程组失败");
        let pid = child.id().expect("获取测试进程 PID 失败");

        kill_process_group_with_candidates(pid, &["/nonexistent/happycode_kill"]).await;
        let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
        assert!(
            wait_for_process_exit(pid).await,
            "外部 kill 不可用时回退清理未能终止进程组"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kill_process_group_falls_back_when_candidate_fails() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new("kill_fallback_fail");
        let failing_kill = dir.path().join("fake_kill.sh");
        std::fs::write(&failing_kill, "#!/bin/sh\necho 'simulated failure' >&2\nexit 1\n")
            .expect("写入假 kill 脚本失败");
        std::fs::set_permissions(&failing_kill, std::fs::Permissions::from_mode(0o755))
            .expect("设置可执行权限失败");

        let pid_file = dir.path().join("child.pid");
        let mut cmd = build_shell_command(&format!(
            "sleep 20 & echo $! > '{}'; wait",
            pid_file.display()
        ));
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .kill_on_drop(true);
        let mut child = cmd.spawn().expect("启动测试进程组失败");
        let pgid = child.id().expect("获取测试进程 PID 失败");
        let child_pid = wait_for_pid_file(&pid_file).await;

        let failing_str = failing_kill.to_string_lossy();
        kill_process_group_with_candidates(pgid, &[failing_str.as_ref()]).await;
        let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
        assert!(
            wait_for_process_exit(child_pid).await,
            "候选终止命令返回非零后回退清理未能终止后代进程"
        );
        assert!(
            wait_for_process_exit(pgid).await,
            "候选终止命令返回非零后回退清理未能终止进程组"
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_timeout_kills_process_tree_and_respects_strict() {
        let dir = TempDir::new("win_timeout");
        let pid_file = dir.path().join("child.pid");
        let marker = dir.path().join("late.marker");
        let ps_pid = escape_ps_single_quoted(&pid_file.to_string_lossy());
        let ps_marker = escape_ps_single_quoted(&marker.to_string_lossy());
        let cmd = format!(
            "$child = Start-Process -NoNewWindow -PassThru powershell -ArgumentList '-NoProfile','-Command','Start-Sleep -Seconds 15; New-Item -ItemType File -Force ''{ps_marker}'' | Out-Null'; Set-Content -Path '{ps_pid}' -Value $child.Id; Start-Sleep -Seconds 20"
        );

        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));
        let cfg_non_strict = FileHooksConfig {
            pre_tool_use: vec![rule("*", &cmd, Some(0), false)],
            ..Default::default()
        };
        match HookRunner::new(&cfg_non_strict, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Feedback(msg) => assert!(msg.contains("超过 1 秒")),
            other => panic!("期望非严格超时告警 Feedback，实际 {other:?}"),
        }
        let pid = wait_for_pid_file(&pid_file).await;
        assert!(wait_for_process_exit(pid).await, "Windows 超时后子进程树仍存活");
        assert!(!marker.exists());

        let _ = std::fs::remove_file(&pid_file);
        let cfg_strict = FileHooksConfig {
            pre_tool_use: vec![rule("*", &cmd, Some(1), true)],
            ..Default::default()
        };
        match HookRunner::new(&cfg_strict, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Block(msg) => assert!(msg.contains("超过 1 秒")),
            other => panic!("期望严格超时 Block，实际 {other:?}"),
        }
        let pid2 = wait_for_pid_file(&pid_file).await;
        assert!(wait_for_process_exit(pid2).await, "Windows 严格超时后子进程树仍存活");
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_cancellation_token_kills_process_tree_and_stops_chain() {
        let dir = TempDir::new("win_cancel");
        let pid_file = dir.path().join("child.pid");
        let marker = dir.path().join("after_cancel.marker");
        let ps_pid = escape_ps_single_quoted(&pid_file.to_string_lossy());
        let ps_marker = escape_ps_single_quoted(&marker.to_string_lossy());
        let cmd = format!(
            "$child = Start-Process -NoNewWindow -PassThru powershell -ArgumentList '-NoProfile','-Command','Start-Sleep -Seconds 20'; Set-Content -Path '{ps_pid}' -Value $child.Id; Start-Sleep -Seconds 25"
        );
        let cfg = FileHooksConfig {
            pre_tool_use: vec![
                rule("*", &cmd, Some(30), false),
                rule(
                    "*",
                    &format!("New-Item -ItemType File -Force '{ps_marker}' | Out-Null"),
                    None,
                    false,
                ),
            ],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        let pid_file_wait = pid_file.clone();

        tokio::spawn(async move {
            let _ = wait_for_pid_file(&pid_file_wait).await;
            cancel_trigger.cancel();
        });

        let outcome = HookRunner::new(&cfg, dir.path()).run(&input, &cancel).await;
        assert_eq!(outcome, HookOutcome::Block("钩子执行已取消".to_string()));
        let pid = wait_for_pid_file(&pid_file).await;
        assert!(wait_for_process_exit(pid).await, "Windows 取消后子进程树仍存活");
        assert!(!marker.exists());
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_parent_exit_with_inherited_pipe_preserves_json_block_and_kills_descendant() {
        let dir = TempDir::new("win_early_exit_block");
        let pid_file = dir.path().join("child.pid");
        let ps_pid = escape_ps_single_quoted(&pid_file.to_string_lossy());
        let cmd = format!(
            "$child = Start-Process -NoNewWindow -PassThru powershell -ArgumentList '-NoProfile','-Command','Start-Sleep -Seconds 20'; Set-Content -Path '{ps_pid}' -Value $child.Id; Write-Output '{{\"decision\":\"block\",\"reason\":\"保留阻断原因\"}}'; exit 0"
        );
        let cfg = FileHooksConfig {
            pre_tool_use: vec![rule("*", &cmd, Some(5), false)],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("edit_file"));
        let outcome = HookRunner::new(&cfg, dir.path())
            .run(&input, &CancellationToken::new())
            .await;
        assert_eq!(outcome, HookOutcome::Block("保留阻断原因".to_string()));
        let pid = wait_for_pid_file(&pid_file).await;
        assert!(
            wait_for_process_exit(pid).await,
            "Windows 脚本提前退出后后台后代仍存活"
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_parent_exit_with_inherited_pipe_cancel_kills_descendant() {
        let dir = TempDir::new("win_early_exit_cancel");
        let pid_file = dir.path().join("child.pid");
        let ps_pid = escape_ps_single_quoted(&pid_file.to_string_lossy());
        let cmd = format!(
            "$child = Start-Process -NoNewWindow -PassThru powershell -ArgumentList '-NoProfile','-Command','Start-Sleep -Seconds 20'; Set-Content -Path '{ps_pid}' -Value $child.Id; exit 0"
        );
        let cfg = FileHooksConfig {
            pre_tool_use: vec![rule("*", &cmd, Some(30), false)],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        let pid_file_wait = pid_file.clone();

        tokio::spawn(async move {
            let _ = wait_for_pid_file(&pid_file_wait).await;
            cancel_trigger.cancel();
        });

        let outcome = HookRunner::new(&cfg, dir.path()).run(&input, &cancel).await;
        assert!(
            matches!(outcome, HookOutcome::Allow | HookOutcome::Block(_)),
            "意外结果：{outcome:?}"
        );
        let pid = wait_for_pid_file(&pid_file).await;
        assert!(
            wait_for_process_exit(pid).await,
            "Windows 脚本提前退出且触发取消后后台后代仍存活"
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_native_failure_then_long_utf8_json_block_is_preserved() {
        let dir = TempDir::new("win_native_then_block");
        let reason = "禁止修改受保护的生成文件，请先完成架构评审并补齐单元测试、跨平台编码验证与回归说明文档，确认不会破坏主干构建流程、输出解析稳定性与子进程树清理保证后再重新执行本次工具调用。";
        assert!(reason.chars().count() > 80);
        let cmd = format!(
            "cmd /c \"exit 1\"; Write-Output '{{\"decision\":\"block\",\"reason\":\"{reason}\"}}'"
        );
        let cfg = FileHooksConfig {
            pre_tool_use: vec![rule("*", &cmd, Some(5), false)],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("edit_file"));
        assert_eq!(
            HookRunner::new(&cfg, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Block(reason.to_string())
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_early_return_after_native_failure_preserves_json_block() {
        let dir = TempDir::new("win_early_return_block");
        let cmd = "cmd /c \"exit 1\"\nWrite-Output '{\"decision\":\"block\",\"reason\":\"提前返回阻断\"}'\nreturn";
        let cfg = FileHooksConfig {
            pre_tool_use: vec![rule("*", cmd, Some(5), false)],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("edit_file"));
        assert_eq!(
            HookRunner::new(&cfg, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Block("提前返回阻断".to_string())
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_using_namespace_header_and_exit_2_work() {
        let dir = TempDir::new("win_using_namespace");
        let cmd_return = "using namespace System.IO\n\
                          $name = [Path]::GetFileName('a/b/ok.rs')\n\
                          cmd /c \"exit 1\"\n\
                          Write-Output ('{\"decision\":\"block\",\"reason\":\"' + $name + '\"}')\n\
                          return";
        let cfg_return = FileHooksConfig {
            pre_tool_use: vec![rule("*", cmd_return, Some(5), false)],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("edit_file"));
        assert_eq!(
            HookRunner::new(&cfg_return, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Block("ok.rs".to_string())
        );

        let cmd_exit2 = "using namespace System.IO\n\
                         [Console]::Error.WriteLine([Path]::GetFileName('a/b/blocked.rs'))\n\
                         exit 2";
        let cfg_exit2 = FileHooksConfig {
            pre_tool_use: vec![rule("*", cmd_exit2, Some(5), false)],
            ..Default::default()
        };
        assert_eq!(
            HookRunner::new(&cfg_exit2, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Block("blocked.rs".to_string())
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_explicit_exit_2_blocks_with_utf8_stderr() {
        let dir = TempDir::new("win_exit2");
        let cmd = "[Console]::Error.WriteLine('明确退出码2阻断：禁止执行'); exit 2";
        let cfg = FileHooksConfig {
            pre_tool_use: vec![rule("*", cmd, Some(5), false)],
            ..Default::default()
        };
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));
        assert_eq!(
            HookRunner::new(&cfg, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Block("明确退出码2阻断：禁止执行".to_string())
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_trailing_native_failure_respects_strict_flag() {
        let dir = TempDir::new("win_trailing_fail");
        let cmd = r#"cmd /c "exit 1""#;
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));

        let cfg_non_strict = FileHooksConfig {
            pre_tool_use: vec![rule("*", cmd, Some(5), false)],
            ..Default::default()
        };
        match HookRunner::new(&cfg_non_strict, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Feedback(msg) => assert!(msg.contains("exit_code: 1")),
            other => panic!("期望非严格告警 Feedback，实际 {other:?}"),
        }

        let cfg_strict = FileHooksConfig {
            pre_tool_use: vec![rule("*", cmd, Some(5), true)],
            ..Default::default()
        };
        match HookRunner::new(&cfg_strict, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Block(msg) => assert!(msg.contains("exit_code: 1")),
            other => panic!("期望严格 Block，实际 {other:?}"),
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_dynamic_scriptblock_exit_2_and_bare_exit_preserve_semantics() {
        let dir = TempDir::new("win_dynamic_exit2");
        let input = sample_input(HookEvent::PreToolUse, dir.path(), Some("bash"));

        let cfg_dynamic = FileHooksConfig {
            pre_tool_use: vec![rule(
                "*",
                "& ([scriptblock]::Create('exit 2'))",
                Some(5),
                false,
            )],
            ..Default::default()
        };
        match HookRunner::new(&cfg_dynamic, dir.path())
            .run(&input, &CancellationToken::new())
            .await
        {
            HookOutcome::Block(msg) => assert!(msg.contains("退出码 2")),
            other => panic!("期望动态脚本块 exit 2 返回 Block，实际 {other:?}"),
        }

        let cfg_bare_exit = FileHooksConfig {
            pre_tool_use: vec![rule(
                "*",
                "cmd /c \"exit 1\"\nWrite-Output '{\"decision\":\"block\",\"reason\":\"无参exit阻断\"}'\nexit",
                Some(5),
                false,
            )],
            ..Default::default()
        };
        assert_eq!(
            HookRunner::new(&cfg_bare_exit, dir.path())
                .run(&input, &CancellationToken::new())
                .await,
            HookOutcome::Block("无参exit阻断".to_string())
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn large_stdin_and_stdout_do_not_deadlock_and_cap_capture() {
        let dir = TempDir::new("cap");
        let cfg = FileHooksConfig {
            post_tool_use: vec![rule(
                "bash",
                "head -c 65536 /dev/zero | tr '\\0' 'x'",
                Some(5),
                false,
            )],
            ..Default::default()
        };
        let mut input = sample_input(HookEvent::PostToolUse, dir.path(), Some("bash"));
        // 传入远超管道缓冲区（64KB）的 payload，且钩子完全不读取 stdin
        input.tool_output = Some("y".repeat(128 * 1024));

        let outcome = HookRunner::new(&cfg, dir.path())
            .run(&input, &CancellationToken::new())
            .await;
        match outcome {
            HookOutcome::Feedback(msg) => {
                assert!(msg.contains("超过 32KB 采集上限已截断"));
                assert!(msg.len() <= MAX_STREAM_CAPTURE_BYTES + TRUNCATION_NOTICE.len() + 16);
                assert!(msg.starts_with("xxxx"));
            }
            other => panic!("期望限流 Feedback，实际 {other:?}"),
        }
    }
}
