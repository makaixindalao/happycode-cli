//! 基础设施层：工具调用与结束阶段的确定性本地命令生命周期钩子引擎。
#![allow(dead_code)]

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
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

#[derive(Debug, Deserialize)]
struct HookJsonResponse {
    #[serde(default)]
    decision: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    feedback: Option<String>,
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
        let rules = self.rules_for(input.event);
        let matched: Vec<&CompiledHookRule> = rules
            .iter()
            .filter(|rule| rule.matcher.matches(input.event, input.tool_name.as_deref()))
            .collect();
        if matched.is_empty() {
            return HookOutcome::Allow;
        }

        let payload: Arc<[u8]> = match serde_json::to_vec(input) {
            Ok(bytes) => bytes.into(),
            Err(err) => {
                tracing::warn!(
                    event = %input.event.as_str(),
                    error = %err,
                    "序列化 HookInput 失败，已跳过本轮钩子"
                );
                return HookOutcome::Allow;
            }
        };

        let mut feedbacks = Vec::new();
        for rule in matched {
            if cancel.is_cancelled() {
                return HookOutcome::Block("钩子执行已取消".to_string());
            }

            match self
                .run_single(input.event, rule, Arc::clone(&payload), cancel)
                .await
            {
                HookOutcome::Allow => {}
                HookOutcome::Feedback(msg) => {
                    let trimmed = msg.trim();
                    if !trimmed.is_empty() {
                        feedbacks.push(trimmed.to_string());
                    }
                }
                HookOutcome::Block(reason) => {
                    return HookOutcome::Block(reason);
                }
            }
        }

        if feedbacks.is_empty() {
            HookOutcome::Allow
        } else {
            HookOutcome::Feedback(feedbacks.join("\n\n"))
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
    ) -> HookOutcome {
        let mut cmd = build_shell_command(&rule.command);
        cmd.current_dir(&self.work_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        // Unix 下放入独立进程组，便于超时或取消时可靠清理整个子进程树
        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => {
                let msg = format!("启动钩子命令失败：{err}");
                return handle_hook_failure(event, rule, msg);
            }
        };

        let pid = child.id();
        // 并发写入 stdin 后立即关闭管道，避免大 payload 在子进程不读 stdin 时产生死锁
        let stdin_task = child.stdin.take().map(|mut stdin| {
            tokio::spawn(async move {
                let _ = stdin.write_all(&payload).await;
                let _ = stdin.flush().await;
                drop(stdin);
            })
        });
        let stdout_task = child
            .stdout
            .take()
            .map(|pipe| tokio::spawn(read_stream_capped(pipe, MAX_STREAM_CAPTURE_BYTES)));
        let stderr_task = child
            .stderr
            .take()
            .map(|pipe| tokio::spawn(read_stream_capped(pipe, MAX_STREAM_CAPTURE_BYTES)));

        let status = tokio::select! {
            wait_res = child.wait() => {
                match wait_res {
                    Ok(status) => status,
                    Err(err) => {
                        abort_task(stdin_task);
                        abort_task(stdout_task);
                        abort_task(stderr_task);
                        let msg = format!("等待钩子退出失败：{err}");
                        return handle_hook_failure(event, rule, msg);
                    }
                }
            }
            _ = tokio::time::sleep(Duration::from_secs(rule.timeout_secs)) => {
                terminate_process_tree(pid, &mut child).await;
                abort_task(stdin_task);
                abort_task(stdout_task);
                abort_task(stderr_task);
                let msg = format!("钩子执行超过 {} 秒已强制终止", rule.timeout_secs);
                return handle_hook_failure(event, rule, msg);
            }
            _ = cancel.cancelled() => {
                terminate_process_tree(pid, &mut child).await;
                abort_task(stdin_task);
                abort_task(stdout_task);
                abort_task(stderr_task);
                return HookOutcome::Block("钩子执行已取消".to_string());
            }
        };

        abort_task(stdin_task);
        let (stdout_bytes, stdout_capped) = drain_reader(stdout_task).await;
        let (stderr_bytes, stderr_capped) = drain_reader(stderr_task).await;

        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);

        match status.code() {
            Some(0) => interpret_exit_zero(event, &stdout, stdout_capped),
            Some(2) => {
                let reason = format_stream_output(&stderr, stderr_capped)
                    .or_else(|| format_stream_output(&stdout, stdout_capped))
                    .unwrap_or_else(|| {
                        format!(
                            "钩子 ({}) 以退出码 2 阻断：{}",
                            event.as_str(),
                            rule.command
                        )
                    });
                HookOutcome::Block(reason)
            }
            Some(code) => {
                let detail = format_stream_output(&stderr, stderr_capped)
                    .or_else(|| format_stream_output(&stdout, stdout_capped));
                let msg = match detail {
                    Some(text) => format!("钩子执行失败（exit_code: {code}）：{text}"),
                    None => format!("钩子执行失败（exit_code: {code}）"),
                };
                handle_hook_failure(event, rule, msg)
            }
            None => {
                let detail = format_stream_output(&stderr, stderr_capped)
                    .or_else(|| format_stream_output(&stdout, stdout_capped));
                let msg = match detail {
                    Some(text) => format!("钩子进程被信号终止：{text}"),
                    None => "钩子进程被信号终止".to_string(),
                };
                handle_hook_failure(event, rule, msg)
            }
        }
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

fn interpret_exit_zero(event: HookEvent, stdout: &str, stdout_capped: bool) -> HookOutcome {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return HookOutcome::Allow;
    }

    if !stdout_capped && let Ok(resp) = serde_json::from_str::<HookJsonResponse>(trimmed) {
        if resp
            .decision
            .as_deref()
            .is_some_and(|d| d.trim().eq_ignore_ascii_case("block"))
        {
            let reason = resp
                .reason
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("钩子 ({}) 返回 decision=block 阻断执行", event.as_str()));
            return HookOutcome::Block(reason);
        }
        if let Some(feedback) = resp
            .feedback
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return HookOutcome::Feedback(feedback.to_string());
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

fn handle_hook_failure(event: HookEvent, rule: &CompiledHookRule, message: String) -> HookOutcome {
    tracing::warn!(
        event = %event.as_str(),
        command = %rule.command,
        strict = rule.strict,
        "{message}"
    );
    if rule.strict {
        HookOutcome::Block(message)
    } else {
        HookOutcome::Feedback(format!("[hook 告警] {message}"))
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

async fn drain_reader(task: Option<tokio::task::JoinHandle<(Vec<u8>, bool)>>) -> (Vec<u8>, bool) {
    let Some(handle) = task else {
        return (Vec::new(), false);
    };
    let abort_handle = handle.abort_handle();
    match tokio::time::timeout(PIPE_DRAIN_TIMEOUT, handle).await {
        Ok(Ok(res)) => res,
        _ => {
            abort_handle.abort();
            (Vec::new(), false)
        }
    }
}

#[cfg(unix)]
fn build_shell_command(command: &str) -> Command {
    let mut cmd = Command::new("/bin/bash");
    cmd.arg("-c").arg(command);
    cmd
}

#[cfg(windows)]
fn build_shell_command(command: &str) -> Command {
    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-Command", command]);
    cmd
}

async fn terminate_process_tree(pid: Option<u32>, child: &mut Child) {
    if let Some(pid) = pid {
        #[cfg(unix)]
        {
            let _ = Command::new("kill")
                .args(["-9", &format!("-{pid}")])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
        #[cfg(windows)]
        {
            let _ = Command::new("taskkill")
                .args(["/T", "/F", "/PID", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
    }
    let _ = child.kill().await;
    let _ = tokio::time::timeout(PIPE_DRAIN_TIMEOUT, child.wait()).await;
}

/// 边读边限制内存占用并持续排空管道，避免子进程阻塞在写管道或爆内存。
async fn read_stream_capped<R: AsyncRead + Unpin>(mut reader: R, limit: usize) -> (Vec<u8>, bool) {
    let mut captured = Vec::new();
    let mut truncated = false;
    let mut buf = [0u8; 4096];

    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if captured.len() < limit {
                    let remaining = limit - captured.len();
                    let take = n.min(remaining);
                    captured.extend_from_slice(&buf[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
        }
    }

    (captured, truncated)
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
            let alive = Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await
                .is_ok_and(|s| s.success());
            if !alive {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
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
