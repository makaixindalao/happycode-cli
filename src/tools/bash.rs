use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::VecDeque;
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::output::{
    format_archive_notice, format_large_output_with_meta, spill_archive, truncate_head_tail,
};
use super::{MAX_OUTPUT_BYTES, ToolBox};
use crate::config_file::SandboxMode;
use crate::sandbox::SandboxStatus;

/// 始终从子进程环境中剔除的 LLM API 密钥环境变量（防子命令或提示注入窃取主代理凭据）
const STRIPPED_LLM_ENV_VARS: &[&str] = &[
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENCODE_API_KEY",
    "LLM_API_KEY",
];

/// 禁网沙箱下同步剔除的代理与宿主控制套接字环境变量
const STRIPPED_NET_ENV_VARS: &[&str] = &[
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "SSH_AUTH_SOCK",
    "DOCKER_HOST",
];

/// 命令执行超时与单流内存采集上限（2MB，同时保留头部与尾部滑动缓冲）
const DEFAULT_BASH_TIMEOUT_SECS: u64 = 60;
const MAX_BASH_TIMEOUT_SECS: u64 = 600;
const MAX_STREAM_CAPTURE_BYTES: usize = 2 * 1024 * 1024;
const STREAM_HEAD_PERCENT: usize = 35;
const PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(1);

#[derive(Deserialize)]
struct BashArgs {
    command: String,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

/// 生成 `bash` 工具在触发审批时的执行前摘要（只解析不执行）
pub(super) fn preview_bash(arguments_json: &str) -> Option<String> {
    let args: BashArgs = serde_json::from_str(arguments_json).ok()?;
    let command = args.command.trim();
    if command.is_empty() {
        return None;
    }

    let timeout = args
        .timeout_secs
        .unwrap_or(DEFAULT_BASH_TIMEOUT_SECS)
        .clamp(1, MAX_BASH_TIMEOUT_SECS);
    Some(format!("执行命令：{command}（超时 {timeout} 秒）"))
}

use std::sync::atomic::{AtomicBool, Ordering};
const TERMINATED: &str = "已强制终止";
const INTERRUPTED: &str = "可能已部分生效";

impl ToolBox {
    /// 构造受当前 `ProcessSandbox` 与 `SandboxPolicy` 约束的 Shell 命令（前台 `bash` 与后台 `bash_bg` 共用）。
    pub(super) fn build_sandboxed_shell_command(&self, command: &str) -> Result<Command> {
        let mut cmd = self
            .sandbox
            .wrap_shell_command(command, &self.sandbox_policy)?;
        cmd.current_dir(&self.root)
            // 子命令不接终端：否则交互式命令会抢走主程序的键盘输入，
            // 或把终端属性改坏（表现为后续退格删字异常）
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        // Unix 下将子进程放进独立进程组，超时或中断时可一并清理整个进程树（防孤儿进程残留）
        #[cfg(unix)]
        cmd.process_group(0);

        for var in STRIPPED_LLM_ENV_VARS {
            cmd.env_remove(var);
        }
        if self.sandbox_policy.mode != SandboxMode::Off && self.sandbox_policy.needs_unshare_net() {
            for var in STRIPPED_NET_ENV_VARS {
                cmd.env_remove(var);
            }
        }

        Ok(cmd)
    }

    /// 根据当前沙箱状态、模式与命令输出判定是否应附带独立 `[沙箱提示]`（不污染 `capture_notes`）。
    pub(super) fn sandbox_hint(&self, stdout: &str, stderr: &str) -> Option<&'static str> {
        if self.sandbox_policy.mode == SandboxMode::Off
            || !matches!(self.sandbox.status(), SandboxStatus::Active { .. })
        {
            return None;
        }
        sandbox_hint_for_policy(self.sandbox_policy.mode, self.sandbox_policy.allow_network, stdout, stderr)
    }

    pub(super) async fn exec_bash(
        &self,
        arguments_json: &str,
        cancel: &CancellationToken,
    ) -> Result<String> {
        let args: BashArgs =
            serde_json::from_str(arguments_json).context("bash 参数 JSON 格式无效")?;

        let command = args.command.trim();
        if command.is_empty() {
            bail!("command 不能为空");
        }
        if cancel.is_cancelled() {
            bail!("命令已被用户中断");
        }

        let timeout_secs = args
            .timeout_secs
            .unwrap_or(DEFAULT_BASH_TIMEOUT_SECS)
            .clamp(1, MAX_BASH_TIMEOUT_SECS);

        let mut cmd = self.build_sandboxed_shell_command(command)?;
        let mut child = cmd
            .spawn()
            .with_context(|| format!("启动 Shell 命令失败: {command}"))?;

        let pid = child.id();
        let stdout_pipe = child.stdout.take().context("无法捕获 stdout")?;
        let stderr_pipe = child.stderr.take().context("无法捕获 stderr")?;

        let stdout_buf = Arc::new(Mutex::new(StreamHeadTailBuffer::new(
            MAX_STREAM_CAPTURE_BYTES,
        )));
        let stderr_buf = Arc::new(Mutex::new(StreamHeadTailBuffer::new(
            MAX_STREAM_CAPTURE_BYTES,
        )));
        let stdout_done = Arc::new(AtomicBool::new(false));
        let stderr_done = Arc::new(AtomicBool::new(false));

        let mut stdout_task = tokio::spawn(pump_stream_head_tail(
            stdout_pipe,
            Arc::clone(&stdout_buf),
            Arc::clone(&stdout_done),
        ));
        let mut stderr_task = tokio::spawn(pump_stream_head_tail(
            stderr_pipe,
            Arc::clone(&stderr_buf),
            Arc::clone(&stderr_done),
        ));

        let ending = tokio::select! {
            wait_res = child.wait() => {
                match wait_res {
                    Ok(status) => Ending::Exited(status),
                    Err(err) => {
                        abort_and_join(&mut stdout_task).await;
                        abort_and_join(&mut stderr_task).await;
                        return Err(err).context("等待命令结束失败");
                    }
                }
            }
            _ = tokio::time::sleep(Duration::from_secs(timeout_secs)) => Ending::TimedOut,
            _ = cancel.cancelled() => Ending::Cancelled,
        };
        if !matches!(ending, Ending::Exited(_)) {
            terminate_process_tree(pid, &mut child).await;
        }
        // 命令留下的后台进程会一直占着管道，给短暂收尾时间；超时则停止采集并让读取任务后台排空，
        // 避免关闭管道读端导致后台子进程收到 SIGPIPE 提前退出
        let stdout_timed_out = drain_or_detach(&mut stdout_task, &stdout_done, PIPE_DRAIN_TIMEOUT).await;
        let stderr_timed_out = drain_or_detach(&mut stderr_task, &stderr_done, PIPE_DRAIN_TIMEOUT).await;

        let stdout = stdout_buf
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_text(MAX_STREAM_CAPTURE_BYTES);
        let stderr = stderr_buf
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_text(MAX_STREAM_CAPTURE_BYTES);

        let mut capture_notes = Vec::new();
        if stdout.dropped_bytes > 0 {
            capture_notes.push(format!(
                "stdout 超过单流 {MAX_STREAM_CAPTURE_BYTES} 字节上限，已丢弃中间约 {} 字节，仅保留头尾",
                stdout.dropped_bytes
            ));
        }
        if stderr.dropped_bytes > 0 {
            capture_notes.push(format!(
                "stderr 超过单流 {MAX_STREAM_CAPTURE_BYTES} 字节上限，已丢弃中间约 {} 字节，仅保留头尾",
                stderr.dropped_bytes
            ));
        }
        if stdout_timed_out || stderr_timed_out {
            capture_notes.push(
                "命令留下的后台进程仍在运行，它之后的输出不会出现在这里".to_string(),
            );
        }
        let capture_note = (!capture_notes.is_empty()).then(|| capture_notes.join("；"));

        let stdout_nonempty = !stdout.text.trim().is_empty();
        let stderr_nonempty = !stderr.text.trim().is_empty();

        let status = match ending {
            Ending::Exited(status) => status,
            Ending::TimedOut | Ending::Cancelled => {
                let mut partial = String::new();
                if stdout_nonempty {
                    partial.push_str(&stdout.text);
                    if !stdout.text.ends_with('\n') {
                        partial.push('\n');
                    }
                }
                if stderr_nonempty {
                    partial.push_str("[stderr]\n");
                    partial.push_str(&stderr.text);
                    if !stderr.text.ends_with('\n') {
                        partial.push('\n');
                    }
                }
                let partial = partial.trim_end();
                let so_far = if partial.is_empty() {
                    String::new()
                } else {
                    format!(
                        "\n此前的输出：\n{}",
                        format_large_output_with_meta(
                            "bash",
                            partial,
                            MAX_OUTPUT_BYTES,
                            self.outputs_dir.as_deref(),
                            capture_note.as_deref(),
                        )
                    )
                };
                match ending {
                    Ending::TimedOut => {
                        bail!("命令执行超过 {timeout_secs} 秒{TERMINATED}：{command}{so_far}")
                    }
                    Ending::Cancelled => {
                        bail!("命令执行到一半被用户中断，{INTERRUPTED}{so_far}")
                    }
                    Ending::Exited(_) => unreachable!(),
                }
            }
        };

        let exit_desc = match status.code() {
            Some(code) => format!("exit_code: {code}"),
            None => "exit_code: (被信号终止)".to_string(),
        };
        let hint = (!status.success())
            .then(|| self.sandbox_hint(&stdout.text, &stderr.text))
            .flatten();

        let mut rendered = if !stdout_nonempty && !stderr_nonempty {
            let empty_out = format!("{exit_desc}\n(无输出)");
            format_large_output_with_meta(
                "bash",
                &empty_out,
                MAX_OUTPUT_BYTES,
                self.outputs_dir.as_deref(),
                capture_note.as_deref(),
            )
        } else {
            let mut combined = String::new();
            combined.push_str(&exit_desc);
            combined.push('\n');
            if stdout_nonempty {
                combined.push_str(&stdout.text);
                if !stdout.text.ends_with('\n') {
                    combined.push('\n');
                }
            }
            if stderr_nonempty {
                combined.push_str("[stderr]\n");
                combined.push_str(&stderr.text);
                if !stderr.text.ends_with('\n') {
                    combined.push('\n');
                }
            }

            let combined_trimmed = combined.trim_end();

            // 双流同时非空且合并后超出展示上限时，为两个流分别分配展示预算并各自保留头尾，
            // 避免大 stderr 把 stdout 末尾的关键失败摘要挤出视野；合并文本仍统一落盘一份归档。
            if stdout_nonempty && stderr_nonempty && combined_trimmed.len() > MAX_OUTPUT_BYTES {
                let saved_path =
                    spill_archive("bash", combined_trimmed, self.outputs_dir.as_deref());
                let stdout_body = stdout.text.trim_end();
                let stderr_body = stderr.text.trim_end();
                let content_budget = MAX_OUTPUT_BYTES.saturating_sub(exit_desc.len() + 32);
                let half = content_budget / 2;
                let (stdout_budget, stderr_budget) = if stdout_body.len() <= half {
                    (
                        stdout_body.len(),
                        content_budget.saturating_sub(stdout_body.len()),
                    )
                } else if stderr_body.len() <= half {
                    (
                        content_budget.saturating_sub(stderr_body.len()),
                        stderr_body.len(),
                    )
                } else {
                    (half, content_budget.saturating_sub(half))
                };

                let stdout_view = truncate_head_tail(stdout_body, stdout_budget);
                let stderr_view = truncate_head_tail(stderr_body, stderr_budget);
                let archive_notice =
                    format_archive_notice(saved_path.as_deref(), capture_note.as_deref());

                format!(
                    "{exit_desc}\n{stdout_view}\n[stderr]\n{stderr_view}\n... [{archive_notice}] ..."
                )
            } else {
                format_large_output_with_meta(
                    "bash",
                    combined_trimmed,
                    MAX_OUTPUT_BYTES,
                    self.outputs_dir.as_deref(),
                    capture_note.as_deref(),
                )
            }
        };

        if let Some(hint) = hint {
            rendered.push_str("\n[沙箱提示] ");
            rendered.push_str(hint);
        }

        Ok(rendered)
    }
}

enum Ending {
    Exited(ExitStatus),
    TimedOut,
    Cancelled,
}

/// 根据沙箱模式与输出特征生成精确的失败提示（供前台 `bash` 与后台 `bg_status` 复用）
fn sandbox_hint_for_policy(
    mode: SandboxMode,
    allow_network: bool,
    stdout: &str,
    stderr: &str,
) -> Option<&'static str> {
    if mode == SandboxMode::Off {
        return None;
    }

    let stderr_lower = stderr.to_ascii_lowercase();
    let stdout_lower = stdout.to_ascii_lowercase();
    let any_stream = |pred: fn(&str) -> bool| pred(&stderr_lower) || pred(&stdout_lower);

    let net_hit = any_stream(has_network_block_signature);
    let write_hit = any_stream(has_write_block_signature);
    let eperm_hit = any_stream(has_eperm_signature);

    match mode {
        SandboxMode::ReadOnly => (net_hit || write_hit || eperm_hit).then_some(
            "当前处于 Plan 只读沙箱，禁止写入与联网；如需修改或联网请按 Tab 或 `/mode build` 切回 Build 模式",
        ),
        SandboxMode::WorkspaceWrite if !allow_network => {
            if net_hit {
                Some(
                    "当前沙箱默认禁止访问外网（allow_network = false）；如需执行 npm install / cargo / git push 等联网命令，可通过 `/config` 开启沙箱联网或在 config.toml 的 [sandbox] 中设置 allow_network = true",
                )
            } else if write_hit {
                Some(
                    "当前沙箱仅允许写入工作区与少量构建缓存；如需写入其他目录，请在 config.toml 的 [sandbox] 中配置 extra_writable",
                )
            } else if eperm_hit {
                Some(
                    "当前沙箱默认禁止访问外网（allow_network = false）且仅允许写入工作区与少量构建缓存（并保护敏感凭据与 .git 配置）；如需联网可通过 `/config` 开启或设置 allow_network = true，如需写入其他目录请在 config.toml 的 [sandbox] 中配置 extra_writable",
                )
            } else {
                None
            }
        }
        SandboxMode::WorkspaceWrite => (write_hit || eperm_hit).then_some(
            "当前沙箱仅允许写入工作区与少量构建缓存（并保护敏感凭据与 .git 配置）；如需写入其他目录，请在 config.toml 的 [sandbox] 中配置 extra_writable",
        ),
        SandboxMode::Off => None,
    }
}

fn has_network_block_signature(lower: &str) -> bool {
    const PHRASES: &[&str] = &[
        "could not resolve host",
        "temporary failure in name resolution",
        "failed to lookup address",
        "network is unreachable",
        "nodename nor servname provided",
    ];
    PHRASES.iter().any(|p| lower.contains(p))
        || contains_ascii_word(lower, "enotfound")
        || contains_ascii_word(lower, "eai_again")
}

fn has_write_block_signature(lower: &str) -> bool {
    lower.contains("read-only file system") || contains_ascii_word(lower, "erofs")
}

fn has_eperm_signature(lower: &str) -> bool {
    lower.contains("operation not permitted") || contains_ascii_word(lower, "eperm")
}

/// ASCII 词边界匹配：避免 `eperm` 误命中 `usePermission` / `filePermission` 等标识符
fn contains_ascii_word(haystack_lower: &str, word_lower: &str) -> bool {
    if word_lower.is_empty() {
        return false;
    }
    let bytes = haystack_lower.as_bytes();
    let mut search_from = 0;
    while let Some(rel) = haystack_lower[search_from..].find(word_lower) {
        let start = search_from + rel;
        let end = start + word_lower.len();
        let left_ok = start == 0 || !is_ascii_word_byte(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ascii_word_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        search_from = start + 1;
    }
    false
}

fn is_ascii_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}
pub(super) async fn kill_process_tree_by_pid(pid: u32) {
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

pub(super) async fn terminate_process_tree(pid: Option<u32>, child: &mut tokio::process::Child) {
    if let Some(pid) = pid {
        kill_process_tree_by_pid(pid).await;
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

async fn abort_and_join(task: &mut JoinHandle<()>) {
    task.abort();
    let _ = task.await;
}

/// 等待管道任务收尾；若超时则标记停止采集并分离任务继续排空，返回是否超时。
async fn drain_or_detach(
    task: &mut JoinHandle<()>,
    stop_capture: &AtomicBool,
    timeout: Duration,
) -> bool {
    if tokio::time::timeout(timeout, &mut *task).await.is_err() {
        stop_capture.store(true, Ordering::Release);
        true
    } else {
        false
    }
}

/// 单流 Head + Tail 采集结果（编码后严格不超过单流字节上限）
pub(super) struct CapturedText {
    pub(super) text: String,
    pub(super) dropped_bytes: u64,
}

/// 线程安全的单流 Head + Tail 缓冲区：边读边留头部 35% + 滚动尾部 65%，支持超时快照
pub(super) struct StreamHeadTailBuffer {
    head_limit: usize,
    tail_limit: usize,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    dropped_bytes: u64,
}

impl StreamHeadTailBuffer {
    pub(super) fn new(limit: usize) -> Self {
        let head_limit = ((limit as u128) * (STREAM_HEAD_PERCENT as u128) / 100) as usize;
        let tail_limit = limit.saturating_sub(head_limit);
        Self {
            head_limit,
            tail_limit,
            head: Vec::new(),
            tail: VecDeque::new(),
            dropped_bytes: 0,
        }
    }

    fn push(&mut self, mut slice: &[u8]) {
        if self.head.len() < self.head_limit {
            let take = slice.len().min(self.head_limit - self.head.len());
            self.head.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
        }
        if slice.is_empty() {
            return;
        }
        if self.tail_limit == 0 {
            self.dropped_bytes = self.dropped_bytes.saturating_add(slice.len() as u64);
            return;
        }
        if slice.len() >= self.tail_limit {
            let drop_now = self.tail.len() + (slice.len() - self.tail_limit);
            self.dropped_bytes = self.dropped_bytes.saturating_add(drop_now as u64);
            self.tail.clear();
            self.tail
                .extend(slice[slice.len() - self.tail_limit..].iter().copied());
        } else {
            let overflow = (self.tail.len() + slice.len()).saturating_sub(self.tail_limit);
            if overflow > 0 {
                self.tail.drain(..overflow);
                self.dropped_bytes = self.dropped_bytes.saturating_add(overflow as u64);
            }
            self.tail.extend(slice.iter().copied());
        }
    }

    pub(super) fn take_text(&mut self, limit: usize) -> CapturedText {
        let head = std::mem::take(&mut self.head);
        let tail = std::mem::take(&mut self.tail);
        let dropped = std::mem::take(&mut self.dropped_bytes);
        encode_head_tail_capped(&head, &tail, dropped, limit)
    }
}

async fn pump_stream_head_tail<R: AsyncRead + Unpin>(
    mut reader: R,
    target: Arc<Mutex<StreamHeadTailBuffer>>,
    stop_capture: Arc<AtomicBool>,
) {
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if !stop_capture.load(Ordering::Acquire) {
                    target
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(&buf[..n]);
                }
            }
        }
    }
}

/// 将原始 head/tail 字节安全解码为 UTF-8，确保最终编码字节数严格不超过 `limit`。
fn encode_head_tail_capped(
    head: &[u8],
    tail: &VecDeque<u8>,
    mut dropped_bytes: u64,
    limit: usize,
) -> CapturedText {
    let (tail_a, tail_b) = tail.as_slices();
    if dropped_bytes == 0 {
        let mut bytes = Vec::with_capacity(head.len() + tail.len());
        bytes.extend_from_slice(head);
        bytes.extend_from_slice(tail_a);
        bytes.extend_from_slice(tail_b);
        let decoded = String::from_utf8_lossy(&bytes).into_owned();
        if decoded.len() <= limit {
            return CapturedText {
                text: decoded,
                dropped_bytes: 0,
            };
        }
        // 含非法 UTF-8 字节经替换膨胀后超过 `limit`，继续按头尾收紧并记录丢弃字节
        let head_budget = ((limit as u128) * (STREAM_HEAD_PERCENT as u128) / 100) as usize;
        let tail_budget = limit.saturating_sub(head_budget);
        let split_at = decoded.floor_char_boundary(head_budget.min(decoded.len()));
        let tail_start = decoded
            .ceil_char_boundary(decoded.len().saturating_sub(tail_budget).max(split_at));
        let mut fallback_tail = VecDeque::new();
        fallback_tail.extend(decoded.as_bytes()[tail_start..].iter().copied());
        dropped_bytes = (tail_start.saturating_sub(split_at)) as u64;
        return encode_head_tail_capped(
            &decoded.as_bytes()[..split_at],
            &fallback_tail,
            dropped_bytes,
            limit,
        );
    }

    let mut tail_bytes = Vec::with_capacity(tail.len());
    tail_bytes.extend_from_slice(tail_a);
    tail_bytes.extend_from_slice(tail_b);
    // 丢弃滑动窗口头部可能被截断的 UTF-8 续字节，避免产生乱码替换符
    let tail_offset = tail_bytes
        .iter()
        .position(|&b| (b & 0b1100_0000) != 0b1000_0000)
        .unwrap_or(tail_bytes.len());
    dropped_bytes = dropped_bytes.saturating_add(tail_offset as u64);

    let head_owned = String::from_utf8_lossy(head).into_owned();
    let tail_owned = String::from_utf8_lossy(&tail_bytes[tail_offset..]).into_owned();
    let mut head_str = head_owned.as_str();
    let mut tail_str = tail_owned.as_str();

    let build_marker = |dropped: u64, head_s: &str| -> String {
        let prefix = if !head_s.is_empty() && !head_s.ends_with('\n') {
            "\n"
        } else {
            ""
        };
        format!("{prefix}... (流中间已丢弃约 {dropped} 字节，单流上限 {limit} 字节) ...\n")
    };

    // 最多迭代三次以吸收 marker 数字位数变化带来的字节差
    for _ in 0..3 {
        let marker = build_marker(dropped_bytes, head_str);
        if marker.len() >= limit {
            let cut = marker.floor_char_boundary(limit);
            return CapturedText {
                text: marker[..cut].to_string(),
                dropped_bytes,
            };
        }
        let body_budget = limit - marker.len();
        if head_str.len() + tail_str.len() <= body_budget {
            let mut out = String::with_capacity(head_str.len() + marker.len() + tail_str.len());
            out.push_str(head_str);
            out.push_str(&marker);
            out.push_str(tail_str);
            return CapturedText {
                text: out,
                dropped_bytes,
            };
        }

        let head_budget = ((body_budget as u128) * (STREAM_HEAD_PERCENT as u128) / 100) as usize;
        let tail_budget = body_budget.saturating_sub(head_budget);
        let new_head_end = head_str.floor_char_boundary(head_budget.min(head_str.len()));
        let new_tail_start = tail_str.ceil_char_boundary(tail_str.len().saturating_sub(tail_budget));
        let extra_drop = (head_str.len() - new_head_end) + new_tail_start;
        head_str = &head_str[..new_head_end];
        tail_str = &tail_str[new_tail_start..];
        dropped_bytes = dropped_bytes.saturating_add(extra_drop as u64);
    }

    let marker = build_marker(dropped_bytes, head_str);
    let body_budget = limit.saturating_sub(marker.len());
    let head_end = head_str.floor_char_boundary((body_budget / 2).min(head_str.len()));
    let tail_keep = body_budget.saturating_sub(head_end);
    let tail_start = tail_str.ceil_char_boundary(tail_str.len().saturating_sub(tail_keep));
    let mut out = String::with_capacity(limit);
    out.push_str(&head_str[..head_end]);
    out.push_str(&marker);
    out.push_str(&tail_str[tail_start..]);
    if out.len() > limit {
        out.truncate(out.floor_char_boundary(limit));
    }
    CapturedText {
        text: out,
        dropped_bytes,
    }
}

#[cfg(test)]
pub(super) async fn read_stream_head_tail<R: AsyncRead + Unpin>(
    reader: R,
    limit: usize,
) -> CapturedText {
    let buf = Arc::new(Mutex::new(StreamHeadTailBuffer::new(limit)));
    pump_stream_head_tail(reader, Arc::clone(&buf), Arc::new(AtomicBool::new(false))).await;
    buf.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take_text(limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::SandboxPolicy;
    use std::collections::BTreeSet;
    use std::ffi::OsStr;

    #[test]
    fn contains_ascii_word_avoids_identifier_false_positives() {
        assert!(!contains_ascii_word("usepermission failed", "eperm"));
        assert!(!contains_ascii_word("filepermission denied", "eperm"));
        assert!(!contains_ascii_word("foo_eperm_bar", "eperm"));
        assert!(contains_ascii_word("eperm: operation not permitted", "eperm"));
        assert!(contains_ascii_word("error (eperm) on socket", "eperm"));
        assert!(contains_ascii_word("usepermission\nerrno=eperm", "eperm"));
    }

    #[test]
    fn sandbox_hint_distinguishes_readonly_network_write_and_allow_network() {
        // 标识符中包含 eperm 子串绝不误报
        assert_eq!(
            sandbox_hint_for_policy(
                SandboxMode::WorkspaceWrite,
                false,
                "TypeError: usePermission is not a function\nfilePermission missing",
                "",
            ),
            None
        );

        // ReadOnly (Plan) 给出明确切回 Build 模式提示
        let ro = sandbox_hint_for_policy(
            SandboxMode::ReadOnly,
            false,
            "",
            "bash: file.txt: Operation not permitted",
        )
        .unwrap();
        assert!(ro.contains("Plan 只读沙箱") && ro.contains("/mode build"), "{ro}");

        // WorkspaceWrite(allow_network = false)：网络错误提示 allow_network
        let net = sandbox_hint_for_policy(
            SandboxMode::WorkspaceWrite,
            false,
            "",
            "curl: (6) Could not resolve host: registry.npmjs.org",
        )
        .unwrap();
        assert!(net.contains("allow_network = true"), "{net}");

        // WorkspaceWrite(allow_network = true)：只读路径/EPERM 仍提示 extra_writable，普通网络失败不再误报沙箱
        let write_with_net = sandbox_hint_for_policy(
            SandboxMode::WorkspaceWrite,
            true,
            "",
            "mkdir: /opt/foo: Read-only file system",
        )
        .unwrap();
        assert!(write_with_net.contains("extra_writable"), "{write_with_net}");
        assert!(
            sandbox_hint_for_policy(
                SandboxMode::WorkspaceWrite,
                true,
                "",
                "curl: (6) Could not resolve host: example.invalid",
            )
            .is_none()
        );

        // Off 始终不给提示
        assert!(
            sandbox_hint_for_policy(SandboxMode::Off, false, "", "Operation not permitted")
                .is_none()
        );
    }

    #[test]
    fn build_sandboxed_shell_command_strips_llm_keys_and_net_env_when_unshared() {
        let dir = std::env::temp_dir();
        let ws_no_net = ToolBox::with_sandbox_policy(
            dir.clone(),
            SandboxPolicy {
                mode: SandboxMode::WorkspaceWrite,
                work_dir: dir.clone(),
                memory_write_dir: None,
                extra_writable: Vec::new(),
                allow_network: false,
            },
        )
        .unwrap();
        let cmd_no_net = ws_no_net.build_sandboxed_shell_command("true").unwrap();
        let removed_no_net: BTreeSet<&OsStr> = cmd_no_net
            .as_std()
            .get_envs()
            .filter_map(|(k, v)| v.is_none().then_some(k))
            .collect();
        for key in STRIPPED_LLM_ENV_VARS
            .iter()
            .chain(STRIPPED_NET_ENV_VARS.iter())
        {
            assert!(
                removed_no_net.contains(OsStr::new(key)),
                "禁网模式下应移除环境变量 {key}"
            );
        }

        let ws_net = ToolBox::with_sandbox_policy(
            dir.clone(),
            SandboxPolicy {
                mode: SandboxMode::WorkspaceWrite,
                work_dir: dir,
                memory_write_dir: None,
                extra_writable: Vec::new(),
                allow_network: true,
            },
        )
        .unwrap();
        let cmd_net = ws_net.build_sandboxed_shell_command("true").unwrap();
        let removed_net: BTreeSet<&OsStr> = cmd_net
            .as_std()
            .get_envs()
            .filter_map(|(k, v)| v.is_none().then_some(k))
            .collect();
        for key in STRIPPED_LLM_ENV_VARS {
            assert!(
                removed_net.contains(OsStr::new(key)),
                "联网模式下仍应移除 LLM 密钥环境变量 {key}"
            );
        }
        assert!(!removed_net.contains(OsStr::new("HTTPS_PROXY")));
        assert!(!removed_net.contains(OsStr::new("SSH_AUTH_SOCK")));
    }
}
