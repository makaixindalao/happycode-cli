use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::VecDeque;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use super::output::format_large_output;
use super::{MAX_OUTPUT_BYTES, ToolBox};

/// 命令执行超时与单流内存采集上限（2MB，同时保留头部与尾部滑动缓冲）
const DEFAULT_BASH_TIMEOUT_SECS: u64 = 30;
const MAX_BASH_TIMEOUT_SECS: u64 = 120;
const MAX_STREAM_CAPTURE_BYTES: usize = 2 * 1024 * 1024;
const STREAM_HEAD_PERCENT: usize = 35;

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

impl ToolBox {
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

        let mut child = cmd
            .spawn()
            .with_context(|| format!("启动 Shell 命令失败: {command}"))?;

        let pid = child.id();
        let stdout_pipe = child.stdout.take().context("无法捕获 stdout")?;
        let stderr_pipe = child.stderr.take().context("无法捕获 stderr")?;

        let stdout_task = tokio::spawn(read_stream_head_tail(stdout_pipe, MAX_STREAM_CAPTURE_BYTES));
        let stderr_task = tokio::spawn(read_stream_head_tail(stderr_pipe, MAX_STREAM_CAPTURE_BYTES));

        let status = tokio::select! {
            wait_res = child.wait() => {
                match wait_res {
                    Ok(status) => status,
                    Err(err) => {
                        stdout_task.abort();
                        stderr_task.abort();
                        return Err(err).context("等待命令结束失败");
                    }
                }
            }
            _ = tokio::time::sleep(Duration::from_secs(timeout_secs)) => {
                terminate_process_tree(pid, &mut child).await;
                stdout_task.abort();
                stderr_task.abort();
                bail!("命令执行超过 {timeout_secs} 秒已强制终止：{command}");
            }
            _ = cancel.cancelled() => {
                terminate_process_tree(pid, &mut child).await;
                stdout_task.abort();
                stderr_task.abort();
                bail!("命令已被用户中断");
            }
        };

        // 进程已退出，给管道读取任务短暂收尾时间（防止后台孤儿进程一直占着 fd）
        let stdout_text = match tokio::time::timeout(Duration::from_secs(1), stdout_task).await {
            Ok(Ok(captured)) => captured.into_string(MAX_STREAM_CAPTURE_BYTES),
            _ => String::new(),
        };
        let stderr_text = match tokio::time::timeout(Duration::from_secs(1), stderr_task).await {
            Ok(Ok(captured)) => captured.into_string(MAX_STREAM_CAPTURE_BYTES),
            _ => String::new(),
        };

        let exit_desc = match status.code() {
            Some(code) => format!("exit_code: {code}"),
            None => "exit_code: (被信号终止)".to_string(),
        };

        let mut combined = String::new();
        combined.push_str(&exit_desc);
        combined.push('\n');

        if stdout_text.trim().is_empty() && stderr_text.trim().is_empty() {
            combined.push_str("(无输出)");
        } else {
            if !stdout_text.trim().is_empty() {
                combined.push_str(&stdout_text);
                if !stdout_text.ends_with('\n') {
                    combined.push('\n');
                }
            }
            if !stderr_text.trim().is_empty() {
                combined.push_str("[stderr]\n");
                combined.push_str(&stderr_text);
                if !stderr_text.ends_with('\n') {
                    combined.push('\n');
                }
            }
        }

        Ok(format_large_output(
            "bash",
            combined.trim_end(),
            MAX_OUTPUT_BYTES,
            self.outputs_dir.as_deref(),
        ))
    }
}

#[cfg(unix)]
pub(super) fn build_shell_command(command: &str) -> Command {
    let mut cmd = Command::new("/bin/bash");
    cmd.arg("-c").arg(command);
    cmd
}

#[cfg(windows)]
pub(super) fn build_shell_command(command: &str) -> Command {
    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-Command", command]);
    cmd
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

/// 单流 Head + Tail 滑动/分段采集结果（避免海量输出 OOM 且不丢末尾报错）
pub(super) struct CapturedStream {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    dropped_bytes: u64,
}

impl CapturedStream {
    pub(super) fn into_string(self, limit: usize) -> String {
        let (tail_a, tail_b) = self.tail.as_slices();
        if self.dropped_bytes == 0 {
            let mut bytes = Vec::with_capacity(self.head.len() + self.tail.len());
            bytes.extend_from_slice(&self.head);
            bytes.extend_from_slice(tail_a);
            bytes.extend_from_slice(tail_b);
            return String::from_utf8_lossy(&bytes).into_owned();
        }

        let mut tail_bytes = Vec::with_capacity(self.tail.len());
        tail_bytes.extend_from_slice(tail_a);
        tail_bytes.extend_from_slice(tail_b);
        // 丢弃滑动窗口头部可能被截断的 UTF-8 续字节，避免产生乱码替换符
        let tail_offset = tail_bytes
            .iter()
            .position(|&b| (b & 0b1100_0000) != 0b1000_0000)
            .unwrap_or(tail_bytes.len());

        let head_str = String::from_utf8_lossy(&self.head);
        let tail_str = String::from_utf8_lossy(&tail_bytes[tail_offset..]);
        let mut out = String::with_capacity(head_str.len() + tail_str.len() + 96);
        out.push_str(&head_str);
        if !head_str.is_empty() && !head_str.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!(
            "... (流中间已丢弃约 {} 字节，单流内存采集上限 {limit} 字节) ...\n",
            self.dropped_bytes
        ));
        out.push_str(&tail_str);
        out
    }
}

/// 边读边保留头部 35% 与滚动尾部 65%，总内存严格不超过 `limit`
pub(super) async fn read_stream_head_tail<R: AsyncRead + Unpin>(
    mut reader: R,
    limit: usize,
) -> CapturedStream {
    let head_limit = ((limit as u128) * (STREAM_HEAD_PERCENT as u128) / 100) as usize;
    let tail_limit = limit.saturating_sub(head_limit);

    let mut head = Vec::new();
    let mut tail = VecDeque::new();
    let mut dropped_bytes = 0u64;
    let mut buf = [0u8; 8192];

    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let mut slice = &buf[..n];
                if head.len() < head_limit {
                    let take = slice.len().min(head_limit - head.len());
                    head.extend_from_slice(&slice[..take]);
                    slice = &slice[take..];
                }
                if slice.is_empty() {
                    continue;
                }
                if tail_limit == 0 {
                    dropped_bytes = dropped_bytes.saturating_add(slice.len() as u64);
                    continue;
                }
                if slice.len() >= tail_limit {
                    let drop_now = tail.len() + (slice.len() - tail_limit);
                    dropped_bytes = dropped_bytes.saturating_add(drop_now as u64);
                    tail.clear();
                    tail.extend(slice[slice.len() - tail_limit..].iter().copied());
                } else {
                    let overflow = (tail.len() + slice.len()).saturating_sub(tail_limit);
                    if overflow > 0 {
                        tail.drain(..overflow);
                        dropped_bytes = dropped_bytes.saturating_add(overflow as u64);
                    }
                    tail.extend(slice.iter().copied());
                }
            }
        }
    }

    CapturedStream {
        head,
        tail,
        dropped_bytes,
    }
}
