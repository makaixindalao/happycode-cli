use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use super::{MAX_OUTPUT_BYTES, ToolBox};

/// 命令执行超时与内存采集上限
const DEFAULT_BASH_TIMEOUT_SECS: u64 = 30;
const MAX_BASH_TIMEOUT_SECS: u64 = 120;
const MAX_STREAM_CAPTURE_BYTES: usize = 64 * 1024;

#[derive(Deserialize)]
struct BashArgs {
    command: String,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

/// 生成 `bash` 工具在 Ask 模式下的执行前摘要（只解析不执行）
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

        let mut cmd = build_shell_command(command);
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

        let stdout_task = tokio::spawn(read_stream_capped(stdout_pipe, MAX_STREAM_CAPTURE_BYTES));
        let stderr_task = tokio::spawn(read_stream_capped(stderr_pipe, MAX_STREAM_CAPTURE_BYTES));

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
        let (stdout_bytes, stdout_capped) =
            match tokio::time::timeout(Duration::from_secs(1), stdout_task).await {
                Ok(Ok(res)) => res,
                _ => (Vec::new(), false),
            };
        let (stderr_bytes, stderr_capped) =
            match tokio::time::timeout(Duration::from_secs(1), stderr_task).await {
                Ok(Ok(res)) => res,
                _ => (Vec::new(), false),
            };

        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);

        let exit_desc = match status.code() {
            Some(code) => format!("exit_code: {code}"),
            None => "exit_code: (被信号终止)".to_string(),
        };

        let mut combined = String::new();
        combined.push_str(&exit_desc);
        combined.push('\n');

        if stdout.trim().is_empty() && stderr.trim().is_empty() {
            combined.push_str("(无输出)");
        } else {
            if !stdout.trim().is_empty() {
                combined.push_str(&stdout);
                if !stdout.ends_with('\n') {
                    combined.push('\n');
                }
                if stdout_capped {
                    combined.push_str("... (stdout 超过内存采集上限已截断)\n");
                }
            }
            if !stderr.trim().is_empty() {
                combined.push_str("[stderr]\n");
                combined.push_str(&stderr);
                if !stderr.ends_with('\n') {
                    combined.push('\n');
                }
                if stderr_capped {
                    combined.push_str("... (stderr 超过内存采集上限已截断)\n");
                }
            }
        }

        Ok(truncate_utf8(combined.trim_end(), MAX_OUTPUT_BYTES))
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

/// 边读边限制内存占用，避免 `yes` 或大日志命令把 Agent 进程撑爆 OOM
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

fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let cut = text.floor_char_boundary(max_bytes);
    let omitted = text.len() - cut;
    format!(
        "{}\n... (输出已截断，省略约 {omitted} 字节；请缩小命令输出范围)",
        &text[..cut]
    )
}
