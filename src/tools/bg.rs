use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::sync::oneshot;

use super::bash::{kill_process_tree_by_pid, terminate_process_tree};
use super::{MAX_OUTPUT_BYTES, ToolBox};

/// 单个后台任务的内存环形日志上限（64KB），防止长时间运行的 dev server 导致 OOM
const MAX_BG_LOG_BYTES: usize = 64 * 1024;
const DEFAULT_TAIL_LINES: usize = 50;
const MAX_TAIL_LINES: usize = 200;
const KILL_TAIL_LINES: usize = 10;
const PIPE_DRAIN_TIMEOUT: Duration = Duration::from_millis(200);
const KILL_PIPE_DRAIN_TIMEOUT: Duration = Duration::from_millis(100);
const KILL_WAIT_TIMEOUT: Duration = Duration::from_millis(150);
const KILL_POLL_INTERVAL: Duration = Duration::from_millis(15);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BgStatus {
    Running,
    Exited(Option<i32>),
    Killed,
}

impl BgStatus {
    fn label(self) -> String {
        match self {
            Self::Running => "running".to_string(),
            Self::Exited(Some(code)) => format!("exited (exit_code: {code})"),
            Self::Exited(None) => "exited (exit_code: signal)".to_string(),
            Self::Killed => "killed".to_string(),
        }
    }
}

struct BgTaskState {
    id: String,
    command: String,
    pid: Option<u32>,
    started_at: Instant,
    status: Mutex<BgStatus>,
    output: Mutex<VecDeque<u8>>,
    kill_tx: Mutex<Option<oneshot::Sender<()>>>,
}

/// 后台命令管理器：统一托管长生命周期子进程、环形日志缓冲与退出时进程树清理
pub struct BgManager {
    tasks: Mutex<BTreeMap<String, Arc<BgTaskState>>>,
    seq: AtomicU64,
}

impl Default for BgManager {
    fn default() -> Self {
        Self::new()
    }
}

impl BgManager {
    pub fn new() -> Self {
        Self {
            tasks: Mutex::new(BTreeMap::new()),
            seq: AtomicU64::new(0),
        }
    }

    /// 启动已由 `ToolBox` 完成沙箱封装的后台 Shell 命令，立即返回任务 ID 与操作提示
    pub async fn start(&self, mut cmd: Command, command: &str) -> Result<String> {
        let command = command.trim();
        if command.is_empty() {
            bail!("command 不能为空");
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("启动后台命令失败: {command}"))?;

        let pid = child.id();
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let id_num = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let id = format!("bg_{id_num}");
        let (kill_tx, kill_rx) = oneshot::channel();

        let state = Arc::new(BgTaskState {
            id: id.clone(),
            command: command.to_string(),
            pid,
            started_at: Instant::now(),
            status: Mutex::new(BgStatus::Running),
            output: Mutex::new(VecDeque::new()),
            kill_tx: Mutex::new(Some(kill_tx)),
        });

        self.tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id.clone(), Arc::clone(&state));

        let stdout_task = stdout_pipe.map(|pipe| {
            let pump_state = Arc::clone(&state);
            tokio::spawn(pump_stream(pipe, pump_state))
        });
        let stderr_task = stderr_pipe.map(|pipe| {
            let pump_state = Arc::clone(&state);
            tokio::spawn(pump_stream(pipe, pump_state))
        });

        let monitor_state = Arc::clone(&state);
        tokio::spawn(async move {
            tokio::select! {
                biased;
                _ = kill_rx => {
                    terminate_process_tree(pid, &mut child).await;
                    tokio::join!(
                        drain_pipe_task(stdout_task, KILL_PIPE_DRAIN_TIMEOUT),
                        drain_pipe_task(stderr_task, KILL_PIPE_DRAIN_TIMEOUT),
                    );
                    let mut status = monitor_state
                        .status
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    *status = BgStatus::Killed;
                }
                wait_res = child.wait() => {
                    // 进程自然退出后先等待管道排空，保证退出前输出已写入环形缓冲区
                    tokio::join!(
                        drain_pipe_task(stdout_task, PIPE_DRAIN_TIMEOUT),
                        drain_pipe_task(stderr_task, PIPE_DRAIN_TIMEOUT),
                    );
                    monitor_state
                        .kill_tx
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take();
                    let code = wait_res.ok().and_then(|s| s.code());
                    let mut status = monitor_state
                        .status
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if *status == BgStatus::Running {
                        *status = BgStatus::Exited(code);
                    }
                }
            }
        });

        let pid_str = format_pid(pid);
        Ok(format!(
            "已启动后台任务 {id}（PID {pid_str}）：{command}\n可用 bg_status 查询输出/状态，用 bg_kill 停止。"
        ))
    }

    /// 查询全部后台任务概览，或查看指定任务的状态、PID、耗时与尾部输出
    pub fn status(
        &self,
        task_id: Option<&str>,
        tail_lines: usize,
        sandbox_hint: impl FnOnce(&str) -> Option<&'static str>,
    ) -> Result<String> {
        let normalized = task_id.map(str::trim).filter(|s| !s.is_empty());

        let Some(id) = normalized.filter(|id| !id.eq_ignore_ascii_case("all")) else {
            let mut states: Vec<Arc<BgTaskState>> = {
                let tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
                tasks.values().cloned().collect()
            };
            if states.is_empty() {
                return Ok("(暂无后台任务)".to_string());
            }
            states.sort_by_key(|s| s.started_at);

            let mut lines = Vec::with_capacity(states.len());
            for state in states {
                let status = *state.status.lock().unwrap_or_else(PoisonError::into_inner);
                let secs = state.started_at.elapsed().as_secs();
                lines.push(format!(
                    "{}  [{}]  elapsed={secs}s  cmd={}",
                    state.id,
                    status.label(),
                    state.command
                ));
            }
            return Ok(lines.join("\n"));
        };

        let state = {
            let tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
            tasks
                .get(id)
                .cloned()
                .with_context(|| format!("未找到后台任务: {id}"))?
        };

        let status = *state.status.lock().unwrap_or_else(PoisonError::into_inner);
        let secs = state.started_at.elapsed().as_secs();
        let pid_str = format_pid(state.pid);
        let clamped_lines = tail_lines.clamp(1, MAX_TAIL_LINES);
        let raw_output = snapshot_output(&state);

        let mut out = format!(
            "id: {}\nstatus: {}\npid: {pid_str}\nelapsed: {secs}s\ncommand: {}",
            state.id,
            status.label(),
            state.command
        );

        let trimmed = raw_output.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            out.push_str("\n(暂无输出)");
        } else {
            let lines: Vec<&str> = trimmed.lines().collect();
            let total_lines = lines.len();
            let start_line = total_lines.saturating_sub(clamped_lines);
            let shown_lines = total_lines - start_line;
            let sliced = lines[start_line..].join("\n");
            let tail = truncate_tail_utf8(&sliced, MAX_OUTPUT_BYTES);
            if start_line > 0 {
                out.push_str(&format!(
                    "\n--- output (最近 {shown_lines}/{total_lines} 行) ---\n{tail}"
                ));
            } else {
                out.push_str(&format!("\n--- output ---\n{tail}"));
            }
        }

        if matches!(status, BgStatus::Exited(code) if code != Some(0))
            && let Some(hint) = sandbox_hint(&raw_output)
        {
            out.push_str("\n[沙箱提示] ");
            out.push_str(hint);
        }

        Ok(out)
    }

    /// 终止指定后台任务及其进程树，并返回最后少量输出
    pub async fn kill(&self, task_id: &str) -> Result<String> {
        let task_id = task_id.trim();
        if task_id.is_empty() {
            bail!("task_id 不能为空");
        }

        let state = {
            let tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
            tasks
                .get(task_id)
                .cloned()
                .with_context(|| format!("未找到后台任务: {task_id}"))?
        };

        let initial_status = *state.status.lock().unwrap_or_else(PoisonError::into_inner);
        if initial_status != BgStatus::Running {
            let tail = tail_last_lines(&snapshot_output(&state), KILL_TAIL_LINES);
            let header = format!(
                "后台任务 {task_id} 已结束（{}），无需重复终止",
                initial_status.label()
            );
            return Ok(if tail.is_empty() {
                header
            } else {
                format!("{header}\n--- output (最近输出) ---\n{tail}")
            });
        }

        let tx = state
            .kill_tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(tx) = tx {
            let _ = tx.send(());
        }

        // 等待监控任务在 150ms 内完成进程树终止
        let deadline = Instant::now() + KILL_WAIT_TIMEOUT;
        while Instant::now() < deadline {
            let current = *state.status.lock().unwrap_or_else(PoisonError::into_inner);
            if current != BgStatus::Running {
                break;
            }
            tokio::time::sleep(KILL_POLL_INTERVAL).await;
        }

        // 若监控任务未及时完成清理，兜底按 PID 直接终止进程树
        let still_running =
            *state.status.lock().unwrap_or_else(PoisonError::into_inner) == BgStatus::Running;
        if still_running && let Some(pid) = state.pid {
            kill_process_tree_by_pid(pid).await;
        }

        {
            let mut status = state.status.lock().unwrap_or_else(PoisonError::into_inner);
            *status = BgStatus::Killed;
        }

        let tail = tail_last_lines(&snapshot_output(&state), KILL_TAIL_LINES);
        if tail.is_empty() {
            Ok(format!("已终止后台任务 {task_id}"))
        } else {
            Ok(format!(
                "已终止后台任务 {task_id}\n--- output (最近输出) ---\n{tail}"
            ))
        }
    }

    /// 记录当前仍在运行的后台任务 ID 快照（供取消清理仅回收本轮/本工作流新增任务）
    pub fn snapshot_running_ids(&self) -> HashSet<String> {
        let tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
        tasks
            .iter()
            .filter(|(_, state)| {
                *state.status.lock().unwrap_or_else(PoisonError::into_inner) == BgStatus::Running
            })
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// 终止 `before` 快照之后新启动且仍在运行的全部后台任务，返回实际终止数量
    pub async fn kill_new_since(&self, before: &HashSet<String>) -> usize {
        let to_kill: Vec<String> = {
            let tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
            tasks
                .iter()
                .filter(|(id, state)| {
                    !before.contains(*id)
                        && *state.status.lock().unwrap_or_else(PoisonError::into_inner)
                            == BgStatus::Running
                })
                .map(|(id, _)| id.clone())
                .collect()
        };
        let mut killed = 0usize;
        for id in to_kill {
            if self.kill(&id).await.is_ok() {
                killed += 1;
            }
        }
        killed
    }
}

impl Drop for BgManager {
    fn drop(&mut self) {
        self.stop_all();
    }
}

impl BgManager {
    pub(super) fn stop_all(&self) {
        let states: Vec<Arc<BgTaskState>> = {
            let tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
            tasks.values().cloned().collect()
        };

        // 退出前同步终止所有仍在运行的后台进程树，杜绝孤儿服务残留
        for state in states {
            let was_running = {
                let mut status = state.status.lock().unwrap_or_else(PoisonError::into_inner);
                if *status == BgStatus::Running {
                    *status = BgStatus::Killed;
                    true
                } else {
                    false
                }
            };
            if was_running {
                if let Some(pid) = state.pid {
                    kill_process_tree_sync(pid);
                }
                if let Some(tx) = state
                    .kill_tx
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take()
                {
                    let _ = tx.send(());
                }
            }
        }
    }
}

#[derive(Deserialize)]
struct BashBgArgs {
    command: String,
}

#[derive(Deserialize)]
struct BgStatusArgs {
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    tail_lines: Option<usize>,
}

#[derive(Deserialize)]
struct BgKillArgs {
    task_id: String,
}

/// 生成 `bash_bg` 工具在触发审批时的执行前摘要
pub(super) fn preview_bash_bg(arguments_json: &str) -> Option<String> {
    let args: BashBgArgs = serde_json::from_str(arguments_json).ok()?;
    let command = args.command.trim();
    if command.is_empty() {
        return None;
    }
    Some(format!("后台启动命令：{command}"))
}

/// 生成 `bg_kill` 工具在触发审批时的执行前摘要
pub(super) fn preview_bg_kill(arguments_json: &str) -> Option<String> {
    let args: BgKillArgs = serde_json::from_str(arguments_json).ok()?;
    let task_id = args.task_id.trim();
    if task_id.is_empty() {
        return None;
    }
    Some(format!("终止后台任务：{task_id}"))
}

/// 生成 `bg_status` 工具在触发审批时的执行前摘要
pub(super) fn preview_bg_status(arguments_json: &str) -> Option<String> {
    let args: BgStatusArgs = if arguments_json.trim().is_empty() {
        BgStatusArgs {
            task_id: None,
            tail_lines: None,
        }
    } else {
        serde_json::from_str(arguments_json).ok()?
    };
    let target = args
        .task_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("all");
    Some(format!("查询后台任务：{target}"))
}

impl ToolBox {
    pub(super) async fn exec_bash_bg(&self, arguments_json: &str) -> Result<String> {
        let args: BashBgArgs =
            serde_json::from_str(arguments_json).context("bash_bg 参数 JSON 格式无效")?;
        let command = args.command.trim();
        if command.is_empty() {
            bail!("command 不能为空");
        }
        let cmd = self.build_sandboxed_shell_command(command)?;
        self.bg.start(cmd, command).await
    }

    pub(super) fn exec_bg_status(&self, arguments_json: &str) -> Result<String> {
        let args: BgStatusArgs = if arguments_json.trim().is_empty() {
            BgStatusArgs {
                task_id: None,
                tail_lines: None,
            }
        } else {
            serde_json::from_str(arguments_json).context("bg_status 参数 JSON 格式无效")?
        };
        let tail_lines = args.tail_lines.unwrap_or(DEFAULT_TAIL_LINES);
        self.bg.status(args.task_id.as_deref(), tail_lines, |output| {
            self.sandbox_hint(output, "")
        })
    }

    pub(super) async fn exec_bg_kill(&self, arguments_json: &str) -> Result<String> {
        let args: BgKillArgs =
            serde_json::from_str(arguments_json).context("bg_kill 参数 JSON 格式无效")?;
        self.bg.kill(&args.task_id).await
    }
}

async fn pump_stream<R: AsyncRead + Unpin>(mut reader: R, state: Arc<BgTaskState>) {
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let mut guard = state.output.lock().unwrap_or_else(PoisonError::into_inner);
                push_ring_bytes(&mut guard, &buf[..n], MAX_BG_LOG_BYTES);
            }
        }
    }
}

async fn drain_pipe_task(task: Option<tokio::task::JoinHandle<()>>, timeout: Duration) {
    let Some(handle) = task else {
        return;
    };
    let abort_handle = handle.abort_handle();
    if tokio::time::timeout(timeout, handle).await.is_err() {
        abort_handle.abort();
    }
}

/// 向有界环形缓冲区追加字节，超出上限时丢弃最早写入的字节
fn push_ring_bytes(buf: &mut VecDeque<u8>, data: &[u8], limit: usize) {
    if data.is_empty() || limit == 0 {
        return;
    }
    if data.len() >= limit {
        buf.clear();
        buf.extend(data[data.len() - limit..].iter().copied());
        return;
    }
    let overflow = (buf.len() + data.len()).saturating_sub(limit);
    if overflow > 0 {
        buf.drain(..overflow);
    }
    buf.extend(data.iter().copied());
}

fn snapshot_output(state: &BgTaskState) -> String {
    let bytes = {
        let guard = state.output.lock().unwrap_or_else(PoisonError::into_inner);
        let (a, b) = guard.as_slices();
        let mut bytes = Vec::with_capacity(a.len() + b.len());
        bytes.extend_from_slice(a);
        bytes.extend_from_slice(b);
        bytes
    };
    String::from_utf8_lossy(&bytes).into_owned()
}

fn tail_last_lines(text: &str, max_lines: usize) -> String {
    let trimmed = text.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = trimmed.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    let sliced = lines[start..].join("\n");
    truncate_tail_utf8(&sliced, MAX_OUTPUT_BYTES)
}

fn truncate_tail_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let start = text.ceil_char_boundary(text.len() - max_bytes);
    format!(
        "... (较早输出已截断，省略约 {start} 字节)\n{}",
        &text[start..]
    )
}

fn format_pid(pid: Option<u32>) -> String {
    match pid {
        Some(p) => p.to_string(),
        None => "unknown".to_string(),
    }
}

fn kill_process_tree_sync(pid: u32) {
    #[cfg(unix)]
    {
        let _ = std::process::Command::new("kill")
            .args(["-9", &format!("-{pid}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_evicts_oldest_bytes_when_full() {
        let mut buf = VecDeque::new();
        push_ring_bytes(&mut buf, b"abcdef", 8);
        assert_eq!(buf.make_contiguous(), b"abcdef");

        push_ring_bytes(&mut buf, b"ghij", 8);
        assert_eq!(buf.make_contiguous(), b"cdefghij");

        push_ring_bytes(&mut buf, b"0123456789", 8);
        assert_eq!(buf.make_contiguous(), b"23456789");
    }

    #[test]
    fn truncate_tail_utf8_respects_multibyte_boundaries() {
        let text = "你好世界测试内容";
        let exact = truncate_tail_utf8(text, 9);
        assert!(exact.contains("较早输出已截断"));
        assert!(exact.ends_with("试内容"));

        let mid_char = truncate_tail_utf8(text, 10);
        assert!(mid_char.contains("较早输出已截断"));
        assert!(mid_char.ends_with("试内容"));
    }

    #[tokio::test]
    async fn kill_new_since_only_stops_tasks_started_after_snapshot() {
        let mgr = BgManager::new();
        let mut cmd1 = Command::new(if cfg!(windows) { "cmd" } else { "sh" });
        if cfg!(windows) {
            cmd1.args(["/C", "ping -n 30 127.0.0.1 > nul"]);
        } else {
            cmd1.args(["-c", "sleep 30"]);
        }
        cmd1.stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        let started1 = mgr.start(cmd1, "sleep 30").await.unwrap();
        let before = mgr.snapshot_running_ids();
        assert_eq!(before.len(), 1);
        assert!(started1.contains(before.iter().next().unwrap()));

        let mut cmd2 = Command::new(if cfg!(windows) { "cmd" } else { "sh" });
        if cfg!(windows) {
            cmd2.args(["/C", "ping -n 30 127.0.0.1 > nul"]);
        } else {
            cmd2.args(["-c", "sleep 30"]);
        }
        cmd2.stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        let _started2 = mgr.start(cmd2, "sleep 30").await.unwrap();
        assert_eq!(mgr.snapshot_running_ids().len(), 2);

        let killed = mgr.kill_new_since(&before).await;
        assert_eq!(killed, 1);
        assert_eq!(mgr.snapshot_running_ids(), before);

        // 清理测试遗留任务
        let _ = mgr.kill_new_since(&HashSet::new()).await;
    }
}
