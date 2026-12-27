//! 能力层：基于 stdio 的按需 MCP 客户端与元工具。

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, OwnedRwLockReadGuard, RwLock};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::config_file::{FileMcpConfig, FileMcpServerConfig};
use crate::protocol::ToolDefinition;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 300;
/// 优雅关闭等待上限（留足余量应对 macOS 定时器合并与 Node/Python MCP 服务清理延迟，避免过早升级 SIGKILL）
const GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(500);
const KILL_WAIT_TIMEOUT: Duration = Duration::from_millis(500);
const MAX_RPC_LINE_BYTES: usize = 16 * 1024 * 1024;
const MAX_LIST_PAGES: usize = 32;
const MAX_BRIEF_DESC_CHARS: usize = 200;
const MAX_STDERR_LOG_BYTES: usize = 1024;

/// 单个 MCP 元工具输出预算（与 `ToolBox::MAX_OUTPUT_BYTES` 对齐）
pub const MAX_META_TOOL_OUTPUT_BYTES: usize = 8 * 1024;

/// 工具目录发现时返回的轻量摘要（不含 `inputSchema`）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolBrief {
    pub server: String,
    pub name: String,
    pub description: String,
}

/// 单个工具的完整 Schema 定义（按需查询）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolSchema {
    pub server: String,
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

/// 零启动预热的按需 stdio MCP 客户端管理器
#[derive(Clone)]
pub struct McpManager {
    config: Arc<FileMcpConfig>,
    work_dir: Arc<PathBuf>,
    request_timeout: Duration,
    lifecycle: Arc<RwLock<()>>,
    shutdown: Arc<std::sync::Mutex<ShutdownState>>,
    state: Arc<Mutex<McpState>>,
}

struct ShutdownState {
    active: usize,
    cancel: CancellationToken,
}

impl Default for ShutdownState {
    fn default() -> Self {
        Self {
            active: 0,
            cancel: CancellationToken::new(),
        }
    }
}

struct ShutdownGuard {
    state: Arc<std::sync::Mutex<ShutdownState>>,
}

impl Drop for ShutdownGuard {
    fn drop(&mut self) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.active = st.active.saturating_sub(1);
        if st.active == 0 {
            st.cancel = CancellationToken::new();
        }
    }
}

struct CancelPair<'a> {
    caller: &'a CancellationToken,
    shutdown: &'a CancellationToken,
}

impl CancelPair<'_> {
    fn is_cancelled(&self) -> bool {
        self.caller.is_cancelled() || self.shutdown.is_cancelled()
    }

    fn reason(&self) -> &'static str {
        if self.shutdown.is_cancelled() {
            "MCP 管理器正在关闭，请求已中断"
        } else {
            "MCP 请求已取消"
        }
    }

    async fn cancelled(&self) {
        tokio::select! {
            _ = self.caller.cancelled() => {}
            _ = self.shutdown.cancelled() => {}
        }
    }
}

impl fmt::Debug for McpManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpManager")
            .field("servers", &self.config.servers.keys().collect::<Vec<_>>())
            .field("work_dir", &self.work_dir)
            .field("request_timeout", &self.request_timeout)
            .finish()
    }
}

#[derive(Default)]
struct McpState {
    slots: BTreeMap<String, Arc<Mutex<ServerSlot>>>,
}

#[derive(Default)]
struct ServerSlot {
    conn: Option<ServerConn>,
}

struct ServerConn {
    server_name: String,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
    stderr_task: Option<JoinHandle<()>>,
    next_id: u64,
    last_used: Instant,
    cached_tools: Option<Vec<McpToolSchema>>,
    process: ServerProcess,
}

impl ServerConn {
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    async fn request(
        &mut self,
        method: &str,
        params: Option<Value>,
        timeout: Duration,
        cancel: &CancelPair<'_>,
    ) -> std::result::Result<Value, RpcError> {
        if cancel.is_cancelled() {
            return Err(RpcError::Transport(anyhow!("{}", cancel.reason())));
        }

        let id = self.alloc_id();
        let mut payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
        });
        if let Some(params) = params {
            payload["params"] = params;
        }

        let send_and_recv = async {
            self.write_json_line(&payload)
                .await
                .map_err(RpcError::Transport)?;
            self.read_response_for_id(id).await
        };

        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                Err(RpcError::Transport(anyhow!(
                    "MCP 请求 `{}`.{method} 已中断：{}",
                    self.server_name,
                    cancel.reason()
                )))
            }
            _ = tokio::time::sleep(timeout) => {
                Err(RpcError::Transport(anyhow!(
                    "MCP 请求 `{}`.{method} 超时（{}s）",
                    self.server_name,
                    timeout.as_secs_f32()
                )))
            }
            res = send_and_recv => res,
        }
    }

    async fn notify(
        &mut self,
        method: &str,
        params: Option<Value>,
        timeout: Duration,
        cancel: &CancelPair<'_>,
    ) -> Result<()> {
        if cancel.is_cancelled() {
            bail!(
                "MCP 通知 `{}`.{method} 已中断：{}",
                self.server_name,
                cancel.reason()
            );
        }

        let mut payload = json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        if let Some(params) = params {
            payload["params"] = params;
        }

        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                bail!(
                    "MCP 通知 `{}`.{method} 已中断：{}",
                    self.server_name,
                    cancel.reason()
                );
            }
            _ = tokio::time::sleep(timeout) => {
                bail!(
                    "MCP 通知 `{}`.{method} 超时（{}s）",
                    self.server_name,
                    timeout.as_secs_f32()
                );
            }
            res = self.write_json_line(&payload) => res,
        }
    }

    async fn write_json_line(&mut self, value: &Value) -> Result<()> {
        let stdin = self
            .stdin
            .as_mut()
            .with_context(|| format!("MCP 服务器 `{}` 的 stdin 已关闭", self.server_name))?;
        let mut encoded = serde_json::to_vec(value).context("序列化 JSON-RPC 消息失败")?;
        encoded.push(b'\n');
        stdin
            .write_all(&encoded)
            .await
            .with_context(|| format!("写入 MCP 服务器 `{}` stdin 失败", self.server_name))?;
        stdin
            .flush()
            .await
            .with_context(|| format!("刷新 MCP 服务器 `{}` stdin 失败", self.server_name))?;
        Ok(())
    }

    async fn read_response_for_id(
        &mut self,
        expected_id: u64,
    ) -> std::result::Result<Value, RpcError> {
        loop {
            let line = {
                let stdout = self.stdout.as_mut().ok_or_else(|| {
                    RpcError::Transport(anyhow!("MCP 服务器 `{}` 的 stdout 已关闭", self.server_name))
                })?;
                read_line_capped(stdout, MAX_RPC_LINE_BYTES)
                    .await
                    .map_err(RpcError::Transport)?
            };
            let Some(raw_line) = line else {
                return Err(RpcError::Transport(anyhow!(
                    "MCP 服务器 `{}` 意外退出或关闭了 stdout",
                    self.server_name
                )));
            };

            let trimmed = raw_line.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() {
                continue;
            }

            let msg: Value = match serde_json::from_str::<Value>(trimmed) {
                Ok(v) if v.is_object() => v,
                Ok(_) => {
                    tracing::warn!(
                        target: "mcp",
                        server = %self.server_name,
                        "忽略非对象 JSON stdout 行"
                    );
                    continue;
                }
                Err(err) => {
                    tracing::warn!(
                        target: "mcp",
                        server = %self.server_name,
                        "忽略非 JSON stdout 行: {err}"
                    );
                    continue;
                }
            };

            // 区分无 id 的主动通知与带 id 的服务端请求；带 id 的请求必须回复避免双方死等超时
            if msg.get("method").is_some() {
                let method = msg.get("method").and_then(Value::as_str);
                if let Some(req_id) = msg.get("id").filter(|v| !v.is_null()) {
                    let reply = build_server_request_reply(&msg, req_id, method);
                    self.write_json_line(&reply)
                        .await
                        .map_err(RpcError::Transport)?;
                } else {
                    tracing::debug!(
                        target: "mcp",
                        server = %self.server_name,
                        ?method,
                        "忽略 MCP 服务端主动通知"
                    );
                }
                continue;
            }

            let msg_id = msg.get("id").and_then(Value::as_u64);
            if msg_id != Some(expected_id) {
                tracing::debug!(
                    target: "mcp",
                    server = %self.server_name,
                    expected_id,
                    got_id = ?msg.get("id"),
                    "忽略不匹配的 MCP 响应"
                );
                continue;
            }

            if msg.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
                return Err(RpcError::Transport(anyhow!(
                    "MCP 服务器 `{}` 响应缺少或包含无效的 jsonrpc 版本（期望 \"2.0\"）",
                    self.server_name
                )));
            }

            if let Some(err_obj) = msg.get("error").filter(|v| !v.is_null()) {
                return Err(RpcError::Protocol(format_rpc_error(
                    &self.server_name,
                    err_obj,
                )));
            }

            if let Some(result) = msg.get("result") {
                return Ok(result.clone());
            }

            return Err(RpcError::Transport(anyhow!(
                "MCP 服务器 `{}` 响应缺少 result/error 字段",
                self.server_name
            )));
        }
    }

    async fn fetch_tools_list(
        &mut self,
        timeout: Duration,
        cancel: &CancelPair<'_>,
    ) -> std::result::Result<Vec<McpToolSchema>, RpcError> {
        let mut schemas = Vec::new();
        let mut cursor: Option<String> = None;
        let mut seen_cursors = BTreeSet::new();

        for _ in 0..MAX_LIST_PAGES {
            let params = cursor.as_deref().map(|c| json!({ "cursor": c }));
            let result = self.request("tools/list", params, timeout, cancel).await?;
            let tools = result
                .get("tools")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    self.cached_tools = None;
                    RpcError::Protocol(anyhow!(
                        "MCP 服务器 `{}` 的 tools/list 响应缺少 tools 数组",
                        self.server_name
                    ))
                })?;

            for entry in tools {
                let name = entry
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        self.cached_tools = None;
                        RpcError::Protocol(anyhow!(
                            "MCP 服务器 `{}` 的 tools/list 包含缺少 name 的工具项",
                            self.server_name
                        ))
                    })?;
                let description = entry
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let input_schema = entry
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object" }));

                schemas.push(McpToolSchema {
                    server: self.server_name.clone(),
                    name: name.to_string(),
                    description,
                    input_schema,
                });
            }

            let next_cursor = match result.get("nextCursor") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => {
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        None
                    } else {
                        Some(trimmed.to_string())
                    }
                }
                Some(_) => {
                    self.cached_tools = None;
                    return Err(RpcError::Protocol(anyhow!(
                        "MCP 服务器 `{}` 的 tools/list nextCursor 必须是字符串",
                        self.server_name
                    )));
                }
            };
            match next_cursor {
                None => {
                    self.cached_tools = Some(schemas.clone());
                    self.last_used = Instant::now();
                    return Ok(schemas);
                }
                Some(next) => {
                    if !seen_cursors.insert(next.clone()) {
                        self.cached_tools = None;
                        return Err(RpcError::Protocol(anyhow!(
                            "MCP 服务器 `{}` 的 tools/list 出现重复游标 `{next}`，目录不完整",
                            self.server_name
                        )));
                    }
                    cursor = Some(next);
                }
            }
        }

        self.cached_tools = None;
        Err(RpcError::Protocol(anyhow!(
            "MCP 服务器 `{}` 的 tools/list 分页超过上限（{MAX_LIST_PAGES} 页），目录不完整",
            self.server_name
        )))
    }

    async fn shutdown(mut self) {
        // 先关闭 stdin，给支持 EOF 优雅退出的服务机会；保留 stderr 任务直到进程终止，避免最后日志触发 EPIPE
        self.stdin.take();
        self.stdout.take();
        self.process.terminate().await;
        if let Some(task) = self.stderr_task.take() {
            task.abort();
        }
    }
}

impl Drop for ServerConn {
    fn drop(&mut self) {
        if let Some(task) = self.stderr_task.take() {
            task.abort();
        }
    }
}

struct ServerProcess {
    child: Child,
    pid: Option<u32>,
    child_reaped: bool,
    group_cleaned: bool,
}

impl ServerProcess {
    fn is_alive(&mut self) -> bool {
        if self.child_reaped {
            return false;
        }
        match self.child.try_wait() {
            Ok(None) => true,
            Ok(Some(_)) => {
                // 仅标记直属组长已回收；group_cleaned 保持 false，以便后续 shutdown/Drop 清理残余进程组
                self.child_reaped = true;
                false
            }
            Err(_) => false,
        }
    }

    async fn terminate(&mut self) {
        if let Some(pid) = self.pid
            && !self.group_cleaned
        {
            if !self.child_reaped {
                signal_process_group_async(pid, false).await;
                if matches!(
                    tokio::time::timeout(GRACEFUL_SHUTDOWN_TIMEOUT, self.child.wait()).await,
                    Ok(Ok(_))
                ) {
                    self.child_reaped = true;
                }
            }
            // 无论组长是响应 TERM 退出、崩溃退出还是超时未退，均继续核验并强制清理仍存活的进程组后代
            #[cfg(unix)]
            if process_group_alive_async(pid).await {
                signal_process_group_async(pid, true).await;
            }
            #[cfg(windows)]
            if !self.child_reaped {
                signal_process_group_async(pid, true).await;
            }
            self.group_cleaned = true;
        }

        if !self.child_reaped {
            let _ = self.child.kill().await;
            if matches!(
                tokio::time::timeout(KILL_WAIT_TIMEOUT, self.child.wait()).await,
                Ok(Ok(_))
            ) {
                self.child_reaped = true;
            }
        }
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        if !self.child_reaped
            && let Ok(Some(_)) = self.child.try_wait()
        {
            self.child_reaped = true;
        }
        if let Some(pid) = self.pid
            && !self.group_cleaned
        {
            #[cfg(unix)]
            if process_group_alive_sync(pid) {
                kill_process_group_sync(pid);
            }
            #[cfg(windows)]
            if !self.child_reaped {
                kill_process_group_sync(pid);
            }
            self.group_cleaned = true;
        }
        if !self.child_reaped {
            let _ = self.child.start_kill();
        }
    }
}

enum RpcError {
    /// 传输断开、超时、取消或响应流损坏：清理连接句柄以便下次调用自动重启
    Transport(anyhow::Error),
    /// 服务端返回的合法 JSON-RPC error 或结构化语义错误：连接流仍保持同步
    Protocol(anyhow::Error),
}

impl RpcError {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::Transport(err) | Self::Protocol(err) => err,
        }
    }
}

impl McpManager {
    /// 仅保存配置与工作目录，绝不在构造时拉起任何 MCP 子进程
    pub fn new(config: FileMcpConfig, work_dir: PathBuf) -> Self {
        Self {
            config: Arc::new(config),
            work_dir: Arc::new(work_dir),
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            lifecycle: Arc::new(RwLock::new(())),
            shutdown: Arc::new(std::sync::Mutex::new(ShutdownState::default())),
            state: Arc::new(Mutex::new(McpState::default())),
        }
    }

    /// 为隔离工作区（如 Git Worktree）派生独立状态的管理器：
    /// 默认工作目录、相对 `cwd` 以及原本指向旧工作区内的绝对 `cwd` 均重定向至 `work_dir`。
    pub fn with_work_dir(&self, work_dir: PathBuf) -> Self {
        let old_canon = self
            .work_dir
            .canonicalize()
            .unwrap_or_else(|_| (*self.work_dir).clone());
        let mut next_cfg = (*self.config).clone();
        for server_cfg in next_cfg.servers.values_mut() {
            if let Some(raw_cwd) = server_cfg
                .cwd
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let p = Path::new(raw_cwd);
                if p.is_absolute()
                    && let Ok(rel) = resolve_path_for_prefix(p).strip_prefix(&old_canon)
                {
                    server_cfg.cwd = Some(work_dir.join(rel).to_string_lossy().into_owned());
                }
            }
        }
        Self {
            config: Arc::new(next_cfg),
            work_dir: Arc::new(work_dir),
            request_timeout: self.request_timeout,
            lifecycle: Arc::new(RwLock::new(())),
            shutdown: Arc::new(std::sync::Mutex::new(ShutdownState::default())),
            state: Arc::new(Mutex::new(McpState::default())),
        }
    }

    /// 检查指定 MCP 服务器解析后的 `cwd` 是否严格落在 `root` 边界内。
    pub fn server_cwd_within(&self, server: &str, root: &Path) -> bool {
        let Some(cfg) = self.config.servers.get(server.trim()) else {
            return false;
        };
        let resolved_cwd = match cfg.cwd.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let p = PathBuf::from(raw);
                if p.is_absolute() {
                    p
                } else {
                    self.work_dir.join(p)
                }
            }
            None => (*self.work_dir).clone(),
        };
        let canon_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        let canon_cwd = resolve_path_for_prefix(&resolved_cwd);
        canon_cwd.starts_with(&canon_root)
    }

    #[cfg(all(test, unix))]
    fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    pub fn is_empty(&self) -> bool {
        self.config.servers.is_empty()
    }

    /// 返回已配置 MCP 服务器的静态概览 `(server_name, 一句话说明)`（零子进程启动）
    pub fn server_summaries(&self) -> Vec<(String, String)> {
        self.config
            .servers
            .iter()
            .map(|(name, cfg)| (name.clone(), summarize_server(cfg)))
            .collect()
    }

    /// 配置 0 个服务器时返回空列表；配置 ≥ 1 个服务器时固定仅暴露 3 个极薄元工具
    pub fn tool_definitions(&self) -> Vec<ToolDefinition> {
        if self.config.servers.is_empty() {
            return Vec::new();
        }
        vec![
            ToolDefinition::function(
                "mcp_list_tools",
                "按需列出 MCP 服务器或单个服务器的工具目录（不传 server 时仅返回已配置服务器概览，零子进程启动；传入 server 时懒启动并返回工具名与一句话描述，不倾倒 Schema）。",
                json!({
                    "type": "object",
                    "properties": {
                        "server": {
                            "type": "string",
                            "description": "可选。要查询工具清单的 MCP 服务器名称；省略时仅返回已配置服务器列表。"
                        }
                    }
                }),
            ),
            ToolDefinition::function(
                "mcp_tool_schema",
                "按需查询指定 MCP 工具的完整描述与 JSON inputSchema，供调用 mcp_call 前核对参数。",
                json!({
                    "type": "object",
                    "properties": {
                        "server": {
                            "type": "string",
                            "description": "MCP 服务器名称"
                        },
                        "tool": {
                            "type": "string",
                            "description": "目标工具名称"
                        }
                    },
                    "required": ["server", "tool"]
                }),
            ),
            ToolDefinition::function(
                "mcp_call",
                "懒启动指定 MCP 服务器并调用目标工具，返回格式化后的文本或资源结果。",
                json!({
                    "type": "object",
                    "properties": {
                        "server": {
                            "type": "string",
                            "description": "MCP 服务器名称"
                        },
                        "tool": {
                            "type": "string",
                            "description": "要调用的工具名称"
                        },
                        "arguments": {
                            "type": "object",
                            "description": "传递给目标工具的参数 JSON 对象（可选，默认 {}）"
                        }
                    },
                    "required": ["server", "tool"]
                }),
            ),
        ]
    }

    /// 统一执行 3 个 MCP 元工具并施加 8 KiB 有界输出保护（无落盘目录）；
    /// 需将超限完整输出原子落盘时请调用 [`Self::execute_meta_tool_with_outputs_dir`]。
    #[cfg_attr(not(test), allow(dead_code))]
    pub async fn execute_meta_tool(
        &self,
        name: &str,
        arguments_json: &str,
        cancel: &CancellationToken,
    ) -> Result<String> {
        self.execute_meta_tool_with_outputs_dir(name, arguments_json, cancel, None)
            .await
    }

    /// 统一执行 3 个 MCP 元工具并对结果与错误文本实施 Head 35% + Tail 65% 截断；
    /// 超出 [`MAX_META_TOOL_OUTPUT_BYTES`] 且提供 `outputs_dir` 时，原子落盘完整内容并返回归档路径提示。
    pub async fn execute_meta_tool_with_outputs_dir(
        &self,
        tool_name: &str,
        arguments_json: &str,
        cancel: &CancellationToken,
        outputs_dir: Option<&Path>,
    ) -> Result<String> {
        let result = match tool_name {
            "mcp_list_tools" => self.exec_list_tools(arguments_json, cancel).await,
            "mcp_tool_schema" => self.exec_tool_schema(arguments_json, cancel).await,
            "mcp_call" => self.exec_call(arguments_json, cancel).await,
            _ => bail!("未知的 MCP 元工具：{tool_name}"),
        };
        match result {
            Ok(raw) => Ok(crate::tools::format_large_output(
                tool_name,
                &raw,
                MAX_META_TOOL_OUTPUT_BYTES,
                outputs_dir,
            )),
            Err(err) => {
                // 展开完整错误链后做统一预算校验；超限则替换为单一有界错误，防止上层 `{err:#}` 再次展开原始大文本
                let raw_err = format!("{err:#}");
                if raw_err.len() <= MAX_META_TOOL_OUTPUT_BYTES {
                    Err(err)
                } else {
                    let bounded = crate::tools::format_large_output(
                        tool_name,
                        &raw_err,
                        MAX_META_TOOL_OUTPUT_BYTES,
                        outputs_dir,
                    );
                    Err(anyhow!("{bounded}"))
                }
            }
        }
    }

    /// 懒启动指定服务器并拉取 `tools/list`，返回轻量工具摘要（不倾倒 Schema）
    pub async fn list_tools(
        &self,
        server: &str,
        cancel: &CancellationToken,
    ) -> Result<Vec<McpToolBrief>> {
        let server = server.trim();
        let cfg = self.lookup_server(server)?;
        let (_life, shutdown_cancel) = self.begin_rpc(cancel).await?;
        let cancel_pair = CancelPair {
            caller: cancel,
            shutdown: &shutdown_cancel,
        };

        let slot = self.slot_for(server).await;
        let mut guard = lock_slot_cancellable(&slot, &cancel_pair).await?;
        let conn = self
            .ensure_connected(&mut guard, server, cfg, &cancel_pair)
            .await?;
        match conn
            .fetch_tools_list(self.request_timeout, &cancel_pair)
            .await
        {
            Ok(schemas) => Ok(schemas
                .into_iter()
                .map(|s| McpToolBrief {
                    server: s.server,
                    name: s.name,
                    description: one_line_truncated(&s.description, MAX_BRIEF_DESC_CHARS),
                })
                .collect()),
            Err(RpcError::Transport(err)) => {
                if let Some(dead) = guard.conn.take() {
                    dead.shutdown().await;
                }
                Err(err)
            }
            Err(RpcError::Protocol(err)) => {
                conn.last_used = Instant::now();
                Err(err)
            }
        }
    }

    /// 按需查询指定工具的完整描述与 JSON `inputSchema`
    pub async fn tool_schema(
        &self,
        server: &str,
        tool: &str,
        cancel: &CancellationToken,
    ) -> Result<McpToolSchema> {
        let server = server.trim();
        let tool = tool.trim();
        if tool.is_empty() {
            bail!("tool 不能为空");
        }
        let cfg = self.lookup_server(server)?;
        let (_life, shutdown_cancel) = self.begin_rpc(cancel).await?;
        let cancel_pair = CancelPair {
            caller: cancel,
            shutdown: &shutdown_cancel,
        };

        let slot = self.slot_for(server).await;
        let mut guard = lock_slot_cancellable(&slot, &cancel_pair).await?;
        let conn = self
            .ensure_connected(&mut guard, server, cfg, &cancel_pair)
            .await?;

        if conn.cached_tools.is_none()
            && let Err(err) = conn
                .fetch_tools_list(self.request_timeout, &cancel_pair)
                .await
        {
            match err {
                RpcError::Transport(e) => {
                    if let Some(dead) = guard.conn.take() {
                        dead.shutdown().await;
                    }
                    return Err(e);
                }
                RpcError::Protocol(e) => {
                    conn.last_used = Instant::now();
                    return Err(e);
                }
            }
        }

        conn.last_used = Instant::now();
        conn.cached_tools
            .as_ref()
            .and_then(|list| list.iter().find(|entry| entry.name == tool).cloned())
            .with_context(|| format!("MCP 服务器 `{server}` 中未找到工具 `{tool}`"))
    }

    /// 懒启动指定服务器并执行 `tools/call`，格式化 text/resource 内容返回
    pub async fn call_tool(
        &self,
        server: &str,
        tool: &str,
        arguments: Value,
        cancel: &CancellationToken,
    ) -> Result<String> {
        let server = server.trim();
        let tool = tool.trim();
        if tool.is_empty() {
            bail!("tool 不能为空");
        }
        let args = normalize_call_arguments(arguments)?;
        let cfg = self.lookup_server(server)?;
        let (_life, shutdown_cancel) = self.begin_rpc(cancel).await?;
        let cancel_pair = CancelPair {
            caller: cancel,
            shutdown: &shutdown_cancel,
        };

        let slot = self.slot_for(server).await;
        let mut guard = lock_slot_cancellable(&slot, &cancel_pair).await?;
        let conn = self
            .ensure_connected(&mut guard, server, cfg, &cancel_pair)
            .await?;
        conn.last_used = Instant::now();

        let params = json!({
            "name": tool,
            "arguments": args,
        });
        let result = match conn
            .request("tools/call", Some(params), self.request_timeout, &cancel_pair)
            .await
        {
            Ok(result) => {
                conn.last_used = Instant::now();
                result
            }
            Err(RpcError::Transport(err)) => {
                if let Some(dead) = guard.conn.take() {
                    dead.shutdown().await;
                }
                return Err(err);
            }
            Err(RpcError::Protocol(err)) => {
                conn.last_used = Instant::now();
                return Err(err);
            }
        };

        let formatted = format_tool_call_result(&result);
        if result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            bail!("MCP 工具 `{server}.{tool}` 返回错误：{formatted}");
        }
        Ok(formatted)
    }

    /// 回收空闲超时（默认 300s 或服务器配置的 `idle_timeout_secs`）或已退出的子进程，返回回收数量
    pub async fn reap_idle(&self) -> usize {
        let Ok(_life) = self.lifecycle.try_read() else {
            return 0;
        };
        if self.is_shutting_down() {
            return 0;
        }

        let snapshot: Vec<(String, Arc<Mutex<ServerSlot>>)> = {
            let state = self.state.lock().await;
            state
                .slots
                .iter()
                .map(|(name, slot)| (name.clone(), Arc::clone(slot)))
                .collect()
        };

        let mut reaped = 0;
        for (name, slot) in snapshot {
            let idle_timeout = self
                .config
                .servers
                .get(&name)
                .map(idle_timeout_for)
                .unwrap_or_else(|| Duration::from_secs(DEFAULT_IDLE_TIMEOUT_SECS));

            let Ok(mut guard) = slot.try_lock() else {
                // 正在处理请求，显然不是空闲状态
                continue;
            };

            let should_reap = guard.conn.as_mut().is_some_and(|conn| {
                !conn.process.is_alive() || conn.last_used.elapsed() >= idle_timeout
            });
            if should_reap && let Some(conn) = guard.conn.take() {
                tracing::debug!(target: "mcp", server = %name, "回收空闲或已退出的 MCP 子进程");
                // 保持槽位锁直至旧进程彻底终止，杜绝回收与重启新进程重叠
                conn.shutdown().await;
                reaped += 1;
            }
        }
        reaped
    }

    /// 优雅关闭并清理全部运行中的 MCP 子进程与进程组
    pub async fn shutdown_all(&self) {
        let shutdown_guard = self.enter_shutdown();
        let life = self.lifecycle.write().await;
        let slots: Vec<Arc<Mutex<ServerSlot>>> = {
            let mut state = self.state.lock().await;
            std::mem::take(&mut state.slots).into_values().collect()
        };

        for slot in slots {
            let mut guard = slot.lock().await;
            if let Some(conn) = guard.conn.take() {
                conn.shutdown().await;
            }
        }

        // 先释放写锁再重置关闭门栓，保证关闭期间无并发新连接漏出
        drop(life);
        drop(shutdown_guard);
    }

    async fn exec_list_tools(
        &self,
        arguments_json: &str,
        cancel: &CancellationToken,
    ) -> Result<String> {
        let args: ListToolsArgs = if arguments_json.trim().is_empty() {
            ListToolsArgs::default()
        } else {
            serde_json::from_str(arguments_json).context("mcp_list_tools 参数 JSON 格式无效")?
        };

        let Some(server) = args
            .server
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            let summaries = self.server_summaries();
            if summaries.is_empty() {
                return Ok("(未配置任何 MCP 服务器)".to_string());
            }
            let mut lines = vec![
                "已配置的 MCP 服务器（未启动任何进程，传入 server 可按需拉取工具目录）："
                    .to_string(),
            ];
            for (name, desc) in summaries {
                lines.push(format!("- {name}: {desc}"));
            }
            return Ok(lines.join("\n"));
        };

        let tools = self.list_tools(server, cancel).await?;
        if tools.is_empty() {
            return Ok(format!("MCP 服务器 `{server}` 未暴露任何工具。"));
        }
        let mut lines = vec![format!(
            "{server} 工具目录（用 mcp_tool_schema 查参数，用 mcp_call 调用）："
        )];
        for tool in tools {
            let desc = if tool.description.is_empty() {
                "(无描述)"
            } else {
                &tool.description
            };
            lines.push(format!("- {}: {desc}", tool.name));
        }
        Ok(lines.join("\n"))
    }

    async fn exec_tool_schema(
        &self,
        arguments_json: &str,
        cancel: &CancellationToken,
    ) -> Result<String> {
        let args: ToolSchemaArgs =
            serde_json::from_str(arguments_json).context("mcp_tool_schema 参数 JSON 格式无效")?;
        let schema = self.tool_schema(&args.server, &args.tool, cancel).await?;
        serde_json::to_string_pretty(&json!({
            "server": schema.server,
            "name": schema.name,
            "description": schema.description,
            "inputSchema": schema.input_schema,
        }))
        .context("序列化 MCP 工具 Schema 失败")
    }

    async fn exec_call(&self, arguments_json: &str, cancel: &CancellationToken) -> Result<String> {
        let args: CallToolArgs =
            serde_json::from_str(arguments_json).context("mcp_call 参数 JSON 格式无效")?;
        self.call_tool(&args.server, &args.tool, args.arguments, cancel)
            .await
    }

    fn lookup_server(&self, server: &str) -> Result<&FileMcpServerConfig> {
        if server.is_empty() {
            bail!("server 不能为空");
        }
        if let Some(cfg) = self.config.servers.get(server) {
            return Ok(cfg);
        }
        if self.config.servers.is_empty() {
            bail!("当前未配置任何 MCP 服务器（请求：{server}）");
        }
        let available = self
            .config
            .servers
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        bail!("未知的 MCP 服务器 `{server}`（已配置：{available}）");
    }

    fn is_shutting_down(&self) -> bool {
        self.shutdown
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active
            > 0
    }

    fn check_not_shutting_down(&self) -> Result<CancellationToken> {
        let st = self
            .shutdown
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.active > 0 {
            bail!("MCP 管理器正在关闭，请稍后重试");
        }
        Ok(st.cancel.clone())
    }

    fn enter_shutdown(&self) -> ShutdownGuard {
        let mut st = self
            .shutdown
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.active += 1;
        st.cancel.cancel();
        ShutdownGuard {
            state: Arc::clone(&self.shutdown),
        }
    }

    async fn begin_rpc(
        &self,
        caller_cancel: &CancellationToken,
    ) -> Result<(OwnedRwLockReadGuard<()>, CancellationToken)> {
        let shutdown_cancel = self.check_not_shutting_down()?;
        let pair = CancelPair {
            caller: caller_cancel,
            shutdown: &shutdown_cancel,
        };
        if pair.is_cancelled() {
            bail!("{}", pair.reason());
        }
        let life = tokio::select! {
            biased;
            _ = pair.cancelled() => bail!("{}", pair.reason()),
            guard = Arc::clone(&self.lifecycle).read_owned() => guard,
        };
        // 二次校验，防止等待读锁期间已触发 shutdown_all
        let shutdown_cancel = self.check_not_shutting_down()?;
        let pair = CancelPair {
            caller: caller_cancel,
            shutdown: &shutdown_cancel,
        };
        if pair.is_cancelled() {
            bail!("{}", pair.reason());
        }
        Ok((life, shutdown_cancel))
    }

    async fn slot_for(&self, server: &str) -> Arc<Mutex<ServerSlot>> {
        let mut state = self.state.lock().await;
        Arc::clone(
            state
                .slots
                .entry(server.to_string())
                .or_insert_with(|| Arc::new(Mutex::new(ServerSlot::default()))),
        )
    }

    async fn ensure_connected<'a>(
        &self,
        slot: &'a mut ServerSlot,
        server: &str,
        cfg: &FileMcpServerConfig,
        cancel: &CancelPair<'_>,
    ) -> Result<&'a mut ServerConn> {
        if let Some(conn) = slot.conn.as_mut() {
            if conn.process.is_alive() {
                return Ok(slot.conn.as_mut().expect("刚校验过连接存在"));
            }
            tracing::warn!(
                target: "mcp",
                server = %server,
                "检测到 MCP 子进程已退出，将清理句柄并重新启动"
            );
            if let Some(dead) = slot.conn.take() {
                dead.shutdown().await;
            }
        }

        if cancel.is_cancelled() {
            bail!("{}", cancel.reason());
        }

        let mut conn = spawn_server(server, cfg, &self.work_dir)?;
        if let Err(err) = handshake(&mut conn, self.request_timeout, cancel).await {
            conn.shutdown().await;
            return Err(err);
        }
        conn.last_used = Instant::now();
        slot.conn = Some(conn);
        Ok(slot.conn.as_mut().expect("刚插入新连接"))
    }
}

#[derive(Default, Deserialize)]
struct ListToolsArgs {
    #[serde(default)]
    server: Option<String>,
}

#[derive(Deserialize)]
struct ToolSchemaArgs {
    server: String,
    tool: String,
}

#[derive(Deserialize)]
struct CallToolArgs {
    server: String,
    tool: String,
    #[serde(default = "default_empty_object")]
    arguments: Value,
}

fn default_empty_object() -> Value {
    json!({})
}

fn normalize_call_arguments(arguments: Value) -> Result<Value> {
    match arguments {
        Value::Null => Ok(json!({})),
        Value::Object(_) => Ok(arguments),
        _ => bail!("arguments 必须是 JSON 对象"),
    }
}

async fn lock_slot_cancellable<'a>(
    slot: &'a Mutex<ServerSlot>,
    cancel: &CancelPair<'_>,
) -> Result<tokio::sync::MutexGuard<'a, ServerSlot>> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => bail!("{}", cancel.reason()),
        guard = slot.lock() => Ok(guard),
    }
}

fn resolve_path_for_prefix(path: &Path) -> PathBuf {
    if let Ok(canon) = path.canonicalize() {
        return canon;
    }
    let mut normalized = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    let mut cursor = normalized.as_path();
    let mut missing = Vec::new();
    while !cursor.exists() {
        let Some(name) = cursor.file_name() else {
            return normalized;
        };
        missing.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            return normalized;
        };
        cursor = parent;
    }
    let mut resolved = cursor.canonicalize().unwrap_or_else(|_| cursor.to_path_buf());
    for seg in missing.into_iter().rev() {
        resolved.push(seg);
    }
    resolved
}

fn spawn_server(server: &str, cfg: &FileMcpServerConfig, work_dir: &Path) -> Result<ServerConn> {
    let command = cfg.command.trim();
    if command.is_empty() {
        bail!("MCP 服务器 `{server}` 的 command 不能为空");
    }

    let resolved_cwd = match cfg.cwd.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let path = PathBuf::from(raw);
            if path.is_absolute() {
                path
            } else {
                work_dir.join(path)
            }
        }
        None => work_dir.to_path_buf(),
    };

    let mut cmd = Command::new(command);
    cmd.args(&cfg.args)
        .envs(&cfg.env)
        .current_dir(&resolved_cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    // Unix 下放入独立进程组，确保空闲回收、超时中断与 Drop 都能一并清理子进程树
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("启动 MCP 服务器 `{server}` 失败：{command}"))?;

    let pid = child.id();
    let stdin = child
        .stdin
        .take()
        .with_context(|| format!("无法捕获 MCP 服务器 `{server}` 的 stdin"))?;
    let stdout = child
        .stdout
        .take()
        .with_context(|| format!("无法捕获 MCP 服务器 `{server}` 的 stdout"))?;
    let stderr = child.stderr.take();
    let stderr_task = stderr.map(|pipe| {
        let name = server.to_string();
        tokio::spawn(drain_stderr(pipe, name))
    });

    tracing::debug!(
        target: "mcp",
        server = %server,
        pid = ?pid,
        cwd = %resolved_cwd.display(),
        "已按需拉起 MCP 子进程"
    );

    Ok(ServerConn {
        server_name: server.to_string(),
        stdin: Some(stdin),
        stdout: Some(BufReader::new(stdout)),
        stderr_task,
        next_id: 1,
        last_used: Instant::now(),
        cached_tools: None,
        process: ServerProcess {
            child,
            pid,
            child_reaped: false,
            group_cleaned: false,
        },
    })
}

async fn handshake(
    conn: &mut ServerConn,
    timeout: Duration,
    cancel: &CancelPair<'_>,
) -> Result<()> {
    let init_params = json!({
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {
            "name": "happycode",
            "version": env!("CARGO_PKG_VERSION"),
        },
    });
    let result = conn
        .request("initialize", Some(init_params), timeout, cancel)
        .await
        .map_err(RpcError::into_anyhow)
        .with_context(|| format!("MCP 服务器 `{}` initialize 握手失败", conn.server_name))?;

    validate_initialize_result(&conn.server_name, &result)?;

    conn.notify("notifications/initialized", None, timeout, cancel)
        .await
        .with_context(|| {
            format!(
                "MCP 服务器 `{}` 发送 notifications/initialized 失败",
                conn.server_name
            )
        })?;
    Ok(())
}

fn validate_initialize_result(server: &str, result: &Value) -> Result<()> {
    let obj = result
        .as_object()
        .with_context(|| format!("MCP 服务器 `{server}` 的 initialize 响应 result 必须是 JSON 对象"))?;
    let negotiated = obj
        .get("protocolVersion")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .with_context(|| {
            format!("MCP 服务器 `{server}` 的 initialize 响应缺少有效的 protocolVersion")
        })?;
    if negotiated != MCP_PROTOCOL_VERSION {
        bail!(
            "MCP 服务器 `{server}` 协商了不支持的协议版本 `{negotiated}`（客户端仅支持 `{MCP_PROTOCOL_VERSION}`）"
        );
    }
    if !obj.get("capabilities").is_some_and(Value::is_object) {
        bail!("MCP 服务器 `{server}` 的 initialize 响应缺少有效的 capabilities 对象");
    }
    if !obj.get("serverInfo").is_some_and(Value::is_object) {
        bail!("MCP 服务器 `{server}` 的 initialize 响应缺少有效的 serverInfo 对象");
    }
    Ok(())
}

fn build_server_request_reply(msg: &Value, req_id: &Value, method: Option<&str>) -> Value {
    if msg.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32600,
                "message": "Invalid Request: jsonrpc must be \"2.0\"",
            },
        });
    }
    match method {
        Some("ping") => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {},
        }),
        Some(other) => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {other}"),
            },
        }),
        None => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32600,
                "message": "Invalid Request: method must be a string",
            },
        }),
    }
}

async fn read_line_capped(
    reader: &mut BufReader<ChildStdout>,
    limit: usize,
) -> Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .await
            .context("读取 MCP 子进程 stdout 失败")?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len() + take > limit {
                reader.consume(take);
                bail!("MCP 响应单行超过上限 ({limit} 字节)");
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        }
        let len = available.len();
        if buf.len() + len > limit {
            reader.consume(len);
            bail!("MCP 响应单行超过上限 ({limit} 字节)");
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }
    let line = String::from_utf8(buf).context("MCP stdout 输出包含无效 UTF-8")?;
    Ok(Some(line))
}

async fn drain_stderr<R: AsyncRead + Unpin>(mut reader: R, server: String) {
    let mut read_buf = [0u8; 4096];
    let mut line_buf = Vec::new();
    let mut truncated = false;

    loop {
        match reader.read(&mut read_buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                for &byte in &read_buf[..n] {
                    if byte == b'\n' {
                        emit_stderr_line(&server, &mut line_buf, truncated);
                        truncated = false;
                    } else if byte != b'\r' {
                        if line_buf.len() < MAX_STDERR_LOG_BYTES {
                            line_buf.push(byte);
                        } else {
                            truncated = true;
                        }
                    }
                }
            }
        }
    }

    if !line_buf.is_empty() {
        emit_stderr_line(&server, &mut line_buf, truncated);
    }
}

fn emit_stderr_line(server: &str, line_buf: &mut Vec<u8>, truncated: bool) {
    let text = String::from_utf8_lossy(line_buf);
    if truncated {
        tracing::debug!(target: "mcp", server = %server, "[stderr] {text}…(truncated)");
    } else if !text.is_empty() {
        tracing::debug!(target: "mcp", server = %server, "[stderr] {text}");
    }
    line_buf.clear();
}

fn format_rpc_error(server: &str, err_obj: &Value) -> anyhow::Error {
    let code = err_obj.get("code").and_then(Value::as_i64);
    let message = err_obj
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("未知错误");
    match (code, err_obj.get("data")) {
        (Some(code), Some(data)) if !data.is_null() => {
            anyhow!("MCP 服务器 `{server}` 返回错误 ({code}): {message} ({data})")
        }
        (Some(code), _) => anyhow!("MCP 服务器 `{server}` 返回错误 ({code}): {message}"),
        (None, _) => anyhow!("MCP 服务器 `{server}` 返回错误: {message}"),
    }
}

fn format_tool_call_result(result: &Value) -> String {
    let Some(items) = result.get("content").and_then(Value::as_array) else {
        if let Some(structured) = result.get("structuredContent") {
            return serde_json::to_string_pretty(structured).unwrap_or_else(|_| structured.to_string());
        }
        return "(无返回内容)".to_string();
    };
    if items.is_empty() {
        if let Some(structured) = result.get("structuredContent") {
            return serde_json::to_string_pretty(structured).unwrap_or_else(|_| structured.to_string());
        }
        return "(无返回内容)".to_string();
    }

    let mut parts = Vec::with_capacity(items.len());
    for item in items {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "text" => {
                if let Some(text) = item.get("text").and_then(Value::as_str) {
                    parts.push(text.to_string());
                } else {
                    parts.push(item.to_string());
                }
            }
            "resource" => {
                let Some(resource) = item.get("resource") else {
                    parts.push(item.to_string());
                    continue;
                };
                let uri = resource.get("uri").and_then(Value::as_str).unwrap_or("");
                let mime = resource
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("application/octet-stream");
                if let Some(text) = resource.get("text").and_then(Value::as_str) {
                    if uri.is_empty() {
                        parts.push(text.to_string());
                    } else {
                        parts.push(format!("[resource: {uri}]\n{text}"));
                    }
                } else if let Some(blob) = resource.get("blob").and_then(Value::as_str) {
                    parts.push(format!(
                        "[resource: {uri} (binary, {mime}, {} base64 chars)]",
                        blob.len()
                    ));
                } else if !uri.is_empty() {
                    parts.push(format!("[resource: {uri}]"));
                } else {
                    parts.push(resource.to_string());
                }
            }
            "image" | "audio" => {
                let mime = item
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                let data_len = item
                    .get("data")
                    .and_then(Value::as_str)
                    .map(str::len)
                    .unwrap_or(0);
                parts.push(format!("[{kind}: {mime}, {data_len} base64 chars]"));
            }
            _ => parts.push(item.to_string()),
        }
    }
    parts.join("\n")
}

fn summarize_server(cfg: &FileMcpServerConfig) -> String {
    cfg.description
        .as_deref()
        .map(|d| one_line_truncated(d, MAX_BRIEF_DESC_CHARS))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("stdio: {}", cfg.command.trim()))
}

fn idle_timeout_for(cfg: &FileMcpServerConfig) -> Duration {
    Duration::from_secs(cfg.idle_timeout_secs.unwrap_or(DEFAULT_IDLE_TIMEOUT_SECS))
}

fn one_line_truncated(raw: &str, max_chars: usize) -> String {
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    let collapsed = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
    if max_chars == 0 || collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = collapsed.chars().take(keep).collect();
    out.push('…');
    out
}

#[cfg(unix)]
async fn process_group_alive_async(pid: u32) -> bool {
    Command::new("kill")
        .args(["-0", &format!("-{pid}")])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .is_ok_and(|s| s.success())
}

#[cfg(unix)]
fn process_group_alive_sync(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &format!("-{pid}")])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

async fn signal_process_group_async(pid: u32, force: bool) {
    #[cfg(unix)]
    {
        let sig = if force { "-9" } else { "-TERM" };
        let _ = Command::new("kill")
            .args([sig, &format!("-{pid}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
    #[cfg(windows)]
    {
        let _ = force;
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
}

fn kill_process_group_sync(pid: u32) {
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
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "happycode_mcp_{prefix}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("创建测试临时目录失败");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const MOCK_SERVER_PY: &str = r#"
import json
import os
import subprocess
import sys
import time

state_dir = sys.argv[1]
spawn_file = os.path.join(state_dir, "spawns")
pids_file = os.path.join(state_dir, "pids")
init_notif_file = os.path.join(state_dir, "initialized")

with open(spawn_file, "a", encoding="utf-8") as f:
    f.write("1\n")

# 在同一进程组内拉起一个后台子进程，验证销毁时会一并清理进程组
child = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

with open(pids_file, "a", encoding="utf-8") as f:
    f.write(f"{os.getpid()},{child.pid}\n")

# 持续输出一点 stderr，验证 stderr 不会被管道阻塞
sys.stderr.write("mock server started\n")
sys.stderr.flush()

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")

    if method == "initialize":
        # 先发非 JSON 行、主动通知、带 id 的 ping 和不支持的服务端请求，并验证客户端回复后才返回结果
        sys.stdout.write("noisy non-json stdout line\n")
        sys.stdout.flush()
        send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info"}})
        send({"jsonrpc": "2.0", "id": msg_id, "method": "ping"})
        ping_reply = json.loads(sys.stdin.readline())
        assert ping_reply == {"jsonrpc": "2.0", "id": msg_id, "result": {}}, f"bad ping reply: {ping_reply}"
        send({"jsonrpc": "2.0", "id": "srv-9", "method": "sampling/createMessage"})
        err_reply = json.loads(sys.stdin.readline())
        assert err_reply.get("jsonrpc") == "2.0", f"bad err jsonrpc: {err_reply}"
        assert err_reply.get("id") == "srv-9", f"bad err id: {err_reply}"
        assert err_reply.get("error", {}).get("code") == -32601, f"bad err code: {err_reply}"
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-mcp", "version": "1.0.0"},
            },
        })
    elif method == "notifications/initialized":
        with open(init_notif_file, "a", encoding="utf-8") as f:
            f.write("ok\n")
    elif method == "tools/list":
        cursor = (msg.get("params") or {}).get("cursor")
        if cursor is None:
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "tools": [
                        {
                            "name": "echo",
                            "description": "回显输入消息。\n第二行详细说明不应出现在目录里。",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "msg": {"type": "string", "description": "secret_schema_marker"}
                                },
                                "required": ["msg"],
                            },
                        }
                    ],
                    "nextCursor": "page2",
                },
            })
        elif cursor == "page2":
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "tools": [
                        {
                            "name": "resource_demo",
                            "description": "返回文本、资源与图片占位符",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                        {
                            "name": "fail_soft",
                            "description": "返回 isError: true",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                        {
                            "name": "crash_now",
                            "description": "直接崩溃退出",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                        {
                            "name": "slow_op",
                            "description": "慢操作用于验证超时与取消",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                        {
                            "name": "rpc_err",
                            "description": "返回 JSON-RPC error",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                    ]
                },
            })
    elif method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "echo":
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"echo:{args.get('msg', '')}"}],
                    "isError": False,
                },
            })
        elif name == "resource_demo":
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [
                        {"type": "text", "text": "hello"},
                        {
                            "type": "resource",
                            "resource": {"uri": "mem://doc.txt", "text": "doc body"},
                        },
                        {
                            "type": "resource",
                            "resource": {
                                "uri": "mem://bin.dat",
                                "mimeType": "application/octet-stream",
                                "blob": "YWJjZA==",
                            },
                        },
                        {
                            "type": "image",
                            "mimeType": "image/png",
                            "data": "iVBORw0KGgo=",
                        },
                    ]
                },
            })
        elif name == "fail_soft":
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": "bad input"}],
                    "isError": True,
                },
            })
        elif name == "rpc_err":
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": "invalid params"},
            })
        elif name == "crash_now":
            os._exit(42)
        elif name == "slow_op":
            time.sleep(10)
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": "late"}]},
            })
"#;

    fn write_mock_server(dir: &Path) -> PathBuf {
        let script = dir.join("mock_mcp.py");
        fs::write(&script, MOCK_SERVER_PY).expect("写入 mock MCP 脚本失败");
        script
    }

    fn mock_config(
        script: &Path,
        state_dir: &Path,
        idle_timeout_secs: Option<u64>,
    ) -> FileMcpConfig {
        let mut servers = BTreeMap::new();
        servers.insert(
            "mock".to_string(),
            FileMcpServerConfig {
                command: "python3".to_string(),
                args: vec![
                    script.to_string_lossy().into_owned(),
                    state_dir.to_string_lossy().into_owned(),
                ],
                env: BTreeMap::new(),
                cwd: None,
                description: Some("模拟 MCP 服务\n忽略第二行".to_string()),
                idle_timeout_secs,
            },
        );
        FileMcpConfig { servers }
    }

    fn spawn_count(state_dir: &Path) -> usize {
        let path = state_dir.join("spawns");
        fs::read_to_string(path)
            .map(|s| s.lines().count())
            .unwrap_or(0)
    }

    #[cfg(unix)]
    fn recorded_pid_pairs(state_dir: &Path) -> Vec<(u32, u32)> {
        let path = state_dir.join("pids");
        fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| {
                let (a, b) = line.split_once(',')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            })
            .collect()
    }

    #[cfg(unix)]
    fn pid_is_alive(pid: u32) -> bool {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    #[cfg(unix)]
    async fn wait_pid_gone(pid: u32) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if !pid_is_alive(pid) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("进程 PID {pid} 在超时后仍未退出");
    }

    #[test]
    fn empty_config_exposes_no_tools() {
        let mgr = McpManager::new(FileMcpConfig::default(), PathBuf::from("."));
        assert!(mgr.is_empty());
        assert!(mgr.server_summaries().is_empty());
        assert!(mgr.tool_definitions().is_empty());
    }

    #[test]
    fn multiple_servers_expose_exactly_three_thin_meta_tools() {
        let mut servers = BTreeMap::new();
        for (name, desc) in [
            ("alpha", Some("第一个服务")),
            ("beta", None),
            ("gamma", Some("第三服务\n附带额外说明")),
        ] {
            servers.insert(
                name.to_string(),
                FileMcpServerConfig {
                    command: format!("{name}-bin"),
                    description: desc.map(str::to_string),
                    ..Default::default()
                },
            );
        }
        let mgr = McpManager::new(FileMcpConfig { servers }, PathBuf::from("."));
        assert!(!mgr.is_empty());
        assert_eq!(
            mgr.server_summaries(),
            vec![
                ("alpha".to_string(), "第一个服务".to_string()),
                ("beta".to_string(), "stdio: beta-bin".to_string()),
                ("gamma".to_string(), "第三服务".to_string()),
            ]
        );
        let defs = mgr.tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.function.name.as_str()).collect();
        assert_eq!(names, vec!["mcp_list_tools", "mcp_tool_schema", "mcp_call"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn end_to_end_lazy_lifecycle_and_reap_shutdown() {
        let tmp = TempDirGuard::new("e2e");
        let script = write_mock_server(tmp.path());
        let mgr = McpManager::new(mock_config(&script, tmp.path(), Some(0)), tmp.path().to_path_buf());
        let cancel = CancellationToken::new();

        // 1. 构造后零进程
        assert_eq!(spawn_count(tmp.path()), 0);

        // 2. mcp_list_tools 无参数仅返回静态概览，零子进程启动
        let overview = mgr
            .execute_meta_tool("mcp_list_tools", "{}", &cancel)
            .await
            .unwrap();
        assert!(overview.contains("mock: 模拟 MCP 服务"));
        assert!(!overview.contains("忽略第二行"));
        assert_eq!(spawn_count(tmp.path()), 0);

        // 3. 指定 server 懒启动并拉取分页工具目录，不倾倒 inputSchema
        let catalog = mgr
            .execute_meta_tool("mcp_list_tools", r#"{"server":"mock"}"#, &cancel)
            .await
            .unwrap();
        assert_eq!(spawn_count(tmp.path()), 1);
        assert!(catalog.contains("- echo: 回显输入消息。"));
        assert!(catalog.contains("- resource_demo:"));
        assert!(!catalog.contains("第二行详细说明"));
        assert!(!catalog.contains("secret_schema_marker"));
        assert!(tmp.path().join("initialized").exists());

        // 4. 按需取单工具 Schema（复用同一子进程）
        let schema_json = mgr
            .execute_meta_tool(
                "mcp_tool_schema",
                r#"{"server":"mock","tool":"echo"}"#,
                &cancel,
            )
            .await
            .unwrap();
        let schema_val: Value = serde_json::from_str(&schema_json).unwrap();
        assert_eq!(schema_val["server"], "mock");
        assert_eq!(schema_val["name"], "echo");
        assert_eq!(
            schema_val["inputSchema"]["properties"]["msg"]["description"],
            "secret_schema_marker"
        );
        assert_eq!(spawn_count(tmp.path()), 1);

        // 5. 执行 tools/call 并格式化 text / resource / image
        let echo = mgr
            .execute_meta_tool(
                "mcp_call",
                r#"{"server":"mock","tool":"echo","arguments":{"msg":"hi"}}"#,
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(echo, "echo:hi");

        let res_out = mgr
            .execute_meta_tool(
                "mcp_call",
                r#"{"server":"mock","tool":"resource_demo"}"#,
                &cancel,
            )
            .await
            .unwrap();
        assert!(res_out.contains("hello"));
        assert!(res_out.contains("[resource: mem://doc.txt]\ndoc body"));
        assert!(res_out.contains("mem://bin.dat (binary, application/octet-stream, 8 base64 chars)"));
        assert!(res_out.contains("[image: image/png, 12 base64 chars]"));
        assert!(!res_out.contains("YWJjZA=="));
        assert!(!res_out.contains("iVBORw0KGgo="));
        assert_eq!(spawn_count(tmp.path()), 1);

        // 6. isError 与 JSON-RPC error 报错但保持连接存活
        let soft_err = mgr
            .execute_meta_tool("mcp_call", r#"{"server":"mock","tool":"fail_soft"}"#, &cancel)
            .await
            .unwrap_err();
        assert!(soft_err.to_string().contains("bad input"));
        let rpc_err = mgr
            .execute_meta_tool("mcp_call", r#"{"server":"mock","tool":"rpc_err"}"#, &cancel)
            .await
            .unwrap_err();
        assert!(rpc_err.to_string().contains("-32602"));
        assert_eq!(spawn_count(tmp.path()), 1);

        // 7. reap_idle(idle_timeout_secs=0) 彻底回收子进程及进程组内孙进程
        assert_eq!(mgr.reap_idle().await, 1);
        let first_pair = recorded_pid_pairs(tmp.path())[0];
        wait_pid_gone(first_pair.0).await;
        wait_pid_gone(first_pair.1).await;

        // 8. 回收后再次调用会自动重启，再由 shutdown_all 彻底销毁
        let echo2 = mgr
            .execute_meta_tool(
                "mcp_call",
                r#"{"server":"mock","tool":"echo","arguments":{"msg":"again"}}"#,
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(echo2, "echo:again");
        assert_eq!(spawn_count(tmp.path()), 2);

        mgr.shutdown_all().await;
        let second_pair = recorded_pid_pairs(tmp.path())[1];
        wait_pid_gone(second_pair.0).await;
        wait_pid_gone(second_pair.1).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn reap_idle_keeps_active_server_alive() {
        let tmp = TempDirGuard::new("reap_keep");
        let script = write_mock_server(tmp.path());
        let mgr = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );
        let cancel = CancellationToken::new();

        mgr.list_tools("mock", &cancel).await.unwrap();
        assert_eq!(mgr.reap_idle().await, 0);
        let (pid, _) = recorded_pid_pairs(tmp.path())[0];
        assert!(pid_is_alive(pid));

        mgr.shutdown_all().await;
        wait_pid_gone(pid).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn crash_cleans_handle_and_next_call_restarts() {
        let tmp = TempDirGuard::new("crash");
        let script = write_mock_server(tmp.path());
        let mgr = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );
        let cancel = CancellationToken::new();

        let err = mgr
            .call_tool("mock", "crash_now", json!({}), &cancel)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("退出") || err.to_string().contains("stdout"));
        assert_eq!(spawn_count(tmp.path()), 1);

        let recovered = mgr
            .call_tool("mock", "echo", json!({"msg": "ok"}), &cancel)
            .await
            .unwrap();
        assert_eq!(recovered, "echo:ok");
        assert_eq!(spawn_count(tmp.path()), 2);

        mgr.shutdown_all().await;
        for (pid, child_pid) in recorded_pid_pairs(tmp.path()) {
            wait_pid_gone(pid).await;
            wait_pid_gone(child_pid).await;
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_and_cancel_interrupt_and_cleanup_process() {
        let tmp = TempDirGuard::new("timeout_cancel");
        let script = write_mock_server(tmp.path());
        let mgr = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        )
        .with_request_timeout(Duration::from_millis(250));

        // 预取消令牌不应拉起任何进程
        let pre_cancelled = CancellationToken::new();
        pre_cancelled.cancel();
        assert!(mgr.list_tools("mock", &pre_cancelled).await.is_err());
        assert_eq!(spawn_count(tmp.path()), 0);

        // 超时中断并销毁进程
        let cancel = CancellationToken::new();
        let err = mgr
            .call_tool("mock", "slow_op", json!({}), &cancel)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("超时"));
        let first_pair = recorded_pid_pairs(tmp.path())[0];
        wait_pid_gone(first_pair.0).await;
        wait_pid_gone(first_pair.1).await;

        // 取消令牌秒断并销毁进程
        let mgr_long = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );
        let tok = CancellationToken::new();
        let tok_fire = tok.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            tok_fire.cancel();
        });
        let started = Instant::now();
        let err = mgr_long
            .call_tool("mock", "slow_op", json!({}), &tok)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("取消"));
        assert!(started.elapsed() < Duration::from_secs(3));
        let second_pair = recorded_pid_pairs(tmp.path())[1];
        wait_pid_gone(second_pair.0).await;
        wait_pid_gone(second_pair.1).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drop_kills_process_group_only_when_last_clone_drops() {
        let tmp = TempDirGuard::new("drop");
        let script = write_mock_server(tmp.path());
        let mgr = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );
        let mgr_clone = mgr.clone();
        let cancel = CancellationToken::new();

        mgr.list_tools("mock", &cancel).await.unwrap();
        let (pid, child_pid) = recorded_pid_pairs(tmp.path())[0];

        // 丢弃其中一个 clone 不应影响仍在使用的连接
        drop(mgr_clone);
        assert!(pid_is_alive(pid));

        // 丢弃最后一个引用时必须自动清理进程组
        drop(mgr);
        wait_pid_gone(pid).await;
        wait_pid_gone(child_pid).await;
    }

    #[tokio::test]
    async fn validates_unknown_server_tool_and_bad_arguments() {
        let tmp = TempDirGuard::new("validation");
        let script = write_mock_server(tmp.path());
        let mgr = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );
        let cancel = CancellationToken::new();

        let err = mgr
            .list_tools("missing", &cancel)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("未知的 MCP 服务器"));
        assert_eq!(spawn_count(tmp.path()), 0);

        let err = mgr
            .call_tool("mock", "echo", json!("not-an-object"), &cancel)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("JSON 对象"));
        assert_eq!(spawn_count(tmp.path()), 0);

        #[cfg(unix)]
        {
            let err = mgr
                .tool_schema("mock", "no_such_tool", &cancel)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("未找到工具"));
            mgr.shutdown_all().await;
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn leader_exiting_on_term_still_kills_term_ignoring_descendant() {
        let script_src = r#"
import json
import os
import signal
import subprocess
import sys

state_dir = sys.argv[1]
child = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
with open(os.path.join(state_dir, "pids"), "a", encoding="utf-8") as f:
    f.write(f"{os.getpid()},{child.pid}\n")

def handle_term(_signum, _frame):
    # 模拟组长响应 SIGTERM 立刻退出，但同组后代忽略 SIGTERM 仍存活
    os._exit(0)

signal.signal(signal.SIGTERM, handle_term)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "term-exit", "version": "1.0"},
            },
        }
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": []}}
    elif method == "tools/call":
        os._exit(42)
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
        let tmp = TempDirGuard::new("term_descendant");
        let script = tmp.path().join("term_exit.py");
        fs::write(&script, script_src).unwrap();

        // 1. shutdown_all：组长响应 SIGTERM 立即退出后，仍须强制销毁忽略 SIGTERM 的后代
        let mgr = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );
        let cancel = CancellationToken::new();
        mgr.list_tools("mock", &cancel).await.unwrap();
        let (leader1, child1) = recorded_pid_pairs(tmp.path())[0];
        // 等待后代进程注册完成 SIG_IGN 处理器
        tokio::time::sleep(Duration::from_millis(120)).await;
        mgr.shutdown_all().await;
        wait_pid_gone(leader1).await;
        wait_pid_gone(child1).await;

        // 2. 组长崩溃退出：仍须清理忽略 SIGTERM 的后代
        let mgr_crash = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );
        let _ = mgr_crash.call_tool("mock", "boom", json!({}), &cancel).await;
        let (leader2, child2) = recorded_pid_pairs(tmp.path())[1];
        wait_pid_gone(leader2).await;
        wait_pid_gone(child2).await;
        mgr_crash.shutdown_all().await;

        // 3. Drop：最后一个引用丢弃时同样清理忽略 SIGTERM 的后代
        let mgr_drop = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );
        mgr_drop.list_tools("mock", &cancel).await.unwrap();
        let (leader3, child3) = recorded_pid_pairs(tmp.path())[2];
        tokio::time::sleep(Duration::from_millis(120)).await;
        drop(mgr_drop);
        wait_pid_gone(leader3).await;
        wait_pid_gone(child3).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn concurrent_shutdown_all_blocks_respawn_and_interrupts_slow_call() {
        let tmp = TempDirGuard::new("concurrent_shutdown");
        let script = write_mock_server(tmp.path());
        let mgr = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );

        let mgr_slow = mgr.clone();
        let slow_task = tokio::spawn(async move {
            mgr_slow
                .call_tool("mock", "slow_op", json!({}), &CancellationToken::new())
                .await
        });

        // 等 slow_op 真正拉起子进程
        let deadline = Instant::now() + Duration::from_secs(3);
        while spawn_count(tmp.path()) == 0 {
            assert!(Instant::now() < deadline, "等待 mock 启动超时");
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;

        let mgr_sd1 = mgr.clone();
        let mgr_sd2 = mgr.clone();
        let mgr_race = mgr.clone();
        let sd1 = tokio::spawn(async move { mgr_sd1.shutdown_all().await });
        let sd2 = tokio::spawn(async move { mgr_sd2.shutdown_all().await });
        tokio::task::yield_now().await;
        let race_res = mgr_race
            .call_tool("mock", "echo", json!({"msg": "during_shutdown"}), &CancellationToken::new())
            .await;

        sd1.await.unwrap();
        sd2.await.unwrap();
        let slow_res = slow_task.await.unwrap();
        assert!(slow_res.is_err());
        assert!(race_res.is_err());
        assert_eq!(spawn_count(tmp.path()), 1);
        for (pid, child_pid) in recorded_pid_pairs(tmp.path()) {
            wait_pid_gone(pid).await;
            wait_pid_gone(child_pid).await;
        }

        // 关闭结束后再次调用可正常重启
        let after = mgr
            .call_tool("mock", "echo", json!({"msg": "reborn"}), &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(after, "echo:reborn");
        assert_eq!(spawn_count(tmp.path()), 2);
        mgr.shutdown_all().await;
        for (pid, child_pid) in recorded_pid_pairs(tmp.path()) {
            wait_pid_gone(pid).await;
            wait_pid_gone(child_pid).await;
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn reap_idle_holds_slot_lock_until_old_process_exits() {
        let script_src = r#"
import json
import os
import signal
import sys
import time

state_dir = sys.argv[1]
pids_file = os.path.join(state_dir, "pids")
events_file = os.path.join(state_dir, "events")
exiting_file = os.path.join(state_dir, "exiting")
release_file = os.path.join(state_dir, "release_exit")

def log_event(text):
    with open(events_file, "a", encoding="utf-8") as f:
        f.write(text + "\n")

def finish():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(exiting_file, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    deadline = time.monotonic() + 0.4
    while not os.path.exists(release_file) and time.monotonic() < deadline:
        time.sleep(0.005)
    log_event(f"exit:{os.getpid()}")
    os._exit(0)

signal.signal(signal.SIGTERM, lambda _s, _f: finish())
with open(pids_file, "a", encoding="utf-8") as f:
    f.write(f"{os.getpid()},0\n")
log_event(f"start:{os.getpid()}")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "slow-exit", "version": "1.0"},
            },
        }
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": []}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()

finish()
"#;
        let tmp = TempDirGuard::new("reap_no_overlap");
        let script = tmp.path().join("slow_exit.py");
        fs::write(&script, script_src).unwrap();
        let mgr = McpManager::new(
            mock_config(&script, tmp.path(), Some(0)),
            tmp.path().to_path_buf(),
        );
        let cancel = CancellationToken::new();

        mgr.list_tools("mock", &cancel).await.unwrap();
        let mgr_reap = mgr.clone();
        let mgr_call = mgr.clone();
        let reap_task = tokio::spawn(async move { mgr_reap.reap_idle().await });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !tmp.path().join("exiting").exists() {
            assert!(Instant::now() < deadline, "等待旧进程进入退出流程超时");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let list_task =
            tokio::spawn(async move { mgr_call.list_tools("mock", &CancellationToken::new()).await });
        // 让并发的 list_tools 充分运行到槽位锁竞争点，核验旧进程未退出前未拉起新进程
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        let mid_events: Vec<String> = fs::read_to_string(tmp.path().join("events"))
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(
            mid_events.len(),
            1,
            "旧进程仍在退出阶段，list_tools 必须被槽位锁阻塞而不得拉起新进程: {mid_events:?}"
        );

        // 放行旧进程完成退出，确保在 GRACEFUL_SHUTDOWN_TIMEOUT 内优雅退出并释放槽位锁
        fs::write(tmp.path().join("release_exit"), "go").unwrap();

        assert_eq!(reap_task.await.unwrap(), 1);
        list_task.await.unwrap().unwrap();

        let events: Vec<String> = fs::read_to_string(tmp.path().join("events"))
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert!(events.len() >= 3, "实际事件: {events:?}");
        assert!(events[0].starts_with("start:"));
        assert!(
            events[1].starts_with("exit:"),
            "旧进程退出前不应启动新进程: {events:?}"
        );
        assert!(events[2].starts_with("start:"), "事件顺序异常: {events:?}");
        assert_eq!(
            events[0].strip_prefix("start:"),
            events[1].strip_prefix("exit:"),
            "exit 事件应属于首个旧进程: {events:?}"
        );
        assert_ne!(
            events[0].strip_prefix("start:"),
            events[2].strip_prefix("start:"),
            "重启后应拉起新进程: {events:?}"
        );

        mgr.shutdown_all().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn validate_initialize_and_jsonrpc_version() {
        let cases: &[(&str, &str, &str)] = &[
            (
                "missing_protocol_version",
                r#"{"jsonrpc":"2.0","id":msg_id,"result":{"capabilities":{},"serverInfo":{"name":"x","version":"1"}}}"#,
                "protocolVersion",
            ),
            (
                "unsupported_protocol_version",
                r#"{"jsonrpc":"2.0","id":msg_id,"result":{"protocolVersion":"2099-01-01","capabilities":{},"serverInfo":{"name":"x","version":"1"}}}"#,
                "不支持的协议版本",
            ),
            (
                "null_result",
                r#"{"jsonrpc":"2.0","id":msg_id,"result":None}"#,
                "JSON 对象",
            ),
            (
                "missing_capabilities",
                r#"{"jsonrpc":"2.0","id":msg_id,"result":{"protocolVersion":"2024-11-05","serverInfo":{"name":"x","version":"1"}}}"#,
                "capabilities",
            ),
            (
                "missing_server_info",
                r#"{"jsonrpc":"2.0","id":msg_id,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}"#,
                "serverInfo",
            ),
            (
                "wrong_jsonrpc_version",
                r#"{"jsonrpc":"1.0","id":msg_id,"result":{"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"x","version":"1"}}}"#,
                "jsonrpc",
            ),
            (
                "missing_jsonrpc_version",
                r#"{"id":msg_id,"result":{"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"x","version":"1"}}}"#,
                "jsonrpc",
            ),
        ];

        for (label, resp_expr, expected_substr) in cases {
            let tmp = TempDirGuard::new(label);
            let script = tmp.path().join("bad_init.py");
            let script_src = format!(
                r#"
import json, os, sys
state_dir = sys.argv[1]
with open(os.path.join(state_dir, "pids"), "a", encoding="utf-8") as f:
    f.write(f"{{os.getpid()}},0\n")
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        sys.stdout.write(json.dumps({resp_expr}) + "\n")
        sys.stdout.flush()
    elif method == "notifications/initialized":
        with open(os.path.join(state_dir, "initialized"), "w", encoding="utf-8") as f:
            f.write("bad\n")
"#
            );
            fs::write(&script, script_src).unwrap();
            let mgr = McpManager::new(
                mock_config(&script, tmp.path(), Some(60)),
                tmp.path().to_path_buf(),
            );
            let err = mgr
                .list_tools("mock", &CancellationToken::new())
                .await
                .unwrap_err();
            let full = format!("{err:#}");
            assert!(
                full.contains(expected_substr),
                "用例 {label} 预期包含 `{expected_substr}`，实际：{full}"
            );
            assert!(
                !tmp.path().join("initialized").exists(),
                "用例 {label} 握手失败时不应发送 notifications/initialized"
            );
            let (pid, _) = recorded_pid_pairs(tmp.path())[0];
            wait_pid_gone(pid).await;
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn incomplete_pagination_and_duplicate_cursor_are_not_cached() {
        let script_src = r#"
import json, os, sys

state_dir = sys.argv[1]
mode = sys.argv[2]
count_file = os.path.join(state_dir, "list_calls")

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "pager", "version": "1.0"},
            },
        }
    elif method == "tools/list":
        with open(count_file, "a", encoding="utf-8") as f:
            f.write("1\n")
        cursor = (msg.get("params") or {}).get("cursor")
        if mode == "dup":
            nxt = "loop"
            resp = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "tools": [{"name": "t1", "description": "first", "inputSchema": {"type": "object"}}],
                    "nextCursor": nxt,
                },
            }
        else:
            page = 0 if cursor is None else int(cursor)
            resp = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "tools": [{"name": f"t_{page}", "description": "p", "inputSchema": {"type": "object"}}],
                    "nextCursor": str(page + 1),
                },
            }
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
        for (mode, expected) in [("dup", "重复游标"), ("overflow", "分页超过上限")] {
            let tmp = TempDirGuard::new(&format!("pager_{mode}"));
            let script = tmp.path().join("pager.py");
            fs::write(&script, script_src).unwrap();

            let mut servers = BTreeMap::new();
            servers.insert(
                "mock".to_string(),
                FileMcpServerConfig {
                    command: "python3".to_string(),
                    args: vec![
                        script.to_string_lossy().into_owned(),
                        tmp.path().to_string_lossy().into_owned(),
                        mode.to_string(),
                    ],
                    ..Default::default()
                },
            );
            let mgr = McpManager::new(FileMcpConfig { servers }, tmp.path().to_path_buf());
            let cancel = CancellationToken::new();

            let err = mgr.list_tools("mock", &cancel).await.unwrap_err();
            assert!(
                err.to_string().contains(expected),
                "模式 {mode} 预期错误包含 `{expected}`，实际：{err}"
            );
            let calls_after_list = fs::read_to_string(tmp.path().join("list_calls"))
                .unwrap()
                .lines()
                .count();

            // 若错误地缓存了部分结果，tool_schema("t1"/"t_0") 会直接命中缓存而不会再次发起 tools/list
            let target = if mode == "dup" { "t1" } else { "t_0" };
            let err2 = mgr.tool_schema("mock", target, &cancel).await.unwrap_err();
            assert!(err2.to_string().contains(expected));
            let calls_after_schema = fs::read_to_string(tmp.path().join("list_calls"))
                .unwrap()
                .lines()
                .count();
            assert!(
                calls_after_schema > calls_after_list,
                "模式 {mode} 不应缓存不完整的分页结果"
            );

            mgr.shutdown_all().await;
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn meta_tools_truncate_large_outputs_and_spill_to_outputs_dir() {
        let script_src = r#"
import json
import sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

TOOLS = []
for i in range(400):
    TOOLS.append({
        "name": f"tool_{i:03d}",
        "description": f"TOOL_DESC_{i:03d}_" + ("x" * 170),
        "inputSchema": {"type": "object", "properties": {}},
    })

BIG_PROPS = {}
for i in range(900):
    BIG_PROPS[f"field_{i:04d}"] = {
        "type": "string",
        "description": f"SCHEMA_FIELD_{i:04d}_" + ("s" * 50),
    }
TOOLS[0]["inputSchema"] = {"type": "object", "properties": BIG_PROPS}

BIG_CALL_TEXT = (
    "CALL_HEAD_MARKER\n"
    + "".join(f"CALL_MID_LINE_{i:04d} " + ("m" * 60) + "\n" for i in range(1000))
    + "CALL_TAIL_MARKER\n"
)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "big-mock", "version": "1.0"},
            },
        })
    elif method == "tools/list":
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": TOOLS},
        })
    elif method == "tools/call":
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": BIG_CALL_TEXT}],
                "isError": False,
            },
        })
"#;
        let tmp = TempDirGuard::new("large_meta");
        let outputs_dir = tmp.path().join("outputs");
        let script = tmp.path().join("big_mock.py");
        fs::write(&script, script_src).unwrap();

        let mgr = McpManager::new(
            mock_config(&script, tmp.path(), Some(60)),
            tmp.path().to_path_buf(),
        );
        let cancel = CancellationToken::new();

        let extract_archive = |out: &str, tool_prefix: &str| -> String {
            let path_str = out
                .split("完整输出已保存至 ")
                .nth(1)
                .and_then(|s| s.split('，').next())
                .unwrap_or_else(|| panic!("{tool_prefix} 缺少归档路径提示：{out}"));
            assert!(path_str.contains(tool_prefix), "{path_str}");
            assert!(out.contains("read_file"), "{out}");
            fs::read_to_string(path_str).unwrap()
        };

        let assert_bounded = |out: &str| {
            let marker = out
                .find("... [已省略中间")
                .unwrap_or_else(|| panic!("应包含省略提示：{out}"));
            let tail_start = out.find("] ...\n").unwrap() + "] ...\n".len();
            let head_len = marker;
            let tail_len = out.len() - tail_start;
            assert!(
                head_len + tail_len <= MAX_META_TOOL_OUTPUT_BYTES,
                "头尾字节超出预算：head={head_len}, tail={tail_len}, max={MAX_META_TOOL_OUTPUT_BYTES}"
            );
            assert!(tail_len > head_len, "应保留 Tail 65% > Head 35%");
        };

        // 1. mcp_list_tools (> 64 KiB)
        let list_out = mgr
            .execute_meta_tool_with_outputs_dir(
                "mcp_list_tools",
                r#"{"server":"mock"}"#,
                &cancel,
                Some(&outputs_dir),
            )
            .await
            .unwrap();
        assert_bounded(&list_out);
        assert!(list_out.contains("TOOL_DESC_000_"), "{list_out}");
        assert!(list_out.contains("TOOL_DESC_399_"), "{list_out}");
        assert!(!list_out.contains("TOOL_DESC_200_"), "{list_out}");
        let list_full = extract_archive(&list_out, "mcp_list_tools_");
        assert!(list_full.len() > 64 * 1024, "len={}", list_full.len());
        assert!(list_full.contains("TOOL_DESC_000_"));
        assert!(list_full.contains("TOOL_DESC_200_"));
        assert!(list_full.contains("TOOL_DESC_399_"));

        // 2. mcp_tool_schema (> 64 KiB)
        let schema_out = mgr
            .execute_meta_tool_with_outputs_dir(
                "mcp_tool_schema",
                r#"{"server":"mock","tool":"tool_000"}"#,
                &cancel,
                Some(&outputs_dir),
            )
            .await
            .unwrap();
        assert_bounded(&schema_out);
        assert!(schema_out.contains("SCHEMA_FIELD_0000_"), "{schema_out}");
        assert!(schema_out.contains("SCHEMA_FIELD_0899_"), "{schema_out}");
        assert!(!schema_out.contains("SCHEMA_FIELD_0450_"), "{schema_out}");
        let schema_full = extract_archive(&schema_out, "mcp_tool_schema_");
        assert!(schema_full.len() > 64 * 1024, "len={}", schema_full.len());
        assert!(schema_full.contains("SCHEMA_FIELD_0000_"));
        assert!(schema_full.contains("SCHEMA_FIELD_0450_"));
        assert!(schema_full.contains("SCHEMA_FIELD_0899_"));

        // 3. mcp_call (> 64 KiB)
        let call_out = mgr
            .execute_meta_tool_with_outputs_dir(
                "mcp_call",
                r#"{"server":"mock","tool":"tool_000"}"#,
                &cancel,
                Some(&outputs_dir),
            )
            .await
            .unwrap();
        assert_bounded(&call_out);
        assert!(call_out.contains("CALL_HEAD_MARKER"), "{call_out}");
        assert!(call_out.contains("CALL_TAIL_MARKER"), "{call_out}");
        assert!(!call_out.contains("CALL_MID_LINE_0500"), "{call_out}");
        let call_full = extract_archive(&call_out, "mcp_call_");
        assert!(call_full.len() > 64 * 1024, "len={}", call_full.len());
        assert!(call_full.contains("CALL_HEAD_MARKER"));
        assert!(call_full.contains("CALL_MID_LINE_0500"));
        assert!(call_full.contains("CALL_TAIL_MARKER"));

        // 4. 直调 execute_meta_tool 同样受到 8 KiB 有界截断保护（无落盘目录）
        let bounded_no_dir = mgr
            .execute_meta_tool(
                "mcp_call",
                r#"{"server":"mock","tool":"tool_000"}"#,
                &cancel,
            )
            .await
            .unwrap();
        assert_bounded(&bounded_no_dir);
        assert!(bounded_no_dir.contains("未落盘完整输出"), "{bounded_no_dir}");
        assert!(bounded_no_dir.contains("CALL_HEAD_MARKER"));
        assert!(bounded_no_dir.contains("CALL_TAIL_MARKER"));
        assert!(!bounded_no_dir.contains("CALL_MID_LINE_0500"));

        mgr.shutdown_all().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn meta_tools_truncate_large_errors_and_spill_to_outputs_dir() {
        let script_src = r#"
import json
import sys

mode = sys.argv[2] if len(sys.argv) > 2 else "call"

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def big_text(prefix):
    return (
        f"{prefix}_HEAD_MARKER\n"
        + "".join(f"{prefix}_MID_LINE_{i:04d} " + ("e" * 60) + "\n" for i in range(1000))
        + f"{prefix}_TAIL_MARKER"
    )

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "err-mock", "version": "1.0"},
            },
        })
    elif method == "tools/list":
        if mode == "list_err":
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": -32001,
                    "message": "LIST_ERR_HEAD_MARKER\n" + ("l" * 1024),
                    "data": {"detail": big_text("LIST_ERR")},
                },
            })
        else:
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "tools": [
                        {"name": "fail_big", "description": "big isError", "inputSchema": {"type": "object"}},
                        {"name": "rpc_err_big", "description": "big rpc error", "inputSchema": {"type": "object"}},
                    ]
                },
            })
    elif method == "tools/call":
        name = (msg.get("params") or {}).get("name")
        if name == "fail_big":
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": big_text("IS_ERR")}],
                    "isError": True,
                },
            })
        elif name == "rpc_err_big":
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": -32000,
                    "message": "RPC_ERR_HEAD_MARKER\n" + ("r" * 1024),
                    "data": {"detail": big_text("RPC_ERR")},
                },
            })
"#;
        let tmp = TempDirGuard::new("large_meta_err");
        let outputs_dir = tmp.path().join("outputs");
        let script = tmp.path().join("err_mock.py");
        fs::write(&script, script_src).unwrap();

        let mut servers = BTreeMap::new();
        servers.insert(
            "mock".to_string(),
            FileMcpServerConfig {
                command: "python3".to_string(),
                args: vec![
                    script.to_string_lossy().into_owned(),
                    tmp.path().to_string_lossy().into_owned(),
                    "call".to_string(),
                ],
                ..Default::default()
            },
        );
        servers.insert(
            "mock_list_err".to_string(),
            FileMcpServerConfig {
                command: "python3".to_string(),
                args: vec![
                    script.to_string_lossy().into_owned(),
                    tmp.path().to_string_lossy().into_owned(),
                    "list_err".to_string(),
                ],
                ..Default::default()
            },
        );
        let mgr = McpManager::new(FileMcpConfig { servers }, tmp.path().to_path_buf());
        let cancel = CancellationToken::new();

        let assert_bounded = |text: &str| {
            let marker = text
                .find("... [已省略中间")
                .unwrap_or_else(|| panic!("应包含省略提示：{text}"));
            let tail_start = text.find("] ...\n").unwrap() + "] ...\n".len();
            // 当 head 不以换行符结尾时，format_large_output 会额外插入一个 '\n' 再拼接省略提示
            let head_len = text[..marker]
                .strip_suffix('\n')
                .map_or(marker, str::len);
            let tail_len = text.len() - tail_start;
            assert!(
                head_len + tail_len <= MAX_META_TOOL_OUTPUT_BYTES,
                "错误文本头尾字节超出预算：head={head_len}, tail={tail_len}, max={MAX_META_TOOL_OUTPUT_BYTES}"
            );
            assert!(tail_len > head_len, "应保留 Tail 65% > Head 35%");
        };

        let extract_archive = |text: &str, tool_prefix: &str| -> String {
            let path_str = text
                .split("完整输出已保存至 ")
                .nth(1)
                .and_then(|s| s.split('，').next())
                .unwrap_or_else(|| panic!("{tool_prefix} 缺少归档路径提示：{text}"));
            assert!(path_str.contains(tool_prefix), "{path_str}");
            assert!(text.contains("read_file"), "{text}");
            fs::read_to_string(path_str).unwrap()
        };

        let cases = [
            (
                "mcp_call",
                r#"{"server":"mock","tool":"fail_big"}"#,
                "IS_ERR_HEAD_MARKER",
                "IS_ERR_MID_LINE_0500",
                "IS_ERR_TAIL_MARKER",
                "mcp_call_",
            ),
            (
                "mcp_call",
                r#"{"server":"mock","tool":"rpc_err_big"}"#,
                "RPC_ERR_HEAD_MARKER",
                "RPC_ERR_MID_LINE_0500",
                "RPC_ERR_TAIL_MARKER",
                "mcp_call_",
            ),
            (
                "mcp_list_tools",
                r#"{"server":"mock_list_err"}"#,
                "LIST_ERR_HEAD_MARKER",
                "LIST_ERR_MID_LINE_0500",
                "LIST_ERR_TAIL_MARKER",
                "mcp_list_tools_",
            ),
            (
                "mcp_tool_schema",
                r#"{"server":"mock_list_err","tool":"any"}"#,
                "LIST_ERR_HEAD_MARKER",
                "LIST_ERR_MID_LINE_0500",
                "LIST_ERR_TAIL_MARKER",
                "mcp_tool_schema_",
            ),
        ];

        for (tool_name, args_json, head, mid, tail, prefix) in cases {
            // 有 outputs_dir：返回有界 Err 并完整归档
            let err = mgr
                .execute_meta_tool_with_outputs_dir(tool_name, args_json, &cancel, Some(&outputs_dir))
                .await
                .unwrap_err();
            let err_text = format!("{err:#}");
            assert_bounded(&err_text);
            assert!(err_text.contains(head), "{tool_name}: {err_text}");
            assert!(err_text.contains(tail), "{tool_name}: {err_text}");
            assert!(!err_text.contains(mid), "{tool_name} 不应展开中段原文：{err_text}");
            let full = extract_archive(&err_text, prefix);
            assert!(full.len() > 64 * 1024, "len={}", full.len());
            assert!(full.contains(head));
            assert!(full.contains(mid));
            assert!(full.contains(tail));

            // 无 outputs_dir（直调 execute_meta_tool）：同样截断到预算内且不展开原文
            let err_no_dir = mgr
                .execute_meta_tool(tool_name, args_json, &cancel)
                .await
                .unwrap_err();
            let text_no_dir = format!("{err_no_dir:#}");
            assert_bounded(&text_no_dir);
            assert!(text_no_dir.contains("未落盘完整输出"), "{tool_name}: {text_no_dir}");
            assert!(text_no_dir.contains(head), "{tool_name}: {text_no_dir}");
            assert!(text_no_dir.contains(tail), "{tool_name}: {text_no_dir}");
            assert!(!text_no_dir.contains(mid), "{tool_name} 不应展开中段原文：{text_no_dir}");
        }

        // 预取消的小错误应原样返回，不被截断或落盘
        let pre_cancelled = CancellationToken::new();
        pre_cancelled.cancel();
        let files_before = fs::read_dir(&outputs_dir).unwrap().count();
        let cancel_err = mgr
            .execute_meta_tool_with_outputs_dir(
                "mcp_call",
                r#"{"server":"mock","tool":"fail_big"}"#,
                &pre_cancelled,
                Some(&outputs_dir),
            )
            .await
            .unwrap_err();
        let cancel_text = format!("{cancel_err:#}");
        assert!(cancel_text.contains("取消"), "{cancel_text}");
        assert!(!cancel_text.contains("已省略中间"), "{cancel_text}");
        assert_eq!(fs::read_dir(&outputs_dir).unwrap().count(), files_before);

        mgr.shutdown_all().await;
    }
}
