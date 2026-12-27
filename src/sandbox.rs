//! 基础设施层：跨平台 OS 级进程沙箱策略与执行封装（零 `unsafe`）。
//!
//! - macOS：原生 Seatbelt（`/usr/bin/sandbox-exec` + SBPL profile）
//! - Linux：优先探测 `bwrap`（bubblewrap）隔离；不可用时显式返回 `SandboxStatus::Degraded`
//!   （预留后续 Landlock 后端接入位点），绝不静默伪装已沙箱化
//! - 其他平台：显式返回 `SandboxStatus::Degraded`

#![forbid(unsafe_code)]

use anyhow::{Context, Result, bail};
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use tokio::process::Command;

use crate::config_file::{FileSandboxConfig, SandboxMode};
use crate::permission::AgentMode;

/// macOS Seatbelt 执行器默认路径
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const SEATBELT_EXECUTABLE: &str = "/usr/bin/sandbox-exec";
/// Linux bubblewrap 可执行文件名
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const BWRAP_EXECUTABLE: &str = "bwrap";
/// Unix 下受沙箱封装的子 Shell（探测与正式执行共用同一真值源）
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
const SHELL_EXECUTABLE: &str = "/bin/bash";
/// Seatbelt 运行时探测使用的最小有效 SBPL profile（验证沙箱应用、写拒绝与禁网）
#[cfg(target_os = "macos")]
const SEATBELT_PROBE_PROFILE: &str = "(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write-data (literal \"/dev/null\"))\n(deny network*)";

/// 默认禁止子进程读取与写入的用户敏感凭据路径（相对 `$HOME`）
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
const SENSITIVE_HOME_PATHS: &[&str] = &[
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".cargo/credentials",
    ".cargo/credentials.toml",
    ".config/gh",
    ".config/git/credentials",
    ".config/gcloud",
    ".azure",
    ".git-credentials",
    ".codex/auth.json",
    ".claude/.credentials.json",
    ".docker/config.json",
    ".happycode/config.toml",
    ".happycode/trusted",
    ".happycode/trust.json",
];

/// `WorkspaceWrite` 模式下默认放行写入的极窄本地编译/锁中间缓存子目录（相对 `$HOME`）。
/// 严禁放行全局包/源码/钩子缓存目录（如 `.cache`、`.cargo/registry`、`.npm`、`go/pkg/mod` 等），
/// 杜绝跨项目供应链投毒；其余路径需由用户通过 `extra_writable` 显式授权。
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
const DEV_CACHE_HOME_PATHS: &[&str] = &[
    ".cache/go-build",
    "Library/Caches/go-build",
    ".cargo/.package-cache",
    ".cargo/.package-cache-mutate",
    ".rustup/tmp",
];

/// 工作区内必须保持只读的 Git 元数据路径（防止通过改写钩子或配置逃逸沙箱）
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
const WORKSPACE_READONLY_GIT_PATHS: &[&str] = &[".git/hooks", ".git/config"];

/// 单次命令执行对应的沙箱策略
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxPolicy {
    pub mode: SandboxMode,
    pub work_dir: PathBuf,
    pub memory_write_dir: Option<PathBuf>,
    pub extra_writable: Vec<PathBuf>,
    pub allow_network: bool,
}

impl SandboxPolicy {
    /// 判断当前策略是否需要禁用网络（`ReadOnly` 或 `allow_network = false`）
    pub fn needs_unshare_net(&self) -> bool {
        self.mode == SandboxMode::ReadOnly || !self.allow_network
    }

    /// 从配置文件 `[sandbox]` 节与当前 Agent 模式生成沙箱策略。
    ///
    /// - 未显式指定 `mode` 时：`Build` 默认 `WorkspaceWrite`，`Plan` 默认 `ReadOnly`
    /// - `Plan` 模式下即使用户配置了 `WorkspaceWrite` 也自动收紧为 `ReadOnly`
    /// - `Off` 显式关闭沙箱
    /// - `ReadOnly` 下强制禁用网络出站
    pub fn from_config(
        cfg: &FileSandboxConfig,
        agent_mode: AgentMode,
        work_dir: PathBuf,
        memory_write_dir: Option<PathBuf>,
    ) -> Self {
        Self::from_config_with_home(
            cfg,
            agent_mode,
            work_dir,
            memory_write_dir,
            resolve_home_dir().as_deref(),
        )
    }

    fn from_config_with_home(
        cfg: &FileSandboxConfig,
        agent_mode: AgentMode,
        work_dir: PathBuf,
        memory_write_dir: Option<PathBuf>,
        home: Option<&Path>,
    ) -> Self {
        let mode = match (cfg.mode, agent_mode) {
            (None, AgentMode::Build) => SandboxMode::WorkspaceWrite,
            (None, AgentMode::Plan) => SandboxMode::ReadOnly,
            (Some(SandboxMode::WorkspaceWrite), AgentMode::Plan) => SandboxMode::ReadOnly,
            (Some(explicit), _) => explicit,
        };

        let allow_network = if mode == SandboxMode::ReadOnly {
            false
        } else {
            cfg.allow_network.unwrap_or(false)
        };

        let abs_work = resolve_absolute_path(&work_dir, None);
        let memory_write_dir =
            memory_write_dir.map(|dir| resolve_absolute_path(&dir, Some(&abs_work)));
        let extra_writable = cfg
            .extra_writable
            .iter()
            .filter_map(|raw| {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let expanded = expand_tilde(trimmed, home);
                Some(resolve_absolute_path(&expanded, Some(&abs_work)))
            })
            .collect();

        Self {
            mode,
            work_dir: abs_work,
            memory_write_dir,
            extra_writable,
            allow_network,
        }
    }
}

/// 沙箱后端可用状态
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxStatus {
    /// OS 级沙箱已激活
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    Active { backend: &'static str },
    /// 用户显式关闭（`SandboxMode::Off`）
    Disabled,
    /// 当前环境不支持或探测失败，显式降级运行
    Degraded { reason: String },
}

/// 跨平台进程沙箱抽象
pub trait ProcessSandbox: Send + Sync {
    fn status(&self) -> SandboxStatus;
    fn wrap_shell_command(&self, command: &str, policy: &SandboxPolicy) -> Result<Command>;
}

/// 根据策略与运行平台创建对应的沙箱后端实例
pub fn create_sandbox(policy: &SandboxPolicy) -> Arc<dyn ProcessSandbox> {
    if policy.mode == SandboxMode::Off {
        return Arc::new(DisabledSandbox);
    }

    #[cfg(target_os = "macos")]
    {
        Arc::new(SeatbeltSandbox::detect())
    }

    #[cfg(target_os = "linux")]
    {
        Arc::new(LinuxSandbox::detect_for_policy(policy))
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let reason = format!(
            "当前操作系统 ({}) 暂不支持 OS 级进程沙箱，子进程将以未隔离模式降级运行",
            std::env::consts::OS
        );
        tracing::warn!(%reason, "进程沙箱降级");
        Arc::new(UnsupportedSandbox { reason })
    }
}

/// 显式关闭模式（直通原生 Shell）
#[derive(Debug, Default)]
pub struct DisabledSandbox;

impl ProcessSandbox for DisabledSandbox {
    fn status(&self) -> SandboxStatus {
        SandboxStatus::Disabled
    }

    fn wrap_shell_command(&self, command: &str, _policy: &SandboxPolicy) -> Result<Command> {
        Ok(build_plain_shell_command(command))
    }
}

/// 非支持平台的显式降级后端
#[cfg_attr(any(target_os = "macos", target_os = "linux"), allow(dead_code))]
#[derive(Debug)]
struct UnsupportedSandbox {
    reason: String,
}

impl ProcessSandbox for UnsupportedSandbox {
    fn status(&self) -> SandboxStatus {
        SandboxStatus::Degraded {
            reason: self.reason.clone(),
        }
    }

    fn wrap_shell_command(&self, command: &str, policy: &SandboxPolicy) -> Result<Command> {
        if policy.mode != SandboxMode::Off {
            tracing::warn!(reason = %self.reason, "进程沙箱不可用，降级执行 Shell 命令");
        }
        Ok(build_plain_shell_command(command))
    }
}

/// macOS 原生 Seatbelt 沙箱（基于 `/usr/bin/sandbox-exec`）
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Debug)]
pub struct SeatbeltSandbox {
    executable: PathBuf,
    status: SandboxStatus,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
impl SeatbeltSandbox {
    pub fn detect() -> Self {
        Self::with_executable(PathBuf::from(SEATBELT_EXECUTABLE))
    }

    pub fn with_executable(executable: PathBuf) -> Self {
        let status = if is_executable_file(&executable) {
            #[cfg(target_os = "macos")]
            {
                if let Err(err) = probe_seatbelt_usable(&executable) {
                    let reason = format!(
                        "检测到 {} 但运行时探测失败（{}），macOS Seatbelt 沙箱不可用，子进程将以未隔离模式降级运行",
                        executable.display(),
                        err
                    );
                    tracing::warn!(%reason, "Seatbelt 沙箱运行时探测失败，显式降级");
                    return Self {
                        executable,
                        status: SandboxStatus::Degraded { reason },
                    };
                }
            }
            SandboxStatus::Active {
                backend: "seatbelt",
            }
        } else {
            let reason = format!(
                "未找到可执行的 {}，macOS Seatbelt 沙箱不可用，子进程将以未隔离模式降级运行",
                executable.display()
            );
            tracing::warn!(%reason, "Seatbelt 沙箱不可用，显式降级");
            SandboxStatus::Degraded { reason }
        };
        Self { executable, status }
    }
}

impl ProcessSandbox for SeatbeltSandbox {
    fn status(&self) -> SandboxStatus {
        self.status.clone()
    }

    fn wrap_shell_command(&self, command: &str, policy: &SandboxPolicy) -> Result<Command> {
        if policy.mode == SandboxMode::Off {
            return Ok(build_plain_shell_command(command));
        }

        if let SandboxStatus::Degraded { reason } = &self.status {
            tracing::warn!(%reason, "Seatbelt 沙箱处于降级状态，未隔离执行 Shell 命令");
            return Ok(build_plain_shell_command(command));
        }

        let profile = build_sbpl_profile(policy)?;
        let mut cmd = Command::new(&self.executable);
        cmd.arg("-p")
            .arg(profile)
            .arg("/bin/bash")
            .arg("-c")
            .arg(command);
        Ok(cmd)
    }
}

/// Linux 进程沙箱：优先使用 bubblewrap（`bwrap`），预留后续 Landlock 后端位点
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Debug)]
pub struct LinuxSandbox {
    executable: Option<PathBuf>,
    status: SandboxStatus,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl LinuxSandbox {
    pub fn detect_for_policy(policy: &SandboxPolicy) -> Self {
        let executable = find_executable_in_path(BWRAP_EXECUTABLE);
        Self::with_executable_for_policy(executable, policy)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn with_executable(executable: Option<PathBuf>) -> Self {
        // 默认按需要 `--unshare-net` 的严格隔离档位探测
        Self::with_executable_and_net(executable, true)
    }

    pub fn with_executable_for_policy(
        executable: Option<PathBuf>,
        policy: &SandboxPolicy,
    ) -> Self {
        Self::with_executable_and_net(executable, policy.needs_unshare_net())
    }

    fn with_executable_and_net(executable: Option<PathBuf>, unshare_net: bool) -> Self {
        let status = match executable.as_deref() {
            Some(path) if is_executable_file(path) => {
                #[cfg(target_os = "linux")]
                {
                    if let Err(err) = probe_bwrap_usable(path, unshare_net) {
                        let reason = format!(
                            "检测到 bwrap ({}) 但无法启用当前策略所需的命名空间挂载隔离（{}），且尚未启用 Landlock 后端；子进程将以未隔离模式降级运行",
                            path.display(),
                            err
                        );
                        tracing::warn!(%reason, "Linux bwrap 沙箱探测失败，显式降级");
                        return Self {
                            executable: None,
                            status: SandboxStatus::Degraded { reason },
                        };
                    }
                }
                let _ = unshare_net;
                SandboxStatus::Active {
                    backend: "bubblewrap",
                }
            }
            _ => {
                if let Some(backend) = detect_landlock_backend() {
                    SandboxStatus::Active { backend }
                } else {
                    let reason = "未检测到可用的 bwrap（bubblewrap），且当前版本尚未启用 Landlock 后端；子进程将以未隔离模式降级运行，请安装 bubblewrap".to_string();
                    tracing::warn!(%reason, "Linux 沙箱不可用，显式降级");
                    SandboxStatus::Degraded { reason }
                }
            }
        };

        let usable_exec = if matches!(status, SandboxStatus::Active { backend: "bubblewrap" }) {
            executable
        } else {
            None
        };

        Self {
            executable: usable_exec,
            status,
        }
    }
}

impl ProcessSandbox for LinuxSandbox {
    fn status(&self) -> SandboxStatus {
        self.status.clone()
    }

    fn wrap_shell_command(&self, command: &str, policy: &SandboxPolicy) -> Result<Command> {
        if policy.mode == SandboxMode::Off {
            return Ok(build_plain_shell_command(command));
        }

        let Some(bwrap_path) = &self.executable else {
            if let SandboxStatus::Degraded { reason } = &self.status {
                tracing::warn!(%reason, "Linux 沙箱处于降级状态，未隔离执行 Shell 命令");
            }
            return Ok(build_plain_shell_command(command));
        };

        let home = resolve_home_dir();
        let tmpdir = resolve_temp_dir();
        let args = build_bwrap_args(command, policy, home.as_deref(), tmpdir.as_deref())?;
        let mut cmd = Command::new(bwrap_path);
        cmd.args(args);
        Ok(cmd)
    }
}

/// 后续 Landlock 后端探测位点（当前未接入，始终返回 `None` 以避免伪装沙箱化）
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn detect_landlock_backend() -> Option<&'static str> {
    None
}

/// 公共的运行时沙箱探针：以独立进程组（匹配 `tools/bash.rs` 与 `tools/bg.rs`）启动沙箱执行无副作用命令
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn run_runtime_probe(program: &Path, args: &[OsString]) -> Result<()> {
    let mut cmd = std::process::Command::new(program);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let output = cmd.output()?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let detail = stderr.trim();
    if detail.is_empty() {
        bail!("退出码 {}", output.status);
    }
    bail!("{detail}");
}

#[cfg(target_os = "macos")]
fn probe_seatbelt_usable(executable: &Path) -> Result<()> {
    let args: Vec<OsString> = vec![
        "-p".into(),
        SEATBELT_PROBE_PROFILE.into(),
        SHELL_EXECUTABLE.into(),
        "-c".into(),
        "true".into(),
    ];
    run_runtime_probe(executable, &args)
}

#[cfg(target_os = "linux")]
fn probe_bwrap_usable(bwrap_path: &Path, unshare_net: bool) -> Result<()> {
    let args = build_bwrap_probe_args(unshare_net);
    run_runtime_probe(bwrap_path, &args)
}

/// 构造 `bwrap` 公共基础参数（探测与正式执行共用单一真值源）。
///
/// 必须同时传入 `--unshare-pid` 与 `--new-session`：调用方（`tools/bash.rs` / `tools/bg.rs`）会通过
/// `process_group(0)` 将子进程设为进程组长，若缺少 `--unshare-pid`，`bwrap` 会在原进程直接执行
/// `setsid()` 触发 `EPERM`，且 `--proc /proc` 会回退绑定宿主机 procfs。
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn bwrap_base_args(unshare_net: bool) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec![
        "--die-with-parent".into(),
        "--unshare-pid".into(),
        "--new-session".into(),
        "--ro-bind".into(),
        "/".into(),
        "/".into(),
        "--dev".into(),
        "/dev".into(),
        "--proc".into(),
        "/proc".into(),
    ];
    if unshare_net {
        args.push("--unshare-net".into());
    }
    args
}

/// 构造与正式执行路径一致的 `bwrap` 探测参数
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn build_bwrap_probe_args(unshare_net: bool) -> Vec<OsString> {
    let mut args = bwrap_base_args(unshare_net);
    args.push("--".into());
    args.push(SHELL_EXECUTABLE.into());
    args.push("-c".into());
    args.push("true".into());
    args
}

/// 构造当前环境下的 macOS SBPL profile
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn build_sbpl_profile(policy: &SandboxPolicy) -> Result<String> {
    let home = resolve_home_dir();
    if home.is_none() {
        tracing::warn!("未能解析 HOME 环境变量，敏感凭据目录拒绝规则将无法展开");
    }
    let tmpdir = resolve_temp_dir();
    build_sbpl_profile_with_env(policy, home.as_deref(), tmpdir.as_deref())
}

/// 使用显式 `home` 与 `tmpdir` 构造 SBPL profile（便于零 `unsafe` 单测与真实 `sandbox-exec` 集成验证）。
///
/// 规则顺序严格遵守 SBPL “后者覆盖前者”语义：
/// 1. 默认放行基础系统能力 `(allow default)`
/// 2. 全面禁止文件写入 `(deny file-write*)`
/// 3. 始终放行 `/dev/null` 写入（`file-write-data`）
/// 4. `WorkspaceWrite` 放行规范化与原始软链接变体的 `work_dir`、`/tmp`、`/private/tmp`、`$TMPDIR`、极窄构建缓存、`memory_write_dir`、`extra_writable`
/// 5. `ReadOnly` 或 `!allow_network` 时禁止网络 `(deny network*)`；`WorkspaceWrite` 仅放行 `localhost:*` TCP 回环与严格限定在 `<work_dir>` 内的 Unix socket
/// 6. 最后追加 `$HOME` 敏感凭据与工作区 `.env`/`.happycode/config.toml` 的 `(deny file-read* file-write* ...)`，
///    以及 `<work_dir>/.git/hooks` / `<work_dir>/.git/config` 的 `(deny file-write* ...)`，确保即使 `work_dir` / `extra_writable` 覆盖也无法绕过
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn build_sbpl_profile_with_env(
    policy: &SandboxPolicy,
    home: Option<&Path>,
    tmpdir: Option<&Path>,
) -> Result<String> {
    let resolved = resolve_policy_paths(policy);
    let mut lines = vec![
        "(version 1)".to_string(),
        "(allow default)".to_string(),
        "(deny file-write*)".to_string(),
        "(allow file-write-data (literal \"/dev/null\"))".to_string(),
    ];

    if policy.mode == SandboxMode::WorkspaceWrite {
        let mut writable = Vec::new();
        let mut seen = BTreeSet::new();

        push_path_variants(&resolved.work_dir, &mut writable, &mut seen)?;

        for fixed in ["/tmp", "/private/tmp"] {
            push_path_variants(Path::new(fixed), &mut writable, &mut seen)?;
        }

        if let Some(tmp) = tmpdir {
            let abs_tmp = resolve_absolute_path(tmp, None);
            if abs_tmp != Path::new("/") {
                push_path_variants(&abs_tmp, &mut writable, &mut seen)?;
            }
        }

        if let Some(home_dir) = home {
            let abs_home = resolve_absolute_path(home_dir, None);
            for rel in DEV_CACHE_HOME_PATHS {
                let cache_path = abs_home.join(rel);
                push_path_variants(&cache_path, &mut writable, &mut seen)?;
            }
        }

        if let Some(mem_dir) = &resolved.memory_write_dir {
            push_path_variants(mem_dir, &mut writable, &mut seen)?;
        }

        for extra in &resolved.extra_writable {
            push_path_variants(extra, &mut writable, &mut seen)?;
        }

        if !writable.is_empty() {
            let mut clause = String::from("(allow file-write*");
            for path in writable {
                clause.push_str(&format!(" (subpath \"{}\")", escape_sbpl_string(&path)));
            }
            clause.push(')');
            lines.push(clause);
        }
    }

    if policy.needs_unshare_net() {
        lines.push("(deny network*)".to_string());
        // WorkspaceWrite 禁外网时仅放行本机 TCP 回环（localhost:*）及严格限定在工作区内的 Unix 套接字，
        // 严禁无路径放行 unix-socket（防止直连 /var/run/docker.sock、/var/run/mDNSResponder、$SSH_AUTH_SOCK）；
        // ReadOnly 保持全禁。
        if policy.mode == SandboxMode::WorkspaceWrite {
            lines.push("(allow network-bind (local ip \"localhost:*\"))".to_string());
            lines.push("(allow network-inbound (local ip \"localhost:*\"))".to_string());
            lines.push("(allow network-outbound (remote ip \"localhost:*\"))".to_string());
            let mut ws_unix = Vec::new();
            let mut ws_seen = BTreeSet::new();
            push_path_variants(&resolved.work_dir, &mut ws_unix, &mut ws_seen)?;
            ws_unix.retain(|p| p != "/");
            if !ws_unix.is_empty() {
                for (op, scope) in [
                    ("network-bind", "local"),
                    ("network-inbound", "local"),
                    ("network-outbound", "remote"),
                ] {
                    let mut clause = format!("(allow {op}");
                    for path in &ws_unix {
                        clause.push_str(&format!(
                            " ({scope} unix-socket (subpath \"{}\"))",
                            escape_sbpl_string(path)
                        ));
                    }
                    clause.push(')');
                    lines.push(clause);
                }
            }
        }
    }

    // 敏感凭据（$HOME 凭据 + 工作区内 .env / .happycode/config.toml）读写拒绝规则始终排在最后
    let mut denied_rw = Vec::new();
    let mut seen_rw = BTreeSet::new();
    if let Some(home_dir) = home {
        let abs_home = resolve_absolute_path(home_dir, None);
        for rel in SENSITIVE_HOME_PATHS {
            let target = abs_home.join(rel);
            push_path_variants(&target, &mut denied_rw, &mut seen_rw)?;
        }
    }
    for ws_secret in collect_workspace_secret_paths(&resolved.work_dir) {
        push_path_variants(&ws_secret, &mut denied_rw, &mut seen_rw)?;
    }
    if !denied_rw.is_empty() {
        let mut clause = String::from("(deny file-read* file-write*");
        for path in denied_rw {
            clause.push_str(&format!(" (subpath \"{}\")", escape_sbpl_string(&path)));
        }
        clause.push(')');
        lines.push(clause);
    }

    // 工作区内 .git/hooks 与 .git/config 禁止写入（保留只读以便 git status/diff 正常运行）
    let mut denied_git_write = Vec::new();
    let mut seen_git = BTreeSet::new();
    for rel in WORKSPACE_READONLY_GIT_PATHS {
        let target = resolved.work_dir.join(rel);
        push_path_variants(&target, &mut denied_git_write, &mut seen_git)?;
    }
    if !denied_git_write.is_empty() {
        let mut clause = String::from("(deny file-write*");
        for path in denied_git_write {
            clause.push_str(&format!(" (subpath \"{}\")", escape_sbpl_string(&path)));
        }
        clause.push(')');
        lines.push(clause);
    }

    Ok(lines.join("\n"))
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn build_sbpl_profile_for_test(
    policy: &SandboxPolicy,
    home: Option<&Path>,
) -> Result<String> {
    let tmpdir = resolve_temp_dir();
    build_sbpl_profile_with_env(policy, home, tmpdir.as_deref())
}

/// 构造 Linux bubblewrap (`bwrap`) 参数列表（只读根 + 按需可写绑定 + 可选 `--unshare-net` + 敏感路径遮蔽）
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn build_bwrap_args(
    command: &str,
    policy: &SandboxPolicy,
    home: Option<&Path>,
    tmpdir: Option<&Path>,
) -> Result<Vec<OsString>> {
    let mut args = bwrap_base_args(policy.needs_unshare_net());
    let resolved = resolve_policy_paths(policy);

    if policy.mode == SandboxMode::WorkspaceWrite {
        let mut seen = BTreeSet::new();
        let mut bind_targets = Vec::new();

        if !resolved.work_dir.exists() {
            bail!(
                "bwrap 沙箱工作目录不存在，无法绑定可写挂载: {}",
                resolved.work_dir.display()
            );
        }
        bind_targets.push(resolved.work_dir.clone());

        let fixed_tmp = PathBuf::from("/tmp");
        if fixed_tmp.exists() {
            bind_targets.push(fixed_tmp);
        }

        if let Some(tmp) = tmpdir {
            let abs_tmp = resolve_absolute_path(tmp, None);
            if abs_tmp != Path::new("/") {
                if abs_tmp.exists() {
                    bind_targets.push(abs_tmp);
                } else {
                    tracing::warn!(path = %abs_tmp.display(), "TMPDIR 不存在，跳过 bwrap 可写绑定");
                }
            }
        }

        if let Some(home_dir) = home {
            let abs_home = resolve_absolute_path(home_dir, None);
            for rel in DEV_CACHE_HOME_PATHS {
                let cache_path = abs_home.join(rel);
                if cache_path.exists() {
                    bind_targets.push(cache_path);
                }
            }
        }

        if let Some(mem_dir) = &resolved.memory_write_dir {
            ensure_writable_dir(mem_dir, home)?;
            bind_targets.push(mem_dir.clone());
        }
        for extra in &resolved.extra_writable {
            ensure_writable_dir(extra, home)?;
            bind_targets.push(extra.clone());
        }

        for target in bind_targets {
            let mut variants = Vec::new();
            let mut local_seen = BTreeSet::new();
            push_path_variants(&target, &mut variants, &mut local_seen)?;
            for variant in variants {
                let p = Path::new(&variant);
                if p.exists() && seen.insert(variant.clone()) {
                    args.push("--bind".into());
                    args.push(variant.clone().into());
                    args.push(variant.into());
                }
            }
        }
    }

    // 敏感凭据与工作区受保护路径遮蔽放在所有 `--bind` 之后，避免 `work_dir` / `extra_writable` 覆盖时绕过
    let mut seen_masks = BTreeSet::new();
    let mut mask_targets = Vec::new();
    if let Some(home_dir) = home {
        let abs_home = resolve_absolute_path(home_dir, None);
        for rel in SENSITIVE_HOME_PATHS {
            mask_targets.push(abs_home.join(rel));
        }
    }
    mask_targets.extend(collect_workspace_secret_paths(&resolved.work_dir));

    for target in mask_targets {
        let mut variants = Vec::new();
        let mut local_seen = BTreeSet::new();
        push_path_variants(&target, &mut variants, &mut local_seen)?;
        for variant in variants {
            let p = Path::new(&variant);
            if !seen_masks.insert(variant.clone()) {
                continue;
            }
            if let Ok(meta) = std::fs::metadata(p) {
                if meta.is_dir() {
                    args.push("--tmpfs".into());
                    args.push(variant.clone().into());
                    args.push("--remount-ro".into());
                    args.push(variant.into());
                } else {
                    args.push("--ro-bind".into());
                    args.push("/dev/null".into());
                    args.push(variant.into());
                }
            }
        }
    }

    // WorkspaceWrite 下将工作区内已存在的 .git/hooks 与 .git/config 只读绑定自身（保留可读但禁止篡改）
    if policy.mode == SandboxMode::WorkspaceWrite {
        let mut seen_ro_git = BTreeSet::new();
        for rel in WORKSPACE_READONLY_GIT_PATHS {
            let target = resolved.work_dir.join(rel);
            let mut variants = Vec::new();
            let mut local_seen = BTreeSet::new();
            push_path_variants(&target, &mut variants, &mut local_seen)?;
            for variant in variants {
                let p = Path::new(&variant);
                if !seen_ro_git.insert(variant.clone()) {
                    continue;
                }
                if p.exists() {
                    args.push("--ro-bind".into());
                    args.push(variant.clone().into());
                    args.push(variant.into());
                }
            }
        }
    }

    args.push("--".into());
    args.push(SHELL_EXECUTABLE.into());
    args.push("-c".into());
    args.push(command.into());

    Ok(args)
}

/// 收集工作区内需要禁止子进程读写的敏感文件路径：
/// 始终包含 `<work_dir>/.env` 与 `<work_dir>/.happycode/config.toml`，
/// 并补充工作区根目录已存在的非模板 `.env.*`（及 `.envrc` / 大小写变体 `.ENV`）。
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn collect_workspace_secret_paths(work_dir: &Path) -> Vec<PathBuf> {
    let mut paths = vec![
        work_dir.join(".env"),
        work_dir.join(".happycode/config.toml"),
    ];
    if let Ok(entries) = std::fs::read_dir(work_dir) {
        let mut discovered = Vec::new();
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            if let Some(name) = file_name.to_str()
                && is_workspace_env_secret_name(name)
            {
                let path = entry.path();
                if path != paths[0] {
                    discovered.push(path);
                }
            }
        }
        discovered.sort();
        paths.extend(discovered);
    }
    paths
}

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn is_workspace_env_secret_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower == ".env" || lower == ".envrc" {
        return true;
    }
    lower.starts_with(".env.")
        && !(lower.ends_with(".example")
            || lower.ends_with(".sample")
            || lower.ends_with(".template"))
}

#[cfg(unix)]
fn build_plain_shell_command(command: &str) -> Command {
    let mut cmd = Command::new("/bin/bash");
    cmd.arg("-c").arg(command);
    cmd
}

#[cfg(windows)]
fn build_plain_shell_command(command: &str) -> Command {
    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-Command", command]);
    cmd
}

/// 转义 SBPL 双引号字符串字面量中的特殊字符
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn escape_sbpl_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn path_to_utf8_no_nul(path: &Path) -> Result<String> {
    let s = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("沙箱路径包含非 UTF-8 字符: {}", path.display()))?;
    if s.contains('\0') {
        bail!("沙箱路径包含非法 NUL 字节");
    }
    Ok(strip_trailing_slashes(s).to_string())
}

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn strip_trailing_slashes(s: &str) -> &str {
    let trimmed = s.trim_end_matches('/');
    if trimmed.is_empty() && s.starts_with('/') {
        "/"
    } else {
        trimmed
    }
}

fn resolve_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn resolve_temp_dir() -> Option<PathBuf> {
    std::env::var_os("TMPDIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| Some(std::env::temp_dir()))
}

fn expand_tilde(raw: &str, home: Option<&Path>) -> PathBuf {
    if raw == "~" {
        return home
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(raw));
    }
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home_dir) = home
    {
        return home_dir.join(rest);
    }
    PathBuf::from(raw)
}

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
struct ResolvedPolicyPaths {
    work_dir: PathBuf,
    memory_write_dir: Option<PathBuf>,
    extra_writable: Vec<PathBuf>,
}

/// 统一将策略路径解析为绝对路径（各后端共用单一真值源，避免相对 `work_dir` 二次拼接）
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn resolve_policy_paths(policy: &SandboxPolicy) -> ResolvedPolicyPaths {
    let work_dir = resolve_absolute_path(&policy.work_dir, None);
    let memory_write_dir = policy
        .memory_write_dir
        .as_ref()
        .map(|p| resolve_absolute_path(p, Some(&work_dir)));
    let extra_writable = policy
        .extra_writable
        .iter()
        .map(|p| resolve_absolute_path(p, Some(&work_dir)))
        .collect();
    ResolvedPolicyPaths {
        work_dir,
        memory_write_dir,
        extra_writable,
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn is_under_sensitive_home(target: &Path, home: Option<&Path>) -> Result<bool> {
    let Some(home_dir) = home else {
        return Ok(false);
    };
    let abs_home = resolve_absolute_path(home_dir, None);
    let mut target_variants = Vec::new();
    let mut target_seen = BTreeSet::new();
    push_path_variants(target, &mut target_variants, &mut target_seen)?;

    let mut sensitive_variants = Vec::new();
    let mut sensitive_seen = BTreeSet::new();
    for rel in SENSITIVE_HOME_PATHS {
        push_path_variants(
            &abs_home.join(rel),
            &mut sensitive_variants,
            &mut sensitive_seen,
        )?;
    }

    Ok(target_variants.iter().any(|t| {
        let tp = Path::new(t);
        sensitive_variants.iter().any(|s| tp.starts_with(s))
    }))
}

/// 确保 `bwrap` 显式声明的可写目录在宿主侧就绪（首次运行自动创建；失败、断链或落入敏感目录时明确报错）
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn ensure_writable_dir(target: &Path, home: Option<&Path>) -> Result<()> {
    match std::fs::symlink_metadata(target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() && !target.exists() {
                bail!("可写绑定路径为无效软链接，无法挂载: {}", target.display());
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if is_under_sensitive_home(target, home)? {
                bail!(
                    "可写绑定路径位于敏感凭据目录下，拒绝自动创建: {}",
                    target.display()
                );
            }
            std::fs::create_dir_all(target)
                .with_context(|| format!("创建 bwrap 可写绑定目录失败: {}", target.display()))
        }
        Err(err) => {
            Err(err).with_context(|| format!("检查 bwrap 可写绑定路径失败: {}", target.display()))
        }
    }
}

fn resolve_absolute_path(path: &Path, base: Option<&Path>) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    if let Some(b) = base {
        return b.join(path);
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

/// 词法规范化路径（消除 `.` 与可控的 `..`，不访问文件系统）
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    let mut has_root = false;

    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => {
                out.push(comp.as_os_str());
                has_root = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if let Some(Component::Normal(_)) = out.components().next_back() {
                    out.pop();
                } else if !has_root {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(seg) => out.push(seg),
        }
    }

    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

/// 解析路径的规范绝对形式：若目标不存在，则向上回溯到最深存在祖先进行 `canonicalize` 后拼接后缀
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn canonicalize_with_ancestors(path: &Path) -> Option<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Some(canon);
    }

    let mut cur = path.to_path_buf();
    let mut tail_rev: Vec<Option<OsString>> = Vec::new();
    loop {
        if let Ok(mut canon) = std::fs::canonicalize(&cur) {
            for item in tail_rev.into_iter().rev() {
                match item {
                    Some(seg) => canon.push(seg),
                    None => {
                        if let Some(Component::Normal(_)) = canon.components().next_back() {
                            canon.pop();
                        }
                    }
                }
            }
            return Some(canon);
        }
        let next = match cur.components().next_back() {
            Some(Component::Normal(seg)) => Some(seg.to_os_string()),
            Some(Component::ParentDir) => None,
            Some(Component::CurDir) => {
                if !cur.pop() {
                    return None;
                }
                continue;
            }
            _ => return None,
        };
        if !cur.pop() {
            return None;
        }
        tail_rev.push(next);
    }
}

/// 收集路径的词法规范化形式与祖先规范化形式（同时覆盖 `/var` 与 `/private/var`、`/tmp` 与 `/private/tmp`）
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn push_path_variants(path: &Path, out: &mut Vec<String>, seen: &mut BTreeSet<String>) -> Result<()> {
    let lexical = normalize_lexical(path);
    let lexical_str = path_to_utf8_no_nul(&lexical)?;
    if seen.insert(lexical_str.clone()) {
        out.push(lexical_str);
    }

    if let Some(canon) = canonicalize_with_ancestors(&lexical) {
        let canon_str = path_to_utf8_no_nul(&canon)?;
        if seen.insert(canon_str.clone()) {
            out.push(canon_str);
        }
    }

    if let Some(canon_raw) = canonicalize_with_ancestors(path) {
        let canon_raw_str = path_to_utf8_no_nul(&canon_raw)?;
        if seen.insert(canon_raw_str.clone()) {
            out.push(canon_raw_str);
        }
    }

    Ok(())
}

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn find_executable_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempGuard {
        path: PathBuf,
    }

    impl TempGuard {
        fn new_in(parent: &Path, label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!("hac-sandbox-{label}-{}-{seq}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("创建测试临时目录失败");
            Self { path: dir }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[cfg(target_os = "macos")]
    fn sh_quote(s: &str) -> String {
        format!("'{}'", s.replace('\'', "'\"'\"'"))
    }

    #[test]
    fn from_config_resolves_mode_defaults_plan_tightening_and_paths() {
        let work_dir = PathBuf::from("/workspace/demo");
        let mem_dir = Some(PathBuf::from("/home/u/.happycode/memory"));
        let home = Path::new("/home/u");

        let default_build = SandboxPolicy::from_config_with_home(
            &FileSandboxConfig::default(),
            AgentMode::Build,
            work_dir.clone(),
            mem_dir.clone(),
            Some(home),
        );
        assert_eq!(default_build.mode, SandboxMode::WorkspaceWrite);
        assert!(!default_build.allow_network);
        assert_eq!(default_build.memory_write_dir, mem_dir);

        let default_plan = SandboxPolicy::from_config_with_home(
            &FileSandboxConfig::default(),
            AgentMode::Plan,
            work_dir.clone(),
            mem_dir.clone(),
            Some(home),
        );
        assert_eq!(default_plan.mode, SandboxMode::ReadOnly);
        assert!(!default_plan.allow_network);

        // Plan 模式将显式 WorkspaceWrite 收紧为 ReadOnly，并强制关闭网络
        let tightened = SandboxPolicy::from_config_with_home(
            &FileSandboxConfig {
                mode: Some(SandboxMode::WorkspaceWrite),
                allow_network: Some(true),
                extra_writable: vec![
                    "  ".to_string(),
                    "~/cache".to_string(),
                    "target/out".to_string(),
                    "/opt/shared".to_string(),
                ],
            },
            AgentMode::Plan,
            work_dir.clone(),
            mem_dir.clone(),
            Some(home),
        );
        assert_eq!(tightened.mode, SandboxMode::ReadOnly);
        assert!(!tightened.allow_network);
        assert_eq!(
            tightened.extra_writable,
            vec![
                PathBuf::from("/home/u/cache"),
                PathBuf::from("/workspace/demo/target/out"),
                PathBuf::from("/opt/shared"),
            ]
        );

        // Off 显式关闭（即便在 Plan 模式）
        let off_plan = SandboxPolicy::from_config_with_home(
            &FileSandboxConfig {
                mode: Some(SandboxMode::Off),
                allow_network: Some(true),
                extra_writable: Vec::new(),
            },
            AgentMode::Plan,
            work_dir.clone(),
            None,
            Some(home),
        );
        assert_eq!(off_plan.mode, SandboxMode::Off);
        assert!(off_plan.allow_network);

        let net_build = SandboxPolicy::from_config_with_home(
            &FileSandboxConfig {
                mode: Some(SandboxMode::WorkspaceWrite),
                allow_network: Some(true),
                extra_writable: Vec::new(),
            },
            AgentMode::Build,
            work_dir,
            None,
            Some(home),
        );
        assert_eq!(net_build.mode, SandboxMode::WorkspaceWrite);
        assert!(net_build.allow_network);
    }

    #[test]
    fn escapes_sbpl_string_literals_and_rejects_nul() {
        let escaped = escape_sbpl_string("/tmp/a \"b\" \\ c (d); $e\nf\rg\th");
        assert_eq!(escaped, r#"/tmp/a \"b\" \\ c (d); $e\nf\rg\th"#);
        assert!(path_to_utf8_no_nul(Path::new("/tmp/bad\0path")).is_err());
        assert_eq!(strip_trailing_slashes("/tmp/foo///"), "/tmp/foo");
        assert_eq!(strip_trailing_slashes("/"), "/");
    }

    #[test]
    fn sbpl_profile_orders_sensitive_denies_after_writes_and_respects_modes() {
        let policy = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: PathBuf::from("/tmp/ws/"),
            memory_write_dir: Some(PathBuf::from("/Users/test/.happycode/memory")),
            extra_writable: vec![PathBuf::from("/Users/test")],
            allow_network: false,
        };
        let profile = build_sbpl_profile_with_env(
            &policy,
            Some(Path::new("/Users/test")),
            Some(Path::new("/")),
        )
        .unwrap();

        let allow_pos = profile
            .find("(allow file-write*")
            .expect("WorkspaceWrite 应包含 file-write* 放行规则");
        let deny_cred_pos = profile
            .find("(deny file-read* file-write*")
            .expect("应包含敏感凭据读写拒绝规则");
        let deny_git_pos = profile
            .rfind("(deny file-write*")
            .expect("应包含工作区 .git 写保护规则");
        assert!(
            deny_cred_pos > allow_pos,
            "敏感凭据拒绝规则必须位于可写放行规则之后"
        );
        assert!(
            deny_git_pos > allow_pos,
            "工作区 .git 写拒绝规则必须位于可写放行规则之后"
        );
        assert!(profile.contains("(subpath \"/tmp/ws\")"));
        assert!(profile.contains("(subpath \"/tmp\")"));
        assert!(profile.contains("(subpath \"/private/tmp\")"));
        assert!(profile.contains("(subpath \"/Users/test/.happycode/memory\")"));
        assert!(profile.contains("(subpath \"/Users/test/.cache/go-build\")"));
        assert!(!profile.contains("(subpath \"/Users/test/.cache\")"));
        assert!(!profile.contains("(subpath \"/Users/test/.cargo/registry\")"));
        assert!(!profile.contains("(subpath \"/Users/test/.npm\")"));
        // TMPDIR 为 "/" 时不得放大成整盘可写
        assert!(!profile.contains("(subpath \"/\")"));
        assert!(profile.contains("(deny network*)"));
        // 严禁全局无路径限制的 unix-socket 放行，仅限定在工作区子路径内
        assert!(!profile.contains("(local unix-socket)"));
        assert!(!profile.contains("(remote unix-socket)"));
        assert!(profile.contains("(local unix-socket (subpath \"/tmp/ws\"))"));
        assert!(profile.contains("(remote unix-socket (subpath \"/tmp/ws\"))"));
        assert!(profile.contains("(subpath \"/tmp/ws/.env\")"));
        assert!(profile.contains("(subpath \"/tmp/ws/.happycode/config.toml\")"));
        assert!(profile.contains("(subpath \"/tmp/ws/.git/hooks\")"));
        assert!(profile.contains("(subpath \"/tmp/ws/.git/config\")"));
        for rel in SENSITIVE_HOME_PATHS {
            let expected = format!("(subpath \"/Users/test/{rel}\")");
            assert!(profile.contains(&expected), "缺少敏感路径规则: {expected}");
        }

        // allow_network = true 时 WorkspaceWrite 放开网络
        let net_policy = SandboxPolicy {
            allow_network: true,
            ..policy.clone()
        };
        let net_profile =
            build_sbpl_profile_with_env(&net_policy, Some(Path::new("/Users/test")), None).unwrap();
        assert!(!net_profile.contains("(deny network*)"));

        // ReadOnly 仅允许 /dev/null 写入且即使 allow_network = true 也禁网（含回环与 unix-socket）
        let ro_policy = SandboxPolicy {
            mode: SandboxMode::ReadOnly,
            allow_network: true,
            ..policy
        };
        let ro_profile =
            build_sbpl_profile_with_env(&ro_policy, Some(Path::new("/Users/test")), None).unwrap();
        assert!(!ro_profile.contains("(allow file-write*"));
        assert!(ro_profile.contains("(allow file-write-data (literal \"/dev/null\"))"));
        assert!(ro_profile.contains("(deny network*)"));
        assert!(!ro_profile.contains("localhost:*"));
        assert!(!ro_profile.contains("unix-socket"));
        assert!(ro_profile.contains("(deny file-read* file-write*"));
        assert!(ro_profile.contains("(subpath \"/tmp/ws/.env\")"));
    }

    #[test]
    fn bwrap_args_bind_scoped_paths_mask_credentials_and_unshare_net() {
        let root = TempGuard::new_in(&std::env::temp_dir(), "bwrap");
        let work = root.path().join("work");
        let mem = root.path().join("mem");
        let extra = root.path().join("extra");
        let fake_home = root.path().join("home");
        std::fs::create_dir_all(work.join(".happycode")).unwrap();
        std::fs::create_dir_all(work.join(".git/hooks")).unwrap();
        std::fs::write(work.join(".env"), "SECRET=1\n").unwrap();
        std::fs::write(work.join(".env.local"), "LOCAL=2\n").unwrap();
        std::fs::write(work.join(".env.example"), "EXAMPLE=0\n").unwrap();
        std::fs::write(work.join(".happycode/config.toml"), "api_key = \"k\"\n").unwrap();
        std::fs::write(work.join(".git/config"), "[core]\n").unwrap();
        std::fs::create_dir_all(&mem).unwrap();
        std::fs::create_dir_all(&extra).unwrap();
        std::fs::create_dir_all(fake_home.join(".ssh")).unwrap();
        std::fs::write(fake_home.join(".netrc"), "secret").unwrap();

        let policy = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: work.clone(),
            memory_write_dir: Some(mem.clone()),
            extra_writable: vec![extra.clone()],
            allow_network: false,
        };
        let args: Vec<String> = build_bwrap_args(
            "echo hi",
            &policy,
            Some(&fake_home),
            Some(&std::env::temp_dir()),
        )
        .unwrap()
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();

        assert!(args.windows(3).any(|w| w == ["--ro-bind", "/", "/"]));
        assert!(args.contains(&"--unshare-pid".to_string()));
        assert!(args.contains(&"--new-session".to_string()));
        assert!(args.contains(&"--unshare-net".to_string()));
        let work_str = work.to_string_lossy().into_owned();
        let mem_str = mem.to_string_lossy().into_owned();
        let extra_str = extra.to_string_lossy().into_owned();
        assert!(args.windows(3).any(|w| w == ["--bind", &work_str, &work_str]));
        assert!(args.windows(3).any(|w| w == ["--bind", &mem_str, &mem_str]));
        assert!(args.windows(3).any(|w| w == ["--bind", &extra_str, &extra_str]));

        let ssh_str = fake_home.join(".ssh").to_string_lossy().into_owned();
        let netrc_str = fake_home.join(".netrc").to_string_lossy().into_owned();
        let ws_env_str = work.join(".env").to_string_lossy().into_owned();
        let ws_env_local_str = work.join(".env.local").to_string_lossy().into_owned();
        let ws_env_example_str = work.join(".env.example").to_string_lossy().into_owned();
        let ws_cfg_str = work
            .join(".happycode/config.toml")
            .to_string_lossy()
            .into_owned();
        let ws_git_hooks_str = work.join(".git/hooks").to_string_lossy().into_owned();
        let ws_git_cfg_str = work.join(".git/config").to_string_lossy().into_owned();
        let last_bind_idx = args.iter().rposition(|a| a == "--bind").unwrap();
        let ssh_mask_idx = args
            .windows(4)
            .position(|w| w == ["--tmpfs", &ssh_str, "--remount-ro", &ssh_str])
            .expect("应对存在的 .ssh 目录施加只读 tmpfs 遮蔽");
        let netrc_mask_idx = args
            .windows(3)
            .position(|w| w == ["--ro-bind", "/dev/null", &netrc_str])
            .expect("应对存在的 .netrc 文件施加 /dev/null 遮蔽");
        let ws_env_mask_idx = args
            .windows(3)
            .position(|w| w == ["--ro-bind", "/dev/null", &ws_env_str])
            .expect("应对工作区 .env 施加 /dev/null 遮蔽");
        let ws_env_local_mask_idx = args
            .windows(3)
            .position(|w| w == ["--ro-bind", "/dev/null", &ws_env_local_str])
            .expect("应对工作区非模板 .env.local 施加 /dev/null 遮蔽");
        let ws_cfg_mask_idx = args
            .windows(3)
            .position(|w| w == ["--ro-bind", "/dev/null", &ws_cfg_str])
            .expect("应对工作区 .happycode/config.toml 施加 /dev/null 遮蔽");
        let ws_git_hooks_ro_idx = args
            .windows(3)
            .position(|w| w == ["--ro-bind", &ws_git_hooks_str, &ws_git_hooks_str])
            .expect("应对工作区 .git/hooks 施加只读自绑定");
        let ws_git_cfg_ro_idx = args
            .windows(3)
            .position(|w| w == ["--ro-bind", &ws_git_cfg_str, &ws_git_cfg_str])
            .expect("应对工作区 .git/config 施加只读自绑定");
        assert!(ssh_mask_idx > last_bind_idx);
        assert!(netrc_mask_idx > last_bind_idx);
        assert!(ws_env_mask_idx > last_bind_idx);
        assert!(ws_env_local_mask_idx > last_bind_idx);
        assert!(ws_cfg_mask_idx > last_bind_idx);
        assert!(ws_git_hooks_ro_idx > last_bind_idx);
        assert!(ws_git_cfg_ro_idx > last_bind_idx);
        assert!(
            !args
                .windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", &ws_env_example_str]),
            "模板文件 .env.example 不应被遮蔽"
        );

        // ReadOnly 不绑定任何可写目录，仍遮蔽工作区敏感文件且始终禁用网络
        let ro_policy = SandboxPolicy {
            mode: SandboxMode::ReadOnly,
            allow_network: true,
            ..policy
        };
        let ro_args: Vec<String> = build_bwrap_args("echo hi", &ro_policy, Some(&fake_home), None)
            .unwrap()
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!ro_args.contains(&"--bind".to_string()));
        assert!(ro_args.contains(&"--unshare-pid".to_string()));
        assert!(ro_args.contains(&"--new-session".to_string()));
        assert!(ro_args.contains(&"--unshare-net".to_string()));
        assert!(
            ro_args
                .windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", &ws_env_str])
        );

        // 探测参数必须与正式执行路径复用同一公共参数集和 Shell
        let probe_net_off: Vec<String> = build_bwrap_probe_args(true)
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            probe_net_off,
            vec![
                "--die-with-parent",
                "--unshare-pid",
                "--new-session",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--unshare-net",
                "--",
                "/bin/bash",
                "-c",
                "true",
            ]
        );
        let probe_net_on: Vec<String> = build_bwrap_probe_args(false)
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!probe_net_on.contains(&"--unshare-net".to_string()));
        assert!(probe_net_on.contains(&"--unshare-pid".to_string()));
        assert!(probe_net_on.contains(&"--new-session".to_string()));
        assert!(probe_net_on.ends_with(&["--".into(), "/bin/bash".into(), "-c".into(), "true".into()]));
    }

    #[test]
    fn bwrap_prepares_missing_writable_dirs_and_errors_on_missing_work_dir_or_sensitive_target() {
        let root = TempGuard::new_in(&std::env::temp_dir(), "bwrap-missing");
        let work = root.path().join("work");
        let fake_home = root.path().join("home");
        let missing_mem = root.path().join("mem_first_run");
        let missing_extra = root.path().join("extra_first_run");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&fake_home).unwrap();

        // 1) work_dir 不存在时必须明确报错（不静默省略）
        let missing_work = root.path().join("no_such_work");
        let bad_work_policy = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: missing_work.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };
        let err = build_bwrap_args("echo hi", &bad_work_policy, Some(&fake_home), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains(&missing_work.to_string_lossy().into_owned()));

        // 2) 首次运行时尚未创建的 memory_write_dir / extra_writable 应在宿主侧准备并完成 --bind
        let first_run_policy = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: work.clone(),
            memory_write_dir: Some(missing_mem.clone()),
            extra_writable: vec![missing_extra.clone()],
            allow_network: false,
        };
        let args: Vec<String> =
            build_bwrap_args("echo hi", &first_run_policy, Some(&fake_home), None)
                .unwrap()
                .into_iter()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
        assert!(missing_mem.is_dir(), "应自动创建首次使用的 memory_write_dir");
        assert!(missing_extra.is_dir(), "应自动创建首次使用的 extra_writable");
        let mem_str = missing_mem.to_string_lossy().into_owned();
        let extra_str = missing_extra.to_string_lossy().into_owned();
        assert!(args.windows(3).any(|w| w == ["--bind", &mem_str, &mem_str]));
        assert!(args.windows(3).any(|w| w == ["--bind", &extra_str, &extra_str]));

        // 3) 拒绝在敏感凭据目录下自动创建不存在的路径
        let sensitive_sub = fake_home.join(".ssh").join("new_sub");
        let sensitive_policy = SandboxPolicy {
            extra_writable: vec![sensitive_sub.clone()],
            ..first_run_policy
        };
        let sens_err = build_bwrap_args("echo hi", &sensitive_policy, Some(&fake_home), None)
            .unwrap_err()
            .to_string();
        assert!(sens_err.contains(&sensitive_sub.to_string_lossy().into_owned()));
        assert!(!sensitive_sub.exists());

        // 4) 断链仍应明确报错，不得被当作可写目录
        #[cfg(unix)]
        {
            let broken_link = root.path().join("broken_link");
            std::os::unix::fs::symlink(root.path().join("nonexistent_target"), &broken_link)
                .unwrap();
            let link_err = ensure_writable_dir(&broken_link, Some(&fake_home))
                .unwrap_err()
                .to_string();
            assert!(link_err.contains("无效软链接"));
            assert!(link_err.contains(&broken_link.to_string_lossy().into_owned()));
        }

        // 5) 并发首次初始化同一共享可写目录必须幂等成功（不误报无效软链接）
        let shared_dir = root.path().join("shared_concurrent_dir");
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let dir = shared_dir.clone();
            let home_clone = fake_home.clone();
            let gate = std::sync::Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                gate.wait();
                ensure_writable_dir(&dir, Some(&home_clone))
            }));
        }
        for handle in handles {
            handle.join().unwrap().expect("并发首次创建共享目录应成功");
        }
        assert!(shared_dir.is_dir());
    }

    #[test]
    fn relative_work_dir_does_not_double_join_relative_extra_writable() {
        let root = TempGuard::new_in(&std::env::temp_dir(), "rel-ws");
        let work_dir = root.path().join("repo");
        let cache_dir = work_dir.join("cache");
        let mem_dir = work_dir.join("mem");
        std::fs::create_dir_all(&cache_dir).unwrap();
        std::fs::create_dir_all(&mem_dir).unwrap();

        let cwd = std::env::current_dir().unwrap();
        let rel_work = PathBuf::from("rel_repo_check");
        let policy = SandboxPolicy::from_config_with_home(
            &FileSandboxConfig {
                mode: Some(SandboxMode::WorkspaceWrite),
                allow_network: Some(false),
                extra_writable: vec!["cache".to_string()],
            },
            AgentMode::Build,
            rel_work.clone(),
            Some(PathBuf::from("mem")),
            Some(Path::new("/home/u")),
        );
        let expected_work = cwd.join(&rel_work);
        let expected_cache = expected_work.join("cache");
        let expected_mem = expected_work.join("mem");
        let doubled = expected_work.join("rel_repo_check/cache");

        assert_eq!(policy.work_dir, expected_work);
        assert_eq!(policy.extra_writable, vec![expected_cache.clone()]);
        assert_eq!(policy.memory_write_dir, Some(expected_mem.clone()));

        let profile =
            build_sbpl_profile_with_env(&policy, Some(Path::new("/home/u")), None).unwrap();
        assert!(profile.contains(&format!("(subpath \"{}\")", expected_cache.display())));
        assert!(profile.contains(&format!("(subpath \"{}\")", expected_mem.display())));
        assert!(!profile.contains(&doubled.display().to_string()));

        // bwrap 后端同样不得二次拼接（用临时目录内已存在的相对路径测试，不污染工作区）
        let raw_policy = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: work_dir.clone(),
            memory_write_dir: Some(PathBuf::from("mem")),
            extra_writable: vec![PathBuf::from("cache")],
            allow_network: false,
        };
        let bwrap_args: Vec<String> = build_bwrap_args("echo hi", &raw_policy, None, None)
            .unwrap()
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let cache_str = cache_dir.to_string_lossy().into_owned();
        let mem_str = mem_dir.to_string_lossy().into_owned();
        assert!(bwrap_args.windows(3).any(|w| w == ["--bind", &cache_str, &cache_str]));
        assert!(bwrap_args.windows(3).any(|w| w == ["--bind", &mem_str, &mem_str]));

        // 当手动构造相对 work_dir 与相对 extra_writable 时，resolve_policy_paths 也只拼接一次
        let manual = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: rel_work,
            memory_write_dir: Some(PathBuf::from("mem")),
            extra_writable: vec![PathBuf::from("cache")],
            allow_network: false,
        };
        let resolved = resolve_policy_paths(&manual);
        assert_eq!(resolved.extra_writable, vec![expected_cache]);
        assert_eq!(resolved.memory_write_dir, Some(expected_mem));
    }

    #[test]
    fn degraded_and_disabled_statuses_are_explicit() {
        let policy = SandboxPolicy {
            mode: SandboxMode::Off,
            work_dir: std::env::temp_dir(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };
        let disabled = create_sandbox(&policy);
        assert_eq!(disabled.status(), SandboxStatus::Disabled);

        let missing_seatbelt =
            SeatbeltSandbox::with_executable(PathBuf::from("/nonexistent/sandbox-exec"));
        assert!(matches!(
            missing_seatbelt.status(),
            SandboxStatus::Degraded { reason } if reason.contains("sandbox-exec")
        ));

        let missing_bwrap = LinuxSandbox::with_executable(None);
        assert!(matches!(
            missing_bwrap.status(),
            SandboxStatus::Degraded { reason } if reason.contains("bwrap") && reason.contains("Landlock")
        ));
    }

    #[cfg(unix)]
    #[test]
    fn runtime_probe_reports_stderr_failure_and_seatbelt_degrades() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempGuard::new_in(&std::env::temp_dir(), "probe-fail");
        let fake_exec = dir.path().join("fake-sandbox-exec");
        std::fs::write(
            &fake_exec,
            "#!/bin/sh\necho \"sandbox_apply: Operation not permitted\" >&2\nexit 71\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_exec).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_exec, perms).unwrap();

        let probe_err = run_runtime_probe(&fake_exec, &[]).unwrap_err().to_string();
        assert!(probe_err.contains("sandbox_apply: Operation not permitted"));

        #[cfg(target_os = "macos")]
        {
            let degraded = SeatbeltSandbox::with_executable(fake_exec);
            assert!(matches!(
                degraded.status(),
                SandboxStatus::Degraded { reason }
                    if reason.contains("sandbox_apply: Operation not permitted")
            ));
        }
    }

    #[cfg(target_os = "macos")]
    async fn run_sbpl(profile: &str, script: &str) -> std::process::Output {
        Command::new(SEATBELT_EXECUTABLE)
            .arg("-p")
            .arg(profile)
            .arg("/bin/bash")
            .arg("-c")
            .arg(script)
            .output()
            .await
            .expect("执行 sandbox-exec 失败")
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn macos_seatbelt_enforces_workspace_write_credentials_and_network() {
        // 使用 /var/tmp（与 /tmp、/private/tmp、$TMPDIR 分离，同时真实验证 /var -> /private/var 软链接）
        let base = TempGuard::new_in(Path::new("/var/tmp"), "ws");
        let work = base.path().join("work");
        let outside = base.path().join("outside");
        let mem = base.path().join("memory");
        let extra = base.path().join("extra");
        let fake_home = base.path().join("fake_home");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(&mem).unwrap();
        std::fs::create_dir_all(&extra).unwrap();

        let is_sensitive_dir = |rel: &str| {
            matches!(
                rel,
                ".ssh"
                    | ".aws"
                    | ".gnupg"
                    | ".kube"
                    | ".config/gh"
                    | ".config/gcloud"
                    | ".azure"
                    | ".happycode/trusted"
            )
        };
        for rel in SENSITIVE_HOME_PATHS {
            let p = fake_home.join(rel);
            if is_sensitive_dir(rel) {
                std::fs::create_dir_all(&p).unwrap();
                std::fs::write(p.join("secret"), "TOP_SECRET").unwrap();
            } else {
                if let Some(parent) = p.parent() {
                    std::fs::create_dir_all(parent).unwrap();
                }
                std::fs::write(&p, "TOP_SECRET").unwrap();
            }
        }
        std::fs::create_dir_all(work.join(".happycode")).unwrap();
        std::fs::create_dir_all(work.join(".git/hooks")).unwrap();
        std::fs::write(work.join("hello.txt"), "hello-ws").unwrap();
        std::fs::write(work.join(".env"), "WS_SECRET=topsecret\n").unwrap();
        std::fs::write(work.join(".env.local"), "WS_LOCAL=topsecret\n").unwrap();
        std::fs::write(work.join(".env.example"), "WS_EXAMPLE=public\n").unwrap();
        std::fs::write(work.join(".happycode/config.toml"), "api_key = \"topsecret\"\n").unwrap();
        std::fs::write(work.join(".git/config"), "[core]\n").unwrap();
        std::os::unix::fs::symlink(fake_home.join(".ssh/secret"), work.join("ssh_link")).unwrap();

        let policy = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: work.clone(),
            memory_write_dir: Some(mem.clone()),
            extra_writable: vec![extra.clone()],
            allow_network: false,
        };
        let tmpdir = resolve_temp_dir();
        let profile =
            build_sbpl_profile_with_env(&policy, Some(&fake_home), tmpdir.as_deref()).unwrap();

        // 1) 工作区内读写、子进程执行、memory_write_dir、extra_writable 与 /dev/null 均可用
        let ok_script = format!(
            "cat {hello} && echo written > {out} && echo mem > {mem_f} && echo ext > {ext_f} && echo dev > /dev/null && /bin/ls {work} >/dev/null",
            hello = sh_quote(&work.join("hello.txt").to_string_lossy()),
            out = sh_quote(&work.join("created.txt").to_string_lossy()),
            mem_f = sh_quote(&mem.join("note.md").to_string_lossy()),
            ext_f = sh_quote(&extra.join("cache.dat").to_string_lossy()),
            work = sh_quote(&work.to_string_lossy()),
        );
        let ok = run_sbpl(&profile, &ok_script).await;
        assert!(
            ok.status.success(),
            "工作区内操作应成功: stderr={}",
            String::from_utf8_lossy(&ok.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&ok.stdout), "hello-ws");
        assert!(work.join("created.txt").exists());
        assert!(mem.join("note.md").exists());
        assert!(extra.join("cache.dat").exists());

        // 2) 工作区外写入必须被 OS 级拒绝
        let outside_file = outside.join("escape.txt");
        let deny_write = run_sbpl(
            &profile,
            &format!("echo bad > {}", sh_quote(&outside_file.to_string_lossy())),
        )
        .await;
        assert!(!deny_write.status.success(), "工作区外写入必须被拒绝");
        assert!(!outside_file.exists());

        // 3) 所有敏感凭据路径读写（含经工作区软链接读取）均必须被拒绝
        for rel in SENSITIVE_HOME_PATHS {
            let target = if is_sensitive_dir(rel) {
                fake_home.join(rel).join("secret")
            } else {
                fake_home.join(rel)
            };
            let quoted = sh_quote(&target.to_string_lossy());
            let read_res = run_sbpl(&profile, &format!("cat {quoted}")).await;
            assert!(!read_res.status.success(), "敏感路径读取必须被拒绝: {rel}");
            assert!(
                !String::from_utf8_lossy(&read_res.stdout).contains("TOP_SECRET"),
                "不得泄露敏感内容: {rel}"
            );
            let write_res = run_sbpl(&profile, &format!("echo x > {quoted}")).await;
            assert!(!write_res.status.success(), "敏感路径写入必须被拒绝: {rel}");
        }
        let link_res = run_sbpl(
            &profile,
            &format!("cat {}", sh_quote(&work.join("ssh_link").to_string_lossy())),
        )
        .await;
        assert!(!link_res.status.success(), "经工作区软链接读取 .ssh 必须被拒绝");

        // 3b) 工作区内敏感文件 (.env / .env.local / .happycode/config.toml) 不可读不可写，
        //     模板 .env.example 仍可读；.git/hooks 与 .git/config 不可写但 .git/config 可读
        for ws_rel in [".env", ".env.local", ".happycode/config.toml"] {
            let quoted = sh_quote(&work.join(ws_rel).to_string_lossy());
            let r = run_sbpl(&profile, &format!("cat {quoted}")).await;
            assert!(!r.status.success(), "工作区敏感文件不可读: {ws_rel}");
            assert!(!String::from_utf8_lossy(&r.stdout).contains("topsecret"));
            let w = run_sbpl(&profile, &format!("echo bad > {quoted}")).await;
            assert!(!w.status.success(), "工作区敏感文件不可写: {ws_rel}");
        }
        let env_example_read = run_sbpl(
            &profile,
            &format!("cat {}", sh_quote(&work.join(".env.example").to_string_lossy())),
        )
        .await;
        assert!(
            env_example_read.status.success()
                && String::from_utf8_lossy(&env_example_read.stdout).contains("WS_EXAMPLE"),
            "工作区模板 .env.example 应可读"
        );
        let git_hook_write = run_sbpl(
            &profile,
            &format!(
                "echo evil > {}",
                sh_quote(&work.join(".git/hooks/pre-commit").to_string_lossy())
            ),
        )
        .await;
        assert!(!git_hook_write.status.success(), "工作区 .git/hooks 必须不可写");
        assert!(!work.join(".git/hooks/pre-commit").exists());
        let git_cfg_write = run_sbpl(
            &profile,
            &format!(
                "echo evil >> {}",
                sh_quote(&work.join(".git/config").to_string_lossy())
            ),
        )
        .await;
        assert!(!git_cfg_write.status.success(), "工作区 .git/config 必须不可写");
        let git_cfg_read = run_sbpl(
            &profile,
            &format!("cat {}", sh_quote(&work.join(".git/config").to_string_lossy())),
        )
        .await;
        assert!(
            git_cfg_read.status.success()
                && String::from_utf8_lossy(&git_cfg_read.stdout).contains("[core]"),
            "工作区 .git/config 应保持可读"
        );

        // 即使 extra_writable 覆盖了整个 fake_home，敏感凭据仍不可读/写
        let wide_policy = SandboxPolicy {
            extra_writable: vec![fake_home.clone()],
            ..policy.clone()
        };
        let wide_profile =
            build_sbpl_profile_with_env(&wide_policy, Some(&fake_home), tmpdir.as_deref()).unwrap();
        let wide_ssh = sh_quote(&fake_home.join(".ssh/secret").to_string_lossy());
        assert!(!run_sbpl(&wide_profile, &format!("cat {wide_ssh}")).await.status.success());
        assert!(
            !run_sbpl(&wide_profile, &format!("echo bad > {wide_ssh}"))
                .await
                .status
                .success()
        );

        // 4) WorkspaceWrite 下 allow_network=false 时：
        //    - 高危全局包缓存目录（如 ~/.cargo/registry、~/.cache 根目录）必须不可写
        //    - 极窄编译中间缓存目录（如 ~/.cache/go-build）应允许写入
        //    - 本机回环 127.0.0.1 应放行，工作区内 Unix socket 可用
        //    - 工作区外 Unix socket（如 /var/run/mDNSResponder 及 outside/out.sock）必须拒绝
        //    - 非回环外网地址（192.0.2.1）必须立即被 OS 拒绝（EPERM）
        let cargo_registry = fake_home.join(".cargo/registry");
        std::fs::create_dir_all(&cargo_registry).unwrap();
        let registry_file = cargo_registry.join("poison.dat");
        let registry_write = run_sbpl(
            &profile,
            &format!("echo bad > {}", sh_quote(&registry_file.to_string_lossy())),
        )
        .await;
        assert!(
            !registry_write.status.success() && !registry_file.exists(),
            "高危全局包缓存 ~/.cargo/registry 必须不可写"
        );

        let cache_root_file = fake_home.join(".cache/poison.dat");
        let go_build_cache = fake_home.join(".cache/go-build");
        std::fs::create_dir_all(&go_build_cache).unwrap();
        let cache_root_write = run_sbpl(
            &profile,
            &format!("echo bad > {}", sh_quote(&cache_root_file.to_string_lossy())),
        )
        .await;
        assert!(
            !cache_root_write.status.success() && !cache_root_file.exists(),
            "~/.cache 根目录必须不可写"
        );

        let go_build_file = go_build_cache.join("probe.dat");
        let go_build_write = run_sbpl(
            &profile,
            &format!("echo ok > {}", sh_quote(&go_build_file.to_string_lossy())),
        )
        .await;
        assert!(
            go_build_write.status.success() && go_build_file.exists(),
            "窄编译缓存目录 ~/.cache/go-build 应在 WorkspaceWrite 下可写: stderr={}",
            String::from_utf8_lossy(&go_build_write.stderr)
        );

        let outside_sock_path = outside.join("out.sock");
        let _outside_unix_listener = std::os::unix::net::UnixListener::bind(&outside_sock_path).unwrap();
        let outside_unix_cmd = format!(
            "python3 -c 'import socket, sys\ns=socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\ntry:\n s.connect({:?})\n sys.exit(0)\nexcept PermissionError:\n sys.exit(42)\nexcept Exception:\n sys.exit(1)'",
            outside_sock_path.to_string_lossy()
        );
        let outside_unix_denied = run_sbpl(&profile, &outside_unix_cmd).await;
        assert_eq!(
            outside_unix_denied.status.code(),
            Some(42),
            "工作区外 Unix socket 连接必须被拒绝: stderr={}",
            String::from_utf8_lossy(&outside_unix_denied.stderr)
        );

        if Path::new("/var/run/mDNSResponder").exists() {
            let mdns_cmd = "python3 -c 'import socket, sys\ns=socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\ntry:\n s.connect(\"/var/run/mDNSResponder\")\n sys.exit(0)\nexcept PermissionError:\n sys.exit(42)\nexcept Exception:\n sys.exit(1)'";
            let mdns_denied = run_sbpl(&profile, mdns_cmd).await;
            assert_eq!(
                mdns_denied.status.code(),
                Some(42),
                "连接 /var/run/mDNSResponder 必须触发 EPERM: stderr={}",
                String::from_utf8_lossy(&mdns_denied.stderr)
            );
        }

        let inside_sock_path = work.join("in.sock");
        let inside_unix_cmd = format!(
            "python3 -c 'import socket\ns=socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\ns.bind({0:?})\ns.listen(1)\nc=socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\nc.connect({0:?})\nc.close(); s.close()'",
            inside_sock_path.to_string_lossy()
        );
        let inside_unix_ok = run_sbpl(&profile, &inside_unix_cmd).await;
        assert!(
            inside_unix_ok.status.success(),
            "工作区内 Unix socket 应放行: stderr={}",
            String::from_utf8_lossy(&inside_unix_ok.stderr)
        );

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let loopback_cmd = format!(
            "python3 -c 'import socket; s=socket.socket(); s.settimeout(2); s.connect((\"127.0.0.1\", {})); s.close()'",
            addr.port()
        );
        let loopback_res = run_sbpl(&profile, &loopback_cmd).await;
        assert!(
            loopback_res.status.success(),
            "WorkspaceWrite 下 allow_network=false 应放行本地回环: stderr={}",
            String::from_utf8_lossy(&loopback_res.stderr)
        );

        let external_cmd = "python3 -c 'import socket, sys\ns=socket.socket(); s.settimeout(2)\ntry:\n s.connect((\"192.0.2.1\", 80))\n sys.exit(0)\nexcept PermissionError:\n sys.exit(42)\nexcept Exception:\n sys.exit(1)'";
        let external_denied = run_sbpl(&profile, external_cmd).await;
        assert_eq!(
            external_denied.status.code(),
            Some(42),
            "allow_network=false 时外网出站必须触发 EPERM: stderr={}",
            String::from_utf8_lossy(&external_denied.stderr)
        );

        let allow_net_policy = SandboxPolicy {
            allow_network: true,
            ..policy
        };
        let allow_net_profile =
            build_sbpl_profile_with_env(&allow_net_policy, Some(&fake_home), tmpdir.as_deref())
                .unwrap();
        let allowed_net = run_sbpl(&allow_net_profile, &loopback_cmd).await;
        assert!(
            allowed_net.status.success(),
            "allow_network=true 时网络应放行: stderr={}",
            String::from_utf8_lossy(&allowed_net.stderr)
        );
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn macos_seatbelt_readonly_and_off_and_special_chars() {
        let base = TempGuard::new_in(Path::new("/var/tmp"), "ro");
        let work = base.path().join("dir \"q\" \\ (p); $v\nend");
        let outside = base.path().join("outside");
        let fake_home = base.path().join("fake_home");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(fake_home.join(".ssh")).unwrap();
        std::fs::write(fake_home.join(".ssh/id_rsa"), "SECRET").unwrap();
        std::fs::write(work.join("in.txt"), "readable").unwrap();

        let ro_policy = SandboxPolicy {
            mode: SandboxMode::ReadOnly,
            work_dir: work.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: true, // ReadOnly 仍应强制禁网
        };
        let ro_profile = build_sbpl_profile_with_env(&ro_policy, Some(&fake_home), None).unwrap();

        // ReadOnly 下可读工作区文件与写 /dev/null
        let read_ok = run_sbpl(
            &ro_profile,
            &format!(
                "cat {} && echo ok > /dev/null",
                sh_quote(&work.join("in.txt").to_string_lossy())
            ),
        )
        .await;
        assert!(read_ok.status.success());
        assert_eq!(String::from_utf8_lossy(&read_ok.stdout), "readable");

        // ReadOnly 下工作区内写入、/tmp 写入、敏感目录读取、网络出站全部被拒绝
        let ro_target = work.join("blocked.txt");
        let ro_write = run_sbpl(
            &ro_profile,
            &format!("echo no > {}", sh_quote(&ro_target.to_string_lossy())),
        )
        .await;
        assert!(!ro_write.status.success(), "ReadOnly 下工作区内写入必须被拒绝");
        assert!(!ro_target.exists());

        let ro_tmp_target =
            PathBuf::from(format!("/tmp/hac-sandbox-ro-deny-{}", std::process::id()));
        let ro_tmp_write = run_sbpl(
            &ro_profile,
            &format!("echo no > {}", sh_quote(&ro_tmp_target.to_string_lossy())),
        )
        .await;
        let existed_in_tmp = ro_tmp_target.exists();
        if existed_in_tmp {
            let _ = std::fs::remove_file(&ro_tmp_target);
        }
        assert!(!ro_tmp_write.status.success(), "ReadOnly 下 /tmp 写入必须被拒绝");
        assert!(!existed_in_tmp);

        let ro_ssh = run_sbpl(
            &ro_profile,
            &format!(
                "cat {}",
                sh_quote(&fake_home.join(".ssh/id_rsa").to_string_lossy())
            ),
        )
        .await;
        assert!(!ro_ssh.status.success(), "ReadOnly 下敏感目录读取必须被拒绝");

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let net_cmd = format!(
            "python3 -c 'import socket; s=socket.socket(); s.settimeout(2); s.connect((\"127.0.0.1\", {})); s.close()'",
            addr.port()
        );
        assert!(
            !run_sbpl(&ro_profile, &net_cmd).await.status.success(),
            "ReadOnly 下网络必须被拒绝"
        );

        // 含特殊字符路径在 WorkspaceWrite 下仍可正常转义并写入
        let ws_policy = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: work.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };
        let sandbox = create_sandbox(&ws_policy);
        assert_eq!(
            sandbox.status(),
            SandboxStatus::Active {
                backend: "seatbelt"
            }
        );

        let special_out = work.join("ok.txt");
        let out = sandbox
            .wrap_shell_command(
                &format!("echo ok > {}", sh_quote(&special_out.to_string_lossy())),
                &ws_policy,
            )
            .unwrap()
            .output()
            .await
            .unwrap();
        assert!(
            out.status.success(),
            "特殊字符路径应正常转义写入: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(special_out.exists());

        // 通过 create_sandbox 得到的 SeatbeltSandbox 真实拦截工作区外写入
        let outside_blocked = outside.join("blocked.txt");
        let deny_out = sandbox
            .wrap_shell_command(
                &format!("echo no > {}", sh_quote(&outside_blocked.to_string_lossy())),
                &ws_policy,
            )
            .unwrap()
            .output()
            .await
            .unwrap();
        assert!(!deny_out.status.success());
        assert!(!outside_blocked.exists());

        // Off 模式直通不套沙箱，可写入工作区外目录
        let off_policy = SandboxPolicy {
            mode: SandboxMode::Off,
            ..ws_policy
        };
        let off_sandbox = create_sandbox(&off_policy);
        assert_eq!(off_sandbox.status(), SandboxStatus::Disabled);
        let off_file = outside.join("off_ok.txt");
        let off_out = off_sandbox
            .wrap_shell_command(
                &format!("echo yes > {}", sh_quote(&off_file.to_string_lossy())),
                &off_policy,
            )
            .unwrap()
            .output()
            .await
            .unwrap();
        assert!(off_out.status.success());
        assert!(off_file.exists());
    }
}
