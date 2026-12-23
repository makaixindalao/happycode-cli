//! 基础设施层：配置文件结构与 TOML 反序列化（与运行时 `config.rs` 解耦）。

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use crate::inbox::SendMode;
use crate::permission::{AgentMode, PermissionConfig};

/// hac 识别的顶层配置键（用于区分项目内 hac 配置与他工具的 `config.toml`）
pub const KNOWN_KEYS: &[&str] = &[
    "base_url",
    "url",
    "api_key",
    "key",
    "model",
    "context_window",
    "reasoning_effort",
    "mode",
    "send_mode",
    "permission",
    "models",
    "sandbox",
    "mcp",
    "hooks",
];

/// 子进程 OS 沙箱隔离模式
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    #[default]
    WorkspaceWrite,
    ReadOnly,
    Off,
}

/// `[sandbox]` 配置节
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
pub struct FileSandboxConfig {
    #[serde(default)]
    pub mode: Option<SandboxMode>,
    #[serde(default)]
    pub allow_network: Option<bool>,
    #[serde(default)]
    pub extra_writable: Vec<String>,
}

/// `[mcp.servers.<name>]` 单个 stdio MCP 服务器配置
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
pub struct FileMcpServerConfig {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub idle_timeout_secs: Option<u64>,
}

/// `[mcp]` 配置节
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
pub struct FileMcpConfig {
    #[serde(default)]
    pub servers: BTreeMap<String, FileMcpServerConfig>,
}

/// `[[hooks.*]]` 单条钩子规则
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct FileHookRule {
    #[serde(default = "default_hook_matcher")]
    pub matcher: String,
    pub command: String,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub strict: bool,
}

/// `[hooks]` 配置节
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
pub struct FileHooksConfig {
    #[serde(default)]
    pub pre_tool_use: Vec<FileHookRule>,
    #[serde(default)]
    pub post_tool_use: Vec<FileHookRule>,
    #[serde(default)]
    pub stop: Vec<FileHookRule>,
}

/// 对应 `[models.<alias>]` 单条预设配置，缺省字段继承顶层解析值
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct FileModelProfile {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default, alias = "url")]
    pub base_url: Option<String>,
    #[serde(default, alias = "key")]
    pub api_key: Option<String>,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

/// 对应 `config.toml` 的文件结构（同时兼容 `url` / `key` 简写字段名）
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct FileConfig {
    #[serde(default, alias = "url")]
    pub base_url: Option<String>,
    #[serde(default, alias = "key")]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub mode: Option<AgentMode>,
    #[serde(default)]
    pub send_mode: Option<SendMode>,
    #[serde(default)]
    pub permission: PermissionConfig,
    #[serde(default)]
    pub models: BTreeMap<String, FileModelProfile>,
    #[serde(default)]
    pub sandbox: FileSandboxConfig,
    #[serde(default)]
    pub mcp: FileMcpConfig,
    #[serde(default)]
    pub hooks: FileHooksConfig,
}

impl FileConfig {
    /// 解析 TOML 配置文本；若不包含任何 hac 识别字段（例如其他工具的 `config.toml`），返回 `Ok(None)`
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn parse(raw: &str) -> Result<Option<Self>> {
        Ok(Self::parse_with_keys(raw)?.map(|(cfg, _)| cfg))
    }

    /// 解析 TOML 配置文本并同时返回顶层显式出现的键集合（单次解析，供项目层覆写判断）
    pub fn parse_with_keys(raw: &str) -> Result<Option<(Self, BTreeSet<String>)>> {
        let table: toml::Table = toml::from_str(raw).context("解析 TOML 配置文件失败")?;
        if !table.keys().any(|key| KNOWN_KEYS.contains(&key.as_str())) {
            return Ok(None);
        }
        let keys = table.keys().cloned().collect();
        let cfg = table
            .try_into::<Self>()
            .context("解析 TOML 配置文件失败")?;
        Ok(Some((cfg, keys)))
    }
}

fn default_hook_matcher() -> String {
    "*".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sandbox_mcp_and_hooks_sections() {
        let raw = r#"
            api_key = "sk-test"

            [sandbox]
            mode = "read-only"
            allow_network = false
            extra_writable = ["/tmp/cache"]

            [mcp.servers.fs]
            command = "npx"
            args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
            cwd = "."
            description = "文件系统服务"
            idle_timeout_secs = 120

            [mcp.servers.fs.env]
            LOG_LEVEL = "info"
            API_TOKEN = "secret"

            [[hooks.pre_tool_use]]
            matcher = "bash"
            command = "echo pre"
            timeout_secs = 5
            strict = true

            [[hooks.post_tool_use]]
            command = "echo post"

            [[hooks.stop]]
            matcher = "*"
            command = "echo stop"
        "#;

        let cfg = FileConfig::parse(raw).unwrap().expect("应识别为 hac 配置");
        assert_eq!(cfg.sandbox.mode, Some(SandboxMode::ReadOnly));
        assert_eq!(cfg.sandbox.allow_network, Some(false));
        assert_eq!(cfg.sandbox.extra_writable, vec!["/tmp/cache"]);

        let fs_server = cfg.mcp.servers.get("fs").expect("应包含 fs MCP 服务");
        assert_eq!(fs_server.command, "npx");
        assert_eq!(
            fs_server.args,
            vec!["-y", "@modelcontextprotocol/server-filesystem", "."]
        );
        assert_eq!(fs_server.cwd.as_deref(), Some("."));
        assert_eq!(fs_server.description.as_deref(), Some("文件系统服务"));
        assert_eq!(fs_server.idle_timeout_secs, Some(120));
        assert_eq!(
            fs_server.env.get("LOG_LEVEL").map(String::as_str),
            Some("info")
        );
        assert_eq!(
            fs_server.env.get("API_TOKEN").map(String::as_str),
            Some("secret")
        );

        assert_eq!(cfg.hooks.pre_tool_use.len(), 1);
        assert_eq!(cfg.hooks.pre_tool_use[0].matcher, "bash");
        assert_eq!(cfg.hooks.pre_tool_use[0].command, "echo pre");
        assert_eq!(cfg.hooks.pre_tool_use[0].timeout_secs, Some(5));
        assert!(cfg.hooks.pre_tool_use[0].strict);

        assert_eq!(cfg.hooks.post_tool_use.len(), 1);
        assert_eq!(cfg.hooks.post_tool_use[0].matcher, "*");
        assert!(!cfg.hooks.post_tool_use[0].strict);

        assert_eq!(cfg.hooks.stop.len(), 1);
        assert_eq!(cfg.hooks.stop[0].matcher, "*");
        assert_eq!(cfg.hooks.stop[0].command, "echo stop");
    }

    #[test]
    fn sandbox_mode_uses_kebab_case_and_defaults_to_workspace_write() {
        assert_eq!(SandboxMode::default(), SandboxMode::WorkspaceWrite);
        assert_eq!(
            serde_json::to_string(&SandboxMode::WorkspaceWrite).unwrap(),
            "\"workspace-write\""
        );
        assert_eq!(
            serde_json::to_string(&SandboxMode::ReadOnly).unwrap(),
            "\"read-only\""
        );
        assert_eq!(serde_json::to_string(&SandboxMode::Off).unwrap(), "\"off\"");
    }

    #[test]
    fn ignores_non_hac_toml_and_empty_config() {
        let other = r#"
            [server]
            host = "127.0.0.1"
            port = 8080

            [database]
            dsn = "postgres://localhost/app"
        "#;
        assert_eq!(FileConfig::parse(other).unwrap(), None);
        assert_eq!(FileConfig::parse("").unwrap(), None);
        assert!(FileConfig::parse("api_key = ").is_err());

        // 仅含新节（如 [sandbox] / [mcp] / [[hooks.*]]）也应被识别为 hac 配置
        assert!(
            FileConfig::parse("[sandbox]\nmode = \"off\"\n")
                .unwrap()
                .is_some()
        );
        assert!(
            FileConfig::parse("[mcp.servers.a]\ncommand = \"srv\"\n")
                .unwrap()
                .is_some()
        );
        assert!(
            FileConfig::parse("[[hooks.stop]]\ncommand = \"true\"\n")
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn existing_minimal_config_defaults_new_sections() {
        let cfg = FileConfig::parse("url = \"https://example.com/v1\"\nkey = \"k\"\n")
            .unwrap()
            .expect("应识别为 hac 配置");
        assert_eq!(cfg.base_url.as_deref(), Some("https://example.com/v1"));
        assert_eq!(cfg.api_key.as_deref(), Some("k"));
        assert_eq!(cfg.sandbox, FileSandboxConfig::default());
        assert_eq!(cfg.mcp, FileMcpConfig::default());
        assert_eq!(cfg.hooks, FileHooksConfig::default());
    }
}
