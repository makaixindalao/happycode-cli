//! 基础设施层：配置文件的结构、读取与改写。各层配置如何合成由 [`crate::config`] 决定。

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::atomic_file;
use crate::inbox::SendMode;
use crate::permission::{AgentMode, PermissionConfig};
use crate::protocol::ApiProtocol;

/// 默认用户级 hac 配置与状态根目录（`~/.happycode`），放于底层避免 `memory`/`session`/`config` 循环依赖
pub fn default_home_dir() -> PathBuf {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir)
        .join(".happycode")
}

/// 自动记忆召回策略（放于 `config_file` 作为值类型单一真值源，消除 `config_file <-> memory` 环）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryRecallMode {
    /// 自动（默认）：优先用轻量 LLM 语义精选，失败或超时自动降级到本地高阈值匹配
    #[default]
    Auto,
    /// 仅本地词法与字符匹配（零额外网络请求与费用）
    Local,
    /// 关闭自动召回（仍允许模型按需用 list_dir / read_file 主动查阅记忆目录）
    Off,
}

impl MemoryRecallMode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Local, Self::Off];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Local => "local",
            Self::Off => "off",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "自动语义召回",
            Self::Local => "仅本地匹配",
            Self::Off => "关闭自动召回",
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::Auto => "每轮语义筛选相关记忆，失败时降级为本地匹配",
            Self::Local => "仅按本地关键词/词元匹配召回，零额外请求",
            Self::Off => "不自动注入，由模型按需查阅记忆目录",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mode| s.trim().eq_ignore_ascii_case(mode.as_str()))
    }
}

/// hac 识别的顶层配置键（用于区分项目内 hac 配置与他工具的 `config.toml`）
pub const KNOWN_KEYS: &[&str] = &[
    "base_url",
    "url",
    "api_key",
    "key",
    "protocol",
    "model",
    "context_window",
    "reasoning_effort",
    "mode",
    "send_mode",
    "memory_recall",
    "memory_recall_model",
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

/// 对应 `[models.<alias>]` 单条预设配置，缺省字段继承顶层配置
#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
pub struct FileModelProfile {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default, alias = "url")]
    pub base_url: Option<String>,
    #[serde(default, alias = "key")]
    pub api_key: Option<String>,
    #[serde(default)]
    pub protocol: Option<ApiProtocol>,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

/// 对应 `config.toml` 的文件结构（同时兼容 `url` / `key` 简写字段名）
#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
pub struct FileConfig {
    #[serde(default, alias = "url")]
    pub base_url: Option<String>,
    #[serde(default, alias = "key")]
    pub api_key: Option<String>,
    #[serde(default)]
    pub protocol: Option<ApiProtocol>,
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
    pub memory_recall: Option<MemoryRecallMode>,
    #[serde(default)]
    pub memory_recall_model: Option<String>,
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
    /// 解析原文。`Ok(None)` 表示其中没有任何 hac 的字段，是别的工具的文件
    pub fn parse(raw: &str) -> Result<Option<Self>, toml::de::Error> {
        Ok(Self::parse_with_keys(raw)?.map(|(cfg, _)| cfg))
    }

    /// 解析 TOML 配置文本并同时返回顶层显式出现的键集合（单次解析，供项目层覆写判断）
    pub fn parse_with_keys(raw: &str) -> Result<Option<(Self, BTreeSet<String>)>, toml::de::Error> {
        let table: toml::Table = toml::from_str(raw)?;
        if !table.keys().any(|key| KNOWN_KEYS.contains(&key.as_str())) {
            return Ok(None);
        }
        let keys = table.keys().cloned().collect();
        let cfg = table.try_into::<Self>()?;
        Ok(Some((cfg, keys)))
    }

    #[cfg(test)]
    pub fn read(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("读取配置文件失败：{}", path.display()))?;
        let parsed =
            Self::parse(&raw).with_context(|| format!("配置文件格式有误：{}", path.display()))?;
        Ok(parsed.unwrap_or_default())
    }
}

fn default_hook_matcher() -> String {
    "*".to_string()
}

fn read_document(path: &Path) -> Result<toml_edit::DocumentMut> {
    fs::read_to_string(path)
        .with_context(|| format!("读取配置文件失败：{}", path.display()))?
        .parse()
        .with_context(|| format!("配置文件格式有误：{}", path.display()))
}

/// 修改配置文件的一个字符串字段，其余内容、注释与文件权限保持不变。
/// `path_in_file` 是从外到内的键名，外层的表须已存在
pub fn write_setting(path: &Path, path_in_file: &[&str], value: &str) -> Result<()> {
    // 跟随软链接，避免把链接替换成普通文件
    let target = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let exists = target.exists();
    let mut doc = match exists {
        true => read_document(&target)?,
        false => toml_edit::DocumentMut::new(),
    };
    // 启动之后文件可能已换成别的工具的（如切换了分支），不能往里写
    if !doc.is_empty() && !matches!(FileConfig::parse(&doc.to_string()), Ok(Some(_))) {
        bail!("{} 已不是 hac 的配置", target.display());
    }
    let (key, tables) = path_in_file.split_last().context("缺少配置项名称")?;
    let mut table: &mut dyn toml_edit::TableLike = doc.as_table_mut();
    for name in tables {
        table = table
            .get_mut(name)
            .and_then(toml_edit::Item::as_table_like_mut)
            .with_context(|| format!("配置文件中没有 [{}]", tables.join(".")))?;
    }
    match table.get_mut(key).and_then(toml_edit::Item::as_value_mut) {
        // 沿用原值的前后空白与行尾注释
        Some(current) => {
            let decor = current.decor().clone();
            *current = value.into();
            *current.decor_mut() = decor;
        }
        None => {
            table.insert(key, toml_edit::value(value));
        }
    }

    if let Some(dir) = target.parent() {
        fs::create_dir_all(dir)?;
    }
    atomic_file::replace(&target, doc.to_string().as_bytes())
        .with_context(|| format!("写入配置文件失败：{}", target.display()))
}

/// 修改配置文件的一个布尔字段（若父表不存在则自动创建，如 `[sandbox]`），其余内容与注释保持不变。
pub fn write_bool_setting(path: &Path, path_in_file: &[&str], value: bool) -> Result<()> {
    let target = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let exists = target.exists();
    let mut doc = match exists {
        true => read_document(&target)?,
        false => toml_edit::DocumentMut::new(),
    };
    if !doc.is_empty() && !matches!(FileConfig::parse(&doc.to_string()), Ok(Some(_))) {
        bail!("{} 已不是 hac 的配置", target.display());
    }
    let (key, tables) = path_in_file.split_last().context("缺少配置项名称")?;
    let mut table: &mut dyn toml_edit::TableLike = doc.as_table_mut();
    for name in tables {
        if table.get(name).is_none() {
            table.insert(name, toml_edit::Item::Table(toml_edit::Table::new()));
        }
        table = table
            .get_mut(name)
            .and_then(toml_edit::Item::as_table_like_mut)
            .with_context(|| format!("配置项 [{}] 不是合法表结构", tables.join(".")))?;
    }
    match table.get_mut(key).and_then(toml_edit::Item::as_value_mut) {
        Some(current) => {
            let decor = current.decor().clone();
            *current = value.into();
            *current.decor_mut() = decor;
        }
        None => {
            table.insert(key, toml_edit::value(value));
        }
    }

    if let Some(dir) = target.parent() {
        fs::create_dir_all(dir)?;
    }
    atomic_file::replace(&target, doc.to_string().as_bytes())
        .with_context(|| format!("写入配置文件失败：{}", target.display()))
}

/// 去掉首尾空白；空串视为没有填写
pub fn clean(value: &Option<String>) -> Option<String> {
    let value = value.as_deref()?.trim();
    (!value.is_empty()).then(|| value.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn saving_send_mode_keeps_everything_else_intact() {
        let dir = env::temp_dir().join(format!("happycode_send_mode_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        let original =
            "# 说明\napi_key = \"k\" # 密钥\n\n[models.pro]\nmodel = \"m\"\n# 结尾注释\n";
        fs::write(&path, original).unwrap();
        assert_eq!(FileConfig::read(&path).unwrap().send_mode, None);

        write_setting(&path, &["send_mode"], "queue").unwrap();
        let saved = fs::read_to_string(&path).unwrap();
        assert_eq!(saved.replace("send_mode = \"queue\"\n", ""), original);
        assert_eq!(
            FileConfig::read(&path).unwrap().send_mode,
            Some(SendMode::Queue)
        );

        // 已有字段原地改值，保留行尾注释
        fs::write(&path, "send_mode = \"queue\" # 发送\nmodel = \"m\"\n").unwrap();
        write_setting(&path, &["send_mode"], "now").unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "send_mode = \"now\" # 发送\nmodel = \"m\"\n"
        );

        // 已换成其他工具的文件时不写入
        for foreign in ["title = \"站点\"\n", "[model]\nname = \"x\"\n"] {
            fs::write(&path, foreign).unwrap();
            assert!(write_setting(&path, &["send_mode"], "now").is_err());
            assert_eq!(fs::read_to_string(&path).unwrap(), foreign);
        }

        // 格式有误时不改动文件；文件不存在时新建
        fs::write(&path, "api_key = ").unwrap();
        assert!(write_setting(&path, &["send_mode"], "now").is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "api_key = ");
        let fresh = dir.join("sub").join("config.toml");
        write_setting(&fresh, &["send_mode"], "queue").unwrap();
        assert_eq!(
            FileConfig::read(&fresh).unwrap().send_mode,
            Some(SendMode::Queue)
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parses_standard_and_alias_fields() {
        let std_cfg: FileConfig = toml::from_str(
            r#"
            base_url = "https://api.deepseek.com/v1"
            api_key = "sk-demo"
            model = "deepseek-chat"
            context_window = 200000
            "#,
        )
        .unwrap();
        assert_eq!(
            std_cfg.base_url.as_deref(),
            Some("https://api.deepseek.com/v1")
        );
        assert_eq!(std_cfg.api_key.as_deref(), Some("sk-demo"));
        assert_eq!(std_cfg.model.as_deref(), Some("deepseek-chat"));
        assert_eq!(std_cfg.context_window, Some(200_000));

        let alias_cfg: FileConfig = toml::from_str(
            r#"
            url = "https://example.com/v1"
            key = "sk-alias"
            model = "deepseek-reasoner"
            "#,
        )
        .unwrap();
        assert_eq!(
            alias_cfg.base_url.as_deref(),
            Some("https://example.com/v1")
        );
        assert_eq!(alias_cfg.api_key.as_deref(), Some("sk-alias"));
        assert_eq!(alias_cfg.model.as_deref(), Some("deepseek-reasoner"));
    }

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

        // 仅含新节（如 [sandbox] / [mcp] / [[hooks.*]] / memory_recall）也应被识别为 hac 配置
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
        assert!(
            FileConfig::parse("memory_recall = \"local\"\n")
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
