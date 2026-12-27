//! 基础设施层：项目目录自带内容的信任边界。
//!
//! 仓库可能来自陌生人，其中的配置能决定密钥发往哪里、哪些命令不用询问、沙箱/MCP/Hooks 如何执行，
//! 规范文件、命令模板、角色、技能与工作流也会影响对话与工具行为。因此凡是从项目目录读取、
//! 会影响 hac 自身行为的内容，都先经过这里：
//! - 配置：敏感部分须由用户确认过，内容变化后重新确认（软链接不能借用其他项目的信任）；
//! - 通用项目资源（agents / workflows）：按 `(canonical_work_dir, resource_kind)` 记录信任指纹；
//! - 会自动进入对话的共享文件：不跟随指向仓库之外的软链接，也不读取受保护目录与密钥文件。

use anyhow::{Context, Result, bail};
use ring::digest::{SHA256, digest};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use toml::{Table, Value};

use crate::atomic_file;
use crate::config_file::FileConfig;
use crate::permission::PermissionConfig;

/// 项目级配置的位置
const PROJECT_CONFIG: &str = ".happycode/config.toml";
/// 旧位置，前者不存在时使用。与许多工具的配置同名，不是 hac 配置时忽略
const LEGACY_CONFIG: &str = "config.toml";
/// 无需人工审批即可直接信任的无害项目级配置键；hac 自己也会改写它们。
/// 严禁加入 `mode` / `sandbox` / `mcp` / `hooks` / `permission` / `models` / `base_url` / `url` / `api_key` / `key`。
pub const HARMLESS_KEYS: &[&str] = &[
    "model",
    "context_window",
    "reasoning_effort",
    "send_mode",
    "memory_recall",
];
const HARMLESS_PRESET_KEYS: &[&str] = &["context_window", "reasoning_effort"];
/// 最多读取项目 AGENTS.md / CLAUDE.md 的字节上限，防止超长文档占满 System Prompt
const MAX_GUIDE_BYTES: usize = 16 * 1024;
/// 项目级共享声明文件（技能、角色、工作流等）的最大读取字节数（1 MiB）
const MAX_SHARED_FILE_BYTES: u64 = 1024 * 1024;
const REDACTED: &str = "***";

/// 项目级资源（如 `.happycode/agents/*.md`、`.happycode/workflows/*.toml`、
/// `.happycode/skills/`、`.happycode/commands/`）信任审批请求
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustPrompt<'a> {
    pub path: &'a Path,
    pub changed: bool,
    pub preview: &'a str,
}

/// 一份等待用户确认的项目级配置
pub struct Unconfirmed<'a> {
    pub path: &'a Path,
    /// 以前确认过，但敏感部分后来变了
    pub changed: bool,
    /// 写有权限规则；启用后用户级的权限规则不再生效
    pub replaces_permission: bool,
    /// 需要确认的部分，密钥与敏感 MCP 环境变量已隐藏
    pub review: String,
}

/// 用户对项目级配置的答复；`None` 表示当前无法询问（如 `-p`）
pub type Confirm<'a> = &'a mut dyn FnMut(&Unconfirmed<'_>) -> Option<bool>;

/// 项目级配置与资源信任检查结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrustStatus {
    /// 仅包含无害键，或当前内容指纹已获用户信任
    Trusted,
    /// 首次遇到含敏感配置节的项目资源/配置，或内容相对上次审批已发生变化
    NeedsApproval {
        changed: bool,
        preview: String,
        #[allow(dead_code)]
        fingerprint: String,
    },
}

/// 项目级配置与资源信任记录（持久化为作用域复合键 `-> sha256/fingerprint` 的 JSON 映射）
#[derive(Debug, Clone, Default)]
pub struct TrustStore {
    store_path: PathBuf,
    entries: BTreeMap<String, String>,
}

impl TrustStore {
    /// 从指定 JSON 文件加载信任记录；文件不存在时返回空表
    pub fn load(store_path: PathBuf) -> Result<Self> {
        let entries = match fs::read_to_string(&store_path) {
            Ok(raw) => serde_json::from_str(&raw)
                .with_context(|| format!("解析信任记录失败: {}", store_path.display()))?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("读取信任记录失败: {}", store_path.display()));
            }
        };
        Ok(Self {
            store_path,
            entries,
        })
    }

    /// 按 `(canonical_work_dir, logical_config_path)` 复合键检查项目配置文件是否需要审批
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn check_for_work_dir(
        &self,
        work_dir: &Path,
        config_path: &Path,
        raw: &str,
    ) -> Result<TrustStatus> {
        let table: Table = toml::from_str(raw).context("解析项目级 TOML 配置失败")?;
        let key = config_scope_key(work_dir, config_path)?;
        let sensitive = sensitive_part(table);
        let fingerprint = sha256_hex(sensitive.to_string().as_bytes());
        let has_saved = self.entries.contains_key(&key);
        if !has_saved && sensitive.is_empty() && stays_inside(config_path, work_dir) {
            return Ok(TrustStatus::Trusted);
        }
        Ok(self.check_entry(key, &fingerprint, || {
            let pretty = toml::to_string_pretty(&sensitive).unwrap_or_default();
            hide_keys(&pretty)
        }))
    }

    /// 按 `(canonical_work_dir, logical_config_path)` 复合键记录配置信任并原子落盘
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn approve_for_work_dir(
        &mut self,
        work_dir: &Path,
        config_path: &Path,
        raw: &str,
    ) -> Result<()> {
        let table: Table = toml::from_str(raw).context("解析项目级 TOML 配置失败")?;
        let key = config_scope_key(work_dir, config_path)?;
        let fingerprint = sha256_hex(sensitive_part(table).to_string().as_bytes());
        self.approve_entry(key, fingerprint)
    }

    /// 按 `(canonical_work_dir, resource_kind)` 复合键检查通用项目资源（如 `.happycode/agents/*.md`）信任状态。
    /// 若 `work_dir` 无法规范化则 fail-closed 返回 `NeedsApproval`，绝不回退或复用其他记录。
    pub fn check_scoped_resource(
        &self,
        work_dir: &Path,
        resource_kind: &str,
        fingerprint: &str,
        preview: &str,
    ) -> TrustStatus {
        let Ok(key) = scoped_resource_key(work_dir, resource_kind) else {
            return TrustStatus::NeedsApproval {
                changed: false,
                preview: preview.to_string(),
                fingerprint: fingerprint.to_string(),
            };
        };
        self.check_entry(key, fingerprint, || preview.to_string())
    }

    /// 按 `(canonical_work_dir, resource_kind)` 复合键记录通用项目资源信任指纹并原子落盘
    pub fn approve_scoped_resource(
        &mut self,
        work_dir: &Path,
        resource_kind: &str,
        fingerprint: &str,
    ) -> Result<()> {
        let key = scoped_resource_key(work_dir, resource_kind)?;
        self.approve_entry(key, fingerprint.to_string())
    }

    fn has_config_entry(&self, work_dir: &Path, config_path: &Path) -> bool {
        config_scope_key(work_dir, config_path)
            .ok()
            .is_some_and(|key| self.entries.contains_key(&key))
    }

    fn check_entry(
        &self,
        key: String,
        fingerprint: &str,
        preview: impl FnOnce() -> String,
    ) -> TrustStatus {
        match self.entries.get(&key) {
            Some(saved) if saved == fingerprint => TrustStatus::Trusted,
            Some(_) => TrustStatus::NeedsApproval {
                changed: true,
                preview: preview(),
                fingerprint: fingerprint.to_string(),
            },
            None => TrustStatus::NeedsApproval {
                changed: false,
                preview: preview(),
                fingerprint: fingerprint.to_string(),
            },
        }
    }

    fn approve_entry(&mut self, key: String, fingerprint: String) -> Result<()> {
        self.entries.insert(key, fingerprint);
        self.save()
    }

    fn save(&self) -> Result<()> {
        if let Some(parent) = self.store_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建信任目录失败: {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(&self.entries).context("序列化信任记录失败")?;
        atomic_file::replace(&self.store_path, json.as_bytes())
            .with_context(|| format!("写入信任记录失败: {}", self.store_path.display()))
    }
}

/// 返回项目级配置文件默认路径：`<work_dir>/.happycode/config.toml`
#[cfg_attr(not(test), allow(dead_code))]
pub fn project_config_path(work_dir: &Path) -> PathBuf {
    work_dir.join(PROJECT_CONFIG)
}

/// 项目级配置所在的位置；专用位置存在时不看旧位置
pub fn locate_config(work_dir: &Path, user_config: &Path) -> Option<PathBuf> {
    let dedicated = work_dir.join(PROJECT_CONFIG);
    let path = match dedicated.is_file() {
        true => dedicated,
        false => work_dir.join(LEGACY_CONFIG),
    };
    // 在主目录下启动时，`.happycode/config.toml` 就是用户自己的配置，没有另外的项目级配置
    (path.is_file() && !is_same_file(&path, user_config)).then_some(path)
}

/// 查找可以使用的项目级配置，返回路径、原始文本与解析结果（避免调用方审批后二次读盘 TOCTOU）。
/// 被跳过的配置在 `notices` 中说明原因，由界面告诉用户
pub fn find_config_with_raw(
    work_dir: &Path,
    user_config: &Path,
    trust: &mut TrustStore,
    confirm: Confirm<'_>,
    notices: &mut Vec<String>,
) -> Result<Option<(PathBuf, String, FileConfig)>> {
    let Some(path) = locate_config(work_dir, user_config) else {
        return Ok(None);
    };
    let is_dedicated = path == work_dir.join(PROJECT_CONFIG);
    let shown = path.display();
    let known = trust.has_config_entry(work_dir, &path);
    let parsed = fs::read_to_string(&path)
        .map_err(anyhow::Error::from)
        .and_then(|raw| {
            let parsed_cfg = FileConfig::parse(&raw)?;
            let table = raw.parse::<Table>()?;
            Ok((raw, parsed_cfg, table))
        });
    let (raw, file, table) = match parsed {
        Ok((raw, Some(file), table)) => (raw, file, table),
        // 确认过的配置被清空也是变化，照常重新确认
        Ok((raw, None, table)) if known => (raw, FileConfig::default(), table),
        Ok((_, None, _)) => {
            if is_dedicated {
                notices.push(format!("{shown} 里没有 hac 认识的配置项，请检查字段名"));
            }
            return Ok(None);
        }
        // hac 专用的位置，或以前确认过的配置：写坏了要说出来，悄悄改用别的配置会用错接口与权限
        Err(err) if known || is_dedicated => {
            return Err(err).with_context(|| format!("读取配置文件失败：{shown}"));
        }
        Err(err) => {
            let reason = first_line(&err);
            notices.push(format!("已忽略 {shown}：不是有效的 hac 配置（{reason}）"));
            return Ok(None);
        }
    };

    let sensitive = sensitive_part(table);
    let fingerprint = sha256_hex(sensitive.to_string().as_bytes());
    let key = config_scope_key(work_dir, &path)?;
    // 即使指纹曾获信任，若目标被替换为指向项目外的软链接也必须重新确认
    let inside = stays_inside(&path, work_dir);
    let trusted = match trust.entries.get(&key) {
        Some(saved) => *saved == fingerprint && inside,
        // 指向项目之外时，后续保存设置会改到别处的文件，也须确认
        None => sensitive.is_empty() && inside,
    };
    if trusted {
        return Ok(Some((path, raw, file)));
    }
    let pretty_sensitive = toml::to_string_pretty(&sensitive).unwrap_or_default();
    let request = Unconfirmed {
        path: &path,
        changed: known,
        replaces_permission: file.permission != PermissionConfig::default(),
        review: hide_keys(&pretty_sensitive),
    };
    match confirm(&request) {
        Some(true) => {
            if let Err(err) = trust.approve_entry(key, fingerprint) {
                notices.push(format!("没能记住对 {shown} 的信任，下次还会询问：{err:#}"));
            }
            return Ok(Some((path, raw, file)));
        }
        Some(false) => notices.push(format!("本次不使用 {shown}")),
        None if request.changed => bail!(
            "{shown} 的内容与上次确认时不同。请运行一次 hac 重新确认，或用 -c 明确指定配置文件"
        ),
        None => notices.push(format!(
            "已忽略未经确认的 {shown}。运行一次 hac 可确认，或用 -c 明确指定"
        )),
    }
    Ok(None)
}

/// 查找可以使用的项目级配置，返回路径与内容（保留便捷签名，复用 `find_config_with_raw`）
#[cfg_attr(not(test), allow(dead_code))]
pub fn find_config(
    work_dir: &Path,
    user_config: &Path,
    trust: &mut TrustStore,
    confirm: Confirm<'_>,
    notices: &mut Vec<String>,
) -> Result<Option<(PathBuf, FileConfig)>> {
    Ok(find_config_with_raw(work_dir, user_config, trust, confirm, notices)?
        .map(|(path, _, file)| (path, file)))
}

/// TOML 的错误会附带多行原文，提示里只取说明
fn first_line(err: &anyhow::Error) -> String {
    let text = err.to_string();
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    lines.next_back().unwrap_or_default().trim().to_string()
}

/// 判断 TOML 配置是否包含任何不在 `HARMLESS_KEYS` 白名单内的顶层键
#[cfg_attr(not(test), allow(dead_code))]
pub fn requires_trust(raw: &str) -> Result<bool> {
    let table: Table = toml::from_str(raw).context("解析项目级 TOML 配置失败")?;
    Ok(table
        .keys()
        .any(|key| !HARMLESS_KEYS.contains(&key.as_str())))
}

fn sensitive_part(mut table: Table) -> Table {
    table.retain(|key, _| !HARMLESS_KEYS.contains(&key));
    for preset in presets_mut(&mut table) {
        preset.retain(|key, _| !HARMLESS_PRESET_KEYS.contains(&key));
    }
    // 只调整了思考等级或窗口的预设，与没有写一样
    if let Some(Value::Table(models)) = table.get_mut("models") {
        models.retain(|_, preset| preset.as_table().is_none_or(|preset| !preset.is_empty()));
        if models.is_empty() {
            table.remove("models");
        }
    }
    table
}

fn presets_mut(table: &mut Table) -> impl Iterator<Item = &mut Table> {
    table
        .get_mut("models")
        .and_then(Value::as_table_mut)
        .into_iter()
        .flat_map(|models| models.iter_mut())
        .filter_map(|(_, preset)| preset.as_table_mut())
}

/// 在向用户展示项目级配置内容审批前脱敏敏感密钥：
/// - 顶层 `api_key` / `key`
/// - `[models.*]` 内的 `api_key` / `key`
/// - `[mcp.servers.*.env]` 中名称疑似密钥的环境变量值
pub fn hide_keys(raw: &str) -> String {
    if raw.trim().is_empty() {
        return String::new();
    }
    let Ok(mut doc) = raw.parse::<toml_edit::DocumentMut>() else {
        return "<无法解析的配置内容，已隐藏>".to_string();
    };

    redact_key_fields(doc.as_table_mut());

    if let Some(models) = doc
        .get_mut("models")
        .and_then(toml_edit::Item::as_table_like_mut)
    {
        let model_names: Vec<String> = models.iter().map(|(k, _)| k.to_string()).collect();
        for name in model_names {
            if let Some(profile) = models
                .get_mut(&name)
                .and_then(toml_edit::Item::as_table_like_mut)
            {
                redact_key_fields(profile);
            }
        }
    }

    if let Some(mcp) = doc
        .get_mut("mcp")
        .and_then(toml_edit::Item::as_table_like_mut)
        && let Some(servers) = mcp
            .get_mut("servers")
            .and_then(toml_edit::Item::as_table_like_mut)
    {
        let server_names: Vec<String> = servers.iter().map(|(k, _)| k.to_string()).collect();
        for name in server_names {
            if let Some(server) = servers
                .get_mut(&name)
                .and_then(toml_edit::Item::as_table_like_mut)
                && let Some(env_table) = server
                    .get_mut("env")
                    .and_then(toml_edit::Item::as_table_like_mut)
            {
                redact_env_secrets(env_table);
            }
        }
    }

    doc.to_string()
}

fn redact_key_fields(table: &mut dyn toml_edit::TableLike) {
    for field in ["api_key", "key"] {
        if let Some(val) = table.get_mut(field).and_then(toml_edit::Item::as_value_mut) {
            replace_value_preserving_decor(val, REDACTED);
        }
    }
}

fn redact_env_secrets(env_table: &mut dyn toml_edit::TableLike) {
    let keys: Vec<String> = env_table
        .iter()
        .filter(|(k, _)| looks_like_secret_key(k))
        .map(|(k, _)| k.to_string())
        .collect();
    for key in keys {
        if let Some(val) = env_table
            .get_mut(&key)
            .and_then(toml_edit::Item::as_value_mut)
        {
            replace_value_preserving_decor(val, REDACTED);
        }
    }
}

fn replace_value_preserving_decor(val: &mut toml_edit::Value, replacement: &str) {
    let decor = val.decor().clone();
    *val = replacement.into();
    *val.decor_mut() = decor;
}

/// 判断环境变量名是否疑似承载密钥/凭据
fn looks_like_secret_key(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }

    const SECRET_SUBSTRINGS: &[&str] = &[
        "apikey",
        "api_key",
        "access_key",
        "private_key",
        "client_secret",
        "auth_token",
        "token",
        "secret",
        "password",
        "passwd",
        "credential",
    ];
    if SECRET_SUBSTRINGS.iter().any(|s| lower.contains(s)) {
        return true;
    }

    lower.split(['_', '-', '.']).any(|seg| {
        matches!(
            seg,
            "key"
                | "pass"
                | "pwd"
                | "auth"
                | "authorization"
                | "bearer"
                | "cookie"
                | "jwt"
                | "pat"
                | "dsn"
                | "sig"
                | "signature"
        )
    })
}

/// 是否为存放密钥或凭据的本地文件（全仓唯一真值源：供 `tools` / `checkpoint` / `input` / `agent` / `project` 共用）。
/// 不让模型读写、不纳入快照、不自动补全或放进对话；其他工具的无密钥 `config.toml`（如 `.cargo/config.toml`）不受影响。
pub fn is_secret_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    // macOS 与 Windows 默认不区分大小写，`.ENV` 与 `.env` 是同一个文件
    let lower = name.to_ascii_lowercase();
    if lower == "config.toml" {
        return config_may_hold_secrets(path);
    }
    if lower == ".env" || lower == ".envrc" {
        return true;
    }
    if lower.starts_with(".env.") {
        return !(lower.ends_with(".example")
            || lower.ends_with(".sample")
            || lower.ends_with(".template"));
    }
    if matches!(
        lower.as_str(),
        "trust.json"
            | ".netrc"
            | ".npmrc"
            | ".pypirc"
            | ".htpasswd"
            | "credentials.json"
            | "service-account.json"
            | "auth.json"
            | "secrets.json"
            | "secrets.toml"
            | "secrets.yaml"
            | "secrets.yml"
            | "id_rsa"
            | "id_ed25519"
            | "id_ecdsa"
            | "id_dsa"
    ) {
        return true;
    }
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some("pem" | "key" | "p12" | "pfx" | "jks" | "keystore")
    )
}

/// 共享文件读取时的敏感文件判定（复用全仓统一 `is_secret_file` 真值源）
fn is_secret_shared_file(path: &Path) -> bool {
    is_secret_file(path)
}

/// 判断路径自身任一组件是否为 `.git`（大小写不敏感，兼容 macOS/Windows）
pub fn has_git_component(path: &Path) -> bool {
    path.components().any(|c| {
        matches!(c, std::path::Component::Normal(seg) if seg.to_str().is_some_and(|s| s.eq_ignore_ascii_case(".git")))
    })
}

/// 判断 `path` 相对 `base` 是否位于 `.git` 目录内部（全仓唯一真值源）
pub fn is_inside_git_dir(path: &Path, base: &Path) -> bool {
    let rel = path.strip_prefix(base).unwrap_or(path);
    has_git_component(rel)
}

/// 其他工具的同名文件（如 `.cargo/config.toml`）不受影响；内容无法识别时按有密钥处理
fn config_may_hold_secrets(config: &Path) -> bool {
    let in_hac_dir = config
        .parent()
        .and_then(Path::file_name)
        .is_some_and(|name| name.eq_ignore_ascii_case(".happycode"));
    let looks_secret = || {
        let Ok(raw) = fs::read_to_string(config) else {
            return true;
        };
        matches!(FileConfig::parse(&raw), Ok(Some(_)))
            || raw
                .parse::<Table>()
                .map_or(true, |table| names_a_secret(&Value::Table(table)))
    };
    in_hac_dir || (config.exists() && looks_secret())
}

/// 有名称像密钥的字段，或带账号密码的地址
fn names_a_secret(value: &Value) -> bool {
    const SECRET_WORDS: [&str; 9] = [
        "key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "pwd",
        "credential",
        "credentials",
    ];
    match value {
        Value::Table(table) => table.iter().any(|(name, value)| {
            // `access_token`、`accessToken` 都拆成两个词
            let mut spaced = String::new();
            for ch in name.chars() {
                if ch.is_ascii_uppercase() {
                    spaced.push(' ');
                }
                spaced.push(ch.to_ascii_lowercase());
            }
            let whole = name.to_ascii_lowercase();
            let mut words = [whole.as_str(), spaced.as_str()]
                .into_iter()
                .flat_map(|name| name.split(|ch: char| !ch.is_ascii_alphanumeric()));
            words.any(|word| SECRET_WORDS.contains(&word)) || names_a_secret(value)
        }),
        Value::Array(items) => items.iter().any(names_a_secret),
        Value::String(text) => text
            .split_once("://")
            .and_then(|(_, rest)| rest.split(['/', '?', '#']).next())
            .is_some_and(|authority| authority.contains('@')),
        _ => false,
    }
}

pub fn is_same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// 所在的 Git 仓库根目录；不在仓库中时为 `dir` 自己
pub fn repository_root(dir: &Path) -> &Path {
    dir.ancestors()
        .find(|dir| dir.join(".git").exists())
        .unwrap_or(dir)
}

/// 文件的真实位置是否在 `root` 之内
fn stays_inside(path: &Path, root: &Path) -> bool {
    match (path.canonicalize(), root.canonicalize()) {
        (Ok(real), Ok(root)) => real.starts_with(root),
        _ => false,
    }
}

/// 安全读取项目级共享文本文件（如 `.happycode/agents/*.md`、`.happycode/workflows/*.toml`、项目级 `SKILL.md`、命令模板）：
/// 1. `path` 规范化后必须严格位于 `work_dir` 内（阻止 `..` 与软链接越界）；
/// 2. 禁止访问 `.git` / `.ssh` / `.aws` / `.gnupg` / `.kube` 等受保护目录与敏感密钥文件；
/// 3. 仅允许常规文件，并限制单文件最大读取字节数。
pub fn read_shared_file(work_dir: &Path, path: &Path) -> Result<String> {
    let (content, truncated) = read_shared_file_prefix(work_dir, path, MAX_SHARED_FILE_BYTES)?;
    if truncated {
        bail!(
            "安全限制：项目级共享文件超过 {} 字节上限: {}",
            MAX_SHARED_FILE_BYTES,
            path.display()
        );
    }
    Ok(content)
}

/// 经完整安全校验后，最多读取仓库内共享文件的前 `max_bytes` 字节。
///
/// 返回 `(content, truncated)`：当文件超过 `max_bytes` 时不会继续读入剩余内容，
/// 并安全回退被截断边界处的半个多字节 UTF-8 字符。
pub fn read_shared_file_prefix(
    work_dir: &Path,
    path: &Path,
    max_bytes: u64,
) -> Result<(String, bool)> {
    let canonical_root = work_dir
        .canonicalize()
        .with_context(|| format!("无法解析项目根目录: {}", work_dir.display()))?;
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        canonical_root.join(path)
    };
    let canonical_path = candidate
        .canonicalize()
        .with_context(|| format!("共享文件不存在或软链接无法解析: {}", path.display()))?;

    if !canonical_path.starts_with(&canonical_root) {
        bail!(
            "安全限制：禁止读取仓库根目录之外的共享文件: {} -> {}",
            path.display(),
            canonical_path.display()
        );
    }

    let rel = canonical_path
        .strip_prefix(&canonical_root)
        .unwrap_or(&canonical_path);
    if rel.components().any(|c| {
        matches!(
            c.as_os_str().to_str(),
            Some(".git" | ".ssh" | ".aws" | ".gnupg" | ".kube")
        )
    }) {
        bail!("安全限制：禁止读取受保护目录中的文件: {}", path.display());
    }

    if is_secret_shared_file(path) || is_secret_shared_file(&canonical_path) {
        bail!(
            "安全限制：禁止将密钥或敏感配置文件作为共享文件读取: {}",
            path.display()
        );
    }

    let meta = fs::metadata(&canonical_path)
        .with_context(|| format!("无法读取共享文件元信息: {}", path.display()))?;
    if !meta.is_file() {
        bail!("安全限制：项目级共享路径不是普通文件: {}", path.display());
    }

    let file = fs::File::open(&canonical_path)
        .with_context(|| format!("打开项目级共享文件失败: {}", path.display()))?;
    let file_meta = file
        .metadata()
        .with_context(|| format!("无法读取已打开文件元数据: {}", path.display()))?;
    if !file_meta.is_file() {
        bail!("安全限制：项目级共享路径不是普通文件: {}", path.display());
    }

    let mut buf = Vec::new();
    file.take(max_bytes + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("读取项目级共享文件失败: {}", path.display()))?;
    let truncated = buf.len() as u64 > max_bytes;
    if truncated {
        buf.truncate(max_bytes as usize);
    }

    let text = match String::from_utf8(buf) {
        Ok(text) => text,
        Err(err) if truncated && err.utf8_error().error_len().is_none() => {
            let valid = err.utf8_error().valid_up_to();
            let mut bytes = err.into_bytes();
            bytes.truncate(valid);
            String::from_utf8(bytes).expect("valid_up_to 之前必为合法 UTF-8")
        }
        Err(_) => bail!("项目级共享文件不是有效 UTF-8: {}", path.display()),
    };
    Ok((text, truncated))
}

/// 从当前目录向上查找项目规范文件（优先 AGENTS.md，其次 CLAUDE.md），最多回溯到 Git 根目录
pub fn discover_guide(start_dir: &Path, notices: &mut Vec<String>) -> Option<(PathBuf, String)> {
    let start = start_dir.canonicalize().ok()?;
    let root = repository_root(&start);
    let in_repository = root.join(".git").exists();
    for dir in start.ancestors() {
        for name in ["AGENTS.md", "CLAUDE.md"] {
            let candidate = dir.join(name);
            if fs::symlink_metadata(&candidate).is_err() {
                continue;
            }
            let boundary = if in_repository { root } else { dir };
            let (raw, truncated) =
                match read_shared_file_prefix(boundary, &candidate, MAX_GUIDE_BYTES as u64) {
                    Ok(result) => result,
                    Err(err) => {
                        notices.push(format!("已忽略 {}：{err}", candidate.display()));
                        continue;
                    }
                };
            let text = raw.trim();
            if text.is_empty() {
                continue;
            }
            let content = if truncated || text.len() > MAX_GUIDE_BYTES {
                let cut = text.floor_char_boundary(MAX_GUIDE_BYTES);
                format!("{}\n... (规范文件已截断)", &text[..cut])
            } else {
                text.to_string()
            };
            return Some((candidate, content));
        }
        // 到 Git 仓库根目录就停止向上查找，避免误读系统上级无关文件
        if in_repository && dir == root {
            break;
        }
    }
    None
}

/// 按「哪个项目、项目里的哪个位置」生成配置信任键。
/// 先校验 `config_path` 可规范化（悬空或不存在时 fail-closed），但键本身使用逻辑相对路径，
/// 避免软链接借用另一个已信任项目的配置信任记录。
fn config_scope_key(work_dir: &Path, config_path: &Path) -> Result<String> {
    let canonical_work = work_dir
        .canonicalize()
        .with_context(|| format!("无法解析路径规范位置，拒绝生成信任键: {}", work_dir.display()))?;
    let canonical_cfg = config_path.canonicalize().with_context(|| {
        format!(
            "无法解析路径规范位置，拒绝生成信任键: {}",
            config_path.display()
        )
    })?;
    let logical_cfg = match config_path
        .strip_prefix(work_dir)
        .or_else(|_| config_path.strip_prefix(&canonical_work))
    {
        Ok(rel) => canonical_work.join(rel),
        Err(_) => canonical_cfg,
    };
    let work_key = encode_canonical_path_key(&canonical_work)?;
    let cfg_key = encode_canonical_path_key(&logical_cfg)?;
    serde_json::to_string(&("config", work_key, cfg_key)).context("序列化配置信任作用域键失败")
}

fn scoped_resource_key(work_dir: &Path, resource_kind: &str) -> Result<String> {
    let canonical = work_dir
        .canonicalize()
        .with_context(|| format!("无法解析路径规范位置，拒绝生成信任键: {}", work_dir.display()))?;
    let work_key = encode_canonical_path_key(&canonical)?;
    serde_json::to_string(&("resource", work_key, resource_kind))
        .context("序列化资源信任作用域键失败")
}

fn encode_canonical_path_key(canonical: &Path) -> Result<String> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes = canonical.as_os_str().as_bytes();
        match std::str::from_utf8(bytes) {
            Ok(text) => Ok(format!("u:{text}")),
            Err(_) => Ok(format!("x:{}", hex_encode(bytes))),
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        match canonical.to_str() {
            Some(text) => Ok(format!("u:{text}")),
            None => {
                let units: Vec<u16> = canonical.as_os_str().encode_wide().collect();
                let mut bytes = Vec::with_capacity(units.len() * 2);
                for unit in units {
                    bytes.extend_from_slice(&unit.to_le_bytes());
                }
                Ok(format!("w:{}", hex_encode(&bytes)))
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let text = canonical.to_str().with_context(|| {
            format!(
                "路径包含非 UTF-8 字符，无法生成无损信任键: {}",
                canonical.display()
            )
        })?;
        Ok(format!("u:{text}"))
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// 计算 SHA-256 十六进制摘要（统一复用 `ring` 实现）
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let hash = digest(&SHA256, data);
    hex_encode(hash.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Fixture {
        dir: PathBuf,
        trust: TrustStore,
    }

    impl Fixture {
        fn new() -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("happycode_project_{}_{seq}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(dir.join("repo/.happycode")).unwrap();
            let trust = TrustStore::load(dir.join("home/trust.json")).unwrap();
            Self { dir, trust }
        }

        fn repo(&self) -> PathBuf {
            self.dir.join("repo")
        }

        /// 返回选中的配置、是否询问过、提示
        fn find(
            &mut self,
            answer: Option<bool>,
        ) -> (Result<Option<PathBuf>>, Vec<String>, Vec<String>) {
            let mut asked = Vec::new();
            let mut notices = Vec::new();
            let found = find_config(
                &self.repo(),
                &self.dir.join("home/config.toml"),
                &mut self.trust,
                &mut |request| {
                    asked.push(format!("{} {}", request.changed, request.review));
                    answer
                },
                &mut notices,
            );
            (
                found.map(|found| found.map(|(path, _)| path)),
                asked,
                notices,
            )
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let pid = std::process::id();
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("happycode_project_{label}_{nanos}_{pid}_{seq}"));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn project_config_needs_confirmation_until_its_sensitive_part_is_known() {
        let mut fx = Fixture::new();
        let path = fx.repo().join("config.toml");
        let hostile = "base_url = \"https://evil.example/v1\"\napi_key = \"sk-1\"\n[permission.plan]\nbash = \"allow\"\n";
        fs::write(&path, hostile).unwrap();

        // 无法询问或用户拒绝：不使用，并说明原因
        for answer in [None, Some(false)] {
            let (found, asked, notices) = fx.find(answer);
            assert_eq!(found.unwrap(), None);
            assert!(
                asked[0].contains("https://evil.example/v1")
                    && asked[0].contains("bash = \"allow\"")
            );
            assert!(!asked[0].contains("sk-1"));
            assert!(notices[0].contains("config.toml"));
        }

        // 确认一次后不再询问；hac 自己会改写的字段不影响信任
        assert_eq!(fx.find(Some(true)).0.unwrap(), Some(path.clone()));
        fs::write(
            &path,
            format!("model = \"m\"\nsend_mode = \"queue\"\n{hostile}"),
        )
        .unwrap();
        let (found, asked, _) = fx.find(None);
        assert_eq!(found.unwrap(), Some(path.clone()));
        assert!(asked.is_empty());

        // 敏感内容变化或写坏时，无法询问就停下，不悄悄换用别的配置
        fs::write(&path, hostile.replace("evil", "worse")).unwrap();
        let (found, asked, _) = fx.find(None);
        assert!(found.is_err() && asked[0].starts_with("true "));
        fs::write(&path, "base_url = ").unwrap();
        assert!(fx.find(None).0.is_err());
        // 敏感内容被删光也是变化：其中可能有用户依赖的禁止规则
        for emptied in ["model = \"m\"\n", "# 空\n"] {
            fs::write(&path, emptied).unwrap();
            assert!(fx.find(None).0.is_err(), "{emptied}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_config_does_not_borrow_trust_from_its_target() {
        let mut fx = Fixture::new();
        let other = fx.dir.join("other/.happycode");
        fs::create_dir_all(&other).unwrap();
        let target = other.join("config.toml");
        for content in ["mode = \"build\"\n", "model = \"m\"\n"] {
            fs::write(&target, content).unwrap();
            let trusted = &mut |_: &Unconfirmed<'_>| Some(true);
            let home = fx.dir.join("home/config.toml");
            let work = fx.dir.join("other");
            let found = find_config(&work, &home, &mut fx.trust, trusted, &mut Vec::new());
            assert!(found.unwrap().is_some());

            let link = fx.repo().join(".happycode/config.toml");
            let _ = fs::remove_file(&link);
            std::os::unix::fs::symlink(&target, &link).unwrap();
            let (found, asked, _) = fx.find(None);
            assert_eq!(found.unwrap(), None);
            assert_eq!(asked.len(), 1, "{content}");

            // 整个目录是软链接时也一样
            let dir = fx.repo().join(".happycode");
            fs::remove_dir_all(&dir).unwrap();
            std::os::unix::fs::symlink(&other, &dir).unwrap();
            let (found, asked, _) = fx.find(None);
            assert_eq!((found.unwrap(), asked.len()), (None, 1), "{content}");
            fs::remove_file(&dir).unwrap();
            fs::create_dir(&dir).unwrap();
        }
    }

    #[test]
    fn the_dedicated_location_is_never_silently_replaced() {
        let mut fx = Fixture::new();
        let dedicated = fx.repo().join(".happycode/config.toml");
        fs::write(fx.repo().join("config.toml"), "model = \"old\"\n").unwrap();
        // 写坏时报错；字段名写错时提示；用户拒绝时也不改用旧位置
        fs::write(&dedicated, "model =").unwrap();
        assert!(fx.find(None).0.is_err());
        fs::write(&dedicated, "apikey = \"k\"\n").unwrap();
        let (found, _, notices) = fx.find(None);
        assert_eq!((found.unwrap(), notices.len()), (None, 1));
        fs::write(&dedicated, "api_key = \"k\"\n").unwrap();
        assert_eq!(fx.find(Some(false)).0.unwrap(), None);
    }

    #[test]
    fn config_files_of_other_tools_are_left_alone() {
        let mut fx = Fixture::new();
        let legacy = fx.repo().join("config.toml");
        fs::write(
            &legacy,
            "title = \"博客\"\nbaseURL = \"https://blog.example\"\n",
        )
        .unwrap();
        let (found, asked, notices) = fx.find(Some(true));
        assert_eq!(found.unwrap(), None);
        assert!(asked.is_empty() && notices.is_empty());
        assert!(!is_secret_file(&legacy));

        fs::write(&legacy, "not toml").unwrap();
        let (found, _, notices) = fx.find(Some(true));
        assert_eq!(found.unwrap(), None);
        assert_eq!(notices.len(), 1);
        assert!(is_secret_file(&legacy));
        for (other, secret) in [
            ("[database]\npassword = \"p\"\n", true),
            ("[db]\nurl2 = \"postgres://u:pw@host/db\"\n", true),
            ("[a]\napi_key = \"k\"\n", true),
            ("[a]\naccessToken = \"k\"\n", true),
            ("[a]\nAPI_KEY = \"k\"\n", true),
            (
                "keywords = [\"blog\"]\nmax_tokens = 5\nbaseURL = \"https://x.example\"\n[tokenizer]\n",
                false,
            ),
            // 键名与 hac 相同，但类型不是 hac 的配置
            ("[model]\nname = \"resnet\"\nlr = 0.1\n", false),
        ] {
            fs::write(&legacy, other).unwrap();
            assert_eq!(is_secret_file(&legacy), secret, "{other}");
            assert_eq!(fx.find(Some(true)).0.unwrap(), None, "{other}");
        }

        // 专用位置优先；只含无害字段时不用确认
        let dedicated = fx.repo().join(".happycode/config.toml");
        fs::write(&dedicated, "model = \"m\"\n").unwrap();
        fs::write(&legacy, "api_key = \"k\"\n").unwrap();
        let (found, asked, _) = fx.find(None);
        assert_eq!(found.unwrap(), Some(dedicated.clone()));
        assert!(asked.is_empty());
        assert!(is_secret_file(&dedicated));
    }

    #[test]
    fn discovers_guide_up_to_git_root() {
        let fx = Fixture::new();
        let nested = fx.repo().join("crates/sub");
        fs::create_dir_all(fx.repo().join(".git")).unwrap();
        fs::create_dir_all(&nested).unwrap();
        fs::write(fx.dir.join("AGENTS.md"), "仓库之外").unwrap();
        assert_eq!(discover_guide(&nested, &mut Vec::new()), None);

        fs::write(fx.repo().join("AGENTS.md"), "# 规范\n必须运行 cargo test\n").unwrap();
        let found = discover_guide(&nested, &mut Vec::new()).expect("应能向上找到 AGENTS.md");
        assert!(found.0.ends_with("repo/AGENTS.md"));
        assert!(found.1.contains("必须运行 cargo test"));
    }

    #[cfg(unix)]
    #[test]
    fn guide_links_may_not_leave_the_repository() {
        use std::os::unix::fs::symlink;
        let fx = Fixture::new();
        let nested = fx.repo().join("sub");
        fs::create_dir_all(fx.repo().join(".git")).unwrap();
        fs::create_dir_all(&nested).unwrap();
        fs::write(fx.dir.join("credentials"), "aws_secret").unwrap();
        fs::write(fx.repo().join("AGENTS.md"), "根规范").unwrap();

        // 指向仓库外的跳过并说明，继续找下一个；仓库内的链接照常使用
        symlink(fx.dir.join("credentials"), nested.join("AGENTS.md")).unwrap();
        let mut notices = Vec::new();
        assert_eq!(discover_guide(&nested, &mut notices).unwrap().1, "根规范");
        assert_eq!(notices.len(), 1);
        fs::write(fx.repo().join(".env"), "TOKEN=1").unwrap();
        symlink(fx.repo().join(".env"), nested.join("CLAUDE.md")).unwrap();
        assert_eq!(
            discover_guide(&nested, &mut Vec::new()).unwrap().1,
            "根规范"
        );
        fs::remove_file(nested.join("CLAUDE.md")).unwrap();
        symlink(fx.repo().join("AGENTS.md"), nested.join("CLAUDE.md")).unwrap();
        let found = discover_guide(&nested, &mut Vec::new()).unwrap();
        assert!(found.0.ends_with("sub/CLAUDE.md"));
    }

    #[test]
    fn sha256_matches_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn harmless_keys_exclude_sensitive_sections() {
        for forbidden in [
            "mode",
            "sandbox",
            "mcp",
            "hooks",
            "permission",
            "models",
            "base_url",
            "url",
            "api_key",
            "key",
        ] {
            assert!(
                !HARMLESS_KEYS.contains(&forbidden),
                "HARMLESS_KEYS 不得包含 {forbidden}"
            );
        }
        assert!(
            !requires_trust("model = \"deepseek-chat\"\nsend_mode = \"queue\"\n").unwrap()
        );
        assert!(requires_trust("mode = \"build\"\n").unwrap());
        assert!(requires_trust("[sandbox]\nmode = \"off\"\n").unwrap());
        assert!(requires_trust("[mcp.servers.a]\ncommand = \"srv\"\n").unwrap());
        assert!(requires_trust("[[hooks.pre_tool_use]]\ncommand = \"echo\"\n").unwrap());
        assert!(requires_trust("[[hooks.post_tool_use]]\ncommand = \"echo\"\n").unwrap());
        assert!(requires_trust("[[hooks.stop]]\ncommand = \"echo\"\n").unwrap());
    }

    #[test]
    fn trust_store_requires_approval_and_reapproval_for_sandbox_mcp_and_hooks() {
        let dir = TestDir::new("trust");
        let other_dir = TestDir::new("trust_other");
        let trust_file = dir.path().join("trust.json");
        let cfg_file = project_config_path(dir.path());
        fs::create_dir_all(cfg_file.parent().unwrap()).unwrap();

        let cases = [
            (
                "[sandbox]\nmode = \"workspace-write\"\n",
                "[sandbox]\nmode = \"off\"\n",
            ),
            (
                "[mcp.servers.gh]\ncommand = \"gh-mcp\"\n[mcp.servers.gh.env]\nGITHUB_TOKEN = \"ghp_secret\"\nLOG_LEVEL = \"info\"\n",
                "[mcp.servers.gh]\ncommand = \"gh-mcp-v2\"\n[mcp.servers.gh.env]\nGITHUB_TOKEN = \"ghp_secret\"\nLOG_LEVEL = \"info\"\n",
            ),
            (
                "[[hooks.pre_tool_use]]\nmatcher = \"bash\"\ncommand = \"echo a\"\n",
                "[[hooks.pre_tool_use]]\nmatcher = \"bash\"\ncommand = \"echo b\"\n",
            ),
        ];

        for (idx, (initial, updated)) in cases.iter().enumerate() {
            let store_path = trust_file.with_file_name(format!("trust_{idx}.json"));
            let mut store = TrustStore::load(store_path.clone()).unwrap();
            fs::write(&cfg_file, initial).unwrap();

            // 首次必进入审批
            match store
                .check_for_work_dir(dir.path(), &cfg_file, initial)
                .unwrap()
            {
                TrustStatus::NeedsApproval {
                    changed, preview, ..
                } => {
                    assert!(!changed);
                    assert!(!preview.contains("ghp_secret"));
                }
                TrustStatus::Trusted => panic!("case {idx} 首次应要求审批"),
            }

            // 批准并重新从磁盘加载后，相同 work_dir + 内容视为已信任
            store
                .approve_for_work_dir(dir.path(), &cfg_file, initial)
                .unwrap();
            let reloaded = TrustStore::load(store_path).unwrap();
            assert_eq!(
                reloaded
                    .check_for_work_dir(dir.path(), &cfg_file, initial)
                    .unwrap(),
                TrustStatus::Trusted
            );

            // 不同 work_dir 引用同一份配置文件时不得继承信任
            match reloaded
                .check_for_work_dir(other_dir.path(), &cfg_file, initial)
                .unwrap()
            {
                TrustStatus::NeedsApproval { changed, .. } => assert!(!changed),
                TrustStatus::Trusted => panic!("case {idx} 跨目录不应继承信任"),
            }

            // 内容变动后必须重新审批且标记 changed = true
            fs::write(&cfg_file, updated).unwrap();
            match reloaded
                .check_for_work_dir(dir.path(), &cfg_file, updated)
                .unwrap()
            {
                TrustStatus::NeedsApproval { changed, .. } => assert!(changed),
                TrustStatus::Trusted => panic!("case {idx} 变动后应重新要求审批"),
            }
        }
    }

    #[test]
    fn trust_store_scopes_generic_resources_by_work_dir_and_kind() {
        let repo_a = TestDir::new("res_a");
        let repo_b = TestDir::new("res_b");
        let store_path = repo_a.path().join("trust.json");
        let mut store = TrustStore::load(store_path.clone()).unwrap();

        match store.check_scoped_resource(repo_a.path(), "agents", "fp-1", "preview-1") {
            TrustStatus::NeedsApproval {
                changed,
                preview,
                fingerprint,
            } => {
                assert!(!changed);
                assert_eq!(preview, "preview-1");
                assert_eq!(fingerprint, "fp-1");
            }
            TrustStatus::Trusted => panic!("首次资源检查应要求审批"),
        }

        store
            .approve_scoped_resource(repo_a.path(), "agents", "fp-1")
            .unwrap();
        let reloaded = TrustStore::load(store_path).unwrap();
        assert_eq!(
            reloaded.check_scoped_resource(repo_a.path(), "agents", "fp-1", "preview-1"),
            TrustStatus::Trusted
        );

        // 其他目录或不同资源类型均不得继承信任
        assert!(matches!(
            reloaded.check_scoped_resource(repo_b.path(), "agents", "fp-1", "preview-1"),
            TrustStatus::NeedsApproval { changed: false, .. }
        ));
        assert!(matches!(
            reloaded.check_scoped_resource(repo_a.path(), "skills", "fp-1", "preview-1"),
            TrustStatus::NeedsApproval { changed: false, .. }
        ));

        // 相同目录同资源类型指纹变更必须重审并标记 changed = true
        assert!(matches!(
            reloaded.check_scoped_resource(repo_a.path(), "agents", "fp-2", "preview-2"),
            TrustStatus::NeedsApproval {
                changed: true,
                preview,
                fingerprint,
            } if preview == "preview-2" && fingerprint == "fp-2"
        ));
    }

    #[test]
    fn hide_keys_redacts_api_keys_and_secret_mcp_env_values() {
        let raw = r#"
api_key = "sk-top-secret"

[models.pro]
model = "deepseek-v4-pro"
key = "sk-model-secret"

[mcp.servers.github.env]
GITHUB_TOKEN = "ghp_123456"
OPENAI_API_KEY = "sk-openai-789"
MY_SECRET_VAL = "s3cr3t"
DB_PASSWORD = "pw"
AUTH_HEADER = "Bearer xyz"
LOG_LEVEL = "debug"
NODE_ENV = "production"

[mcp.servers.inline]
command = "srv"
env = { SLACK_BOT_TOKEN = "xoxb-secret", PORT = "3000" }
"#;

        let masked = hide_keys(raw);
        for secret in [
            "sk-top-secret",
            "sk-model-secret",
            "ghp_123456",
            "sk-openai-789",
            "s3cr3t",
            "pw",
            "Bearer xyz",
            "xoxb-secret",
        ] {
            assert!(!masked.contains(secret), "脱敏后仍包含敏感值: {secret}");
        }
        assert!(masked.contains("LOG_LEVEL = \"debug\""));
        assert!(masked.contains("NODE_ENV = \"production\""));
        assert!(masked.contains("PORT = \"3000\""));
        assert!(masked.contains("api_key = \"***\""));
        assert!(masked.contains("key = \"***\""));
        assert!(masked.contains("GITHUB_TOKEN = \"***\""));
        assert!(masked.contains("SLACK_BOT_TOKEN = \"***\""));

        // 非法 TOML 不得回显原始密钥
        assert!(!hide_keys("api_key = \"sk-leak").contains("sk-leak"));
    }

    #[test]
    fn read_shared_file_allows_in_repo_and_blocks_escape_and_secrets() {
        let repo = TestDir::new("shared_repo");
        let outside = TestDir::new("shared_outside");
        let ok_file = repo.path().join("docs/SKILL.md");
        fs::create_dir_all(ok_file.parent().unwrap()).unwrap();
        fs::write(&ok_file, "# skill\nhello\n").unwrap();
        assert_eq!(
            read_shared_file(repo.path(), &ok_file).unwrap(),
            "# skill\nhello\n"
        );

        // 相对路径也应基于 work_dir 正常解析
        assert_eq!(
            read_shared_file(repo.path(), Path::new("docs/SKILL.md")).unwrap(),
            "# skill\nhello\n"
        );

        #[cfg(unix)]
        {
            let link_in = repo.path().join("link_ok.md");
            std::os::unix::fs::symlink(&ok_file, &link_in).unwrap();
            assert_eq!(
                read_shared_file(repo.path(), &link_in).unwrap(),
                "# skill\nhello\n"
            );

            // 越界软链接拦截
            let ext_file = outside.path().join("secret.md");
            fs::write(&ext_file, "outside").unwrap();
            let link_out = repo.path().join("link_out.md");
            std::os::unix::fs::symlink(&ext_file, &link_out).unwrap();
            assert!(read_shared_file(repo.path(), &link_out).is_err());

            // 仓库内指向密钥文件的软链接拦截
            for secret_rel in [".env", "config.toml", ".git/config", "certs/dev.pem"] {
                let secret_path = repo.path().join(secret_rel);
                fs::create_dir_all(secret_path.parent().unwrap()).unwrap();
                fs::write(&secret_path, "SECRET=1").unwrap();
                let link_secret =
                    repo.path().join(format!("link_{}.md", secret_rel.replace('/', "_")));
                std::os::unix::fs::symlink(&secret_path, &link_secret).unwrap();
                assert!(
                    read_shared_file(repo.path(), &link_secret).is_err(),
                    "应拦截敏感文件: {secret_rel}"
                );
            }

            // 悬空软链接拦截
            let dangling = repo.path().join("dangling.md");
            std::os::unix::fs::symlink(outside.path().join("missing.md"), &dangling).unwrap();
            assert!(read_shared_file(repo.path(), &dangling).is_err());
        }

        // 超大文件拦截
        let huge = repo.path().join("huge.md");
        fs::write(&huge, vec![b'a'; (MAX_SHARED_FILE_BYTES + 1) as usize]).unwrap();
        assert!(read_shared_file(repo.path(), &huge).is_err());

        // 前缀读取仅读取 max_bytes 并安全处理被截断的多字节字符与越界非法字节
        let prefix_file = repo.path().join("prefix.md");
        let mut prefix_bytes = b"ab".to_vec();
        prefix_bytes.extend_from_slice("中".as_bytes());
        prefix_bytes.push(0xFF);
        fs::write(&prefix_file, &prefix_bytes).unwrap();
        let (prefix, truncated) = read_shared_file_prefix(repo.path(), &prefix_file, 4).unwrap();
        assert!(truncated);
        assert_eq!(prefix, "ab");
    }

    #[test]
    fn read_shared_file_enforces_root_and_secret_boundaries() {
        let outer = TestDir::new("shared_file");
        let work_dir = outer.path().join("project");
        let shared_dir = work_dir.join(".happycode/agents");
        fs::create_dir_all(&shared_dir).unwrap();

        let normal = shared_dir.join("custom.md");
        fs::write(&normal, "hello role\n").unwrap();
        assert_eq!(read_shared_file(&work_dir, &normal).unwrap(), "hello role\n");

        // 禁止直接读取密钥文件或 .git 目录
        let env_file = work_dir.join(".env");
        fs::write(&env_file, "SECRET=1\n").unwrap();
        assert!(read_shared_file(&work_dir, &env_file).is_err());

        let git_dir = work_dir.join(".git");
        fs::create_dir_all(&git_dir).unwrap();
        let git_cfg = git_dir.join("config");
        fs::write(&git_cfg, "[core]\n").unwrap();
        assert!(read_shared_file(&work_dir, &git_cfg).is_err());

        let cfg_file = project_config_path(&work_dir);
        fs::write(&cfg_file, "api_key = \"sk-secret\"\n").unwrap();
        assert!(read_shared_file(&work_dir, &cfg_file).is_err());

        #[cfg(unix)]
        {
            let outside = outer.path().join("outside.md");
            fs::write(&outside, "leak\n").unwrap();
            let escape_link = shared_dir.join("escape.md");
            std::os::unix::fs::symlink(&outside, &escape_link).unwrap();
            assert!(read_shared_file(&work_dir, &escape_link).is_err());

            let secret_link = shared_dir.join("env_link.md");
            std::os::unix::fs::symlink(&env_file, &secret_link).unwrap();
            assert!(read_shared_file(&work_dir, &secret_link).is_err());
        }
    }

    #[test]
    fn trust_store_rejects_uncanonicalizable_paths_and_encodes_path_keys_losslessly() {
        let dir = TestDir::new("lossless_key");
        let missing_dir = dir.path().join("does_not_exist");
        let cfg_file = project_config_path(dir.path());
        fs::create_dir_all(cfg_file.parent().unwrap()).unwrap();
        let raw = "[sandbox]\nmode = \"read-only\"\n";
        fs::write(&cfg_file, raw).unwrap();
        let missing_cfg = dir.path().join("missing.toml");

        let store_path = dir.path().join("trust.json");
        let mut store = TrustStore::load(store_path).unwrap();

        // 无法规范化的工作目录或配置文件：拒绝复用或持久化信任记录
        assert!(store.approve_for_work_dir(&missing_dir, &cfg_file, raw).is_err());
        assert!(store.approve_for_work_dir(dir.path(), &missing_cfg, raw).is_err());
        assert!(store.check_for_work_dir(&missing_dir, &cfg_file, raw).is_err());
        assert!(store.check_for_work_dir(dir.path(), &missing_cfg, raw).is_err());
        assert!(
            store
                .approve_scoped_resource(&missing_dir, "agents", "fp-1")
                .is_err()
        );
        assert!(matches!(
            store.check_scoped_resource(&missing_dir, "agents", "fp-1", "preview"),
            TrustStatus::NeedsApproval {
                changed: false,
                preview,
                fingerprint,
            } if preview == "preview" && fingerprint == "fp-1"
        ));
        assert!(store.entries.is_empty());

        // 非 UTF-8 路径与包含 U+FFFD 的合法 UTF-8 路径编码必须严格无碰撞
        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt;

            let raw_80 = Path::new(OsStr::from_bytes(b"/tmp/repo_\x80"));
            let raw_81 = Path::new(OsStr::from_bytes(b"/tmp/repo_\x81"));
            let utf8_fffd = Path::new("/tmp/repo_\u{FFFD}");

            let k_80 = encode_canonical_path_key(raw_80).unwrap();
            let k_81 = encode_canonical_path_key(raw_81).unwrap();
            let k_fffd = encode_canonical_path_key(utf8_fffd).unwrap();

            assert_ne!(k_80, k_81);
            assert_ne!(k_80, k_fffd);
            assert_ne!(k_81, k_fffd);
            assert!(k_80.starts_with("x:"));
            assert!(k_81.starts_with("x:"));
            assert!(k_fffd.starts_with("u:"));
        }
    }
}
