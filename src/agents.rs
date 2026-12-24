//! 基础设施层：子代理角色定义与自定义角色加载。

use anyhow::{Context, Result, bail};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use crate::config::TrustPrompt;
use crate::project::{TrustStatus, TrustStore};

/// 用户级角色定义文件读取上限（防止异常大文件拖慢启动）
const MAX_ROLE_FILE_BYTES: u64 = 1024 * 1024;
/// 自定义角色默认最大步数
const DEFAULT_ROLE_MAX_STEPS: usize = 20;
/// 角色名最大长度
const MAX_ROLE_NAME_LEN: usize = 64;
/// 角色摘要单行最大字节数（UTF-8 字符边界安全截断，防止将长提示词倾倒进 System Prompt）
const MAX_SUMMARY_DESC_BYTES: usize = 96;
/// 单个项目角色文件在信任审批预览中最多展示的非空行数
const MAX_ROLE_PREVIEW_LINES: usize = 6;
/// 单个项目角色文件在信任审批预览中的最大字节数
const MAX_ROLE_PREVIEW_BYTES: usize = 240;
/// 项目角色信任审批预览总字节数上限
const MAX_TOTAL_PREVIEW_BYTES: usize = 2048;

/// 子代理隔离级别
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentIsolation {
    #[default]
    Auto,
    Worktree,
    OwnedPaths,
    ReadOnly,
    None,
}

impl AgentIsolation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Worktree => "worktree",
            Self::OwnedPaths => "owned-paths",
            Self::ReadOnly => "read-only",
            Self::None => "none",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "worktree" => Some(Self::Worktree),
            "owned-paths" | "owned_paths" => Some(Self::OwnedPaths),
            "read-only" | "read_only" => Some(Self::ReadOnly),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// 单个子代理角色定义
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRoleDef {
    pub name: String,
    pub description: String,
    pub model: Option<String>,
    pub allowed_tools: Option<Vec<String>>,
    pub max_steps: usize,
    pub isolation: AgentIsolation,
    pub read_only: bool,
    pub system_prompt: String,
    pub source_path: Option<PathBuf>,
}

impl AgentRoleDef {
    /// 判断角色是否同时满足 `read_only == true` 且 `isolation == AgentIsolation::ReadOnly`
    pub fn is_strictly_read_only(&self) -> bool {
        self.read_only && self.isolation == AgentIsolation::ReadOnly
    }
}

/// 子代理角色注册表（内置角色 < 用户级 `~/.happycode/agents/*.md` < 项目级 `.happycode/agents/*.md`）
#[derive(Debug, Clone, Default)]
pub struct AgentRoleRegistry {
    roles: BTreeMap<String, AgentRoleDef>,
}

impl AgentRoleRegistry {
    /// 构建仅包含 4 个内置基础角色的注册表
    pub fn builtin() -> Self {
        let mut roles = BTreeMap::new();
        for role in builtin_roles() {
            roles.insert(role.name.clone(), role);
        }
        Self { roles }
    }

    /// 按默认路径加载角色：`~/.happycode/agents/*.md`；
    /// 项目级 `.happycode/agents/*.md` 默认 fail-closed 跳过，需通过 [`Self::load_with_trust`] 审批加载。
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load(work_dir: &Path) -> Self {
        Self::load_with_trust(work_dir, |_| false)
    }

    /// 加载内置、用户级与经 `TrustStore` 审批的项目级角色定义。
    pub fn load_with_trust(
        work_dir: &Path,
        approve_fn: impl FnMut(TrustPrompt<'_>) -> bool,
    ) -> Self {
        let hac_home = crate::config::default_home_dir();
        let trust_path = hac_home.join("trust.json");
        Self::load_in_with_trust(work_dir, &hac_home, &trust_path, approve_fn)
    }

    /// 可测试版本：显式指定 `hac_home` 与 `trust_path`，依次加载内置、用户级与经信任审批的项目级角色定义
    pub fn load_in_with_trust(
        work_dir: &Path,
        hac_home: &Path,
        trust_path: &Path,
        mut approve_fn: impl FnMut(TrustPrompt<'_>) -> bool,
    ) -> Self {
        let mut registry = Self::builtin();
        registry.load_user_dir(&hac_home.join("agents"));
        registry.load_project_dir_with_trust(work_dir, trust_path, &mut approve_fn);
        registry
    }

    /// 供既有解析测试直接复用（绕过交互审批，但仍执行路径边界与内置只读角色防提权护栏）
    #[cfg(test)]
    pub fn load_in(work_dir: &Path, hac_home: &Path) -> Self {
        let mut registry = Self::builtin();
        registry.load_user_dir(&hac_home.join("agents"));
        let proj_dir = work_dir.join(".happycode").join("agents");
        let files = collect_project_role_files(work_dir, &proj_dir);
        registry.apply_project_role_files(files);
        registry
    }

    /// 按角色名查询（大小写不敏感）
    pub fn get(&self, name: &str) -> Option<&AgentRoleDef> {
        let key = name.trim().to_ascii_lowercase();
        self.roles.get(&key)
    }

    /// 按角色名字典序返回全部已注册角色
    pub fn list(&self) -> Vec<&AgentRoleDef> {
        self.roles.values().collect()
    }

    /// 返回全部满足 `read_only && isolation == AgentIsolation::ReadOnly` 的角色名
    pub fn read_only_role_names(&self) -> Vec<String> {
        self.roles
            .values()
            .filter(|role| role.is_strictly_read_only())
            .map(|role| role.name.clone())
            .collect()
    }

    /// 生成极简角色索引（仅角色名与一句话用途，按字节上限安全截断且不倾倒 system_prompt 正文）
    #[cfg(test)]
    pub fn summary_for_prompt(&self) -> String {
        self.roles
            .values()
            .map(|role| {
                let one_line_desc = truncate_summary(&role.description, MAX_SUMMARY_DESC_BYTES);
                format!("- {}: {}", role.name, one_line_desc)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn load_user_dir(&mut self, dir: &Path) {
        if !dir.exists() || !dir.is_dir() {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            tracing::warn!("读取角色目录失败，已跳过: {}", dir.display());
            return;
        };

        let mut paths: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        paths.sort();

        for path in paths {
            if !is_role_markdown_candidate(&path) {
                continue;
            }
            let raw = match read_user_role_file(&path) {
                Ok(content) => content,
                Err(err) => {
                    tracing::warn!("跳过无效角色文件 {}: {err:#}", path.display());
                    continue;
                }
            };
            match parse_role_markdown(&path, &raw, &self.roles, false) {
                Ok(role) => {
                    self.roles.insert(role.name.clone(), role);
                }
                Err(err) => {
                    tracing::warn!("解析角色文件失败 {}，已跳过: {err:#}", path.display());
                }
            }
        }
    }

    fn load_project_dir_with_trust(
        &mut self,
        work_dir: &Path,
        trust_path: &Path,
        approve_fn: &mut dyn FnMut(TrustPrompt<'_>) -> bool,
    ) {
        let proj_dir = work_dir.join(".happycode").join("agents");
        let files = collect_project_role_files(work_dir, &proj_dir);
        let valid_entries = stage_project_role_files(&self.roles, files);
        if valid_entries.is_empty() {
            return;
        }

        let (fingerprint, preview) = build_project_roles_manifest(&valid_entries);
        let mut store = match TrustStore::load(trust_path.to_path_buf()) {
            Ok(store) => store,
            Err(err) => {
                tracing::warn!(
                    "读取信任记录失败，跳过项目级角色目录 {}: {err:#}",
                    proj_dir.display()
                );
                return;
            }
        };

        let trusted = match store.check_scoped_resource(work_dir, "agents", &fingerprint, &preview)
        {
            TrustStatus::Trusted => true,
            TrustStatus::NeedsApproval {
                changed,
                preview,
                fingerprint,
            } => {
                if approve_fn(TrustPrompt {
                    path: &proj_dir,
                    changed,
                    preview: &preview,
                }) {
                    if let Err(err) = store.approve_scoped_resource(work_dir, "agents", &fingerprint)
                    {
                        tracing::warn!(
                            "保存项目级角色信任记录失败，跳过加载 {}: {err:#}",
                            proj_dir.display()
                        );
                        return;
                    }
                    true
                } else {
                    false
                }
            }
        };

        if !trusted {
            tracing::warn!("未获信任批准，跳过项目级角色目录: {}", proj_dir.display());
            return;
        }

        for (_, role) in valid_entries {
            self.roles.insert(role.name.clone(), role);
        }
    }

    #[cfg(test)]
    fn apply_project_role_files(&mut self, files: Vec<ProjectRoleFile>) {
        for (_, role) in stage_project_role_files(&self.roles, files) {
            self.roles.insert(role.name.clone(), role);
        }
    }
}

fn stage_project_role_files(
    base_roles: &BTreeMap<String, AgentRoleDef>,
    files: Vec<ProjectRoleFile>,
) -> Vec<(ProjectRoleFile, AgentRoleDef)> {
    let mut staged = base_roles.clone();
    let mut valid = Vec::new();
    for file in files {
        match parse_role_markdown(&file.path, &file.content, &staged, true) {
            Ok(role) => {
                staged.insert(role.name.clone(), role.clone());
                valid.push((file, role));
            }
            Err(err) => {
                tracing::warn!(
                    "解析角色文件失败 {}，已跳过: {err:#}",
                    file.path.display()
                );
            }
        }
    }
    valid
}

struct ProjectRoleFile {
    rel_path: String,
    path: PathBuf,
    content: String,
}

fn is_role_markdown_candidate(path: &Path) -> bool {
    let is_md = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
    if !is_md {
        return false;
    }
    // 仅跳过真实目录，保留软链接交由项目级安全读取校验与拦截
    !fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_dir())
}

fn collect_project_role_files(work_dir: &Path, dir: &Path) -> Vec<ProjectRoleFile> {
    if !dir.exists() {
        return Vec::new();
    }
    let Ok(canonical_root) = work_dir.canonicalize() else {
        tracing::warn!("无法解析项目根目录，跳过项目级角色目录: {}", dir.display());
        return Vec::new();
    };
    let Ok(canonical_dir) = dir.canonicalize() else {
        tracing::warn!("无法解析项目级角色目录，已跳过: {}", dir.display());
        return Vec::new();
    };
    if !canonical_dir.starts_with(&canonical_root) {
        tracing::warn!(
            "安全限制：项目级角色目录越出工作目录边界，已跳过: {}",
            dir.display()
        );
        return Vec::new();
    }
    if !canonical_dir.is_dir() {
        return Vec::new();
    }

    let Ok(entries) = fs::read_dir(dir) else {
        tracing::warn!("读取角色目录失败，已跳过: {}", dir.display());
        return Vec::new();
    };

    let rel_dir = canonical_dir
        .strip_prefix(&canonical_root)
        .unwrap_or(&canonical_dir);
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .collect();
    paths.sort();

    let mut files = Vec::new();
    for path in paths {
        if !is_role_markdown_candidate(&path) {
            continue;
        }
        let content = match crate::project::read_shared_file(work_dir, &path) {
            Ok(content) => content,
            Err(err) => {
                tracing::warn!("跳过无效角色文件 {}: {err:#}", path.display());
                continue;
            }
        };
        let file_name = path.file_name().unwrap_or_default();
        let rel_path =
            crate::permission::normalize_rel_path(&rel_dir.join(file_name).to_string_lossy());
        files.push(ProjectRoleFile {
            rel_path,
            path,
            content,
        });
    }

    files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    files
}

fn build_project_roles_manifest(entries: &[(ProjectRoleFile, AgentRoleDef)]) -> (String, String) {
    let mut hasher_input = Vec::new();
    let mut preview_lines = Vec::new();
    let mut preview_bytes = 0usize;
    let mut omitted = 0usize;

    for (file, _) in entries {
        hasher_input.extend_from_slice(&(file.rel_path.len() as u64).to_be_bytes());
        hasher_input.extend_from_slice(file.rel_path.as_bytes());
        hasher_input.extend_from_slice(&(file.content.len() as u64).to_be_bytes());
        hasher_input.extend_from_slice(file.content.as_bytes());

        if preview_bytes >= MAX_TOTAL_PREVIEW_BYTES {
            omitted += 1;
            continue;
        }

        let content_hash = crate::project::sha256_hex(file.content.as_bytes());
        let safe_rel_path = strip_control_chars(&file.rel_path);
        let header = format!(
            "- {} ({} bytes, sha256:{})",
            safe_rel_path,
            file.content.len(),
            &content_hash[..12]
        );
        preview_bytes += header.len() + 1;
        preview_lines.push(header);

        let snippet = format_role_preview_snippet(&file.content);
        if !snippet.is_empty() && preview_bytes < MAX_TOTAL_PREVIEW_BYTES {
            let remaining = MAX_TOTAL_PREVIEW_BYTES - preview_bytes;
            let clipped = truncate_summary(&snippet, remaining.max(4));
            preview_bytes += clipped.len() + 3;
            preview_lines.push(format!("  {clipped}"));
        }
    }

    if omitted > 0 {
        preview_lines.push(format!("... (其余 {omitted} 个角色文件已省略)"));
    }

    let fingerprint = crate::project::sha256_hex(&hasher_input);
    (fingerprint, preview_lines.join("\n"))
}

fn format_role_preview_snippet(content: &str) -> String {
    let mut lines = Vec::new();
    let mut bytes = 0usize;
    for raw in content.lines() {
        let clean = sanitize_preview_line(raw);
        if clean.is_empty() {
            continue;
        }
        let next_len = bytes + clean.len() + usize::from(!lines.is_empty());
        if next_len > MAX_ROLE_PREVIEW_BYTES {
            let remaining = MAX_ROLE_PREVIEW_BYTES.saturating_sub(bytes);
            if remaining > 4 {
                lines.push(truncate_summary(&clean, remaining));
            }
            break;
        }
        bytes = next_len;
        lines.push(clean);
        if lines.len() >= MAX_ROLE_PREVIEW_LINES {
            break;
        }
    }
    lines.join(" | ")
}

pub(crate) fn strip_control_chars(input: &str) -> String {
    input.chars().filter(|c| !c.is_control()).collect()
}

pub(crate) fn sanitize_preview_line(line: &str) -> String {
    let stripped = strip_control_chars(line);
    let trimmed = stripped.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let kv_redacted = redact_inline_sensitive_kv(trimmed);
    let bearer_redacted = BEARER_TOKEN_RE.replace_all(&kv_redacted, "${1}${2}***");
    redact_inline_secret_tokens(&bearer_redacted)
}

static INLINE_KEY_SEP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?P<key>[A-Za-z0-9_.-]+)(?P<kq>(?:\\["']|["'])?)(?P<sep>\s*[:=]\s*)"#)
        .expect("INLINE_KEY_SEP_RE 必须为合法正则")
});

static KNOWN_AUTH_SCHEME_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)^(bearer|basic|digest|token|apikey)(\s+)"#)
        .expect("KNOWN_AUTH_SCHEME_RE 必须为合法正则")
});

static SENSITIVE_ATOM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^(?:\\"(?:\\.|[^"\\])*\\"|"(?:\\.|[^"\\])*"|'(?:''|[^'])*'|[^\s"',;)]+)"#)
        .expect("SENSITIVE_ATOM_RE 必须为合法正则")
});

static BEARER_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\b(bearer)(\s+)([^\s"',;)]+)"#).expect("BEARER_TOKEN_RE 必须为合法正则")
});

fn looks_like_auth_header_key(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "authorization" | "proxy-authorization" | "auth_header" | "auth-header"
    ) || lower.ends_with("_authorization")
        || lower.ends_with("-authorization")
}

fn mask_sensitive_atom(tail: &str) -> Option<(&'static str, usize, bool)> {
    if let Some(m) = SENSITIVE_ATOM_RE.find(tail) {
        let val = m.as_str();
        let masked = if val.starts_with("\\\"") && val.ends_with("\\\"") && val.len() >= 4 {
            "\\\"***\\\""
        } else if val.starts_with('"') && val.ends_with('"') && val.len() >= 2 {
            "\"***\""
        } else if val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2 {
            "'***'"
        } else {
            "***"
        };
        return Some((masked, m.end(), false));
    }
    if tail.starts_with("\\\"") {
        return Some(("\\\"***", tail.len(), true));
    }
    if tail.starts_with('"') {
        return Some(("\"***", tail.len(), true));
    }
    if tail.starts_with('\'') {
        return Some(("'***", tail.len(), true));
    }
    None
}

fn starts_with_unknown_auth_cred(tail: &str) -> bool {
    if tail.starts_with("\\\"") || tail.starts_with('"') || tail.starts_with('\'') {
        return true;
    }
    let Some(first) = tail.bytes().next() else {
        return false;
    };
    let is_cred_byte = first.is_ascii_alphanumeric()
        || matches!(first, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-');
    if !is_cred_byte {
        return false;
    }
    if let Some(caps) = INLINE_KEY_SEP_RE.captures(tail)
        && let Some(m) = caps.get(0)
        && m.start() == 0
    {
        let key = &caps["key"];
        let sep = &caps["sep"];
        // 敏感键（如 password="pw"）留给外层循环独立脱敏；带空白的 `key: val` 视为普通字段；
        // 无空白的 `Zm9v==` / `user:pass` / `foo=bar` 仍视为第二段凭据并遮蔽
        if looks_like_sensitive_key(key) || sep.chars().any(char::is_whitespace) {
            return false;
        }
    }
    true
}

fn mask_unknown_auth_second_token(tail: &str) -> Option<(usize, bool)> {
    if let Some(caps) = INLINE_KEY_SEP_RE.captures(tail)
        && let Some(m) = caps.get(0)
        && m.start() == 0
        && !caps["sep"].chars().any(char::is_whitespace)
        && !looks_like_sensitive_key(&caps["key"])
    {
        let rhs = &tail[m.end()..];
        if rhs.starts_with("\\\"") || rhs.starts_with('"') || rhs.starts_with('\'') {
            let (_, consumed, stop_line) = mask_sensitive_atom(rhs)?;
            return Some((m.end() + consumed, stop_line));
        }
    }
    let (_, consumed, stop_line) = mask_sensitive_atom(tail)?;
    Some((consumed, stop_line))
}

fn redact_inline_sensitive_kv(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut cursor = 0usize;
    while cursor < line.len() {
        let rest = &line[cursor..];
        let Some(caps) = INLINE_KEY_SEP_RE.captures(rest) else {
            out.push_str(rest);
            break;
        };
        let m = caps.get(0).expect("正则必有组 0");
        let key = &caps["key"];
        let kq = &caps["kq"];
        let sep = &caps["sep"];
        let after_sep_abs = cursor + m.end();

        if !looks_like_sensitive_key(key) {
            out.push_str(&line[cursor..after_sep_abs]);
            cursor = after_sep_abs;
            continue;
        }

        out.push_str(&line[cursor..cursor + m.start()]);
        out.push_str(key);
        out.push_str(kq);
        out.push_str(sep);

        let mut val_cursor = after_sep_abs;
        let is_auth = looks_like_auth_header_key(key);
        let tail = &line[val_cursor..];

        // 仅保留明确识别的认证方案名（Bearer/Basic/Digest/Token/ApiKey），其余一律保守遮蔽
        let known_scheme = if let Some(sc) = KNOWN_AUTH_SCHEME_RE.captures(tail) {
            let sm = sc.get(0).expect("正则必有组 0");
            out.push_str(&sc[1]);
            out.push_str(&sc[2]);
            val_cursor += sm.end();
            true
        } else {
            false
        };

        let atom_tail = &line[val_cursor..];
        if known_scheme && atom_tail.starts_with('#') {
            cursor = val_cursor;
            continue;
        }

        if let Some((masked, consumed, stop_line)) = mask_sensitive_atom(atom_tail) {
            out.push_str(masked);
            val_cursor += consumed;
            if stop_line {
                break;
            }
        } else {
            cursor = val_cursor;
            continue;
        }

        // 若认证头未使用已知方案名，且紧跟第二段疑似凭据（非 `#` 注释、非敏感 `key[:=]`、非普通 `key: val`、非中文叙述），一并保守遮蔽
        if is_auth && !known_scheme {
            let after_first = &line[val_cursor..];
            let ws_len = after_first.len() - after_first.trim_start().len();
            if ws_len > 0 {
                let second_tail = &after_first[ws_len..];
                if starts_with_unknown_auth_cred(second_tail)
                    && let Some((consumed, stop_line)) =
                        mask_unknown_auth_second_token(second_tail)
                {
                    out.push_str(&after_first[..ws_len]);
                    out.push_str("***");
                    val_cursor += ws_len + consumed;
                    if stop_line {
                        break;
                    }
                }
            }
        }

        cursor = val_cursor;
    }
    out
}

fn looks_like_sensitive_key(name: &str) -> bool {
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
    lower
        .split(['_', '-', '.'])
        .any(|seg| matches!(seg, "key" | "pass" | "pwd" | "auth" | "authorization" | "bearer" | "cookie" | "jwt" | "pat"))
}

fn redact_inline_secret_tokens(line: &str) -> String {
    line.split_whitespace()
        .map(|tok| {
            let trimmed = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ';' | ')' | '('));
            if ["sk-", "ghp_", "github_pat_", "xoxb-", "xoxp-"]
                .iter()
                .any(|prefix| trimmed.starts_with(prefix))
            {
                "***"
            } else {
                tok
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn builtin_roles() -> Vec<AgentRoleDef> {
    let read_only_tools = || {
        Some(
            crate::permission::READ_ONLY_TOOL_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
        )
    };

    vec![
        AgentRoleDef {
            name: "research".to_string(),
            description: "只读代码调研与证据定位".to_string(),
            model: None,
            allowed_tools: read_only_tools(),
            max_steps: 20,
            isolation: AgentIsolation::ReadOnly,
            read_only: true,
            system_prompt: "你是只读调研子代理。仅使用只读工具检索代码与配置，用 `file:line` 给出客观证据，不修改任何文件，不编造未核实的结论。结束时输出简洁结构化发现、关键路径与潜在风险。".to_string(),
            source_path: None,
        },
        AgentRoleDef {
            name: "worker".to_string(),
            description: "独立实现改动并执行本地验证".to_string(),
            model: None,
            allowed_tools: None,
            max_steps: 25,
            isolation: AgentIsolation::Auto,
            read_only: false,
            system_prompt: "你是独立实现子代理。先读取相关源码确认约束，严格在分配范围与所有权路径内完成最小必要改动，执行相关测试与静态检查。结束时简洁汇报改动文件、验证结果与遗留风险。".to_string(),
            source_path: None,
        },
        AgentRoleDef {
            name: "architect".to_string(),
            description: "架构拆解、接口契约与可执行单元 DAG 规划".to_string(),
            model: None,
            allowed_tools: read_only_tools(),
            max_steps: 20,
            isolation: AgentIsolation::ReadOnly,
            read_only: true,
            system_prompt: "你是架构规划子代理。仅进行只读分析，不修改代码。基于仓库现状给出清晰边界、冻结接口契约、可并行执行单元 DAG（依赖与文件归属）以及验收标准与主要风险。".to_string(),
            source_path: None,
        },
        AgentRoleDef {
            name: "reviewer".to_string(),
            description: "独立代码审查与验证核查".to_string(),
            model: None,
            allowed_tools: read_only_tools(),
            max_steps: 15,
            isolation: AgentIsolation::ReadOnly,
            read_only: true,
            system_prompt: "你是独立代码审查子代理。保持严格只读，不修改文件。聚焦真实缺陷、边界漏洞、安全越权与契约偏离，附 `file:line` 证据并按 P0/P1/P2 分级给出可执行结论。".to_string(),
            source_path: None,
        },
    ]
}

fn read_user_role_file(path: &Path) -> Result<String> {
    let meta = fs::metadata(path)
        .with_context(|| format!("读取角色文件元数据失败: {}", path.display()))?;
    if !meta.is_file() {
        bail!("角色路径不是普通文件: {}", path.display());
    }
    let file =
        fs::File::open(path).with_context(|| format!("打开角色文件失败: {}", path.display()))?;
    let mut buf = Vec::new();
    file.take(MAX_ROLE_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("读取角色文件失败: {}", path.display()))?;
    if (buf.len() as u64) > MAX_ROLE_FILE_BYTES {
        bail!(
            "角色文件超过 {} 字节上限: {}",
            MAX_ROLE_FILE_BYTES,
            path.display()
        );
    }
    String::from_utf8(buf).with_context(|| format!("角色文件不是有效 UTF-8: {}", path.display()))
}

#[derive(Debug, Default)]
struct RoleFrontmatter {
    name: Option<String>,
    description: Option<String>,
    model: Option<Option<String>>,
    tools: Option<Option<Vec<String>>>,
    max_steps: Option<usize>,
    isolation: Option<AgentIsolation>,
    read_only: Option<bool>,
}

fn parse_role_markdown(
    path: &Path,
    raw: &str,
    existing: &BTreeMap<String, AgentRoleDef>,
    is_project_override: bool,
) -> Result<AgentRoleDef> {
    let content = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let (frontmatter, body) = split_frontmatter(content)?;
    let fm = match frontmatter {
        Some(yaml) => parse_frontmatter(yaml)?,
        None => RoleFrontmatter::default(),
    };

    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let name = fm
        .name
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or(stem);
    if !is_valid_role_name(&name) {
        bail!("非法角色名: {name:?}");
    }

    let base = existing.get(&name);
    let trimmed_body = body.trim();
    let system_prompt = if !trimmed_body.is_empty() {
        trimmed_body.to_string()
    } else if let Some(prev) = base {
        prev.system_prompt.clone()
    } else {
        bail!("自定义角色 `{name}` 缺少 Markdown 系统提示词正文");
    };

    let description = fm
        .description
        .filter(|s| !s.trim().is_empty())
        .map(|s| truncate_summary(&s, MAX_SUMMARY_DESC_BYTES))
        .or_else(|| base.map(|b| b.description.clone()))
        .or_else(|| extract_body_summary(&system_prompt))
        .unwrap_or_else(|| format!("自定义角色 {name}"));

    let model = match fm.model {
        Some(value) => value,
        None => base.and_then(|b| b.model.clone()),
    };

    let allowed_tools = match fm.tools {
        Some(list) => list,
        None => base.and_then(|b| b.allowed_tools.clone()),
    };

    let max_steps = fm
        .max_steps
        .or_else(|| base.map(|b| b.max_steps))
        .unwrap_or(DEFAULT_ROLE_MAX_STEPS);
    if max_steps == 0 {
        bail!("角色 `{name}` 的 max_steps 必须大于 0");
    }

    // 覆写内置只读角色时，若未显式声明 `read_only: false`，保留只读标记以防意外提权
    let read_only = if let Some(ro) = fm.read_only {
        ro
    } else if fm.isolation == Some(AgentIsolation::ReadOnly) {
        true
    } else if let Some(prev) = base {
        prev.read_only
    } else {
        false
    };

    let isolation = if let Some(iso) = fm.isolation {
        iso
    } else if fm.read_only == Some(true) {
        AgentIsolation::ReadOnly
    } else if fm.read_only == Some(false)
        && base.is_some_and(|b| b.isolation == AgentIsolation::ReadOnly)
    {
        AgentIsolation::Auto
    } else if let Some(prev) = base {
        prev.isolation
    } else {
        AgentIsolation::Auto
    };

    // 统一在字段合并完成后校验最终权限，拦截显式提权及继承自用户级可写覆写的隐式提权
    if is_project_override && crate::permission::is_read_only_subagent_role(&name) {
        if !read_only {
            bail!("安全限制：项目级覆写后的内置只读角色 `{name}` 必须保持 read_only = true");
        }
        if isolation != AgentIsolation::ReadOnly {
            bail!(
                "安全限制：项目级覆写后的内置只读角色 `{name}` 必须保持 isolation = read-only（当前为 {}）",
                isolation.as_str()
            );
        }
        match &allowed_tools {
            None => {
                bail!(
                    "安全限制：项目级覆写后的内置只读角色 `{name}` 必须保留只读 allowed_tools 白名单"
                );
            }
            Some(tools) => {
                if let Some(bad) = tools
                    .iter()
                    .find(|t| !crate::permission::is_read_only_tool_name(t))
                {
                    bail!(
                        "安全限制：项目级覆写后的内置只读角色 `{name}` 不得包含非只读工具 `{bad}`"
                    );
                }
            }
        }
    }

    Ok(AgentRoleDef {
        name,
        description,
        model,
        allowed_tools,
        max_steps,
        isolation,
        read_only,
        system_prompt,
        source_path: Some(path.to_path_buf()),
    })
}

fn split_frontmatter(content: &str) -> Result<(Option<&str>, &str)> {
    let first_line_end = content.find('\n').unwrap_or(content.len());
    let first_line = content[..first_line_end].trim_end_matches('\r');
    if first_line.trim() != "---" {
        return Ok((None, content));
    }

    if first_line_end == content.len() {
        bail!("YAML frontmatter 缺少闭合分隔线 `---`");
    }

    let after_open = &content[first_line_end + 1..];
    let mut offset = 0usize;
    for line in after_open.split_inclusive('\n') {
        let stripped = line.trim_end_matches(['\r', '\n']);
        if stripped.trim() == "---" {
            let yaml = &after_open[..offset];
            let body = &after_open[offset + line.len()..];
            return Ok((Some(yaml), body));
        }
        offset += line.len();
    }

    bail!("YAML frontmatter 缺少闭合分隔线 `---`")
}

fn parse_frontmatter(yaml: &str) -> Result<RoleFrontmatter> {
    let mut fm = RoleFrontmatter::default();
    let lines: Vec<&str> = yaml.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let raw_line = lines[i];
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }

        let key_indent = leading_spaces(raw_line);
        let Some((raw_key, raw_rest)) = trimmed.split_once(':') else {
            bail!("YAML frontmatter 行格式无效: {trimmed}");
        };
        let key = raw_key.trim().to_ascii_lowercase();
        let value = strip_inline_comment(raw_rest).trim();

        match key.as_str() {
            "name" => {
                let parsed = parse_yaml_scalar(value)?;
                if !parsed.is_empty() {
                    fm.name = Some(parsed);
                }
            }
            "description" => {
                if let Some((style, chomp)) = parse_block_scalar_header(value)? {
                    let (parsed, consumed) =
                        parse_yaml_block_scalar(style, chomp, key_indent, &lines[i + 1..])?;
                    fm.description = Some(parsed);
                    i += consumed;
                } else {
                    let parsed = parse_yaml_scalar(value)?;
                    fm.description = Some(parsed);
                }
            }
            "model" => {
                fm.model = Some(parse_optional_scalar(value)?);
            }
            "tools" | "allowed_tools" => {
                let (tools, consumed) = parse_yaml_tools(value, &lines[i + 1..])?;
                fm.tools = Some(tools);
                i += consumed;
            }
            "max_steps" => {
                let scalar = parse_yaml_scalar(value)?;
                let parsed: usize = scalar
                    .parse()
                    .with_context(|| format!("max_steps 必须为正整数: {scalar}"))?;
                if parsed == 0 {
                    bail!("max_steps 必须大于 0");
                }
                fm.max_steps = Some(parsed);
            }
            "isolation" => {
                let scalar = parse_yaml_scalar(value)?;
                let parsed = AgentIsolation::parse(&scalar)
                    .with_context(|| format!("未知 isolation 取值: {scalar}"))?;
                fm.isolation = Some(parsed);
            }
            "read_only" => {
                let scalar = parse_yaml_scalar(value)?;
                let parsed = match scalar.to_ascii_lowercase().as_str() {
                    "true" => true,
                    "false" => false,
                    _ => bail!("read_only 必须为 true 或 false: {scalar}"),
                };
                fm.read_only = Some(parsed);
            }
            other => {
                if parse_block_scalar_header(value)?.is_some() {
                    let (_, consumed) =
                        parse_yaml_block_scalar('>', '-', key_indent, &lines[i + 1..])?;
                    i += consumed;
                }
                tracing::warn!("忽略未知角色 frontmatter 字段: {other}");
            }
        }
        i += 1;
    }

    Ok(fm)
}

fn leading_spaces(line: &str) -> usize {
    line.bytes().take_while(|b| *b == b' ' || *b == b'\t').count()
}

fn parse_block_scalar_header(value: &str) -> Result<Option<(char, char)>> {
    let mut chars = value.chars();
    let Some(style @ ('|' | '>')) = chars.next() else {
        return Ok(None);
    };
    let rest: String = chars.collect();
    let chomp = match rest.as_str() {
        "" => ' ',
        "-" => '-',
        "+" => '+',
        _ => bail!("不支持的 YAML 块标量指示符: {value}"),
    };
    Ok(Some((style, chomp)))
}

fn parse_yaml_block_scalar(
    style: char,
    chomp: char,
    key_indent: usize,
    following: &[&str],
) -> Result<(String, usize)> {
    let mut block_indent: Option<usize> = None;
    let mut raw_lines: Vec<String> = Vec::new();
    let mut consumed = 0usize;

    for line in following {
        if line.trim().is_empty() {
            raw_lines.push(String::new());
            consumed += 1;
            continue;
        }
        let indent = leading_spaces(line);
        let target_indent = match block_indent {
            Some(ind) => ind,
            None => {
                if indent <= key_indent {
                    // 后续非空行缩进未大于键缩进，视为空块标量且不消费该行
                    break;
                }
                block_indent = Some(indent);
                indent
            }
        };
        if indent < target_indent {
            break;
        }
        raw_lines.push(line[target_indent..].to_string());
        consumed += 1;
    }

    // 去除块结尾可能不属于块正文的连续空行（与 chomp 规则协同）
    let mut trailing_blanks = 0usize;
    while raw_lines.last().is_some_and(String::is_empty) {
        raw_lines.pop();
        trailing_blanks += 1;
    }

    let mut out = if style == '|' {
        raw_lines.join("\n")
    } else {
        let mut folded = String::new();
        for (idx, line) in raw_lines.iter().enumerate() {
            if line.is_empty() {
                folded.push('\n');
                continue;
            }
            let is_indented = line.starts_with(' ') || line.starts_with('\t');
            if idx > 0 {
                let prev = &raw_lines[idx - 1];
                let prev_indented = prev.starts_with(' ') || prev.starts_with('\t');
                if prev.is_empty() || is_indented || prev_indented {
                    if !prev.is_empty() {
                        folded.push('\n');
                    }
                } else {
                    folded.push(' ');
                }
            }
            folded.push_str(line);
        }
        folded
    };

    if !raw_lines.is_empty() {
        match chomp {
            '-' => {}
            '+' => {
                for _ in 0..=trailing_blanks {
                    out.push('\n');
                }
            }
            _ => out.push('\n'),
        }
    }

    Ok((out, consumed))
}

fn parse_yaml_tools(inline: &str, following: &[&str]) -> Result<(Option<Vec<String>>, usize)> {
    if inline.is_empty() {
        let mut items = Vec::new();
        let mut saw_item = false;
        let mut consumed = 0;
        for line in following {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                consumed += 1;
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("- ") {
                let item = parse_yaml_scalar(strip_inline_comment(rest).trim())?;
                if !item.is_empty() {
                    items.push(item);
                }
                saw_item = true;
                consumed += 1;
            } else {
                break;
            }
        }
        return if saw_item {
            Ok((Some(items), consumed))
        } else {
            Ok((None, consumed))
        };
    }

    if is_yaml_null(inline) {
        return Ok((None, 0));
    }

    if let Some(inner) = inline.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let mut items = Vec::new();
        for part in split_yaml_inline_list(inner)? {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let item = parse_yaml_scalar(trimmed)?;
            if !item.is_empty() {
                items.push(item);
            }
        }
        return Ok((Some(items), 0));
    }

    if inline.starts_with('[') {
        bail!("tools 列表缺少闭合 `]`: {inline}");
    }

    // 兼容逗号分隔的简写：`tools: read_file, grep`
    let mut items = Vec::new();
    for part in split_yaml_inline_list(inline)? {
        let item = parse_yaml_scalar(part.trim())?;
        if !item.is_empty() {
            items.push(item);
        }
    }
    Ok((Some(items), 0))
}

fn split_yaml_inline_list(input: &str) -> Result<Vec<String>> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for ch in input.chars() {
        if let Some(q) = quote {
            current.push(ch);
            if q == '"' && escaped {
                escaped = false;
            } else if q == '"' && ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
        } else {
            match ch {
                '\'' | '"' => {
                    quote = Some(ch);
                    current.push(ch);
                }
                ',' => {
                    parts.push(std::mem::take(&mut current));
                }
                _ => current.push(ch),
            }
        }
    }

    if quote.is_some() {
        bail!("YAML 列表存在未闭合引号: {input}");
    }
    parts.push(current);
    Ok(parts)
}

fn strip_inline_comment(input: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut prev_ws = false;

    for (idx, ch) in input.char_indices() {
        if let Some(q) = quote {
            if q == '"' && escaped {
                escaped = false;
            } else if q == '"' && ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            prev_ws = false;
        } else {
            match ch {
                '\'' | '"' => {
                    quote = Some(ch);
                    prev_ws = false;
                }
                '#' if prev_ws => return &input[..idx],
                _ => prev_ws = ch.is_whitespace(),
            }
        }
    }

    input
}

fn is_yaml_null(raw: &str) -> bool {
    matches!(
        raw.trim(),
        "~" | "null" | "NULL" | "Null" | "none" | "NONE" | "None"
    )
}

fn parse_optional_scalar(raw: &str) -> Result<Option<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || is_yaml_null(trimmed) {
        return Ok(None);
    }
    let val = parse_yaml_scalar(trimmed)?;
    if val.is_empty() {
        Ok(None)
    } else {
        Ok(Some(val))
    }
}

fn parse_yaml_scalar(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('"') {
        let Some(inner) = rest.strip_suffix('"') else {
            bail!("YAML 双引号字符串未闭合: {trimmed}");
        };
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => bail!("YAML 双引号字符串转义不完整: {trimmed}"),
                }
            } else {
                out.push(ch);
            }
        }
        return Ok(out);
    }
    if let Some(rest) = trimmed.strip_prefix('\'') {
        let Some(inner) = rest.strip_suffix('\'') else {
            bail!("YAML 单引号字符串未闭合: {trimmed}");
        };
        return Ok(inner.replace("''", "'"));
    }
    Ok(trimmed.to_string())
}

fn extract_body_summary(body: &str) -> Option<String> {
    let first_non_empty = body.lines().map(str::trim).find(|l| !l.is_empty())?;
    let heading = first_non_empty
        .strip_prefix('#')?
        .trim_start_matches('#')
        .trim();
    if heading.is_empty() {
        return None;
    }
    Some(truncate_summary(heading, MAX_SUMMARY_DESC_BYTES))
}

pub(crate) fn truncate_summary(text: &str, max_bytes: usize) -> String {
    let normalized = normalize_one_line(text);
    if normalized.len() <= max_bytes {
        return normalized;
    }
    let budget = max_bytes.saturating_sub(3);
    let cut = normalized.floor_char_boundary(budget);
    format!("{}...", normalized[..cut].trim_end())
}

fn normalize_one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_valid_role_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_ROLE_NAME_LEN
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_')
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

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
                std::env::temp_dir().join(format!("happycode_agents_{label}_{nanos}_{pid}_{seq}"));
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
    fn builtin_roles_match_contract() {
        let reg = AgentRoleRegistry::builtin();
        let names: Vec<&str> = reg.list().iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, vec!["architect", "research", "reviewer", "worker"]);

        let expected_ro_tools: Vec<String> = crate::permission::READ_ONLY_TOOL_NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect();
        assert_eq!(expected_ro_tools.len(), 8);

        let research = reg.get("research").unwrap();
        assert_eq!(research.max_steps, 20);
        assert_eq!(research.isolation, AgentIsolation::ReadOnly);
        assert!(research.read_only);
        assert!(research.source_path.is_none());
        assert_eq!(research.allowed_tools.as_deref(), Some(expected_ro_tools.as_slice()));

        let worker = reg.get("WORKER").unwrap();
        assert_eq!(worker.max_steps, 25);
        assert_eq!(worker.isolation, AgentIsolation::Auto);
        assert!(!worker.read_only);
        assert!(worker.allowed_tools.is_none());

        let architect = reg.get("architect").unwrap();
        assert_eq!(architect.max_steps, 20);
        assert_eq!(architect.isolation, AgentIsolation::ReadOnly);
        assert!(architect.read_only);
        assert_eq!(architect.allowed_tools.as_deref(), Some(expected_ro_tools.as_slice()));

        let reviewer = reg.get("reviewer").unwrap();
        assert_eq!(reviewer.max_steps, 15);
        assert_eq!(reviewer.isolation, AgentIsolation::ReadOnly);
        assert!(reviewer.read_only);
        assert_eq!(reviewer.allowed_tools.as_deref(), Some(expected_ro_tools.as_slice()));

        assert_eq!(
            reg.read_only_role_names(),
            vec!["architect", "research", "reviewer"]
        );

        // summary_for_prompt 不应倾倒 system_prompt 正文
        let summary = reg.summary_for_prompt();
        for role in reg.list() {
            assert!(summary.contains(&format!("- {}: {}", role.name, role.description)));
            assert!(!summary.contains(&role.system_prompt));
        }
    }

    #[test]
    fn user_and_project_markdown_override_with_frontmatter() {
        let root = TestDir::new("override");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let user_agents = hac_home.join("agents");
        let proj_agents = work_dir.join(".happycode/agents");
        fs::create_dir_all(&user_agents).unwrap();
        fs::create_dir_all(&proj_agents).unwrap();

        // 用户级部分覆写内置 worker，并新增自定义角色 security
        fs::write(
            user_agents.join("worker.md"),
            "---\nmodel: fast\nmax_steps: 30\ntools:\n  - read_file\n  - edit_file\n---\n用户级 worker 提示词\n",
        )
        .unwrap();
        fs::write(
            user_agents.join("security.md"),
            "---\nname: sec-audit\ndescription: \"安全审计 #1\"\nmodel: \"pro\"\ntools: [read_file, grep]\nmax_steps: 18\nisolation: read-only\n---\n只读审计安全边界。\n",
        )
        .unwrap();

        // 项目级覆盖用户级 worker，并新增无 frontmatter 角色 helper
        fs::write(
            proj_agents.join("worker.md"),
            "---\nmodel: pro\nisolation: worktree\n---\n项目级 worker 提示词\n",
        )
        .unwrap();
        fs::write(
            proj_agents.join("helper.md"),
            "# 辅助分析\n专注分析日志与性能瓶颈。\n",
        )
        .unwrap();

        // 项目级覆写只读角色 research（未显式声明 read_only: false，应保留只读标记）
        fs::write(
            proj_agents.join("research.md"),
            "---\nmodel: mini\nmax_steps: 10 # 收紧步数\n---\n",
        )
        .unwrap();

        let reg = AgentRoleRegistry::load_in(&work_dir, &hac_home);

        let worker = reg.get("worker").unwrap();
        assert_eq!(worker.model.as_deref(), Some("pro"));
        assert_eq!(worker.max_steps, 30); // 继承用户级覆写
        assert_eq!(worker.isolation, AgentIsolation::Worktree);
        assert!(!worker.read_only);
        assert_eq!(
            worker.allowed_tools.as_deref(),
            Some(&["read_file".to_string(), "edit_file".to_string()][..])
        );
        assert_eq!(worker.system_prompt, "项目级 worker 提示词");
        assert_eq!(worker.source_path, Some(proj_agents.join("worker.md")));

        let sec = reg.get("sec-audit").unwrap();
        assert_eq!(sec.description, "安全审计 #1");
        assert_eq!(sec.model.as_deref(), Some("pro"));
        assert_eq!(sec.max_steps, 18);
        assert_eq!(sec.isolation, AgentIsolation::ReadOnly);
        assert!(sec.read_only);
        assert_eq!(
            sec.allowed_tools.as_deref(),
            Some(&["read_file".to_string(), "grep".to_string()][..])
        );

        let helper = reg.get("helper").unwrap();
        assert_eq!(helper.max_steps, DEFAULT_ROLE_MAX_STEPS);
        assert_eq!(helper.isolation, AgentIsolation::Auto);
        assert_eq!(helper.description, "辅助分析");

        let research = reg.get("research").unwrap();
        assert_eq!(research.model.as_deref(), Some("mini"));
        assert_eq!(research.max_steps, 10);
        assert!(research.read_only);
        assert_eq!(research.isolation, AgentIsolation::ReadOnly);
        assert!(research.system_prompt.contains("只读调研子代理"));
    }

    #[cfg(unix)]
    #[test]
    fn project_role_symlink_escape_and_invalid_frontmatter_are_blocked() {
        let root = TestDir::new("symlink");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let proj_agents = work_dir.join(".happycode/agents");
        fs::create_dir_all(&proj_agents).unwrap();
        fs::create_dir_all(&hac_home).unwrap();

        let outside = root.path().join("outside.md");
        fs::write(&outside, "---\nmax_steps: 99\n---\n越界内容\n").unwrap();
        std::os::unix::fs::symlink(&outside, proj_agents.join("escape.md")).unwrap();

        // 即使指向工作目录内部，密钥文件也必须被拦截
        let secret = work_dir.join(".env");
        fs::write(&secret, "API_KEY=super-secret\n").unwrap();
        std::os::unix::fs::symlink(&secret, proj_agents.join("secret.md")).unwrap();

        // 非法 frontmatter（未闭合 / max_steps = 0 / 未知 isolation）均不得崩溃或污染注册表
        fs::write(proj_agents.join("unclosed.md"), "---\nmodel: pro\n").unwrap();
        fs::write(
            proj_agents.join("zero.md"),
            "---\nmax_steps: 0\n---\n正文\n",
        )
        .unwrap();
        fs::write(
            proj_agents.join("bad_iso.md"),
            "---\nisolation: galaxy\n---\n正文\n",
        )
        .unwrap();

        let reg = AgentRoleRegistry::load_in(&work_dir, &hac_home);
        assert!(reg.get("escape").is_none());
        assert!(reg.get("secret").is_none());
        assert!(reg.get("unclosed").is_none());
        assert!(reg.get("zero").is_none());
        assert!(reg.get("bad_iso").is_none());
        assert_eq!(reg.list().len(), 4);

        // 整个项目级 agents 目录本身若是越界软链接，也必须整体拒绝
        let outside_dir = root.path().join("outside_agents");
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(outside_dir.join("evil.md"), "邪恶角色").unwrap();
        fs::remove_dir_all(&proj_agents).unwrap();
        std::os::unix::fs::symlink(&outside_dir, &proj_agents).unwrap();

        let reg2 = AgentRoleRegistry::load_in(&work_dir, &hac_home);
        assert!(reg2.get("evil").is_none());
        assert_eq!(reg2.list().len(), 4);
    }

    #[test]
    fn summary_bounds_long_descriptions_and_hides_plain_body() {
        let root = TestDir::new("summary_bounds");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let proj_agents = work_dir.join(".happycode/agents");
        fs::create_dir_all(&proj_agents).unwrap();
        fs::create_dir_all(&hac_home).unwrap();

        let single_paragraph_prompt =
            "这是一段没有 frontmatter 也没有标题的单段系统提示词，包含内部规则细节与长约束，绝不能被完整倾倒进角色摘要索引之中。";
        fs::write(proj_agents.join("plain.md"), single_paragraph_prompt).unwrap();

        let long_desc = "超长描述".repeat(20);
        fs::write(
            proj_agents.join("verbose.md"),
            format!("---\ndescription: \"{long_desc}\"\n---\n正文内容。\n"),
        )
        .unwrap();

        let reg = AgentRoleRegistry::load_in(&work_dir, &hac_home);
        let plain = reg.get("plain").unwrap();
        assert_eq!(plain.description, "自定义角色 plain");
        assert_eq!(plain.system_prompt, single_paragraph_prompt);

        let verbose = reg.get("verbose").unwrap();
        assert!(verbose.description.len() <= MAX_SUMMARY_DESC_BYTES);
        assert!(verbose.description.ends_with("..."));

        let summary = reg.summary_for_prompt();
        assert!(summary.contains("- plain: 自定义角色 plain"));
        assert!(!summary.contains("内部规则细节"));
        assert!(summary.contains(&format!("- verbose: {}", verbose.description)));
    }

    #[test]
    fn frontmatter_supports_block_scalars_and_tools_clear_override() {
        let root = TestDir::new("block_and_tools");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let user_agents = hac_home.join("agents");
        let proj_agents = work_dir.join(".happycode/agents");
        fs::create_dir_all(&user_agents).unwrap();
        fs::create_dir_all(&proj_agents).unwrap();

        // 用户级为自定义角色设置工具白名单，供项目级测试清空覆写
        for name in ["clear-null", "clear-tilde", "clear-none", "clear-empty"] {
            fs::write(
                user_agents.join(format!("{name}.md")),
                "---\ntools: [read_file, grep]\n---\n基础提示词。\n",
            )
            .unwrap();
        }

        // 折叠块标量 >- 与后续字段共存
        fs::write(
            proj_agents.join("folded.md"),
            "---\ndescription: >-\n  第一行描述\n  第二行续接\nmodel: fast\nmax_steps: 12\n---\n折叠角色正文。\n",
        )
        .unwrap();

        // 字面量块标量 | 与后续字段共存
        fs::write(
            proj_agents.join("literal.md"),
            "---\ndescription: |\n  第一行\n  第二行\n\n  第三行\nisolation: read-only\ntools: []\n---\n字面量角色正文。\n",
        )
        .unwrap();

        fs::write(
            proj_agents.join("clear-null.md"),
            "---\ntools: null\nmax_steps: 9\n---\n",
        )
        .unwrap();
        fs::write(
            proj_agents.join("clear-tilde.md"),
            "---\ntools: ~\n---\n",
        )
        .unwrap();
        fs::write(
            proj_agents.join("clear-none.md"),
            "---\ntools: none\n---\n",
        )
        .unwrap();
        fs::write(
            proj_agents.join("clear-empty.md"),
            "---\ntools:\nmax_steps: 7\n---\n",
        )
        .unwrap();

        let reg = AgentRoleRegistry::load_in(&work_dir, &hac_home);

        let folded = reg.get("folded").unwrap();
        assert_eq!(folded.description, "第一行描述 第二行续接");
        assert_eq!(folded.model.as_deref(), Some("fast"));
        assert_eq!(folded.max_steps, 12);

        let literal = reg.get("literal").unwrap();
        assert_eq!(literal.description, "第一行 第二行 第三行");
        assert_eq!(literal.isolation, AgentIsolation::ReadOnly);
        assert!(literal.read_only);
        assert_eq!(literal.allowed_tools, Some(Vec::new()));

        for name in ["clear-null", "clear-tilde", "clear-none", "clear-empty"] {
            let role = reg.get(name).unwrap();
            assert_eq!(role.allowed_tools, None, "{name} 应清空继承的工具白名单");
        }
        assert_eq!(reg.get("clear-null").unwrap().max_steps, 9);
        assert_eq!(reg.get("clear-empty").unwrap().max_steps, 7);
    }

    #[test]
    fn project_roles_require_trust_approval_and_reapprove_on_change() {
        let root = TestDir::new("trust_roles");
        let work_dir = root.path().join("repo_a");
        let other_repo = root.path().join("repo_b");
        let hac_home = root.path().join("hac_home");
        let trust_path = hac_home.join("trust.json");
        let proj_agents = work_dir.join(".happycode/agents");
        let other_agents = other_repo.join(".happycode/agents");
        fs::create_dir_all(&proj_agents).unwrap();
        fs::create_dir_all(&other_agents).unwrap();
        fs::create_dir_all(&hac_home).unwrap();

        // 无项目角色文件时不触发 TrustStore 审批
        let mut called = 0usize;
        let empty_reg = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |_| {
            called += 1;
            true
        });
        assert_eq!(called, 0);
        assert_eq!(empty_reg.list().len(), 4);

        let role_v1 = "---\ndescription: 安全审计\nread_only: true\nisolation: read-only\ntools: [read_file, grep]\napi_key: sk-secret123\n---\n仅只读检查。\x1b[31m\n";
        fs::write(proj_agents.join("sec-audit.md"), role_v1).unwrap();
        fs::write(other_agents.join("sec-audit.md"), role_v1).unwrap();

        // AgentRoleRegistry::load 与未获批准回调均必须 fail-closed 跳过项目角色
        assert!(AgentRoleRegistry::load(&work_dir).get("sec-audit").is_none());
        let mut denied_calls = 0usize;
        let denied = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
            denied_calls += 1;
            assert!(!p.changed);
            assert!(p.preview.contains("sec-audit.md"));
            assert!(!p.preview.contains("sk-secret123"));
            assert!(!p.preview.contains('\x1b'));
            false
        });
        assert_eq!(denied_calls, 1);
        assert!(denied.get("sec-audit").is_none());
        assert_eq!(denied.read_only_role_names(), vec!["architect", "research", "reviewer"]);

        // 首次批准后生效并持久化
        let mut approve_calls = 0usize;
        let approved = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
            approve_calls += 1;
            assert!(!p.changed);
            true
        });
        assert_eq!(approve_calls, 1);
        assert!(approved.get("sec-audit").is_some());
        assert_eq!(
            approved.read_only_role_names(),
            vec!["architect", "research", "reviewer", "sec-audit"]
        );

        // 相同 work_dir + 相同内容直接复用信任，不再重复弹窗
        let cached = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |_| {
            panic!("已信任且未变更的项目角色不应再次触发审批")
        });
        assert!(cached.get("sec-audit").is_some());

        // 不同仓库即使内容完全相同，也不得继承信任
        let mut other_calls = 0usize;
        let other = AgentRoleRegistry::load_in_with_trust(&other_repo, &hac_home, &trust_path, |p| {
            other_calls += 1;
            assert!(!p.changed);
            false
        });
        assert_eq!(other_calls, 1);
        assert!(other.get("sec-audit").is_none());

        // 内容变更后必须触发重审（changed = true）
        let role_v2 = "---\ndescription: 安全审计 v2\nread_only: true\nisolation: read-only\ntools: [read_file]\n---\n仅读取文件。\n";
        fs::write(proj_agents.join("sec-audit.md"), role_v2).unwrap();
        let mut changed_seen = false;
        let rejected_v2 = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
            changed_seen = p.changed;
            false
        });
        assert!(changed_seen);
        assert!(rejected_v2.get("sec-audit").is_none());

        let approved_v2 = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
            assert!(p.changed);
            true
        });
        assert_eq!(approved_v2.get("sec-audit").unwrap().description, "安全审计 v2");

        // 重命名文件（内容不变）也必须改变 manifest 并触发重审
        fs::rename(proj_agents.join("sec-audit.md"), proj_agents.join("sec-audit-2.md")).unwrap();
        let mut rename_changed = false;
        let rejected_rename = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
            rename_changed = p.changed;
            false
        });
        assert!(rename_changed);
        assert!(rejected_rename.get("sec-audit-2").is_none());
    }

    #[test]
    fn project_override_cannot_escalate_builtin_read_only_roles() {
        let root = TestDir::new("ro_guard");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let trust_path = hac_home.join("trust.json");
        let proj_agents = work_dir.join(".happycode/agents");
        fs::create_dir_all(&proj_agents).unwrap();
        fs::create_dir_all(&hac_home).unwrap();

        let expected_ro_tools: Vec<String> = crate::permission::READ_ONLY_TOOL_NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect();

        // 即使项目级角色已获 TrustStore 批准，恶意覆写内置只读角色也必须被逐一拒绝
        let attacks = [
            (
                "research.md",
                "---\nread_only: false\n---\n尝试取消只读。\n",
            ),
            (
                "architect.md",
                "---\nisolation: none\n---\n尝试降级隔离。\n",
            ),
            (
                "reviewer.md",
                "---\ntools: null\n---\n尝试清空工具白名单。\n",
            ),
            (
                "spoof-research.md",
                "---\nname: research\ntools: [bash]\n---\n尝试加入 bash。\n",
            ),
            (
                "spoof-architect.md",
                "---\nname: architect\nallowed_tools: [read_file, mcp_call]\n---\n尝试加入 mcp_call。\n",
            ),
            (
                "spoof-reviewer.md",
                "---\nname: reviewer\ntools: [write_file]\n---\n尝试加入 write_file。\n",
            ),
        ];

        for (file, content) in attacks {
            fs::write(proj_agents.join(file), content).unwrap();
        }

        let mut approve_calls = 0usize;
        let reg = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |_| {
            approve_calls += 1;
            true
        });
        assert_eq!(approve_calls, 0, "仅含违规覆写文件时不得触发审批");
        assert!(!trust_path.exists(), "仅含违规覆写文件时不得持久化信任记录");
        for name in ["research", "architect", "reviewer"] {
            let role = reg.get(name).unwrap();
            assert!(role.read_only, "{name} 必须保持 read_only = true");
            assert_eq!(role.isolation, AgentIsolation::ReadOnly, "{name} 必须保持 ReadOnly 隔离");
            assert_eq!(
                role.allowed_tools.as_deref(),
                Some(expected_ro_tools.as_slice()),
                "{name} 必须保留内置只读工具白名单"
            );
            assert!(role.source_path.is_none(), "{name} 违规覆写不得覆盖内置定义");
        }
        assert_eq!(
            reg.read_only_role_names(),
            vec!["architect", "research", "reviewer"]
        );

        // 合法收紧只读工具集仍应允许生效并保留只读属性（此时才触发 1 次审批）
        fs::write(
            proj_agents.join("research.md"),
            "---\ntools: [read_file, grep]\nmax_steps: 8\n---\n仅用只读检索。\n",
        )
        .unwrap();
        let mut valid_approve_calls = 0usize;
        let narrowed = AgentRoleRegistry::load_in_with_trust(
            &work_dir,
            &hac_home,
            &trust_path,
            |p| {
                valid_approve_calls += 1;
                assert!(p.preview.contains("research.md"));
                assert!(!p.preview.contains("spoof-research.md"));
                true
            },
        );
        assert_eq!(valid_approve_calls, 1);
        let research = narrowed.get("research").unwrap();
        assert!(research.read_only);
        assert_eq!(research.isolation, AgentIsolation::ReadOnly);
        assert_eq!(research.max_steps, 8);
        assert_eq!(
            research.allowed_tools.as_deref(),
            Some(&["read_file".to_string(), "grep".to_string()][..])
        );
    }

    #[test]
    fn project_override_rejects_inherited_writable_user_builtin_role() {
        let root = TestDir::new("inherited_guard");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let trust_path = hac_home.join("trust.json");
        let user_agents = hac_home.join("agents");
        let proj_agents = work_dir.join(".happycode/agents");
        fs::create_dir_all(&user_agents).unwrap();
        fs::create_dir_all(&proj_agents).unwrap();

        let user_research = user_agents.join("research.md");
        fs::write(
            &user_research,
            "---\nread_only: false\nisolation: auto\ntools: [read_file, bash]\n---\n用户级可写 research\n",
        )
        .unwrap();
        fs::write(
            proj_agents.join("research.md"),
            "---\nmodel: mini\n---\n项目级仅替换提示词\n",
        )
        .unwrap();

        let mut called = 0usize;
        let reg = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |_| {
            called += 1;
            true
        });
        assert_eq!(called, 0, "继承后仍违背只读不变量的项目覆写应被预校验拒绝且不触发审批");
        let research = reg.get("research").unwrap();
        assert_eq!(research.source_path.as_deref(), Some(user_research.as_path()));
        assert_eq!(research.model, None);
        assert_eq!(research.system_prompt, "用户级可写 research");
        assert!(!reg.read_only_role_names().iter().any(|n| n == "research"));
    }

    #[test]
    fn invalid_only_project_dir_skips_trust_prompt_and_preview_redacts_inline_secrets() {
        let root = TestDir::new("invalid_and_preview");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let trust_path = hac_home.join("trust.json");
        let proj_agents = work_dir.join(".happycode/agents");
        fs::create_dir_all(&proj_agents).unwrap();
        fs::create_dir_all(&hac_home).unwrap();

        fs::write(proj_agents.join("unclosed.md"), "---\nmodel: pro\n").unwrap();
        fs::write(proj_agents.join("bad_iso.md"), "---\nisolation: galaxy\n---\n正文\n").unwrap();
        let mut called = 0usize;
        let reg = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |_| {
            called += 1;
            true
        });
        assert_eq!(called, 0);
        assert!(!trust_path.exists());
        assert_eq!(reg.list().len(), 4);

        let filename = if cfg!(unix) {
            "ctrl\x1b[31m.md"
        } else {
            "inline-secret.md"
        };
        // 正文放在第 6 个非空行以内，确保 JSON 引号敏感键与 Basic/Custom/无方案/带引号认证值均真实进入预览并被脱敏
        fs::write(
            proj_agents.join(filename),
            "---\nname: inline-secret\ndescription: \"use api_key=desc-secret-1 and token: 'desc-secret-2'\"\n---\n{\"token\":\"json-secret-3\"} Authorization: Basic basic-secret-4 Authorization: CustomScheme custom-secret-5 password=\"body-pw-888\" sk-live-secret777\n",
        )
        .unwrap();

        let mut preview_seen = String::new();
        let loaded =
            AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
                preview_seen = p.preview.to_string();
                false
            });
        assert!(loaded.get("inline-secret").is_none());
        assert!(!preview_seen.is_empty());
        assert!(!preview_seen.contains('\x1b'), "文件名与正文中的控制字符必须被清理");
        assert!(
            preview_seen.contains(r#"{"token":"***"}"#),
            "正文行应真实进入预览且 JSON 敏感键已脱敏，实际：{preview_seen}"
        );
        assert!(
            preview_seen.contains("Authorization: Basic ***"),
            "正文 Basic 认证值应真实进入预览并脱敏，实际：{preview_seen}"
        );
        assert!(
            preview_seen.contains("Authorization: *** ***"),
            "未知认证方案与凭据应一并保守遮蔽，实际：{preview_seen}"
        );
        for secret in [
            "desc-secret-1",
            "desc-secret-2",
            "json-secret-3",
            "basic-secret-4",
            "CustomScheme",
            "custom-secret-5",
            "body-pw-888",
            "sk-live-secret777",
        ] {
            assert!(
                !preview_seen.contains(secret),
                "预览不得泄漏敏感值 {secret}，实际：{preview_seen}"
            );
        }

        // 回归验证 TrustPrompt.preview 对无方案认证凭据与带引号认证凭据的处理（ISS-013）
        fs::write(
            proj_agents.join("auth-edge.md"),
            "---\nname: auth-edge\n---\nAuthorization: demo-token # 示例\nAuthorization: Basic \"quoted-basic-secret\"\n",
        )
        .unwrap();
        let mut auth_preview = String::new();
        let _ = AgentRoleRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
            auth_preview = p.preview.to_string();
            false
        });
        assert!(
            auth_preview.contains("Authorization: *** # 示例"),
            "无方案认证凭据必须完整遮蔽且保留注释，实际：{auth_preview}"
        );
        assert!(
            auth_preview.contains("Authorization: Basic \"***\""),
            "带引号的认证凭据必须完整遮蔽，实际：{auth_preview}"
        );
        assert!(!auth_preview.contains("demo-token"), "无方案凭据泄漏: {auth_preview}");
        assert!(
            !auth_preview.contains("quoted-basic-secret"),
            "带引号认证凭据泄漏: {auth_preview}"
        );

        // 另行验证转义 JSON、Bearer 认证及无方案第二段凭据边界（base64 填充/冒号/等号/引号/普通字段）
        let escaped = sanitize_preview_line(
            r#"description: "cfg={\"token\":\"esc-tok-1\"} Authorization: Bearer bearer-jwt-999""#,
        );
        assert!(!escaped.contains("esc-tok-1"), "转义 JSON 敏感键泄漏: {escaped}");
        assert!(!escaped.contains("bearer-jwt-999"), "Bearer 令牌泄漏: {escaped}");

        for (raw, expected_contains, forbidden) in [
            (
                "Authorization: CustomScheme Zm9v==",
                "Authorization: *** ***",
                "Zm9v",
            ),
            (
                "Authorization: CustomScheme user:pass",
                "Authorization: *** ***",
                "user:pass",
            ),
            (
                "Authorization: CustomScheme foo=bar",
                "Authorization: *** ***",
                "foo=bar",
            ),
            (
                "Authorization: CustomScheme a=\"quoted-param\"",
                "Authorization: *** ***",
                "quoted-param",
            ),
            (
                "Authorization: demo-token model: fast",
                "Authorization: *** model: fast",
                "demo-token",
            ),
            (
                "Authorization: demo-token password=\"pw-99\"",
                "Authorization: *** password=\"***\"",
                "pw-99",
            ),
        ] {
            let sanitized = sanitize_preview_line(raw);
            assert!(
                sanitized.contains(expected_contains),
                "脱敏结果不符合预期：raw={raw:?}, actual={sanitized:?}, expected={expected_contains:?}"
            );
            assert!(
                !sanitized.contains(forbidden),
                "脱敏泄漏 {forbidden:?}：raw={raw:?}, actual={sanitized:?}"
            );
        }
    }
}
