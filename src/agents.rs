#![allow(dead_code)]
//! 基础设施层：子代理角色定义与自定义角色加载。

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// 用户级角色定义文件读取上限（防止异常大文件拖慢启动）
const MAX_ROLE_FILE_BYTES: u64 = 1024 * 1024;
/// 自定义角色默认最大步数
const DEFAULT_ROLE_MAX_STEPS: usize = 20;
/// 角色名最大长度
const MAX_ROLE_NAME_LEN: usize = 64;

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

    /// 按默认路径加载角色：`~/.happycode/agents/*.md` 与 `<work_dir>/.happycode/agents/*.md`
    pub fn load(work_dir: &Path) -> Self {
        Self::load_in(work_dir, &crate::config::default_home_dir())
    }

    /// 可测试版本：显式指定 `hac_home`，依次加载内置、用户级与项目级角色定义
    pub fn load_in(work_dir: &Path, hac_home: &Path) -> Self {
        let mut registry = Self::builtin();
        registry.load_dir(&hac_home.join("agents"), None);
        registry.load_dir(&work_dir.join(".happycode").join("agents"), Some(work_dir));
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

    /// 生成极简角色索引（仅角色名与一句话用途，不倾倒 system_prompt 正文）
    pub fn summary_for_prompt(&self) -> String {
        self.roles
            .values()
            .map(|role| {
                let one_line_desc = normalize_one_line(&role.description);
                format!("- {}: {}", role.name, one_line_desc)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn load_dir(&mut self, dir: &Path, project_work_dir: Option<&Path>) {
        if !dir.exists() {
            return;
        }
        if let Some(work_dir) = project_work_dir {
            let Ok(canonical_root) = work_dir.canonicalize() else {
                tracing::warn!("无法解析项目根目录，跳过项目级角色目录: {}", dir.display());
                return;
            };
            let Ok(canonical_dir) = dir.canonicalize() else {
                tracing::warn!("无法解析项目级角色目录，已跳过: {}", dir.display());
                return;
            };
            if !canonical_dir.starts_with(&canonical_root) {
                tracing::warn!(
                    "安全限制：项目级角色目录越出工作目录边界，已跳过: {}",
                    dir.display()
                );
                return;
            }
            if !canonical_dir.is_dir() {
                return;
            }
        } else if !dir.is_dir() {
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
            let is_md = path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
            if !is_md {
                continue;
            }
            // 仅跳过真实目录，保留软链接交由项目级安全读取校验与拦截
            if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_dir()) {
                continue;
            }

            let raw = match project_work_dir {
                Some(work_dir) => crate::project::read_shared_file(work_dir, &path),
                None => read_user_role_file(&path),
            };
            let raw = match raw {
                Ok(content) => content,
                Err(err) => {
                    tracing::warn!("跳过无效角色文件 {}: {err:#}", path.display());
                    continue;
                }
            };

            match parse_role_markdown(&path, &raw, &self.roles) {
                Ok(role) => {
                    self.roles.insert(role.name.clone(), role);
                }
                Err(err) => {
                    tracing::warn!("解析角色文件失败 {}，已跳过: {err:#}", path.display());
                }
            }
        }
    }
}

fn builtin_roles() -> Vec<AgentRoleDef> {
    let read_only_tools = || {
        Some(vec![
            "list_dir".to_string(),
            "read_file".to_string(),
            "find_files".to_string(),
            "grep".to_string(),
            "bg_status".to_string(),
        ])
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
    tools: Option<Vec<String>>,
    max_steps: Option<usize>,
    isolation: Option<AgentIsolation>,
    read_only: Option<bool>,
}

fn parse_role_markdown(
    path: &Path,
    raw: &str,
    existing: &BTreeMap<String, AgentRoleDef>,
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
        .map(|s| normalize_one_line(&s))
        .or_else(|| base.map(|b| b.description.clone()))
        .or_else(|| extract_body_summary(&system_prompt))
        .unwrap_or_else(|| format!("自定义角色 {name}"));

    let model = match fm.model {
        Some(value) => value,
        None => base.and_then(|b| b.model.clone()),
    };

    let allowed_tools = match fm.tools {
        Some(list) => Some(list),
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
        let trimmed = lines[i].trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }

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
                let parsed = parse_yaml_scalar(value)?;
                fm.description = Some(parsed);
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
                tracing::warn!("忽略未知角色 frontmatter 字段: {other}");
            }
        }
        i += 1;
    }

    Ok(fm)
}

fn parse_yaml_tools(inline: &str, following: &[&str]) -> Result<(Vec<String>, usize)> {
    if inline.is_empty() {
        let mut items = Vec::new();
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
                consumed += 1;
            } else {
                break;
            }
        }
        return Ok((items, consumed));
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
        return Ok((items, 0));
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
    Ok((items, 0))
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

fn parse_optional_scalar(raw: &str) -> Result<Option<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || matches!(trimmed, "~" | "null" | "NULL" | "Null" | "none" | "NONE") {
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
    body.lines()
        .map(str::trim)
        .map(|l| l.trim_start_matches('#').trim())
        .find(|l| !l.is_empty())
        .map(normalize_one_line)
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

        let research = reg.get("research").unwrap();
        assert_eq!(research.max_steps, 20);
        assert_eq!(research.isolation, AgentIsolation::ReadOnly);
        assert!(research.read_only);
        assert!(research.source_path.is_none());

        let worker = reg.get("WORKER").unwrap();
        assert_eq!(worker.max_steps, 25);
        assert_eq!(worker.isolation, AgentIsolation::Auto);
        assert!(!worker.read_only);
        assert!(worker.allowed_tools.is_none());

        let architect = reg.get("architect").unwrap();
        assert_eq!(architect.max_steps, 20);
        assert_eq!(architect.isolation, AgentIsolation::ReadOnly);
        assert!(architect.read_only);

        let reviewer = reg.get("reviewer").unwrap();
        assert_eq!(reviewer.max_steps, 15);
        assert_eq!(reviewer.isolation, AgentIsolation::ReadOnly);
        assert!(reviewer.read_only);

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
}
