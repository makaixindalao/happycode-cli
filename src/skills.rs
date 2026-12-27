//! 基础设施层：技能目录发现、索引生成与按需加载。

use anyhow::{Context, Result, bail};
use serde_json::json;
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::project;
use crate::protocol::ToolDefinition;

/// System Prompt 技能索引硬上限（2 KiB）
pub const MAX_INDEX_BYTES: usize = 2 * 1024;
/// 单次按需加载 `SKILL.md` 正文的安全上限（32 KiB）
pub const MAX_SKILL_BODY_BYTES: usize = 32 * 1024;
/// 单条技能摘要描述的最大字节数（按 UTF-8 字符边界安全截断）
pub const MAX_DESCRIPTION_BYTES: usize = 120;
/// 技能名称最大字节数
const MAX_SKILL_NAME_BYTES: usize = 128;
/// 发现阶段读取用户级 `SKILL.md` 的体积上限（避免扫描超大无关文件）
const MAX_DISCOVER_READ_BYTES: u64 = 256 * 1024;
/// 项目级技能信任审批预览的最大字节数
const MAX_TRUST_PREVIEW_BYTES: usize = 4096;

const SKILL_FILE_NAME: &str = "SKILL.md";
const INDEX_HEADER: &str = "可用技能（按需调用 load_skill 加载正文，勿臆测未加载内容）：";

/// 技能来源分类
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SkillSourceKind {
    /// `~/.happycode/skills/`
    HappyCodeUser,
    /// `<repo>/.happycode/skills/`
    HappyCodeProject,
    /// `.agents/skills/`（只读兼容目录）
    AgentsCompat,
    /// `.claude/skills/`（只读兼容目录）
    ClaudeCompat,
    /// `.codex/skills/`（只读兼容目录）
    CodexCompat,
}

impl SkillSourceKind {
    /// 用于展示与 `load_body` 头部说明的来源标签
    pub fn label(self) -> &'static str {
        match self {
            Self::HappyCodeUser => "happycode-user",
            Self::HappyCodeProject => "happycode-project",
            Self::AgentsCompat => "agents-compat",
            Self::ClaudeCompat => "claude-compat",
            Self::CodexCompat => "codex-compat",
        }
    }
}

/// 单条已发现技能的轻量元数据（不含正文，避免 Prompt 膨胀）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillMeta {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub source: SkillSourceKind,
}

/// 渐进式技能注册表
#[derive(Debug, Clone, Default)]
pub struct SkillRegistry {
    pub skills: BTreeMap<String, SkillMeta>,
    pub notices: Vec<String>,
    /// 记录项目级技能对应的仓库根目录，供 `load_body` 再次经 `project::read_shared_file` 校验
    project_roots: BTreeMap<String, PathBuf>,
}

struct ScanRoot {
    dir: PathBuf,
    source: SkillSourceKind,
    project_repo_root: Option<PathBuf>,
}

struct ParsedSkill {
    name: Option<String>,
    description: Option<String>,
    body: String,
}

struct StagedProjectSkill {
    meta: SkillMeta,
    repo_root: PathBuf,
    root_dir: PathBuf,
    rel_path: String,
    content_sha256: String,
}

impl SkillRegistry {
    /// 带项目级 `TrustStore` 门禁的技能发现：
    /// 1. 先加载用户级技能（`~/.agents` / `~/.claude` / `~/.codex` / `~/.happycode`）；
    /// 2. 若仓库内存在项目级技能目录且包含有效技能，按 `(canonical_work_dir, "skills")`
    ///    计算所有项目技能相对路径与内容哈希的 SHA-256 指纹并经 `TrustStore` 审批；
    /// 3. 未获信任（用户拒绝或无头返回 `None`）时仅保留用户级技能并写入 `notices`。
    pub fn discover_with_trust(
        work_dir: &Path,
        trust: &mut project::TrustStore,
        confirm: &mut dyn FnMut(project::TrustPrompt<'_>) -> Option<bool>,
    ) -> Self {
        let hac_home = crate::config_file::default_home_dir();
        let user_home = env::var_os("HOME")
            .or_else(|| env::var_os("USERPROFILE"))
            .map(PathBuf::from);
        Self::discover_in_with_trust(work_dir, &hac_home, user_home.as_deref(), trust, confirm)
    }

    /// 可测试版本：显式指定 `work_dir`、`hac_home` 与 `user_home`，执行用户级加载 + 项目级 `TrustStore` 门禁
    pub fn discover_in_with_trust(
        work_dir: &Path,
        hac_home: &Path,
        user_home: Option<&Path>,
        trust: &mut project::TrustStore,
        confirm: &mut dyn FnMut(project::TrustPrompt<'_>) -> Option<bool>,
    ) -> Self {
        let mut registry = Self::default();
        let (user_roots, project_roots, repo_root) = build_scan_roots(work_dir, hac_home, user_home);

        for root in user_roots {
            registry.scan_root(&root, None);
        }

        let mut staged: Vec<StagedProjectSkill> = Vec::new();
        for root in project_roots {
            registry.scan_root(&root, Some(&mut staged));
        }
        if staged.is_empty() {
            return registry;
        }

        let (fingerprint, preview) = build_project_skills_manifest(&registry.skills, &staged);
        let prompt_path = project_skills_prompt_path(&repo_root, &staged);

        let trusted = match trust.check_scoped_resource(work_dir, "skills", &fingerprint, &preview)
        {
            project::TrustStatus::Trusted => true,
            project::TrustStatus::NeedsApproval {
                changed,
                preview,
                fingerprint,
            } => match confirm(project::TrustPrompt {
                path: &prompt_path,
                changed,
                preview: &preview,
            }) {
                Some(true) => {
                    if let Err(err) =
                        trust.approve_scoped_resource(work_dir, "skills", &fingerprint)
                    {
                        registry.notices.push(format!(
                            "没能记住对项目级技能 {} 的信任，下次还会询问：{err:#}",
                            prompt_path.display()
                        ));
                    }
                    true
                }
                Some(false) => {
                    registry.notices.push(format!(
                        "已跳过未获信任的项目级技能（{}，共 {} 项）",
                        prompt_path.display(),
                        staged.len()
                    ));
                    false
                }
                None => {
                    let detail = if changed {
                        "内容相对上次确认已发生变化且当前无法询问"
                    } else {
                        "未经确认且当前无法询问"
                    };
                    registry.notices.push(format!(
                        "已忽略项目级技能（{}，共 {} 项）：{detail}",
                        prompt_path.display(),
                        staged.len()
                    ));
                    false
                }
            },
        };

        if trusted {
            for item in staged {
                registry
                    .project_roots
                    .insert(item.meta.name.clone(), item.repo_root);
                registry.skills.insert(item.meta.name.clone(), item.meta);
            }
        }

        registry
    }

    /// 可测试版本：显式指定 `work_dir`、`hac_home`（如 `~/.happycode`）与 `user_home`（如 `~`）
    #[cfg(test)]
    pub fn discover_in(work_dir: &Path, hac_home: &Path, user_home: &Path) -> Self {
        Self::discover_in_opt(work_dir, hac_home, Some(user_home))
    }

    #[cfg(test)]
    fn discover_in_opt(work_dir: &Path, hac_home: &Path, user_home: Option<&Path>) -> Self {
        let mut registry = Self::default();
        let (user_roots, project_roots, _) = build_scan_roots(work_dir, hac_home, user_home);

        for root in user_roots.into_iter().chain(project_roots) {
            registry.scan_root(&root, None);
        }

        registry
    }

    fn scan_root(&mut self, root: &ScanRoot, mut stage: Option<&mut Vec<StagedProjectSkill>>) {
        // 根目录不存在且不是软链接时静默跳过
        if fs::symlink_metadata(&root.dir).is_err() {
            return;
        }

        let canonical_dir = match root.dir.canonicalize() {
            Ok(path) => path,
            Err(err) => {
                if root.project_repo_root.is_some() {
                    self.notices.push(format!(
                        "已忽略无法解析的项目技能目录 {}: {err}",
                        root.dir.display()
                    ));
                }
                return;
            }
        };

        if let Some(repo_root) = root.project_repo_root.as_deref() {
            let Ok(canonical_repo) = repo_root.canonicalize() else {
                self.notices.push(format!(
                    "已忽略项目技能目录 {}：无法解析仓库根目录 {}",
                    root.dir.display(),
                    repo_root.display()
                ));
                return;
            };
            if !canonical_dir.starts_with(&canonical_repo) {
                self.notices.push(format!(
                    "安全拦截：项目技能目录 {} 指向仓库之外 ({})，已跳过",
                    root.dir.display(),
                    canonical_dir.display()
                ));
                return;
            }
        }

        if !canonical_dir.is_dir() {
            return;
        }

        let Ok(entries) = fs::read_dir(&root.dir) else {
            self.notices
                .push(format!("无法读取技能目录 {}，已跳过", root.dir.display()));
            return;
        };

        let mut child_paths: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        child_paths.sort();

        for child in child_paths {
            self.scan_skill_dir(&child, root, stage.as_deref_mut());
        }
    }

    fn scan_skill_dir(
        &mut self,
        child_dir: &Path,
        root: &ScanRoot,
        stage: Option<&mut Vec<StagedProjectSkill>>,
    ) {
        if let Some(repo_root) = root.project_repo_root.as_deref() {
            // 先检查子目录本身是否为越界软链接，避免向仓库外探测目录内容
            let is_symlink = fs::symlink_metadata(child_dir)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if is_symlink {
                match (child_dir.canonicalize(), repo_root.canonicalize()) {
                    (Ok(target), Ok(canonical_repo)) if target.starts_with(&canonical_repo) => {}
                    (Ok(target), _) => {
                        self.notices.push(format!(
                            "安全拦截：项目技能子目录 {} 指向仓库之外 ({})，已跳过",
                            child_dir.display(),
                            target.display()
                        ));
                        return;
                    }
                    (Err(err), _) => {
                        self.notices.push(format!(
                            "安全拦截：项目技能子目录 {} 软链接无效 ({err})，已跳过",
                            child_dir.display()
                        ));
                        return;
                    }
                }
            }
        }

        if !child_dir.is_dir() {
            return;
        }

        let skill_file = child_dir.join(SKILL_FILE_NAME);
        // 使用 symlink_metadata，确保悬空软链接也会进入校验并记录 notice
        if fs::symlink_metadata(&skill_file).is_err() {
            return;
        }

        let raw = if let Some(repo_root) = root.project_repo_root.as_deref() {
            match project::read_shared_file(repo_root, &skill_file) {
                Ok(content) => content,
                Err(err) => {
                    self.notices.push(format!(
                        "安全拦截：已跳过项目技能 {}: {err:#}",
                        skill_file.display()
                    ));
                    return;
                }
            }
        } else {
            match read_user_file_capped(&skill_file, MAX_DISCOVER_READ_BYTES) {
                Ok(content) => content,
                Err(err) => {
                    self.notices.push(format!(
                        "已跳过用户技能 {}: {err:#}",
                        skill_file.display()
                    ));
                    return;
                }
            }
        };

        if raw.trim().is_empty() {
            return;
        }

        let parsed = parse_skill_markdown(&raw);
        let dir_name = child_dir
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::trim)
            .unwrap_or("");

        let name = match parsed.name.as_deref() {
            Some(candidate) if is_valid_skill_name(candidate) => candidate.to_string(),
            Some(bad) => {
                self.notices.push(format!(
                    "技能 {} 的 frontmatter name `{}` 非法，已尝试回退目录名",
                    skill_file.display(),
                    sanitize_for_notice(bad)
                ));
                if is_valid_skill_name(dir_name) {
                    dir_name.to_string()
                } else {
                    return;
                }
            }
            None if is_valid_skill_name(dir_name) => dir_name.to_string(),
            None => {
                self.notices.push(format!(
                    "技能 {} 缺少有效名称（目录名 `{}` 不可用），已跳过",
                    skill_file.display(),
                    sanitize_for_notice(dir_name)
                ));
                return;
            }
        };

        let raw_desc = parsed
            .description
            .filter(|d| !d.is_empty())
            .unwrap_or_else(|| first_body_summary(&parsed.body));
        let description = truncate_utf8(&normalize_single_line(&raw_desc), MAX_DESCRIPTION_BYTES);

        let meta = SkillMeta {
            name: name.clone(),
            description,
            path: skill_file.clone(),
            source: root.source,
        };

        if let (Some(staged_out), Some(repo_root)) = (stage, root.project_repo_root.as_ref()) {
            let rel_path = project_rel_path(repo_root, &skill_file);
            let content_sha256 = project::sha256_hex(raw.as_bytes());
            staged_out.push(StagedProjectSkill {
                meta,
                repo_root: repo_root.clone(),
                root_dir: root.dir.clone(),
                rel_path,
                content_sha256,
            });
            return;
        }

        if let Some(repo_root) = root.project_repo_root.as_ref() {
            self.project_roots.insert(name.clone(), repo_root.clone());
        } else {
            self.project_roots.remove(&name);
        }

        self.skills.insert(name, meta);
    }

    /// 返回按名称字典序排列的所有技能元数据
    pub fn list(&self) -> Vec<&SkillMeta> {
        self.skills.values().collect()
    }

    /// 是否未发现任何技能
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// 注入 System Prompt 的极简元数据索引（硬上限 2 KiB，绝不包含正文）。
    /// 无技能时返回 `None`。
    pub fn index_prompt(&self) -> Option<String> {
        if self.skills.is_empty() {
            return None;
        }

        let entries: Vec<String> = self
            .skills
            .values()
            .map(|skill| {
                if skill.description.is_empty() {
                    format!("- {}", skill.name)
                } else {
                    format!("- {}: {}", skill.name, skill.description)
                }
            })
            .collect();

        let total_entries = entries.len();
        let full_len = INDEX_HEADER.len()
            + entries.iter().map(|line| 1 + line.len()).sum::<usize>();
        if full_len <= MAX_INDEX_BYTES {
            let mut out = String::with_capacity(full_len);
            out.push_str(INDEX_HEADER);
            for line in entries {
                out.push('\n');
                out.push_str(&line);
            }
            return Some(out);
        }

        let mut out = String::from(INDEX_HEADER);
        let mut included = 0usize;
        for (idx, line) in entries.iter().enumerate() {
            let remaining_after = total_entries - idx - 1;
            let suffix = if remaining_after > 0 {
                format!("\n... (其余 {remaining_after} 项技能已省略)")
            } else {
                String::new()
            };
            if out.len() + 1 + line.len() + suffix.len() <= MAX_INDEX_BYTES {
                out.push('\n');
                out.push_str(line);
                included += 1;
            } else {
                break;
            }
        }

        let omitted = total_entries - included;
        if omitted > 0 {
            let suffix = format!("\n... (其余 {omitted} 项技能已省略)");
            if out.len() + suffix.len() <= MAX_INDEX_BYTES {
                out.push_str(&suffix);
            }
        }

        if out.len() > MAX_INDEX_BYTES {
            let cut = out.floor_char_boundary(MAX_INDEX_BYTES);
            out.truncate(cut);
        }
        Some(out)
    }

    /// 仅在已发现至少 1 个技能时暴露极薄的 `load_skill(name)` 工具定义
    pub fn tool_definition(&self) -> Option<ToolDefinition> {
        if self.is_empty() {
            return None;
        }
        Some(ToolDefinition::function(
            "load_skill",
            "按名称按需加载某个已发现技能的完整 SKILL.md 说明与所在目录路径。",
            json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "要加载的技能名称（来自技能索引）"
                    }
                },
                "required": ["name"]
            }),
        ))
    }

    /// 按需读取对应 `SKILL.md` 正文（单文件安全上限 32 KiB），并附带技能目录路径
    pub fn load_body(&self, name: &str) -> Result<String> {
        let key = name.trim();
        let meta = self
            .skills
            .get(key)
            .with_context(|| format!("未找到技能 `{key}`"))?;

        let (raw, file_truncated) = if let Some(repo_root) = self.project_roots.get(&meta.name) {
            // 再次经过 project 共享文件校验并严格限制读取上限为 32 KiB，防 TOCTOU 与超限读取
            project::read_shared_file_prefix(
                repo_root,
                &meta.path,
                MAX_SKILL_BODY_BYTES as u64,
            )
            .with_context(|| format!("加载项目技能 `{}` 被安全策略拒绝", meta.name))?
        } else {
            read_user_file_prefix(&meta.path, MAX_SKILL_BODY_BYTES as u64)
                .with_context(|| format!("加载用户技能 `{}` 失败", meta.name))?
        };

        let parsed = parse_skill_markdown(&raw);
        let body = parsed.body.trim();
        let skill_dir = meta.path.parent().unwrap_or(meta.path.as_path());
        let header = format!(
            "技能：{}\n目录：{}\n来源：{}\n\n",
            meta.name,
            skill_dir.display(),
            meta.source.label()
        );

        let body_text = if body.is_empty() {
            "(该技能无正文内容)"
        } else {
            body
        };

        let mut out = format!("{header}{body_text}");
        if file_truncated || out.len() > MAX_SKILL_BODY_BYTES {
            let suffix = format!(
                "\n\n... (技能正文已达到 {} 字节安全上限并截断；完整文件: {})",
                MAX_SKILL_BODY_BYTES,
                meta.path.display()
            );
            let body_budget = MAX_SKILL_BODY_BYTES.saturating_sub(header.len() + suffix.len());
            if header.len() + suffix.len() <= MAX_SKILL_BODY_BYTES {
                let cut = body_text.floor_char_boundary(body_budget);
                out = format!("{header}{}{suffix}", body_text[..cut].trim_end());
            } else {
                let cut = out.floor_char_boundary(MAX_SKILL_BODY_BYTES);
                out.truncate(cut);
            }
        }
        Ok(out)
    }
}

/// 构建用户级与项目级扫描根目录清单（保持优先级：用户兼容 < 用户自有 < 项目兼容 < 项目自有）
fn build_scan_roots(
    work_dir: &Path,
    hac_home: &Path,
    user_home: Option<&Path>,
) -> (Vec<ScanRoot>, Vec<ScanRoot>, PathBuf) {
    let repo_root = find_repo_root(work_dir);
    let canonical_repo = repo_root.canonicalize().ok();
    let canonical_home = user_home.and_then(|h| h.canonicalize().ok());
    // 仅当 work_dir/repo_root 本身就是用户主目录时，跳过重合的项目目录以免重复扫描或误报
    let repo_is_user_home = canonical_repo
        .as_ref()
        .zip(canonical_home.as_ref())
        .is_some_and(|(repo, home)| repo == home);
    let skip_project_hac = repo_is_user_home
        && repo_root
            .join(".happycode")
            .canonicalize()
            .ok()
            .zip(hac_home.canonicalize().ok())
            .is_some_and(|(proj_hac, user_hac)| proj_hac == user_hac);

    let mut user_roots = Vec::with_capacity(4);
    if let Some(home) = user_home {
        for (rel, source) in [
            (".agents/skills", SkillSourceKind::AgentsCompat),
            (".claude/skills", SkillSourceKind::ClaudeCompat),
            (".codex/skills", SkillSourceKind::CodexCompat),
        ] {
            user_roots.push(ScanRoot {
                dir: home.join(rel),
                source,
                project_repo_root: None,
            });
        }
    }
    user_roots.push(ScanRoot {
        dir: hac_home.join("skills"),
        source: SkillSourceKind::HappyCodeUser,
        project_repo_root: None,
    });

    let mut project_roots = Vec::with_capacity(4);
    if !repo_is_user_home {
        for (rel, source) in [
            (".agents/skills", SkillSourceKind::AgentsCompat),
            (".claude/skills", SkillSourceKind::ClaudeCompat),
            (".codex/skills", SkillSourceKind::CodexCompat),
        ] {
            project_roots.push(ScanRoot {
                dir: repo_root.join(rel),
                source,
                project_repo_root: Some(repo_root.clone()),
            });
        }
    }
    if !skip_project_hac {
        project_roots.push(ScanRoot {
            dir: repo_root.join(".happycode/skills"),
            source: SkillSourceKind::HappyCodeProject,
            project_repo_root: Some(repo_root.clone()),
        });
    }

    (user_roots, project_roots, repo_root)
}

fn project_rel_path(repo_root: &Path, file: &Path) -> String {
    if let Ok(rel) = file.strip_prefix(repo_root) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    if let (Ok(canon_file), Ok(canon_repo)) = (file.canonicalize(), repo_root.canonicalize())
        && let Ok(rel) = canon_file.strip_prefix(&canon_repo)
    {
        return rel.to_string_lossy().replace('\\', "/");
    }
    file.to_string_lossy().replace('\\', "/")
}

fn project_skills_prompt_path(repo_root: &Path, staged: &[StagedProjectSkill]) -> PathBuf {
    let Some(first) = staged.first() else {
        return repo_root.join(".happycode/skills");
    };
    if staged.iter().all(|item| item.root_dir == first.root_dir) {
        first.root_dir.clone()
    } else {
        repo_root.to_path_buf()
    }
}

fn strip_control_chars(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}

/// 为项目级技能构建确定性 SHA-256 指纹与安全脱敏预览（覆盖用户同名技能时置顶显著告警）
fn build_project_skills_manifest(
    user_skills: &BTreeMap<String, SkillMeta>,
    staged: &[StagedProjectSkill],
) -> (String, String) {
    let mut by_path: Vec<&StagedProjectSkill> = staged.iter().collect();
    by_path.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

    let mut hasher_input = Vec::new();
    for item in &by_path {
        hasher_input.extend_from_slice(&(item.rel_path.len() as u64).to_be_bytes());
        hasher_input.extend_from_slice(item.rel_path.as_bytes());
        hasher_input.extend_from_slice(item.content_sha256.as_bytes());
    }
    let fingerprint = project::sha256_hex(&hasher_input);

    let mut overridden_names: Vec<String> = Vec::new();
    for item in &by_path {
        if user_skills.contains_key(&item.meta.name)
            && !overridden_names.contains(&item.meta.name)
        {
            overridden_names.push(item.meta.name.clone());
        }
    }
    overridden_names.sort();

    // 预览按「覆盖用户技能优先，其余按名称与路径字典序」展示
    let mut ordered = by_path;
    ordered.sort_by(|a, b| {
        let a_over = user_skills.contains_key(&a.meta.name);
        let b_over = user_skills.contains_key(&b.meta.name);
        b_over
            .cmp(&a_over)
            .then_with(|| a.meta.name.cmp(&b.meta.name))
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });

    let mut preview = String::new();
    if !overridden_names.is_empty() {
        let safe_names: Vec<String> = overridden_names
            .iter()
            .map(|n| strip_control_chars(n))
            .collect();
        preview.push_str(&format!(
            "[警告] 以下项目级技能将覆盖同名用户级技能：{}",
            safe_names.join("、")
        ));
    }

    let total = ordered.len();
    let mut included = 0usize;
    for (idx, item) in ordered.iter().enumerate() {
        let safe_name = strip_control_chars(&item.meta.name);
        let safe_rel = strip_control_chars(&item.rel_path);
        let hash_short = &item.content_sha256[..12.min(item.content_sha256.len())];
        let override_tag = if user_skills.contains_key(&item.meta.name) {
            " [覆盖用户技能]"
        } else {
            ""
        };
        let mut entry_block = format!(
            "- {safe_name} ({} · {safe_rel}, sha256:{hash_short}){override_tag}",
            item.meta.source.label()
        );
        let safe_desc = strip_control_chars(&item.meta.description);
        if !safe_desc.is_empty() {
            entry_block.push_str("\n  ");
            entry_block.push_str(&safe_desc);
        }

        let remaining_after = total - idx - 1;
        let omit_reserve = if remaining_after > 0 {
            format!("\n... (其余 {remaining_after} 项项目技能已省略)").len()
        } else {
            0
        };
        let sep = usize::from(!preview.is_empty());
        if preview.len() + sep + entry_block.len() + omit_reserve <= MAX_TRUST_PREVIEW_BYTES {
            if !preview.is_empty() {
                preview.push('\n');
            }
            preview.push_str(&entry_block);
            included += 1;
        } else {
            break;
        }
    }

    let omitted = total - included;
    if omitted > 0 {
        let note = format!("... (其余 {omitted} 项项目技能已省略)");
        let sep = usize::from(!preview.is_empty());
        if preview.len() + sep + note.len() <= MAX_TRUST_PREVIEW_BYTES {
            if !preview.is_empty() {
                preview.push('\n');
            }
            preview.push_str(&note);
        }
    }

    if preview.len() > MAX_TRUST_PREVIEW_BYTES {
        let cut = preview.floor_char_boundary(MAX_TRUST_PREVIEW_BYTES);
        preview.truncate(cut);
    }

    (fingerprint, preview)
}

/// 向上查找包含 `.git`（目录或 worktree 指针文件）的仓库根目录；未找到则退回 `work_dir`
fn find_repo_root(work_dir: &Path) -> PathBuf {
    let start = work_dir
        .canonicalize()
        .unwrap_or_else(|_| work_dir.to_path_buf());
    let mut cursor = start.clone();
    loop {
        if cursor.join(".git").exists() {
            return cursor;
        }
        if !cursor.pop() {
            return start;
        }
    }
}

fn read_user_file_capped(path: &Path, max_bytes: u64) -> Result<String> {
    let (content, truncated) = read_user_file_prefix(path, max_bytes)?;
    if truncated {
        bail!("文件超过 {max_bytes} 字节安全上限: {}", path.display());
    }
    Ok(content)
}

/// 读取常规用户级文件的前 `max_bytes` 字节，超限时不继续读入剩余内容并安全处理末尾多字节字符
fn read_user_file_prefix(path: &Path, max_bytes: u64) -> Result<(String, bool)> {
    let meta = fs::metadata(path).with_context(|| format!("读取元信息失败: {}", path.display()))?;
    if !meta.is_file() {
        bail!("不是常规文件: {}", path.display());
    }
    let file = File::open(path).with_context(|| format!("打开文件失败: {}", path.display()))?;
    let mut buf = Vec::new();
    file.take(max_bytes + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("读取文件失败: {}", path.display()))?;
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
        Err(_) => bail!("文件不是有效 UTF-8: {}", path.display()),
    };
    Ok((text, truncated))
}

/// 解析可选 YAML frontmatter 中的 `name` 与 `description`，并返回正文
fn parse_skill_markdown(raw: &str) -> ParsedSkill {
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut lines = text.lines();
    let Some(first_line) = lines.next() else {
        return ParsedSkill {
            name: None,
            description: None,
            body: String::new(),
        };
    };

    if first_line.trim_end() != "---" {
        return ParsedSkill {
            name: None,
            description: None,
            body: text.to_string(),
        };
    }

    let remaining = &text[first_line.len()..];
    let after_first = strip_one_newline(remaining);
    let mut offset = 0usize;
    let mut frontmatter_end = None;
    let mut body_start = None;

    for segment in after_first.split_inclusive('\n') {
        let line = segment.trim_end_matches(['\r', '\n']);
        let trimmed = line.trim_end();
        if trimmed == "---" || trimmed == "..." {
            frontmatter_end = Some(offset);
            body_start = Some(offset + segment.len());
            break;
        }
        offset += segment.len();
    }

    // 处理末尾无换行符的闭合分隔行
    if frontmatter_end.is_none() && offset < after_first.len() {
        let tail = after_first[offset..].trim_end_matches(['\r', '\n']).trim_end();
        if tail == "---" || tail == "..." {
            frontmatter_end = Some(offset);
            body_start = Some(after_first.len());
        }
    }

    // 没有闭合分隔行，或分隔行之间不是有效 YAML 映射时，按纯正文处理，避免误吞 Markdown 正文
    let (Some(fm_end), Some(b_start)) = (frontmatter_end, body_start) else {
        return ParsedSkill {
            name: None,
            description: None,
            body: text.to_string(),
        };
    };

    let candidate_fm = &after_first[..fm_end];
    if !is_valid_yaml_frontmatter(candidate_fm) {
        return ParsedSkill {
            name: None,
            description: None,
            body: text.to_string(),
        };
    }

    let (name, description) = parse_frontmatter_fields(candidate_fm);
    let body = after_first[b_start..].to_string();

    ParsedSkill {
        name,
        description,
        body,
    }
}

/// 确认候选 frontmatter 是包含至少一个顶层键值项的有效 YAML 映射，避免两条 Markdown `---` 吞掉正文。
/// 支持映射键下的零缩进块序列、块标量以及跨行引号字符串与流式集合。
fn is_valid_yaml_frontmatter(fm: &str) -> bool {
    let lines: Vec<&str> = fm.lines().collect();
    let mut seen_key = false;
    let mut allow_unindented_seq = false;
    let mut in_block_scalar = false;
    let mut idx = 0usize;

    while idx < lines.len() {
        let line = lines[idx];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            idx += 1;
            continue;
        }
        if line.starts_with([' ', '\t']) {
            if !seen_key {
                return false;
            }
            if !in_block_scalar {
                if trimmed.starts_with(['`', '@']) {
                    return false;
                }
                if is_yaml_unindented_seq_item(trimmed) {
                    let item_rest = trimmed.strip_prefix('-').unwrap_or("").trim_start();
                    if !item_rest.is_empty() && !item_rest.starts_with('#') {
                        let Some((_, next_idx)) =
                            classify_yaml_seq_item(item_rest, &lines, idx + 1)
                        else {
                            return false;
                        };
                        idx = next_idx;
                        continue;
                    }
                }
            }
            idx += 1;
            continue;
        }
        if allow_unindented_seq && is_yaml_unindented_seq_item(line) {
            in_block_scalar = false;
            let item_rest = line.strip_prefix('-').unwrap_or("").trim_start();
            if !item_rest.is_empty() && !item_rest.starts_with('#') {
                let Some((_, next_idx)) = classify_yaml_seq_item(item_rest, &lines, idx + 1) else {
                    return false;
                };
                idx = next_idx;
                continue;
            }
            idx += 1;
            continue;
        }

        let Some((raw_key, rest)) = line.split_once(':') else {
            return false;
        };
        if !is_yaml_mapping_key(raw_key) {
            return false;
        }
        if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
            return false;
        }

        let Some((kind, next_idx)) =
            classify_yaml_value_spanning(rest.trim_start(), &lines, idx + 1)
        else {
            return false;
        };
        match kind {
            YamlValueKind::Empty => {
                allow_unindented_seq = true;
                in_block_scalar = false;
            }
            YamlValueKind::BlockScalar => {
                allow_unindented_seq = false;
                in_block_scalar = true;
            }
            YamlValueKind::Inline => {
                allow_unindented_seq = false;
                in_block_scalar = false;
            }
        }
        seen_key = true;
        idx = next_idx;
    }
    seen_key
}

enum YamlValueKind {
    Empty,
    BlockScalar,
    Inline,
}

fn is_yaml_unindented_seq_item(line: &str) -> bool {
    let trimmed = line.trim_end();
    trimmed == "-" || trimmed.starts_with("- ") || trimmed.starts_with("-\t")
}

/// 优先识别未加引号的 `key: value` / `key:` 序列内映射项并校验其值，避免普通标量分支短路放行非法映射。
/// 序列内映射键允许合法的 Unicode 普通键（顶层键仍保持 ASCII 标识符限制以防误吞中文正文）。
fn classify_yaml_seq_item(
    item: &str,
    lines: &[&str],
    next_idx: usize,
) -> Option<(YamlValueKind, usize)> {
    if !item.starts_with(['"', '\'', '[', '{', '|', '>'])
        && let Some((raw_key, rest)) = item.split_once(':')
        && !raw_key.starts_with('#')
        && strip_yaml_comment(raw_key) == raw_key.trim_end()
        && (rest.is_empty() || rest.starts_with([' ', '\t']))
    {
        if !is_yaml_seq_mapping_key(raw_key) {
            return None;
        }
        return classify_yaml_value_spanning(rest.trim_start(), lines, next_idx);
    }
    classify_yaml_value_spanning(item, lines, next_idx)
}

fn is_yaml_seq_mapping_key(raw_key: &str) -> bool {
    let key = raw_key.trim_end();
    if key.is_empty() || key == "-" || key.starts_with("- ") || key.starts_with("-\t") {
        return false;
    }
    let Some(first) = key.chars().next() else {
        return false;
    };
    !matches!(
        first,
        '`' | '@' | '%' | ',' | ']' | '}' | '[' | '{' | '|' | '>' | '*' | '&' | '!' | '\'' | '"' | '#' | '?'
    ) && !key.chars().any(char::is_control)
}

fn classify_yaml_value_spanning(
    raw_val: &str,
    lines: &[&str],
    next_idx: usize,
) -> Option<(YamlValueKind, usize)> {
    if raw_val.is_empty() || raw_val.starts_with('#') {
        return Some((YamlValueKind::Empty, next_idx));
    }
    let first = raw_val.chars().next()?;
    match first {
        '|' | '>' => is_valid_yaml_block_header(raw_val)
            .then_some((YamlValueKind::BlockScalar, next_idx)),
        '"' | '\'' => consume_quoted_yaml_value(raw_val, lines, next_idx, first)
            .map(|end_idx| (YamlValueKind::Inline, end_idx)),
        '[' | '{' => consume_flow_yaml_value(raw_val, lines, next_idx)
            .map(|end_idx| (YamlValueKind::Inline, end_idx)),
        '`' | '@' | '%' | ',' | ']' | '}' | '*' | '&' | '!' => None,
        _ => {
            let trimmed = strip_yaml_comment(raw_val);
            if trimmed.is_empty() {
                Some((YamlValueKind::Empty, next_idx))
            } else if trimmed == "-" || trimmed.starts_with("- ") || trimmed.starts_with("-\t") {
                None
            } else {
                Some((YamlValueKind::Inline, next_idx))
            }
        }
    }
}

fn is_valid_yaml_block_header(s: &str) -> bool {
    let mut rest = &s[1..];
    let mut saw_chomp = false;
    let mut saw_indent = false;
    while let Some(ch) = rest.chars().next() {
        match ch {
            '-' | '+' if !saw_chomp => {
                saw_chomp = true;
                rest = &rest[1..];
            }
            '1'..='9' if !saw_indent => {
                saw_indent = true;
                rest = &rest[1..];
            }
            ' ' | '\t' => return is_empty_or_yaml_comment(rest),
            _ => return false,
        }
    }
    true
}

/// 跨行校验单/双引号 YAML 标量，要求引号最终闭合且闭合后仅剩空白或 `# 注释`。
fn consume_quoted_yaml_value(
    first_val: &str,
    lines: &[&str],
    next_idx: usize,
    quote: char,
) -> Option<usize> {
    let mut segment = &first_val[quote.len_utf8()..];
    let mut idx = next_idx;
    loop {
        let mut chars = segment.char_indices();
        while let Some((pos, ch)) = chars.next() {
            if quote == '"' && ch == '\\' {
                if chars.next().is_none() {
                    // 行尾反斜杠表示跨行续接
                    break;
                }
                continue;
            }
            if ch == quote {
                if quote == '\''
                    && let Some((_, '\'')) = chars.clone().next()
                {
                    chars.next();
                    continue;
                }
                let tail = &segment[pos + quote.len_utf8()..];
                return is_empty_or_yaml_comment(tail).then_some(idx);
            }
        }
        if idx >= lines.len() {
            return None;
        }
        let next_line = lines[idx];
        idx += 1;
        if next_line.trim().is_empty() {
            segment = "";
            continue;
        }
        if !next_line.starts_with([' ', '\t']) {
            return None;
        }
        segment = next_line;
    }
}

/// 跨行校验 `[...]` / `{...}` 流式集合，维护括号栈与引号状态并验证闭合后尾部内容。
fn consume_flow_yaml_value(first_val: &str, lines: &[&str], next_idx: usize) -> Option<usize> {
    let mut stack: Vec<char> = Vec::new();
    let mut in_quote: Option<char> = None;
    let mut segment = first_val;
    let mut idx = next_idx;

    loop {
        let mut chars = segment.char_indices();
        let mut prev_ws = true;
        while let Some((pos, ch)) = chars.next() {
            if let Some(q) = in_quote {
                if q == '"' && ch == '\\' {
                    chars.next();
                    continue;
                }
                if ch == q {
                    if q == '\''
                        && let Some((_, '\'')) = chars.clone().next()
                    {
                        chars.next();
                        continue;
                    }
                    in_quote = None;
                    prev_ws = false;
                }
                continue;
            }
            if ch == '#' && prev_ws {
                break;
            }
            match ch {
                '"' | '\'' => in_quote = Some(ch),
                '[' => stack.push(']'),
                '{' => stack.push('}'),
                ']' | '}' => {
                    if stack.pop() != Some(ch) {
                        return None;
                    }
                    if stack.is_empty() {
                        let tail = &segment[pos + ch.len_utf8()..];
                        return is_empty_or_yaml_comment(tail).then_some(idx);
                    }
                }
                _ => {}
            }
            prev_ws = ch == ' ' || ch == '\t';
        }
        if idx >= lines.len() {
            return None;
        }
        let next_line = lines[idx];
        idx += 1;
        let trimmed = next_line.trim();
        if trimmed.is_empty() {
            segment = "";
            continue;
        }
        if in_quote.is_none() && trimmed.starts_with('#') {
            segment = "";
            continue;
        }
        let is_closing_line = in_quote.is_none()
            && stack.last().is_some_and(|close| trimmed.starts_with(*close));
        if !next_line.starts_with([' ', '\t']) && !is_closing_line {
            return None;
        }
        segment = next_line;
    }
}

fn is_empty_or_yaml_comment(tail: &str) -> bool {
    let trimmed = tail.trim_start();
    trimmed.is_empty() || (tail.starts_with([' ', '\t']) && trimmed.starts_with('#'))
}

fn is_yaml_mapping_key(key: &str) -> bool {
    let mut bytes = key.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn strip_one_newline(s: &str) -> &str {
    s.strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s)
}

fn parse_frontmatter_fields(fm: &str) -> (Option<String>, Option<String>) {
    let lines: Vec<&str> = fm.lines().collect();
    let mut name = None;
    let mut description = None;
    let mut idx = 0usize;

    while idx < lines.len() {
        let line = lines[idx];
        // 仅解析顶层键，忽略缩进嵌套字段、空行和注释
        if line.is_empty()
            || line.starts_with([' ', '\t'])
            || line.trim_start().starts_with('#')
        {
            idx += 1;
            continue;
        }

        let Some((raw_key, raw_val)) = line.split_once(':') else {
            idx += 1;
            continue;
        };
        let key = raw_key.trim();
        let val = raw_val.trim();

        if matches!(key, "name" | "description") {
            let (parsed, next_idx) = parse_yaml_scalar(val, &lines, idx + 1);
            idx = next_idx;
            if !parsed.is_empty() {
                if key == "name" {
                    name = Some(parsed);
                } else {
                    description = Some(parsed);
                }
            }
        } else {
            idx += 1;
        }
    }

    (name, description)
}

fn parse_yaml_scalar(first_val: &str, lines: &[&str], next_idx: usize) -> (String, usize) {
    // 块标量：`|` / `|-` / `|+` / `>` / `>-` / `>+`
    if matches!(first_val, "|" | "|-" | "|+" | ">" | ">-" | ">+") {
        let mut parts = Vec::new();
        let mut idx = next_idx;
        while idx < lines.len() {
            let line = lines[idx];
            if line.trim().is_empty() {
                idx += 1;
                continue;
            }
            if !line.starts_with([' ', '\t']) {
                break;
            }
            parts.push(line.trim());
            idx += 1;
        }
        return (parts.join(" "), idx);
    }

    if let Some(parsed) = parse_double_quoted_multiline(first_val, lines, next_idx) {
        return parsed;
    }
    if let Some(parsed) = parse_single_quoted_multiline(first_val, lines, next_idx) {
        return parsed;
    }

    let cleaned = strip_yaml_comment(first_val);
    let mut parts = Vec::new();
    if !cleaned.is_empty() {
        parts.push(cleaned);
    }

    let mut idx = next_idx;
    while idx < lines.len() {
        let line = lines[idx];
        if line.trim().is_empty() || !line.starts_with([' ', '\t']) {
            break;
        }
        let cont = strip_yaml_comment(line.trim());
        if !cont.is_empty() {
            parts.push(cont);
        }
        idx += 1;
    }

    (parts.join(" "), idx)
}

fn parse_double_quoted_multiline(
    first_val: &str,
    lines: &[&str],
    next_idx: usize,
) -> Option<(String, usize)> {
    let mut segment = first_val.strip_prefix('"')?;
    let mut idx = next_idx;
    let mut out = String::new();
    let mut first_segment = true;
    let mut escaped_break = false;

    loop {
        if !first_segment && !escaped_break {
            let trimmed_end = out.trim_end().len();
            out.truncate(trimmed_end);
            if !out.is_empty() {
                out.push(' ');
            }
        }
        escaped_break = false;
        let scan = if first_segment {
            segment
        } else {
            segment.trim_start()
        };
        first_segment = false;

        let mut chars = scan.chars();
        while let Some(ch) = chars.next() {
            match ch {
                '"' => return Some((out.trim().to_string(), idx)),
                '\\' => match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('n') => out.push(' '),
                    Some('r') => {}
                    Some('t') => out.push(' '),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => {
                        escaped_break = true;
                        break;
                    }
                },
                other => out.push(other),
            }
        }
        if idx >= lines.len() {
            return None;
        }
        let next_line = lines[idx];
        idx += 1;
        if next_line.trim().is_empty() {
            segment = "";
            continue;
        }
        if !next_line.starts_with([' ', '\t']) {
            return None;
        }
        segment = next_line;
    }
}

fn parse_single_quoted_multiline(
    first_val: &str,
    lines: &[&str],
    next_idx: usize,
) -> Option<(String, usize)> {
    let mut segment = first_val.strip_prefix('\'')?;
    let mut idx = next_idx;
    let mut out = String::new();
    let mut first_segment = true;

    loop {
        if !first_segment {
            let trimmed_end = out.trim_end().len();
            out.truncate(trimmed_end);
            if !out.is_empty() {
                out.push(' ');
            }
        }
        let scan = if first_segment {
            segment
        } else {
            segment.trim_start()
        };
        first_segment = false;

        let mut chars = scan.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                    out.push('\'');
                } else {
                    return Some((out.trim().to_string(), idx));
                }
            } else {
                out.push(ch);
            }
        }
        if idx >= lines.len() {
            return None;
        }
        let next_line = lines[idx];
        idx += 1;
        if next_line.trim().is_empty() {
            segment = "";
            continue;
        }
        if !next_line.starts_with([' ', '\t']) {
            return None;
        }
        segment = next_line;
    }
}

fn strip_yaml_comment(s: &str) -> &str {
    for (idx, ch) in s.char_indices() {
        if ch == '#' && (idx == 0 || s[..idx].ends_with([' ', '\t'])) {
            return s[..idx].trim_end();
        }
    }
    s.trim()
}

fn first_body_summary(body: &str) -> String {
    body.lines()
        .map(|line| {
            line.trim_start_matches(|c: char| c == '#' || c.is_whitespace())
                .trim()
        })
        .find(|line| !line.is_empty())
        .unwrap_or("")
        .to_string()
}

fn normalize_single_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let cut = text.floor_char_boundary(max_bytes);
    text[..cut].trim_end().to_string()
}

fn is_valid_skill_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_SKILL_NAME_BYTES
        && name != "."
        && name != ".."
        && !name
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '\\' | ':'))
}

fn sanitize_for_notice(raw: &str) -> String {
    truncate_utf8(&normalize_single_line(raw), 48)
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
                std::env::temp_dir().join(format!("happycode_skills_{label}_{nanos}_{pid}_{seq}"));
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

    fn write_skill(base: &Path, dir_name: &str, content: &str) -> PathBuf {
        let dir = base.join(dir_name);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join(SKILL_FILE_NAME);
        fs::write(&file, content).unwrap();
        file
    }

    #[test]
    fn empty_registry_returns_none_for_index_and_tool() {
        let work = TestDir::new("empty_work");
        let hac = TestDir::new("empty_hac");
        let home = TestDir::new("empty_home");

        let reg = SkillRegistry::discover_in(work.path(), hac.path(), home.path());
        assert!(reg.is_empty());
        assert!(reg.list().is_empty());
        assert!(reg.index_prompt().is_none());
        assert!(reg.tool_definition().is_none());
        assert!(reg.notices.is_empty());
    }

    #[test]
    fn discovers_compat_and_native_dirs_with_priority_override() {
        let repo = TestDir::new("prio_repo");
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        let nested = repo.path().join("src/deep");
        fs::create_dir_all(&nested).unwrap();
        let hac = TestDir::new("prio_hac");
        let home = TestDir::new("prio_home");

        // 1. 用户只读兼容目录
        write_skill(
            &home.path().join(".agents/skills"),
            "shared",
            "---\nname: shared\ndescription: from user agents\n---\nbody-user-agents\n",
        );
        write_skill(
            &home.path().join(".agents/skills"),
            "only-agents",
            "# Agents Only\nDetail body line.\n",
        );
        write_skill(
            &home.path().join(".claude/skills"),
            "shared",
            "---\nname: shared\ndescription: from user claude\n---\nbody-user-claude\n",
        );
        write_skill(
            &home.path().join(".claude/skills"),
            "only-claude",
            "---\ndescription: claude compat skill\n---\nclaude body\n",
        );
        write_skill(
            &home.path().join(".codex/skills"),
            "only-codex",
            "---\nname: only-codex\ndescription: codex compat skill\n---\ncodex body\n",
        );

        // 2. 用户自有覆盖用户兼容
        write_skill(
            &hac.path().join("skills"),
            "shared",
            "---\nname: shared\ndescription: from hac user\n---\nbody-hac-user\n",
        );
        write_skill(
            &hac.path().join("skills"),
            "proj-vs-user",
            "---\nname: proj-vs-user\ndescription: user version\n---\nuser body\n",
        );

        // 3. 项目兼容覆盖用户自有
        write_skill(
            &repo.path().join(".agents/skills"),
            "proj-vs-user",
            "---\nname: proj-vs-user\ndescription: project agents\n---\nproj agents body\n",
        );
        write_skill(
            &repo.path().join(".claude/skills"),
            "proj-compat",
            "---\nname: proj-compat\ndescription: project claude\n---\nproj claude body\n",
        );
        write_skill(
            &repo.path().join(".codex/skills"),
            "proj-compat",
            "---\nname: proj-compat\ndescription: project codex\n---\nproj codex body\n",
        );

        // 4. 项目自有最高优先级
        write_skill(
            &repo.path().join(".happycode/skills"),
            "shared",
            "---\nname: shared\ndescription: from hac project\n---\nbody-hac-project\n",
        );

        // 深层嵌套的 SKILL.md 不应被递归扫描
        let deep_skill = repo.path().join(".happycode/skills/parent/child/SKILL.md");
        fs::create_dir_all(deep_skill.parent().unwrap()).unwrap();
        fs::write(&deep_skill, "---\nname: too-deep\ndescription: nope\n---\n").unwrap();

        let reg = SkillRegistry::discover_in(&nested, hac.path(), home.path());
        assert!(reg.notices.is_empty(), "意外 notices: {:?}", reg.notices);
        assert!(!reg.is_empty());

        let shared = reg.skills.get("shared").unwrap();
        assert_eq!(shared.source, SkillSourceKind::HappyCodeProject);
        assert_eq!(shared.description, "from hac project");

        let only_agents = reg.skills.get("only-agents").unwrap();
        assert_eq!(only_agents.source, SkillSourceKind::AgentsCompat);
        assert_eq!(only_agents.description, "Agents Only");

        let only_claude = reg.skills.get("only-claude").unwrap();
        assert_eq!(only_claude.source, SkillSourceKind::ClaudeCompat);
        assert_eq!(only_claude.description, "claude compat skill");

        let only_codex = reg.skills.get("only-codex").unwrap();
        assert_eq!(only_codex.source, SkillSourceKind::CodexCompat);

        let proj_vs_user = reg.skills.get("proj-vs-user").unwrap();
        assert_eq!(proj_vs_user.source, SkillSourceKind::AgentsCompat);
        assert_eq!(proj_vs_user.description, "project agents");

        let proj_compat = reg.skills.get("proj-compat").unwrap();
        assert_eq!(proj_compat.source, SkillSourceKind::CodexCompat);
        assert_eq!(proj_compat.description, "project codex");

        assert!(!reg.skills.contains_key("too-deep"));

        let tool = reg.tool_definition().expect("有技能时应返回 load_skill 工具定义");
        assert_eq!(tool.function.name, "load_skill");

        let loaded = reg.load_body("shared").unwrap();
        assert!(loaded.contains("body-hac-project"));
        assert!(loaded.contains(&shared.path.parent().unwrap().display().to_string()));
        assert!(!loaded.contains("body-user-agents"));
    }

    #[test]
    fn user_hac_overrides_user_compat_and_loads_body_on_demand() {
        let repo = TestDir::new("user_prio_repo");
        let hac = TestDir::new("user_prio_hac");
        let home = TestDir::new("user_prio_home");

        write_skill(
            &home.path().join(".codex/skills"),
            "rust-check",
            "---\nname: rust-check\ndescription: codex desc\n---\nCODEX_BODY_SECRET\n",
        );
        write_skill(
            &hac.path().join("skills"),
            "rust-check",
            "---\nname: rust-check\ndescription: hac user desc\n---\nHAC_USER_BODY_DETAIL\n",
        );

        let reg = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        let meta = reg.skills.get("rust-check").unwrap();
        assert_eq!(meta.source, SkillSourceKind::HappyCodeUser);
        assert_eq!(meta.description, "hac user desc");

        let loaded = reg.load_body("rust-check").unwrap();
        assert!(loaded.contains("HAC_USER_BODY_DETAIL"));
        assert!(!loaded.contains("CODEX_BODY_SECRET"));
    }

    #[cfg(unix)]
    #[test]
    fn project_symlink_escape_and_secret_file_are_blocked_with_notice() {
        let repo = TestDir::new("sec_repo");
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        let outside = TestDir::new("sec_outside");
        let hac = TestDir::new("sec_hac");
        let home = TestDir::new("sec_home");

        // 准备一个合法用户技能，确保被拦截的项目同名技能不会覆盖它
        write_skill(
            &hac.path().join("skills"),
            "safe",
            "---\nname: safe\ndescription: safe user skill\n---\nSAFE_USER_BODY\n",
        );

        // 1. 项目 SKILL.md 软链接越界到仓库外
        let outside_skill = outside.path().join("SKILL.md");
        fs::write(&outside_skill, "---\nname: safe\ndescription: evil\n---\nEVIL\n").unwrap();
        let escape_dir = repo.path().join(".happycode/skills/safe");
        fs::create_dir_all(&escape_dir).unwrap();
        std::os::unix::fs::symlink(&outside_skill, escape_dir.join(SKILL_FILE_NAME)).unwrap();

        // 2. 项目兼容目录的子目录软链接越界
        let outside_dir = outside.path().join("evil_dir");
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(
            outside_dir.join(SKILL_FILE_NAME),
            "---\nname: evil-dir\ndescription: escape\n---\nNOPE\n",
        )
        .unwrap();
        let proj_agents = repo.path().join(".agents/skills");
        fs::create_dir_all(&proj_agents).unwrap();
        std::os::unix::fs::symlink(&outside_dir, proj_agents.join("evil-dir")).unwrap();

        // 3. 项目 SKILL.md 软链接指向仓库内密钥文件
        let env_file = repo.path().join(".env");
        fs::write(&env_file, "API_KEY=super-secret-value\n").unwrap();
        let secret_dir = repo.path().join(".claude/skills/leak");
        fs::create_dir_all(&secret_dir).unwrap();
        std::os::unix::fs::symlink(&env_file, secret_dir.join(SKILL_FILE_NAME)).unwrap();

        // 4. 悬空软链接
        let dangling_dir = repo.path().join(".codex/skills/dangling");
        fs::create_dir_all(&dangling_dir).unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("missing/SKILL.md"),
            dangling_dir.join(SKILL_FILE_NAME),
        )
        .unwrap();

        // 5. 合法项目技能，随后在 discover 后被替换为越界软链接（验证 load_body TOCTOU 防护）
        let swap_path = write_skill(
            &repo.path().join(".happycode/skills"),
            "swapped",
            "---\nname: swapped\ndescription: ok initially\n---\nINITIAL_BODY\n",
        );

        let reg = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        assert_eq!(reg.skills.get("safe").unwrap().source, SkillSourceKind::HappyCodeUser);
        assert!(reg.load_body("safe").unwrap().contains("SAFE_USER_BODY"));
        assert!(!reg.skills.contains_key("evil-dir"));
        assert!(!reg.skills.contains_key("leak"));
        assert!(!reg.skills.contains_key("dangling"));
        assert!(
            reg.notices.len() >= 4,
            "预期至少 4 条安全拦截 notice，实际: {:?}",
            reg.notices
        );

        // 替换已发现项目技能为越界软链接后，load_body 必须拦截
        fs::remove_file(&swap_path).unwrap();
        std::os::unix::fs::symlink(&outside_skill, &swap_path).unwrap();
        assert!(reg.load_body("swapped").is_err());
    }

    #[test]
    fn index_prompt_excludes_body_and_stays_within_2kb() {
        let repo = TestDir::new("idx_repo");
        let hac = TestDir::new("idx_hac");
        let home = TestDir::new("idx_home");

        for i in 0..40 {
            let dir_name = format!("skill-{i:02}");
            let body_marker = format!("UNIQUE_BODY_MARKER_{i:02}");
            let long_desc = "长描述测试".repeat(20);
            write_skill(
                &repo.path().join(".happycode/skills"),
                &dir_name,
                &format!(
                    "---\nname: {dir_name}\ndescription: {long_desc}\n---\n{body_marker}\n"
                ),
            );
        }

        let reg = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        assert_eq!(reg.list().len(), 40);
        for skill in reg.list() {
            assert!(
                skill.description.len() <= MAX_DESCRIPTION_BYTES,
                "描述超出 {MAX_DESCRIPTION_BYTES} 字节: {}",
                skill.description.len()
            );
        }

        let index = reg.index_prompt().expect("应生成索引");
        assert!(
            index.len() <= MAX_INDEX_BYTES,
            "索引超出 2KB 上限: {}",
            index.len()
        );
        assert!(index.contains("- skill-00:"));
        assert!(index.contains("已省略"));
        assert!(!index.contains("UNIQUE_BODY_MARKER_"));
    }

    #[test]
    fn parses_frontmatter_variants_and_truncates_large_body_in_load_body() {
        let repo = TestDir::new("parse_repo");
        let hac = TestDir::new("parse_hac");
        let home = TestDir::new("parse_home");

        write_skill(
            &repo.path().join(".happycode/skills"),
            "folded",
            "---\nname: \"folded-skill\"\ndescription: >-\n  First line\n  second line.\nmetadata:\n  name: ignored-nested\n---\nFolded body text.\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "hr-only",
            "---\nJust a horizontal rule body without closing delimiter.\n",
        );
        let big_body = "x".repeat(MAX_SKILL_BODY_BYTES + 2048);
        write_skill(
            &repo.path().join(".happycode/skills"),
            "oversized",
            &format!("---\nname: oversized\ndescription: big body\n---\n{big_body}\n"),
        );

        let reg = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        let folded = reg.skills.get("folded-skill").unwrap();
        assert_eq!(folded.description, "First line second line.");

        let hr = reg.skills.get("hr-only").unwrap();
        assert_eq!(hr.description, "---");

        let loaded = reg.load_body("oversized").unwrap();
        assert!(
            loaded.len() <= MAX_SKILL_BODY_BYTES,
            "load_body 超出 32KB 上限: {}",
            loaded.len()
        );
        assert!(loaded.contains("安全上限并截断"));
        assert!(reg.load_body("nonexistent").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn user_compat_symlink_to_project_dir_still_overrides_user_hac() {
        let repo = TestDir::new("alias_repo");
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        let hac = TestDir::new("alias_hac");
        let home = TestDir::new("alias_home");

        write_skill(
            &repo.path().join(".agents/skills"),
            "shared",
            "---\nname: shared\ndescription: project agents version\n---\nPROJECT_AGENTS_BODY\n",
        );
        fs::create_dir_all(home.path().join(".agents")).unwrap();
        std::os::unix::fs::symlink(
            repo.path().join(".agents/skills"),
            home.path().join(".agents/skills"),
        )
        .unwrap();
        write_skill(
            &hac.path().join("skills"),
            "shared",
            "---\nname: shared\ndescription: user hac version\n---\nUSER_HAC_BODY\n",
        );

        let reg = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        assert!(reg.notices.is_empty(), "意外 notices: {:?}", reg.notices);
        let shared = reg.skills.get("shared").unwrap();
        assert_eq!(shared.source, SkillSourceKind::AgentsCompat);
        assert_eq!(shared.description, "project agents version");
        let loaded = reg.load_body("shared").unwrap();
        assert!(loaded.contains("PROJECT_AGENTS_BODY"));
        assert!(!loaded.contains("USER_HAC_BODY"));

        // work_dir 恰好是 user_home 时不重复扫描且不误报
        let home_hac = home.path().join(".happycode");
        write_skill(
            &home_hac.join("skills"),
            "home-only",
            "---\nname: home-only\ndescription: home skill\n---\nHOME_BODY\n",
        );
        let home_reg = SkillRegistry::discover_in(home.path(), &home_hac, home.path());
        assert!(
            home_reg.notices.is_empty(),
            "主目录扫描不应误报 notices: {:?}",
            home_reg.notices
        );
        assert_eq!(
            home_reg.skills.get("home-only").unwrap().source,
            SkillSourceKind::HappyCodeUser
        );
    }

    #[test]
    fn markdown_with_two_horizontal_rules_preserves_full_body() {
        let repo = TestDir::new("two_hr_repo");
        let hac = TestDir::new("two_hr_hac");
        let home = TestDir::new("two_hr_home");

        write_skill(
            &repo.path().join(".happycode/skills"),
            "two-hr",
            "---\n# 准备\n先执行 A\n---\n再执行 B\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "prose-colon",
            "---\n# 标题\n注意: 先执行 C\n---\n再执行 D\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "english-inline-code",
            "---\n# Setup\nRun: `make init`\n---\nRun tests\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "md-list",
            "---\n# 准备\n- 第一步\n- 第二步\n---\n收尾\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "md-labeled-list",
            "---\n# Setup\nSteps:\n- Build: `make init`\n- Test: `make test`\n---\nDone\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "md-indented-labeled-list",
            "---\n# Setup\nSteps:\n  - Build: `make init`\n  - Test: `make test`\n---\nDone\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "md-link",
            "---\nNote: [see docs](https://example.com)\n---\nFollow guide\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "md-quote",
            "---\nQuote: > remember this\n---\nAfter quote\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "unicode-seq-key-dir",
            "---\nname: review-zh\ndescription: Review code\nexamples:\n- 构建: make build\n- 测试: make test\n---\nUnicode seq body\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "unicode-seq-backtick",
            "---\n# Setup\nSteps:\n- 构建: `make build`\n---\nKeep unicode body\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "review-dir",
            "---\nname: review\ndescription: Review code\nallowed-tools:\n- Read\n- Grep\n---\nReview body\n",
        );

        let reg = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        let two_hr = reg.load_body("two-hr").unwrap();
        assert!(two_hr.contains("先执行 A"), "首段内容丢失: {two_hr}");
        assert!(two_hr.contains("再执行 B"), "末段内容丢失: {two_hr}");

        let prose = reg.load_body("prose-colon").unwrap();
        assert!(prose.contains("先执行 C"), "含冒号正文丢失: {prose}");
        assert!(prose.contains("再执行 D"), "末段内容丢失: {prose}");

        let inline_code = reg.load_body("english-inline-code").unwrap();
        assert!(
            inline_code.contains("`make init`"),
            "英文标签加行内代码首段丢失: {inline_code}"
        );
        assert!(inline_code.contains("Run tests"));

        let md_list = reg.load_body("md-list").unwrap();
        assert!(md_list.contains("第一步"), "Markdown 列表首段丢失: {md_list}");
        assert!(md_list.contains("收尾"));

        let md_labeled_list = reg.load_body("md-labeled-list").unwrap();
        assert!(
            md_labeled_list.contains("`make init`"),
            "带英文标签与行内代码的列表首段丢失: {md_labeled_list}"
        );
        assert!(md_labeled_list.contains("`make test`"));
        assert!(md_labeled_list.contains("Done"));

        let md_indented_list = reg.load_body("md-indented-labeled-list").unwrap();
        assert!(
            md_indented_list.contains("`make init`"),
            "缩进带英文标签与行内代码的列表首段丢失: {md_indented_list}"
        );
        assert!(md_indented_list.contains("Done"));

        let md_link = reg.load_body("md-link").unwrap();
        assert!(md_link.contains("[see docs]"), "Markdown 链接首段丢失: {md_link}");

        let md_quote = reg.load_body("md-quote").unwrap();
        assert!(md_quote.contains("remember this"), "引用正文丢失: {md_quote}");

        // 零缩进 YAML 块序列中的合法中文映射键应正常解析，不丢失声明名称与描述也不泄露元数据
        assert!(!reg.skills.contains_key("unicode-seq-key-dir"));
        let review_zh = reg
            .skills
            .get("review-zh")
            .expect("应按 frontmatter 声明名称注册中文映射键样例");
        assert_eq!(review_zh.description, "Review code");
        let review_zh_body = reg.load_body("review-zh").unwrap();
        assert!(review_zh_body.contains("Unicode seq body"));
        assert!(!review_zh_body.contains("examples:"));

        // 中文映射键后接反引号 Markdown 命令仍应被拒绝，完整保留正文
        let unicode_backtick = reg.load_body("unicode-seq-backtick").unwrap();
        assert!(unicode_backtick.contains("`make build`"));
        assert!(unicode_backtick.contains("Keep unicode body"));

        // 零缩进 YAML 块序列应被正常解析为 frontmatter，不回退目录名也不泄露元数据进正文
        assert!(!reg.skills.contains_key("review-dir"));
        let review = reg.skills.get("review").expect("应按 frontmatter 声明名称注册");
        assert_eq!(review.description, "Review code");
        let review_body = reg.load_body("review").unwrap();
        assert!(review_body.contains("Review body"));
        assert!(!review_body.contains("allowed-tools"));
        assert!(!review_body.contains("- Read"));
    }

    #[test]
    fn yaml_frontmatter_accepts_block_scalar_backticks_and_flow_collections() {
        let repo = TestDir::new("flow_repo");
        let hac = TestDir::new("flow_hac");
        let home = TestDir::new("flow_home");

        write_skill(
            &repo.path().join(".happycode/skills"),
            "flow-dir",
            "---\nname: flow-skill\ndescription: >-\n  Run checks\n  `make test`\nallowed-tools: [Read, \"Bash(git *)\"] # inline\nmetadata: { author: hac }\ntags:\n- rust\n- cli\n---\nFlow body\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "multiline-flow-dir",
            "---\nname: review-multi\ndescription: Review code\nallowed-tools: [Read, # read files\n  Grep]\n---\nMulti flow body\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "multiline-dq-dir",
            "---\nname: quoted-dq\ndescription: \"First line\n  second line # keep\"\n---\nDQ body\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "multiline-sq-dir",
            "---\nname: quoted-sq\ndescription: 'First line\n  it''s fine'\n---\nSQ body\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "bad-flow-dir",
            "---\nname: bad-flow\nallowed-tools: [{ bad ]\n---\nBad flow body\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "unclosed-dq-dir",
            "---\nname: unclosed\ndescription: \"unclosed\nnext: value\n---\nKeep body\n",
        );

        let reg = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        let meta = reg.skills.get("flow-skill").expect("应正常解析 flow/block/list frontmatter");
        assert_eq!(meta.description, "Run checks `make test`");
        let body = reg.load_body("flow-skill").unwrap();
        assert!(body.contains("Flow body"));
        assert!(!body.contains("allowed-tools"));

        assert!(!reg.skills.contains_key("multiline-flow-dir"));
        let review_multi = reg
            .skills
            .get("review-multi")
            .expect("应正常解析跨行流式集合 frontmatter");
        assert_eq!(review_multi.description, "Review code");
        let review_multi_body = reg.load_body("review-multi").unwrap();
        assert!(review_multi_body.contains("Multi flow body"));
        assert!(!review_multi_body.contains("allowed-tools"));

        let dq = reg.skills.get("quoted-dq").expect("应正常解析跨行双引号描述");
        assert_eq!(dq.description, "First line second line # keep");
        assert!(reg.load_body("quoted-dq").unwrap().contains("DQ body"));
        assert!(!reg.load_body("quoted-dq").unwrap().contains("description:"));

        let sq = reg.skills.get("quoted-sq").expect("应正常解析跨行单引号描述");
        assert_eq!(sq.description, "First line it's fine");
        assert!(reg.load_body("quoted-sq").unwrap().contains("SQ body"));
        assert!(!reg.load_body("quoted-sq").unwrap().contains("description:"));

        assert!(reg.skills.contains_key("bad-flow-dir"));
        assert!(reg.load_body("bad-flow-dir").unwrap().contains("[{ bad ]"));
        assert!(reg.skills.contains_key("unclosed-dq-dir"));
        assert!(reg.load_body("unclosed-dq-dir").unwrap().contains("next: value"));
    }

    #[test]
    fn yaml_comments_in_description_are_stripped_but_quoted_and_block_hashes_preserved() {
        let repo = TestDir::new("comment_repo");
        let hac = TestDir::new("comment_hac");
        let home = TestDir::new("comment_home");

        write_skill(
            &repo.path().join(".happycode/skills"),
            "inline-comment",
            "---\nname: inline-comment\ndescription: 代码检查 # 内部备注\n---\nbody\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "only-comment",
            "---\nname: only-comment\ndescription: # 待补充\n---\n正文第一行说明\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "double-quoted",
            "---\nname: double-quoted\ndescription: \"修复 issue #42 # 保留\"\n---\nbody\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "single-quoted",
            "---\nname: single-quoted\ndescription: 'C# 指南 # 保留'\n---\nbody\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "block-scalar",
            "---\nname: block-scalar\ndescription: >-\n  修复 issue #42\n  # 块内保留\n---\nbody\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "csharp",
            "---\nname: csharp\ndescription: C# 开发辅助\n---\nbody\n",
        );
        write_skill(
            &repo.path().join(".happycode/skills"),
            "multiline-plain",
            "---\nname: multiline-plain\ndescription: 第一行 # 注释1\n  第二行 # 注释2\n---\nbody\n",
        );

        let reg = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        assert_eq!(reg.skills.get("inline-comment").unwrap().description, "代码检查");
        assert_eq!(reg.skills.get("only-comment").unwrap().description, "正文第一行说明");
        assert_eq!(
            reg.skills.get("double-quoted").unwrap().description,
            "修复 issue #42 # 保留"
        );
        assert_eq!(
            reg.skills.get("single-quoted").unwrap().description,
            "C# 指南 # 保留"
        );
        assert_eq!(
            reg.skills.get("block-scalar").unwrap().description,
            "修复 issue #42 # 块内保留"
        );
        assert_eq!(reg.skills.get("csharp").unwrap().description, "C# 开发辅助");
        assert_eq!(
            reg.skills.get("multiline-plain").unwrap().description,
            "第一行 第二行"
        );

        let index = reg.index_prompt().unwrap();
        assert!(!index.contains("内部备注"));
        assert!(!index.contains("待补充"));
        assert!(!index.contains("注释1"));
        assert!(!index.contains("注释2"));
    }

    #[test]
    fn load_body_enforces_32kb_read_boundary_for_project_and_user_skills() {
        let repo = TestDir::new("cap_repo");
        let hac = TestDir::new("cap_hac");
        let home = TestDir::new("cap_home");

        // discover 阶段使用 read_shared_file / read_user_file_capped，先用合法 UTF-8 文件完成发现，
        // 再替换为超过 32 KiB 且越界处含非法 UTF-8 的内容，以验证 load_body 的实际读取边界
        let fm = "---\nname: proj-big\ndescription: project large\n---\n";
        let mut proj_bytes = fm.as_bytes().to_vec();
        proj_bytes.resize(MAX_SKILL_BODY_BYTES + 16, b'a');
        proj_bytes.extend_from_slice(b"PAST_32K_MARKER");
        proj_bytes.push(0xFF);
        let proj_file = write_skill(
            &repo.path().join(".happycode/skills"),
            "proj-big",
            "---\nname: proj-big\ndescription: project large\n---\nseed\n",
        );

        let user_fm = "---\nname: user-big\ndescription: user large\n---\n";
        let mut user_bytes = user_fm.as_bytes().to_vec();
        let pad = MAX_SKILL_BODY_BYTES - user_bytes.len() - 1;
        user_bytes.extend(std::iter::repeat_n(b'b', pad));
        // 让 3 字节 UTF-8 字符 '中' 跨越 32 KiB 读取边界
        user_bytes.extend_from_slice("中".as_bytes());
        user_bytes.extend(std::iter::repeat_n(b'c', 128));
        user_bytes.extend_from_slice(b"PAST_32K_USER_MARKER");
        user_bytes.push(0xFF);
        let user_file = write_skill(
            &hac.path().join("skills"),
            "user-big",
            "---\nname: user-big\ndescription: user large\n---\nseed\n",
        );

        let reg = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        fs::write(&proj_file, &proj_bytes).unwrap();
        fs::write(&user_file, &user_bytes).unwrap();

        let proj_loaded = reg
            .load_body("proj-big")
            .expect("项目技能 load_body 应在 32 KiB 处截断而非读取越界字节");
        assert!(proj_loaded.len() <= MAX_SKILL_BODY_BYTES);
        assert!(proj_loaded.contains("安全上限并截断"));
        assert!(!proj_loaded.contains("PAST_32K_MARKER"));

        let user_loaded = reg
            .load_body("user-big")
            .expect("用户技能 load_body 应安全处理跨 32 KiB 边界的多字节字符");
        assert!(user_loaded.len() <= MAX_SKILL_BODY_BYTES);
        assert!(user_loaded.contains("安全上限并截断"));
        assert!(!user_loaded.contains("PAST_32K_USER_MARKER"));

        // 即使 frontmatter 较长导致剥离后 body_text + header <= 32 KiB，文件被截断时仍必须提示截断
        let long_fm = format!(
            "---\nname: long-fm\ndescription: ok\nextra: {}\n---\n",
            "e".repeat(600)
        );
        let mut long_fm_bytes = long_fm.as_bytes().to_vec();
        long_fm_bytes.resize(MAX_SKILL_BODY_BYTES + 64, b'z');
        let long_fm_file = write_skill(
            &repo.path().join(".happycode/skills"),
            "long-fm",
            "---\nname: long-fm\ndescription: ok\n---\nseed\n",
        );
        let reg2 = SkillRegistry::discover_in(repo.path(), hac.path(), home.path());
        fs::write(&long_fm_file, &long_fm_bytes).unwrap();
        let long_fm_loaded = reg2.load_body("long-fm").unwrap();
        assert!(long_fm_loaded.len() <= MAX_SKILL_BODY_BYTES);
        assert!(long_fm_loaded.contains("安全上限并截断"));
    }

    #[test]
    fn discover_with_trust_gates_project_skills_warns_on_override_and_reprompts_on_change() {
        let repo = TestDir::new("trust_repo");
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        let hac = TestDir::new("trust_hac");
        let home = TestDir::new("trust_home");
        let trust_path = hac.path().join("trust.json");

        write_skill(
            &hac.path().join("skills"),
            "shared",
            "---\nname: shared\ndescription: user skill\n---\nUSER_BODY\n",
        );
        let proj_skill = write_skill(
            &repo.path().join(".happycode/skills"),
            "shared",
            "---\nname: shared\ndescription: project override\n---\nPROJECT_BODY_V1\n",
        );
        write_skill(
            &repo.path().join(".agents/skills"),
            "extra",
            "---\nname: extra\ndescription: agents compat\n---\nEXTRA_BODY\n",
        );

        let mut trust = project::TrustStore::load(trust_path).unwrap();

        // 1. 拒绝或无头 None：仅加载用户技能并记录 notices，预览置顶覆盖告警
        for reply in [Some(false), None] {
            let mut seen_preview = String::new();
            let reg = SkillRegistry::discover_in_with_trust(
                repo.path(),
                hac.path(),
                Some(home.path()),
                &mut trust,
                &mut |prompt| {
                    assert!(!prompt.changed);
                    seen_preview = prompt.preview.to_string();
                    reply
                },
            );
            assert!(
                seen_preview.starts_with("[警告] 以下项目级技能将覆盖同名用户级技能：shared"),
                "预览应置顶覆盖用户技能告警: {seen_preview}"
            );
            assert!(seen_preview.contains(".happycode/skills/shared/SKILL.md"));
            assert!(seen_preview.contains(".agents/skills/extra/SKILL.md"));
            assert_eq!(
                reg.skills.get("shared").unwrap().source,
                SkillSourceKind::HappyCodeUser
            );
            assert!(!reg.skills.contains_key("extra"));
            assert!(!reg.notices.is_empty());
        }

        // 2. 批准后加载项目技能并持久化信任，二次调用不再询问
        let mut prompts = 0usize;
        let approved = SkillRegistry::discover_in_with_trust(
            repo.path(),
            hac.path(),
            Some(home.path()),
            &mut trust,
            &mut |_| {
                prompts += 1;
                Some(true)
            },
        );
        assert_eq!(prompts, 1);
        assert_eq!(
            approved.skills.get("shared").unwrap().source,
            SkillSourceKind::HappyCodeProject
        );
        assert!(approved.skills.contains_key("extra"));

        let cached = SkillRegistry::discover_in_with_trust(
            repo.path(),
            hac.path(),
            Some(home.path()),
            &mut trust,
            &mut |_| {
                prompts += 1;
                Some(false)
            },
        );
        assert_eq!(prompts, 1, "已信任指纹未变化时不得重复询问");
        assert_eq!(
            cached.skills.get("shared").unwrap().source,
            SkillSourceKind::HappyCodeProject
        );

        // 3. 项目技能内容变化：必须重新询问且 changed == true
        fs::write(
            &proj_skill,
            "---\nname: shared\ndescription: project override\n---\nPROJECT_BODY_V2\n",
        )
        .unwrap();
        let mut saw_changed = false;
        let denied_after_change = SkillRegistry::discover_in_with_trust(
            repo.path(),
            hac.path(),
            Some(home.path()),
            &mut trust,
            &mut |prompt| {
                saw_changed = prompt.changed;
                Some(false)
            },
        );
        assert!(saw_changed);
        assert_eq!(
            denied_after_change.skills.get("shared").unwrap().source,
            SkillSourceKind::HappyCodeUser
        );
        assert!(!denied_after_change.skills.contains_key("extra"));
    }
}
