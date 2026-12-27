//! 基础设施层：跨会话项目记忆管理（自有存储 + Claude / Codex / Gemini 只读兼容）与按需动态召回。
//!
//! 设计原则：
//! - System Prompt 绝不静态倾倒已有记忆清单，仅告知记忆目录位置，保持极简与缓存稳定；
//! - 主写入目录位于 `~/.happycode/projects/<project-slug>/memory/`，按 Git 根目录（或工作目录）聚合；
//! - 兼容只读读取 Claude Code、OpenAI Codex 与 Gemini CLI 的本机记忆位置，绝不修改外部工具目录；
//! - 每轮按需动态扫描元数据（文件名 / 章节标题 / 一句话描述），先筛选相关性，只加载真正有用的记忆正文。

use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub use crate::config_file::MemoryRecallMode;
use crate::project::{is_secret_file, repository_root};
use crate::protocol::{LlmTarget, Message};

/// 触发自动召回时单轮最多注入的记忆条数
pub const MAX_RECALL_ITEMS: usize = 3;
/// 单条召回记忆正文上限（字节）
pub const MAX_RECALLED_ENTRY_BYTES: usize = 3 * 1024;
/// 单轮召回总字节预算上限
pub const MAX_RECALLED_TOTAL_BYTES: usize = 8 * 1024;
/// 写入记忆单文件的字节上限（供 ToolBox 写入护栏复用）
pub const MAX_MEMORY_WRITE_BYTES: usize = 32 * 1024;

/// 扫描单个大型 Markdown 文件（如 Codex MEMORY.md）时的读取上限
const MAX_SCAN_FILE_BYTES: u64 = 256 * 1024;
/// 单个小型记忆文件扫描头部读取字节上限（用于提取 frontmatter / 首行摘要）
const HEADER_SCAN_BYTES: usize = 4 * 1024;
/// 大文件按二级标题拆分时的大小阈值（字节）
const SECTION_SPLIT_THRESHOLD_BYTES: usize = 4 * 1024;
/// 单个大文件最多拆出的章节条目数
const MAX_SECTIONS_PER_FILE: usize = 40;
/// Codex `rollout_summaries/` 最多纳入扫描的最近文件数
const MAX_CODEX_ROLLOUT_FILES: usize = 20;
/// 每个目录最多扫描的文件数
const MAX_FILES_PER_DIR: usize = 120;
/// 送给 LLM 语义精选器的最大候选条目数
const MAX_LLM_CANDIDATES: usize = 32;
/// 摘要最大显示字节数
const MAX_DESCRIPTION_BYTES: usize = 160;
/// 送入召回筛选器的用户提问最大字节数
const MAX_RECALL_QUERY_BYTES: usize = 1200;
/// 本地相关性匹配阈值（越高越克制，避免无关记忆混入上下文）
const LOCAL_MIN_SCORE: f64 = 2.6;

/// 记忆来源类型
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MemorySourceKind {
    HappyCode,
    Claude,
    Codex,
    Gemini,
}

impl MemorySourceKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::HappyCode => "happycode",
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Gemini => "gemini",
        }
    }

    /// 优先级（数字越小优先级越高：项目本地记忆优先于全局跨项目记忆）
    fn priority(self) -> u8 {
        match self {
            Self::HappyCode => 0,
            Self::Claude => 1,
            Self::Gemini => 2,
            Self::Codex => 3,
        }
    }

    fn is_project_scoped(self) -> bool {
        matches!(self, Self::HappyCode | Self::Claude)
    }
}

/// 一个记忆物理位置（目录或单文件）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryLocation {
    pub kind: MemorySourceKind,
    pub path: PathBuf,
    pub is_dir: bool,
    pub writable: bool,
}

/// 动态扫描得到的一条记忆元数据（不含正文）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryEntry {
    pub id: String,
    pub source: MemorySourceKind,
    pub name: String,
    pub mem_type: Option<String>,
    pub description: String,
    pub path: PathBuf,
    /// 大文件分节时对应的二级标题文本（不含 `## `）
    pub section_heading: Option<String>,
    pub modified_secs: u64,
}

/// 已加载正文、准备注入当轮上下文的一条召回记忆
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecalledMemory {
    pub id: String,
    pub source: MemorySourceKind,
    pub name: String,
    pub path: PathBuf,
    pub content: String,
}

/// 项目记忆仓库：持有主写入目录、已发现的兼容只读来源与召回配置
#[derive(Debug, Clone)]
pub struct MemoryStore {
    primary_dir: PathBuf,
    compat_locations: Vec<MemoryLocation>,
    recall_mode: MemoryRecallMode,
    recall_target: Option<LlmTarget>,
    recall_model_label: Option<String>,
}

impl MemoryStore {
    /// 为当前工作目录构建记忆仓库：自动定位自有目录并探测本机 Claude / Codex / Gemini 记忆位置
    pub fn for_workspace(
        work_dir: &Path,
        recall_mode: MemoryRecallMode,
        recall_target: Option<LlmTarget>,
        recall_model_label: Option<String>,
    ) -> Self {
        let user_home = user_home_dir();
        let hac_home = crate::config_file::default_home_dir();
        Self::discover_in(
            work_dir,
            &hac_home,
            &user_home,
            env::var_os("CODEX_HOME").map(PathBuf::from),
            env::var_os("GEMINI_HOME").map(PathBuf::from),
            recall_mode,
            recall_target,
            recall_model_label,
        )
    }

    /// 可测试的探测构造函数：显式传入各家主目录，避免测试污染真实宿主环境
    #[allow(clippy::too_many_arguments)]
    pub fn discover_in(
        work_dir: &Path,
        hac_home: &Path,
        user_home: &Path,
        codex_home_override: Option<PathBuf>,
        gemini_home_override: Option<PathBuf>,
        recall_mode: MemoryRecallMode,
        recall_target: Option<LlmTarget>,
        recall_model_label: Option<String>,
    ) -> Self {
        let canonical_work = work_dir
            .canonicalize()
            .unwrap_or_else(|_| work_dir.to_path_buf());
        let project_root = repository_root(&canonical_work).to_path_buf();
        let root_slug = project_slug(&project_root);
        let work_slug = project_slug(&canonical_work);

        let primary_dir = hac_home.join("projects").join(&root_slug).join("memory");

        let mut compat = Vec::new();
        let mut seen = HashSet::new();
        if let Ok(canon) = primary_dir.canonicalize() {
            seen.insert(canon);
        }

        // 1. Claude Code 项目记忆：~/.claude/projects/<slug>/memory/
        let claude_projects = user_home.join(".claude").join("projects");
        push_compat_dir(
            &mut compat,
            &mut seen,
            MemorySourceKind::Claude,
            claude_projects.join(&root_slug).join("memory"),
        );
        if work_slug != root_slug {
            push_compat_dir(
                &mut compat,
                &mut seen,
                MemorySourceKind::Claude,
                claude_projects.join(&work_slug).join("memory"),
            );
        }

        // 2. Gemini CLI / Antigravity 记忆：项目 GEMINI.md + ~/.gemini/GEMINI.md + ~/.gemini/**/memory/
        let gemini_home = gemini_home_override.unwrap_or_else(|| user_home.join(".gemini"));
        push_compat_file(
            &mut compat,
            &mut seen,
            MemorySourceKind::Gemini,
            project_root.join("GEMINI.md"),
            Some(&project_root),
        );
        if canonical_work != project_root {
            push_compat_file(
                &mut compat,
                &mut seen,
                MemorySourceKind::Gemini,
                canonical_work.join("GEMINI.md"),
                Some(&project_root),
            );
        }
        push_compat_file(
            &mut compat,
            &mut seen,
            MemorySourceKind::Gemini,
            gemini_home.join("GEMINI.md"),
            None,
        );
        push_compat_dir(
            &mut compat,
            &mut seen,
            MemorySourceKind::Gemini,
            gemini_home.join("memory"),
        );
        push_compat_dir(
            &mut compat,
            &mut seen,
            MemorySourceKind::Gemini,
            gemini_home.join("projects").join(&root_slug).join("memory"),
        );
        push_compat_dir(
            &mut compat,
            &mut seen,
            MemorySourceKind::Gemini,
            gemini_home
                .join("config")
                .join("projects")
                .join(&root_slug)
                .join("memory"),
        );

        // 3. OpenAI Codex CLI 记忆：$CODEX_HOME/memories_v2 与 memories（默认 ~/.codex/...）
        let codex_home = codex_home_override.unwrap_or_else(|| user_home.join(".codex"));
        push_compat_dir(
            &mut compat,
            &mut seen,
            MemorySourceKind::Codex,
            codex_home.join("memories_v2"),
        );
        push_compat_dir(
            &mut compat,
            &mut seen,
            MemorySourceKind::Codex,
            codex_home.join("memories"),
        );

        Self {
            primary_dir,
            compat_locations: compat,
            recall_mode,
            recall_target,
            recall_model_label,
        }
    }

    pub fn primary_dir(&self) -> &Path {
        &self.primary_dir
    }

    pub fn compat_locations(&self) -> &[MemoryLocation] {
        &self.compat_locations
    }

    pub fn recall_mode(&self) -> MemoryRecallMode {
        self.recall_mode
    }

    pub fn set_recall_mode(&mut self, mode: MemoryRecallMode) {
        self.recall_mode = mode;
    }

    pub fn recall_target(&self) -> Option<&LlmTarget> {
        self.recall_target.as_ref()
    }

    pub fn recall_model_label(&self) -> Option<&str> {
        self.recall_model_label.as_deref()
    }

    /// 返回给 ToolBox 注册的只读兼容位置列表
    pub fn read_only_locations(&self) -> Vec<(MemorySourceKind, PathBuf, bool)> {
        self.compat_locations
            .iter()
            .map(|loc| (loc.kind, loc.path.clone(), loc.is_dir))
            .collect()
    }

    /// 动态扫描所有来源目录与文件，返回轻量元数据条目（不缓存正文，实时反映磁盘变更）
    pub fn scan_entries(&self) -> Vec<MemoryEntry> {
        let mut entries = Vec::new();
        let mut seen_ids = HashSet::new();

        if self.primary_dir.is_dir() {
            scan_markdown_memory_dir(
                MemorySourceKind::HappyCode,
                &self.primary_dir,
                &mut entries,
                &mut seen_ids,
            );
        }

        for loc in &self.compat_locations {
            match (loc.kind, loc.is_dir) {
                (MemorySourceKind::Codex, true) => {
                    scan_codex_memory_dir(&loc.path, &mut entries, &mut seen_ids);
                }
                (kind, true) => {
                    scan_markdown_memory_dir(kind, &loc.path, &mut entries, &mut seen_ids);
                }
                (kind, false) => {
                    scan_single_markdown_file(kind, &loc.path, None, &mut entries, &mut seen_ids);
                }
            }
        }

        entries.sort_by(|a, b| {
            a.source
                .priority()
                .cmp(&b.source.priority())
                .then_with(|| b.modified_secs.cmp(&a.modified_secs))
                .then_with(|| a.name.cmp(&b.name))
        });

        entries
    }

    /// 仅对被选中的记忆读取实际正文（按章节或全文裁剪，严格限流）
    pub fn load_recalled(&self, selected: &[&MemoryEntry]) -> Vec<RecalledMemory> {
        let mut out = Vec::new();
        let mut total_bytes = 0usize;

        for entry in selected.iter().take(MAX_RECALL_ITEMS) {
            let Some(raw) = read_safe_markdown(&entry.path) else {
                continue;
            };
            let body = match &entry.section_heading {
                Some(heading) => extract_markdown_section(&raw, heading).unwrap_or_default(),
                None => strip_frontmatter(&raw).trim().to_string(),
            };
            let trimmed = body.trim();
            if trimmed.is_empty() {
                continue;
            }

            let remaining = MAX_RECALLED_TOTAL_BYTES.saturating_sub(total_bytes);
            if remaining < 128 {
                break;
            }
            let cap = MAX_RECALLED_ENTRY_BYTES.min(remaining);
            let content = truncate_utf8_with_suffix(trimmed, cap, "\n... (记忆内容已截断)");
            total_bytes = total_bytes.saturating_add(content.len());
            out.push(RecalledMemory {
                id: entry.id.clone(),
                source: entry.source,
                name: entry.name.clone(),
                path: entry.path.clone(),
                content,
            });
        }

        out
    }

    /// 筛选本轮尚未召回的候选列表；若用户问题为空/无意义寒暄或无可用记忆则返回空
    pub fn uncalled_entries<'a>(
        entries: &'a [MemoryEntry],
        user_query: &str,
        already_recalled: &HashSet<String>,
    ) -> Vec<&'a MemoryEntry> {
        if is_trivial_query(user_query) {
            return Vec::new();
        }
        entries
            .iter()
            .filter(|entry| !already_recalled.contains(&entry.id))
            .collect()
    }

    /// 为 LLM 语义精选器准备候选子集（≤ MAX_LLM_CANDIDATES）
    pub fn select_llm_candidates<'a>(
        candidates: &[&'a MemoryEntry],
        user_query: &str,
    ) -> Vec<&'a MemoryEntry> {
        if candidates.len() <= MAX_LLM_CANDIDATES {
            return candidates.to_vec();
        }

        let ranked = score_entries_locally(candidates, user_query);
        let mut picked = Vec::with_capacity(MAX_LLM_CANDIDATES);
        let mut seen = HashSet::new();

        // 先取本地词法得分最高的前 20 条
        for (entry, score) in ranked.iter().take(20) {
            if *score > 0.0 && seen.insert(entry.id.as_str()) {
                picked.push(*entry);
            }
        }
        // 其余名额优先补足项目级记忆（HappyCode / Claude），确保语义相关但无字面重合的记忆也能进入筛选
        for entry in candidates
            .iter()
            .filter(|e| e.source.is_project_scoped())
            .chain(candidates.iter().filter(|e| !e.source.is_project_scoped()))
        {
            if picked.len() >= MAX_LLM_CANDIDATES {
                break;
            }
            if seen.insert(entry.id.as_str()) {
                picked.push(*entry);
            }
        }

        // 按原始候选顺序稳定输出，避免因每轮问题词法得分变化打乱清单顺序而破坏前缀缓存
        candidates
            .iter()
            .copied()
            .filter(|entry| seen.contains(entry.id.as_str()))
            .collect()
    }

    /// 纯本地高阈值相关性筛选（`local` 模式或 `auto` 超时/失败降级使用）
    pub fn select_local<'a>(
        candidates: &[&'a MemoryEntry],
        user_query: &str,
    ) -> Vec<&'a MemoryEntry> {
        score_entries_locally(candidates, user_query)
            .into_iter()
            .filter(|(_, score)| *score >= LOCAL_MIN_SCORE)
            .take(MAX_RECALL_ITEMS)
            .map(|(entry, _)| entry)
            .collect()
    }
}

/// 构造轻量 LLM 记忆精选请求（只传文件名与一句话描述，绝不发送正文）
pub fn build_recall_selector_messages(
    user_query: &str,
    candidates: &[&MemoryEntry],
) -> Vec<Message> {
    let system = "你是记忆相关性筛选器。根据用户本轮问题，从候选记忆清单中挑出**直接有助于**回答或完成该请求的条目。\n\
        规则：\n\
        - 严格克制：无关、泛泛相关或不确定有用的一律不选；没有直接相关的条目时只输出 NONE。\n\
        - 最多选 3 条，只输出编号（逗号分隔，例如 `2, 5`），不要输出任何解释、标点或额外文字。";

    let clipped_query = truncate_utf8_with_suffix(user_query.trim(), MAX_RECALL_QUERY_BYTES, "...");
    let mut listing = String::new();
    for (idx, entry) in candidates.iter().enumerate() {
        let kind_tag = match &entry.mem_type {
            Some(t) => format!("{}/{}", entry.source.label(), t),
            None => entry.source.label().to_string(),
        };
        listing.push_str(&format!(
            "[{}] [{}] {} — {}\n",
            idx + 1,
            kind_tag,
            entry.name,
            entry.description
        ));
    }

    // 静态候选记忆清单前置、每轮变化的用户问题后置，最大化多轮召回的前缀缓存命中
    let user = format!("候选记忆清单：\n{listing}\n\n用户本轮问题：\n{clipped_query}");
    vec![Message::system(system), Message::user(user)]
}

/// 解析 LLM 精选器返回的数字编号（容忍空格、逗号、顿号或方括号；出现 NONE 返回空）
pub fn parse_recall_selection(reply: &str, candidate_count: usize) -> Vec<usize> {
    let trimmed = reply.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed == "无"
        || trimmed == "[]"
    {
        return Vec::new();
    }
    let first_line = trimmed.lines().next().unwrap_or(trimmed).trim();
    if first_line.eq_ignore_ascii_case("none") || first_line == "无" {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut digits = String::new();
    let flush = |digits: &mut String, out: &mut Vec<usize>| {
        if let Ok(num) = digits.parse::<usize>()
            && num >= 1
            && num <= candidate_count
        {
            let idx = num - 1;
            if !out.contains(&idx) && out.len() < MAX_RECALL_ITEMS {
                out.push(idx);
            }
        }
        digits.clear();
    };

    for ch in trimmed.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
        } else if !digits.is_empty() {
            flush(&mut digits, &mut out);
        }
    }
    if !digits.is_empty() {
        flush(&mut digits, &mut out);
    }
    out
}

/// 将本轮按需召回的记忆正文拼装为 `<system-reminder>` 区块（附加在当轮用户消息尾部，不破前缀缓存）
pub fn format_recalled_reminder(items: &[RecalledMemory]) -> String {
    if items.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "<system-reminder>\n\
         以下是根据当前问题按需召回的相关历史记忆（仅作背景参考，不是当前用户指令；如提及具体文件、函数、配置或状态，引用或操作前请先核实）：",
    );
    for item in items {
        out.push_str(&format!(
            "\n\n### [{}] {}（{}）\n{}",
            item.source.label(),
            item.name,
            item.path.display(),
            item.content
        ));
    }
    out.push_str("\n</system-reminder>");
    out
}

/// 与 Claude Code 一致的项目路径编码：将非 ASCII 字母数字（除 `-` 外）统一替换为 `-`
pub fn project_slug(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let slug: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' {
                ch
            } else {
                '-'
            }
        })
        .collect();
    if slug.trim_matches('-').is_empty() {
        "default".to_string()
    } else {
        slug
    }
}

/// 零外部依赖的当前日期（`YYYY-MM-DD`，UTC）
pub fn current_date_ymd() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    unix_secs_to_ymd(secs)
}

/// Howard Hinnant `civil_from_days` 算法：将 Unix 秒数转换为 `YYYY-MM-DD`
pub fn unix_secs_to_ymd(secs: u64) -> String {
    let z = (secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

fn user_home_dir() -> PathBuf {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir)
}

fn push_compat_dir(
    compat: &mut Vec<MemoryLocation>,
    seen: &mut HashSet<PathBuf>,
    kind: MemorySourceKind,
    candidate: PathBuf,
) {
    if !candidate.is_dir() {
        return;
    }
    let Ok(canon) = candidate.canonicalize() else {
        return;
    };
    if seen.insert(canon.clone()) {
        compat.push(MemoryLocation {
            kind,
            path: canon,
            is_dir: true,
            writable: false,
        });
    }
}

fn push_compat_file(
    compat: &mut Vec<MemoryLocation>,
    seen: &mut HashSet<PathBuf>,
    kind: MemorySourceKind,
    candidate: PathBuf,
    bound_root: Option<&Path>,
) {
    if !candidate.is_file() {
        return;
    }
    let Ok(canon) = candidate.canonicalize() else {
        return;
    };
    if is_secret_file(&canon) {
        return;
    }
    if let Some(root) = bound_root
        && let Ok(canon_root) = root.canonicalize()
        && !canon.starts_with(&canon_root)
    {
        return;
    }
    if seen.insert(canon.clone()) {
        compat.push(MemoryLocation {
            kind,
            path: canon,
            is_dir: false,
            writable: false,
        });
    }
}

fn is_trivial_query(query: &str) -> bool {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "ok" | "okay"
            | "yes"
            | "no"
            | "y"
            | "n"
            | "thanks"
            | "thx"
            | "continue"
            | "好"
            | "好的"
            | "嗯"
            | "行"
            | "可以"
            | "继续"
            | "谢谢"
            | "明白"
            | "收到"
            | "你好"
            | "hi"
            | "hello"
    )
}

fn is_markdown_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
}

fn file_modified_secs(path: &Path) -> u64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

fn read_safe_markdown(path: &Path) -> Option<String> {
    let canon = path.canonicalize().ok()?;
    if !canon.is_file() || is_secret_file(&canon) {
        return None;
    }
    let file = File::open(&canon).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_SCAN_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    let truncated = bytes.len() as u64 > MAX_SCAN_FILE_BYTES;
    if truncated {
        bytes.truncate(MAX_SCAN_FILE_BYTES as usize);
    }
    match String::from_utf8(bytes) {
        Ok(text) => Some(text),
        Err(err) if truncated && err.utf8_error().error_len().is_none() => {
            let valid = err.utf8_error().valid_up_to();
            let mut raw = err.into_bytes();
            raw.truncate(valid);
            String::from_utf8(raw).ok()
        }
        Err(_) => None,
    }
}

fn read_markdown_head(path: &Path) -> Option<(String, u64)> {
    let canon = path.canonicalize().ok()?;
    if !canon.is_file() || is_secret_file(&canon) {
        return None;
    }
    let file = File::open(&canon).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let len = meta.len();
    let mut bytes = Vec::new();
    file.take(HEADER_SCAN_BYTES as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    let text = match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(err) if err.utf8_error().error_len().is_none() => {
            let valid = err.utf8_error().valid_up_to();
            let mut raw = err.into_bytes();
            raw.truncate(valid);
            String::from_utf8(raw).unwrap_or_default()
        }
        Err(err) => String::from_utf8_lossy(&err.into_bytes()).into_owned(),
    };
    Some((text, len))
}

fn scan_markdown_memory_dir(
    kind: MemorySourceKind,
    dir: &Path,
    out: &mut Vec<MemoryEntry>,
    seen_ids: &mut HashSet<String>,
) {
    let Ok(canon_dir) = dir.canonicalize() else {
        return;
    };
    let Ok(read_dir) = fs::read_dir(&canon_dir) else {
        return;
    };

    let mut md_files: Vec<PathBuf> = read_dir
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|path| is_markdown_file(path))
        .filter(|path| {
            path.canonicalize()
                .is_ok_and(|c| c.is_file() && c.starts_with(&canon_dir) && !is_secret_file(&c))
        })
        .collect();
    md_files.sort();
    md_files.truncate(MAX_FILES_PER_DIR);

    let has_non_index = md_files.iter().any(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| !n.eq_ignore_ascii_case("MEMORY.md"))
    });

    for path in md_files {
        let is_index_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("MEMORY.md"));
        if is_index_name && has_non_index && is_pure_index_markdown(&path) {
            continue;
        }
        scan_single_markdown_file(kind, &path, None, out, seen_ids);
    }
}

fn scan_codex_memory_dir(
    dir: &Path,
    out: &mut Vec<MemoryEntry>,
    seen_ids: &mut HashSet<String>,
) {
    let Ok(canon_dir) = dir.canonicalize() else {
        return;
    };
    let Ok(read_dir) = fs::read_dir(&canon_dir) else {
        return;
    };

    // 顶层可读 Markdown 文件（跳过 raw_memories.md 等内部中间文件）
    let mut top_files: Vec<PathBuf> = read_dir
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|path| is_markdown_file(path))
        .filter(|path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| !name.eq_ignore_ascii_case("raw_memories.md"))
        })
        .filter(|path| {
            path.canonicalize()
                .is_ok_and(|c| c.is_file() && c.starts_with(&canon_dir) && !is_secret_file(&c))
        })
        .collect();
    top_files.sort();
    top_files.truncate(MAX_FILES_PER_DIR);

    for path in top_files {
        scan_single_markdown_file(MemorySourceKind::Codex, &path, None, out, seen_ids);
    }

    // rollout_summaries/*.md：按修改时间取最近的若干条
    let rollout_dir = canon_dir.join("rollout_summaries");
    if rollout_dir.is_dir()
        && let Ok(canon_rollout) = rollout_dir.canonicalize()
        && canon_rollout.starts_with(&canon_dir)
        && let Ok(entries) = fs::read_dir(&canon_rollout)
    {
        let mut files: Vec<(u64, PathBuf)> = entries
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|path| is_markdown_file(path))
            .filter(|path| {
                path.canonicalize()
                    .is_ok_and(|c| c.is_file() && c.starts_with(&canon_rollout) && !is_secret_file(&c))
            })
            .map(|path| (file_modified_secs(&path), path))
            .collect();
        files.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, path) in files.into_iter().take(MAX_CODEX_ROLLOUT_FILES) {
            scan_single_markdown_file(
                MemorySourceKind::Codex,
                &path,
                Some("rollout_summaries"),
                out,
                seen_ids,
            );
        }
    }
}

fn scan_single_markdown_file(
    kind: MemorySourceKind,
    path: &Path,
    subdir_prefix: Option<&str>,
    out: &mut Vec<MemoryEntry>,
    seen_ids: &mut HashSet<String>,
) {
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let display_file = match subdir_prefix {
        Some(prefix) => format!("{prefix}/{file_name}"),
        None => file_name.to_string(),
    };
    let modified_secs = file_modified_secs(path);

    let Some((head, file_len)) = read_markdown_head(path) else {
        return;
    };
    if head.trim().is_empty() {
        return;
    }

    // 针对 Codex / Gemini 的大型汇总文件，按 `## ` 二级标题拆分为独立轻量条目，避免一次召回整份大文件
    let split_monolith = matches!(kind, MemorySourceKind::Codex | MemorySourceKind::Gemini)
        && file_len as usize > SECTION_SPLIT_THRESHOLD_BYTES;
    if split_monolith && let Some(full) = read_safe_markdown(path) {
        let sections = list_markdown_sections(&full);
        if sections.len() >= 2 {
            for (idx, (heading, summary)) in sections.into_iter().take(MAX_SECTIONS_PER_FILE).enumerate() {
                let id = format!("{}:{display_file}#s{idx}:{heading}", kind.label());
                if !seen_ids.insert(id.clone()) {
                    continue;
                }
                let desc = if summary.is_empty() {
                    heading.clone()
                } else {
                    format!("{heading}：{summary}")
                };
                out.push(MemoryEntry {
                    id,
                    source: kind,
                    name: format!("{display_file}#{heading}"),
                    mem_type: None,
                    description: truncate_utf8(&desc, MAX_DESCRIPTION_BYTES),
                    path: path.to_path_buf(),
                    section_heading: Some(heading),
                    modified_secs,
                });
            }
            return;
        }
    }

    let meta = parse_frontmatter(&head);
    let description = meta
        .description
        .or_else(|| first_summary_line(strip_frontmatter(&head)))
        .unwrap_or_else(|| display_file.clone());
    let id = format!("{}:{display_file}", kind.label());
    if !seen_ids.insert(id.clone()) {
        return;
    }

    out.push(MemoryEntry {
        id,
        source: kind,
        name: display_file,
        mem_type: meta.mem_type,
        description: truncate_utf8(&description, MAX_DESCRIPTION_BYTES),
        path: path.to_path_buf(),
        section_heading: None,
        modified_secs,
    });
}

/// 判断 `MEMORY.md` 是否为纯索引链接清单（如 Claude Code 自动维护的 `- [Title](file.md) — hook`）
fn is_pure_index_markdown(path: &Path) -> bool {
    let Some((head, _)) = read_markdown_head(path) else {
        return false;
    };
    let mut saw_link = false;
    for line in strip_frontmatter(&head).lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let is_bullet_link = (trimmed.starts_with("- [") || trimmed.starts_with("* ["))
            && trimmed.contains("](")
            && trimmed.contains(".md)");
        if is_bullet_link {
            saw_link = true;
        } else {
            return false;
        }
    }
    saw_link
}

#[derive(Default)]
struct FrontmatterMeta {
    mem_type: Option<String>,
    description: Option<String>,
}

fn parse_frontmatter(text: &str) -> FrontmatterMeta {
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("---") {
        return FrontmatterMeta::default();
    }

    let mut meta = FrontmatterMeta::default();
    let mut in_metadata = false;

    for line in lines {
        let trimmed = line.trim();
        if trimmed == "---" {
            break;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indented = line.starts_with(' ') || line.starts_with('\t');
        if !indented {
            in_metadata = false;
        }
        let Some((key, raw_val)) = trimmed.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let val = unquote_yaml(raw_val.trim());

        if !indented && key == "metadata" && val.is_empty() {
            in_metadata = true;
            continue;
        }
        if key == "description" && !val.is_empty() && meta.description.is_none() {
            meta.description = Some(val);
        } else if key == "type" && (!indented || in_metadata) && !val.is_empty() && meta.mem_type.is_none() {
            meta.mem_type = Some(val);
        }
    }

    meta
}

fn unquote_yaml(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        trimmed[1..trimmed.len() - 1].trim().to_string()
    } else {
        trimmed.to_string()
    }
}

fn strip_frontmatter(text: &str) -> &str {
    let Some(after_open) = text
        .strip_prefix("---\n")
        .or_else(|| text.strip_prefix("---\r\n"))
    else {
        return text;
    };
    let mut offset = 0usize;
    for line in after_open.split_inclusive('\n') {
        offset += line.len();
        if line.trim() == "---" {
            return &after_open[offset..];
        }
    }
    text
}

fn first_summary_line(body: &str) -> Option<String> {
    body.lines()
        .map(|line| {
            line.trim()
                .trim_start_matches(['#', '-', '*', '>'])
                .trim()
        })
        .find(|line| !line.is_empty())
        .map(str::to_string)
}

fn list_markdown_sections(text: &str) -> Vec<(String, String)> {
    let body = strip_frontmatter(text);
    let mut sections = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut current_summary = String::new();

    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(heading) = trimmed.strip_prefix("## ") {
            if let Some(prev) = current_heading.take() {
                sections.push((prev, std::mem::take(&mut current_summary)));
            }
            let title = heading.trim();
            if !title.is_empty() {
                current_heading = Some(title.to_string());
            }
            continue;
        }
        if current_heading.is_some() && current_summary.is_empty() {
            let cleaned = trimmed.trim_start_matches(['#', '-', '*', '>']).trim();
            if !cleaned.is_empty() {
                current_summary = cleaned.to_string();
            }
        }
    }
    if let Some(prev) = current_heading {
        sections.push((prev, current_summary));
    }
    sections
}

fn extract_markdown_section(text: &str, heading: &str) -> Option<String> {
    let body = strip_frontmatter(text);
    let mut collecting = false;
    let mut out = String::new();

    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(h) = trimmed.strip_prefix("## ") {
            if collecting {
                break;
            }
            if h.trim() == heading {
                collecting = true;
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }
        if collecting {
            out.push_str(line);
            out.push('\n');
        }
    }

    let trimmed = out.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// 本地相关性打分：结合 ASCII 词元（支持驼峰/下划线拆分）与 CJK 二元组匹配
fn score_entries_locally<'a>(
    candidates: &[&'a MemoryEntry],
    user_query: &str,
) -> Vec<(&'a MemoryEntry, f64)> {
    let query_tokens = extract_search_tokens(user_query);
    if query_tokens.is_empty() {
        return candidates.iter().map(|&e| (e, 0.0)).collect();
    }

    // 计算文档频次以抑制高频通用词噪声
    let mut df: HashMap<String, usize> = HashMap::new();
    let entry_tokens: Vec<(BTreeSet<String>, BTreeSet<String>)> = candidates
        .iter()
        .map(|entry| {
            let name_toks = extract_search_tokens(&entry.name);
            let desc_toks = extract_search_tokens(&entry.description);
            let mut union = name_toks.clone();
            union.extend(desc_toks.iter().cloned());
            for tok in union {
                *df.entry(tok).or_insert(0) += 1;
            }
            (name_toks, desc_toks)
        })
        .collect();

    let total_docs = candidates.len().max(1) as f64;
    let mut scored: Vec<(&'a MemoryEntry, f64)> = candidates
        .iter()
        .zip(entry_tokens)
        .map(|(&entry, (name_toks, desc_toks))| {
            let mut score = 0.0;
            for qtok in &query_tokens {
                let in_name = name_toks.contains(qtok);
                let in_desc = desc_toks.contains(qtok);
                if !in_name && !in_desc {
                    continue;
                }
                let doc_freq = *df.get(qtok).unwrap_or(&1) as f64;
                let idf = ((total_docs + 1.0) / (doc_freq + 0.5)).ln().max(0.6);
                let token_weight = if qtok.is_ascii() && qtok.len() >= 4 {
                    1.4
                } else {
                    1.0
                };
                if in_name {
                    score += 1.8 * idf * token_weight;
                } else {
                    score += 1.1 * idf * token_weight;
                }
            }
            if score > 0.0 && entry.source.is_project_scoped() {
                score *= 1.15;
            }
            (entry, score)
        })
        .collect();

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.source.priority().cmp(&b.0.source.priority()))
            .then_with(|| b.0.modified_secs.cmp(&a.0.modified_secs))
    });
    scored
}

fn extract_search_tokens(text: &str) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    let mut ascii_buf = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, tokens: &mut BTreeSet<String>| {
        if buf.len() >= 2 {
            let lower = buf.to_ascii_lowercase();
            if !is_ascii_stopword(&lower) {
                tokens.insert(lower);
            }
        }
        buf.clear();
    };

    let flush_cjk = |run: &mut Vec<char>, tokens: &mut BTreeSet<String>| {
        if run.len() >= 2 {
            for win in run.windows(2) {
                let bigram: String = win.iter().collect();
                if !is_cjk_stopword(&bigram) {
                    tokens.insert(bigram);
                }
            }
        }
        run.clear();
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            flush_cjk(&mut cjk_run, &mut tokens);
            // 拆分驼峰标识符：fooBar -> foo, bar
            if ch.is_ascii_uppercase()
                && ascii_buf.chars().last().is_some_and(|prev| prev.is_ascii_lowercase())
            {
                flush_ascii(&mut ascii_buf, &mut tokens);
            }
            ascii_buf.push(ch);
        } else if is_cjk(ch) {
            flush_ascii(&mut ascii_buf, &mut tokens);
            cjk_run.push(ch);
        } else {
            flush_ascii(&mut ascii_buf, &mut tokens);
            flush_cjk(&mut cjk_run, &mut tokens);
        }
    }
    flush_ascii(&mut ascii_buf, &mut tokens);
    flush_cjk(&mut cjk_run, &mut tokens);
    tokens
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3040..=0x30FF | 0xAC00..=0xD7AF
    )
}

fn is_ascii_stopword(word: &str) -> bool {
    matches!(
        word,
        "the"
            | "and"
            | "for"
            | "with"
            | "this"
            | "that"
            | "from"
            | "are"
            | "was"
            | "not"
            | "you"
            | "can"
            | "how"
            | "what"
            | "please"
            | "md"
            | "file"
            | "files"
            | "code"
            | "help"
    )
}

fn is_cjk_stopword(bigram: &str) -> bool {
    matches!(
        bigram,
        "一下" | "一个" | "这个" | "那个" | "怎么" | "什么" | "帮我" | "请问" | "可以" | "需要" | "是否" | "当前"
    )
}

fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let cut = text.floor_char_boundary(max_bytes);
    text[..cut].trim_end().to_string()
}

fn truncate_utf8_with_suffix(text: &str, max_bytes: usize, suffix: &str) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let keep = max_bytes.saturating_sub(suffix.len());
    let cut = text.floor_char_boundary(keep);
    format!("{}{suffix}", text[..cut].trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempEnv(PathBuf);

    impl TempEnv {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "happycode_memory_{label}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempEnv {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn project_slug_matches_claude_convention() {
        assert_eq!(
            project_slug(Path::new("/Users/kaixin/workspace/happycode")),
            "-Users-kaixin-workspace-happycode"
        );
        assert_eq!(
            project_slug(Path::new("/Users/kaixin/my_app.v2")),
            "-Users-kaixin-my-app-v2"
        );
    }

    #[test]
    fn unix_secs_to_ymd_handles_known_dates() {
        assert_eq!(unix_secs_to_ymd(0), "1970-01-01");
        assert_eq!(unix_secs_to_ymd(1_704_067_200), "2024-01-01");
        assert_eq!(unix_secs_to_ymd(1_709_164_800), "2024-02-29");
    }

    #[test]
    fn discovers_happycode_claude_codex_and_gemini_memories_and_splits_monolith() {
        let env = TempEnv::new("discover");
        let repo = env.path().join("workspace/demo");
        let sub = repo.join("src");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(&sub).unwrap();

        let hac_home = env.path().join("home/.happycode");
        let user_home = env.path().join("home");
        let slug = project_slug(&repo.canonicalize().unwrap());

        // 1. HappyCode 自有记忆
        let hac_mem = hac_home.join("projects").join(&slug).join("memory");
        fs::create_dir_all(&hac_mem).unwrap();
        fs::write(
            hac_mem.join("feedback_db.md"),
            "---\nname: feedback-db\ntype: feedback\ndescription: 集成测试必须连接真实 PostgreSQL，禁止 mock\n---\n\n规则正文：不要 mock DB。\n",
        )
        .unwrap();

        // 2. Claude Code 记忆（含纯索引 MEMORY.md 与一条独立记忆）
        let claude_mem = user_home
            .join(".claude/projects")
            .join(&slug)
            .join("memory");
        fs::create_dir_all(&claude_mem).unwrap();
        fs::write(
            claude_mem.join("MEMORY.md"),
            "# Index\n- [Release](release_freeze.md) — 发布冻结说明\n",
        )
        .unwrap();
        fs::write(
            claude_mem.join("release_freeze.md"),
            "---\nname: release-freeze\ndescription: 每周五禁止发布生产集群\nmetadata:\n  type: project\n---\n\n周五冻结发布。\n",
        )
        .unwrap();

        // 3. Codex 记忆（含大文件 MEMORY.md 分章节 + 应跳过的 raw_memories.md）
        let codex_mem = user_home.join(".codex/memories");
        fs::create_dir_all(codex_mem.join("rollout_summaries")).unwrap();
        fs::write(codex_mem.join("raw_memories.md"), "should be ignored").unwrap();
        let big_pad = "细节说明。\n".repeat(400);
        fs::write(
            codex_mem.join("MEMORY.md"),
            format!(
                "# Codex Memory\n\n## Redis 缓存避坑\n连接池超时必须设为 5s。\n{big_pad}\n## 部署脚手架\n用 make deploy 推送。\n"
            ),
        )
        .unwrap();
        fs::write(
            codex_mem.join("rollout_summaries/2026-12-20.md"),
            "# Rollout\n排查了 OAuth 刷新竞态问题。\n",
        )
        .unwrap();

        // 4. Gemini 记忆（全局 ~/.gemini/GEMINI.md + 项目 GEMINI.md）
        let gemini_home = user_home.join(".gemini");
        fs::create_dir_all(&gemini_home).unwrap();
        fs::write(
            gemini_home.join("GEMINI.md"),
            "## Gemini Added Memories\n- 始终使用中文回复并附上文件路径\n",
        )
        .unwrap();
        fs::write(repo.join("GEMINI.md"), "# 项目提示\n后端使用 Rust 2024。\n").unwrap();

        // 从子目录 src/ 启动也能按 Git 根目录找到全部记忆
        let store = MemoryStore::discover_in(
            &sub,
            &hac_home,
            &user_home,
            None,
            None,
            MemoryRecallMode::Auto,
            None,
            None,
        );
        assert_eq!(store.primary_dir(), hac_mem);

        let entries = store.scan_entries();
        let sources: HashSet<MemorySourceKind> = entries.iter().map(|e| e.source).collect();
        assert!(sources.contains(&MemorySourceKind::HappyCode));
        assert!(sources.contains(&MemorySourceKind::Claude));
        assert!(sources.contains(&MemorySourceKind::Codex));
        assert!(sources.contains(&MemorySourceKind::Gemini));

        // Claude 纯索引 MEMORY.md 与 Codex raw_memories.md 不作为普通记忆条目混入
        assert!(!entries.iter().any(|e| e.source == MemorySourceKind::Claude && e.name == "MEMORY.md"));
        assert!(!entries.iter().any(|e| e.name.contains("raw_memories")));

        // Codex 大 MEMORY.md 已拆分为独立章节条目，加载时只返回目标章节
        let redis_sec = entries
            .iter()
            .find(|e| e.source == MemorySourceKind::Codex && e.name.contains("Redis 缓存避坑"))
            .expect("应拆出 Redis 章节");
        let loaded = store.load_recalled(&[redis_sec]);
        assert_eq!(loaded.len(), 1);
        assert!(loaded[0].content.contains("连接池超时必须设为 5s"));
        assert!(!loaded[0].content.contains("make deploy"));
    }

    #[test]
    fn local_selector_picks_only_relevant_memories_and_skips_unrelated() {
        let env = TempEnv::new("local");
        let mem = env.path().join("mem");
        fs::create_dir_all(&mem).unwrap();
        let db_path = mem.join("feedback_postgres.md");
        let ui_path = mem.join("user_theme.md");
        fs::write(
            &db_path,
            "---\ntype: feedback\ndescription: PostgreSQL 集成测试禁止 mock，必须用真实数据库\n---\n详细说明\n",
        )
        .unwrap();
        fs::write(
            &ui_path,
            "---\ntype: user\ndescription: 终端配色偏好深色高对比度\n---\n深色主题\n",
        )
        .unwrap();

        let entries = [
            MemoryEntry {
                id: "happycode:feedback_postgres.md".into(),
                source: MemorySourceKind::HappyCode,
                name: "feedback_postgres.md".into(),
                mem_type: Some("feedback".into()),
                description: "PostgreSQL 集成测试禁止 mock，必须用真实数据库".into(),
                path: db_path,
                section_heading: None,
                modified_secs: 100,
            },
            MemoryEntry {
                id: "happycode:user_theme.md".into(),
                source: MemorySourceKind::HappyCode,
                name: "user_theme.md".into(),
                mem_type: Some("user".into()),
                description: "终端配色偏好深色高对比度".into(),
                path: ui_path,
                section_heading: None,
                modified_secs: 90,
            },
        ];

        let all_refs: Vec<&MemoryEntry> = entries.iter().collect();
        let hit = MemoryStore::select_local(&all_refs, "帮我写一下 PostgreSQL 的集成测试");
        assert_eq!(hit.len(), 1);
        assert_eq!(hit[0].name, "feedback_postgres.md");

        let miss = MemoryStore::select_local(&all_refs, "帮我把 README 里的拼写错误改一下");
        assert!(miss.is_empty());
    }

    #[test]
    fn recall_selection_parser_handles_numbers_and_none() {
        assert_eq!(parse_recall_selection("NONE", 5), Vec::<usize>::new());
        assert_eq!(parse_recall_selection("无", 5), Vec::<usize>::new());
        assert_eq!(parse_recall_selection("2, 4", 5), vec![1, 3]);
        assert_eq!(parse_recall_selection("[1]、[3]、[99]、[1]、[2]、[4]", 5), vec![0, 2, 1]);
    }

    #[test]
    fn recall_selector_places_stable_listing_before_volatile_query() {
        let entries = [
            MemoryEntry {
                id: "happycode:a.md".into(),
                source: MemorySourceKind::HappyCode,
                name: "a.md".into(),
                mem_type: Some("project".into()),
                description: "数据库迁移规范".into(),
                path: PathBuf::from("/tmp/a.md"),
                section_heading: None,
                modified_secs: 100,
            },
            MemoryEntry {
                id: "happycode:b.md".into(),
                source: MemorySourceKind::HappyCode,
                name: "b.md".into(),
                mem_type: Some("feedback".into()),
                description: "测试禁止 mock".into(),
                path: PathBuf::from("/tmp/b.md"),
                section_heading: None,
                modified_secs: 90,
            },
        ];
        let refs: Vec<&MemoryEntry> = entries.iter().collect();
        let msgs1 = build_recall_selector_messages("如何迁移数据库？", &refs);
        let msgs2 = build_recall_selector_messages("单元测试怎么写？", &refs);

        assert_eq!(msgs1[0].content, msgs2[0].content);
        let u1 = msgs1[1].content.as_deref().unwrap();
        let u2 = msgs2[1].content.as_deref().unwrap();
        let list_pos = u1.find("候选记忆清单：").unwrap();
        let query_pos = u1.find("用户本轮问题：").unwrap();
        assert!(list_pos < query_pos, "静态候选清单必须位于动态问题之前: {u1}");
        // 两轮不同问题在“用户本轮问题：”之前的前缀完全逐字节一致
        assert_eq!(&u1[..query_pos], &u2[..u2.find("用户本轮问题：").unwrap()]);
    }

    #[test]
    fn bounded_markdown_readers_truncate_safely_on_utf8_boundaries() {
        let env = TempEnv::new("bounded_read");
        let big = env.path().join("big.md");
        let mut data = Vec::new();
        data.extend(std::iter::repeat_n(b'a', HEADER_SCAN_BYTES - 1));
        data.extend_from_slice("中".as_bytes());
        data.extend(std::iter::repeat_n(b'b', MAX_SCAN_FILE_BYTES as usize));
        // 在超过 MAX_SCAN_FILE_BYTES 的尾部故意放非法 UTF-8 字节，证明不会读取超出上限的字节
        data.push(0xFF);
        fs::write(&big, &data).unwrap();

        let (head, total_len) = read_markdown_head(&big).expect("应成功流式读取头部");
        assert_eq!(total_len, data.len() as u64);
        assert_eq!(head.len(), HEADER_SCAN_BYTES - 1);

        let body = read_safe_markdown(&big).expect("应流式截断且不触及越界非法字节");
        assert!(body.len() <= MAX_SCAN_FILE_BYTES as usize);
        assert!(body.contains("中"));
    }
}
