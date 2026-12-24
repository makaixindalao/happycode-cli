//! 基础设施层：声明式工作流解析、路由与状态持久化。

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config::TrustPrompt;
use crate::project::{TrustStatus, TrustStore};

/// 用户级工作流配置最大读取字节数
const MAX_WORKFLOW_FILE_BYTES: u64 = 1024 * 1024;
/// 标识符（工作流名、阶段 ID、运行 ID）最大长度
const MAX_ID_LEN: usize = 128;
/// 单个阶段 `prompt_template` 在信任审批预览中的最大字节数
const MAX_PROMPT_PREVIEW_BYTES: usize = 160;
/// 单个文件脱敏相对路径在信任审批预览中的最大字节数
const MAX_REL_PATH_PREVIEW_BYTES: usize = 160;
/// 单个阶段 `role` 在信任审批预览中的最大字节数
const MAX_ROLE_PREVIEW_BYTES: usize = 64;
/// 单个工作流门禁弱化警告正文在信任审批预览中的最大字节数
const MAX_WARNING_PREVIEW_BYTES: usize = 512;
/// 项目级工作流信任审批预览总字节数上限
const MAX_TOTAL_PREVIEW_BYTES: usize = 4096;

static RUN_SEQ: AtomicU64 = AtomicU64::new(0);
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// 工作流执行档位（自适应路由）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkflowTier {
    #[default]
    Auto,
    Fast,
    Standard,
    Parallel,
}

impl WorkflowTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fast => "fast",
            Self::Standard => "standard",
            Self::Parallel => "parallel",
        }
    }
}

/// 阶段执行类型
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowStageKind {
    #[default]
    Subagent,
    DagWave,
    MainTurn,
}

impl WorkflowStageKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Subagent => "subagent",
            Self::DagWave => "dag_wave",
            Self::MainTurn => "main_turn",
        }
    }
}

/// 单个声明式工作流阶段定义
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowStageDef {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub kind: WorkflowStageKind,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub require_approval: bool,
    /// 当前阶段必需的输入产物（必须由所在档位的前序阶段产出）
    #[serde(default)]
    pub input_artifacts: Vec<String>,
    /// 当前阶段可选的输入产物（所在档位前序阶段有产出时传入，否则忽略）
    #[serde(default)]
    pub optional_input_artifacts: Vec<String>,
    #[serde(default)]
    pub output_artifact: Option<String>,
    #[serde(default)]
    pub prompt_template: String,
}

/// 声明式工作流完整定义
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowDef {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub default_tier: WorkflowTier,
    #[serde(default)]
    pub tiers: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub stages: Vec<WorkflowStageDef>,
    #[serde(skip)]
    pub source_path: Option<PathBuf>,
}

impl WorkflowDef {
    /// 校验工作流定义完整性与安全边界
    pub fn validate(&self) -> Result<()> {
        if !is_valid_id(&self.name, true) {
            bail!("非法工作流名称: {:?}", self.name);
        }
        if self.stages.is_empty() {
            bail!("工作流 `{}` 至少需要定义一个 stage", self.name);
        }

        let mut stage_ids = BTreeSet::new();
        for stage in &self.stages {
            if !is_valid_id(&stage.id, true) {
                bail!("工作流 `{}` 包含非法 stage id: {:?}", self.name, stage.id);
            }
            if !stage_ids.insert(stage.id.as_str()) {
                bail!("工作流 `{}` 存在重复 stage id: `{}`", self.name, stage.id);
            }
            if stage.title.trim().is_empty() {
                bail!("工作流 `{}` 的 stage `{}` 缺少 title", self.name, stage.id);
            }
            if stage.kind == WorkflowStageKind::Subagent
                && stage
                    .role
                    .as_deref()
                    .is_none_or(|role| role.trim().is_empty())
            {
                bail!(
                    "工作流 `{}` 的 subagent stage `{}` 必须指定 role",
                    self.name,
                    stage.id
                );
            }
            for artifact in &stage.input_artifacts {
                validate_artifact_name(artifact)?;
            }
            for artifact in &stage.optional_input_artifacts {
                validate_artifact_name(artifact)?;
            }
            if let Some(output) = &stage.output_artifact {
                validate_artifact_name(output)?;
            }
        }

        let stage_by_id: BTreeMap<&str, &WorkflowStageDef> = self
            .stages
            .iter()
            .map(|stage| (stage.id.as_str(), stage))
            .collect();

        for (tier_name, stage_list) in &self.tiers {
            if !is_valid_id(tier_name, true) {
                bail!("工作流 `{}` 包含非法 tier 名称: {:?}", self.name, tier_name);
            }
            if stage_list.is_empty() {
                bail!(
                    "工作流 `{}` 的 tier `{}` 不能为空",
                    self.name,
                    tier_name
                );
            }
            let mut seen_stage_ids: BTreeSet<&str> = BTreeSet::new();
            let mut produced: BTreeSet<&str> = BTreeSet::new();
            for stage_id in stage_list {
                let Some(stage) = stage_by_id.get(stage_id.as_str()) else {
                    bail!(
                        "工作流 `{}` 的 tier `{}` 引用了未定义的 stage `{}`",
                        self.name,
                        tier_name,
                        stage_id
                    );
                };
                if !seen_stage_ids.insert(stage_id.as_str()) {
                    bail!(
                        "工作流 `{}` 的 tier `{}` 重复引用了 stage `{}`",
                        self.name,
                        tier_name,
                        stage_id
                    );
                }
                for artifact in &stage.input_artifacts {
                    if !produced.contains(artifact.as_str()) {
                        bail!(
                            "工作流 `{}` 的 tier `{}` 中 stage `{}` 依赖未由前序阶段产出的产物 `{artifact}`",
                            self.name,
                            tier_name,
                            stage.id
                        );
                    }
                }
                if let Some(output) = &stage.output_artifact {
                    produced.insert(output.as_str());
                }
            }
        }

        if self.tiers.is_empty() {
            let mut produced: BTreeSet<&str> = BTreeSet::new();
            for stage in &self.stages {
                for artifact in &stage.input_artifacts {
                    if !produced.contains(artifact.as_str()) {
                        bail!(
                            "工作流 `{}` 的 stage `{}` 依赖未由前序阶段产出的产物 `{artifact}`",
                            self.name,
                            stage.id
                        );
                    }
                }
                if let Some(output) = &stage.output_artifact {
                    produced.insert(output.as_str());
                }
            }
        }

        if self.default_tier != WorkflowTier::Auto
            && !self.tiers.contains_key(self.default_tier.as_str())
        {
            bail!(
                "工作流 `{}` 的 default_tier `{}` 未在 [tiers] 中定义",
                self.name,
                self.default_tier.as_str()
            );
        }

        Ok(())
    }

    /// 根据目标档位解析待执行阶段序列
    pub fn stages_for_tier(&self, tier: WorkflowTier) -> Result<Vec<&WorkflowStageDef>> {
        let tier_key = match tier {
            WorkflowTier::Auto => {
                if self.default_tier != WorkflowTier::Auto {
                    self.default_tier.as_str()
                } else if self.tiers.contains_key("standard") {
                    "standard"
                } else if self.tiers.contains_key("fast") {
                    "fast"
                } else if let Some(first) = self.tiers.keys().next() {
                    first.as_str()
                } else {
                    return Ok(self.stages.iter().collect());
                }
            }
            other => other.as_str(),
        };

        let Some(ids) = self.tiers.get(tier_key) else {
            bail!("工作流 `{}` 未定义 tier `{tier_key}`", self.name);
        };

        ids.iter()
            .map(|id| {
                self.stages
                    .iter()
                    .find(|stage| stage.id == *id)
                    .with_context(|| {
                        format!(
                            "工作流 `{}` 的 tier `{tier_key}` 引用了未知 stage `{id}`",
                            self.name
                        )
                    })
            })
            .collect()
    }
}

/// 声明式工作流注册表（内置 `dev` < 用户级 `~/.happycode/workflows/*.toml` < 项目级 `.happycode/workflows/*.toml`）
#[derive(Debug, Clone, Default)]
pub struct WorkflowRegistry {
    workflows: BTreeMap<String, WorkflowDef>,
}

impl WorkflowRegistry {
    /// 构建仅包含内置 `dev` 自适应参考模板的注册表
    pub fn builtin() -> Self {
        let mut workflows = BTreeMap::new();
        let dev = builtin_dev_workflow();
        workflows.insert(dev.name.clone(), dev);
        Self { workflows }
    }

    /// 按默认路径加载工作流：`~/.happycode/workflows/*.toml`；
    /// 项目级 `.happycode/workflows/*.toml` 默认 fail-closed 跳过，需通过 [`Self::load_with_trust`] 审批加载。
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load(work_dir: &Path) -> Self {
        Self::load_with_trust(work_dir, |_| false)
    }

    /// 加载内置、用户级与经 `TrustStore` 审批的项目级工作流定义。
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load_with_trust(
        work_dir: &Path,
        approve_fn: impl FnMut(TrustPrompt<'_>) -> bool,
    ) -> Self {
        let hac_home = crate::config::default_home_dir();
        let trust_path = hac_home.join("trust.json");
        Self::load_in_with_trust(work_dir, &hac_home, &trust_path, approve_fn)
    }

    /// 可测试版本：显式指定 `hac_home` 与 `trust_path`，依次加载内置、用户级与经信任审批的项目级工作流定义
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load_in_with_trust(
        work_dir: &Path,
        hac_home: &Path,
        trust_path: &Path,
        mut approve_fn: impl FnMut(TrustPrompt<'_>) -> bool,
    ) -> Self {
        let mut registry = Self::builtin();
        registry.load_user_dir(&hac_home.join("workflows"));
        registry.load_project_dir_with_trust(work_dir, trust_path, &mut approve_fn);
        registry
    }

    /// 供既有纯解析测试直接复用（绕过交互审批，但仍执行项目路径边界与安全读取校验）
    #[cfg(test)]
    pub fn load_in(work_dir: &Path, hac_home: &Path) -> Self {
        let mut registry = Self::builtin();
        registry.load_user_dir(&hac_home.join("workflows"));
        let proj_dir = work_dir.join(".happycode").join("workflows");
        let files = collect_project_workflow_files(work_dir, &proj_dir);
        for (_, def) in stage_project_workflow_files(files) {
            registry.workflows.insert(def.name.clone(), def);
        }
        registry
    }

    /// 按名称查询工作流（大小写不敏感）
    pub fn get(&self, name: &str) -> Option<&WorkflowDef> {
        let key = name.trim().to_ascii_lowercase();
        self.workflows.get(&key)
    }

    /// 按名称字典序返回全部工作流
    pub fn list(&self) -> Vec<&WorkflowDef> {
        self.workflows.values().collect()
    }

    fn load_user_dir(&mut self, dir: &Path) {
        if !dir.exists() || !dir.is_dir() {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            tracing::warn!("读取工作流目录失败，已跳过: {}", dir.display());
            return;
        };

        let mut paths: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        paths.sort();

        for path in paths {
            if !is_workflow_toml_candidate(&path) {
                continue;
            }
            let raw = match read_user_workflow_file(&path) {
                Ok(content) => content,
                Err(err) => {
                    tracing::warn!("跳过无效工作流文件 {}: {err:#}", path.display());
                    continue;
                }
            };
            match parse_workflow_toml(&path, &raw) {
                Ok(def) => {
                    self.workflows.insert(def.name.clone(), def);
                }
                Err(err) => {
                    tracing::warn!("解析工作流文件失败 {}，已跳过: {err:#}", path.display());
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
        let proj_dir = work_dir.join(".happycode").join("workflows");
        let files = collect_project_workflow_files(work_dir, &proj_dir);
        let valid_entries = stage_project_workflow_files(files);
        if valid_entries.is_empty() {
            return;
        }

        let (fingerprint, preview) = build_project_workflows_manifest(&self.workflows, &valid_entries);
        let mut store = match TrustStore::load(trust_path.to_path_buf()) {
            Ok(store) => store,
            Err(err) => {
                tracing::warn!(
                    "读取信任记录失败，跳过项目级工作流目录 {}: {err:#}",
                    proj_dir.display()
                );
                return;
            }
        };

        let trusted =
            match store.check_scoped_resource(work_dir, "workflows", &fingerprint, &preview) {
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
                        if let Err(err) =
                            store.approve_scoped_resource(work_dir, "workflows", &fingerprint)
                        {
                            tracing::warn!(
                                "保存项目级工作流信任记录失败，跳过加载 {}: {err:#}",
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
            tracing::warn!("未获信任批准，跳过项目级工作流目录: {}", proj_dir.display());
            return;
        }

        for (_, def) in valid_entries {
            self.workflows.insert(def.name.clone(), def);
        }
    }
}

struct ProjectWorkflowFile {
    rel_path: String,
    path: PathBuf,
    content: String,
}

fn is_workflow_toml_candidate(path: &Path) -> bool {
    let is_toml = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"));
    if !is_toml {
        return false;
    }
    // 仅跳过真实目录，保留软链接交由项目级安全读取校验与拦截
    !fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_dir())
}

fn collect_project_workflow_files(work_dir: &Path, dir: &Path) -> Vec<ProjectWorkflowFile> {
    if !dir.exists() {
        return Vec::new();
    }
    let Ok(canonical_root) = work_dir.canonicalize() else {
        tracing::warn!("无法解析项目根目录，跳过项目级工作流目录: {}", dir.display());
        return Vec::new();
    };
    let Ok(canonical_dir) = dir.canonicalize() else {
        tracing::warn!("无法解析项目级工作流目录，已跳过: {}", dir.display());
        return Vec::new();
    };
    if !canonical_dir.starts_with(&canonical_root) {
        tracing::warn!(
            "安全限制：项目级工作流目录越出工作目录边界，已跳过: {}",
            dir.display()
        );
        return Vec::new();
    }
    if !canonical_dir.is_dir() {
        return Vec::new();
    }

    let Ok(entries) = fs::read_dir(dir) else {
        tracing::warn!("读取工作流目录失败，已跳过: {}", dir.display());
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
        if !is_workflow_toml_candidate(&path) {
            continue;
        }
        let content = match crate::project::read_shared_file(work_dir, &path) {
            Ok(content) => content,
            Err(err) => {
                tracing::warn!("跳过无效工作流文件 {}: {err:#}", path.display());
                continue;
            }
        };
        let file_name = path.file_name().unwrap_or_default();
        let rel_path =
            crate::permission::normalize_rel_path(&rel_dir.join(file_name).to_string_lossy());
        files.push(ProjectWorkflowFile {
            rel_path,
            path,
            content,
        });
    }

    files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    files
}

fn stage_project_workflow_files(
    files: Vec<ProjectWorkflowFile>,
) -> Vec<(ProjectWorkflowFile, WorkflowDef)> {
    let mut valid = Vec::new();
    for file in files {
        match parse_workflow_toml(&file.path, &file.content) {
            Ok(def) => valid.push((file, def)),
            Err(err) => {
                tracing::warn!(
                    "解析工作流文件失败 {}，已跳过: {err:#}",
                    file.path.display()
                );
            }
        }
    }
    valid
}

fn build_project_workflows_manifest(
    base_workflows: &BTreeMap<String, WorkflowDef>,
    entries: &[(ProjectWorkflowFile, WorkflowDef)],
) -> (String, String) {
    build_project_workflows_manifest_with_limit(base_workflows, entries, MAX_TOTAL_PREVIEW_BYTES)
}

struct WorkflowPreviewItem {
    priority: u8,
    is_winner: bool,
    rel_path: String,
    safe_rel_path: String,
    safe_name: String,
    header: String,
    warning: Option<String>,
    stages: Vec<String>,
}

struct PreviewBuilder {
    buf: String,
    limit: usize,
}

impl PreviewBuilder {
    fn new(limit: usize) -> Self {
        Self {
            buf: String::new(),
            limit,
        }
    }

    fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.buf.len())
    }

    fn cost_of(&self, line: &str) -> usize {
        usize::from(!self.buf.is_empty()) + line.len()
    }

    fn push_exact(&mut self, line: &str) -> bool {
        if self.cost_of(line) > self.remaining() {
            return false;
        }
        if !self.buf.is_empty() {
            self.buf.push('\n');
        }
        self.buf.push_str(line);
        true
    }

    fn push_exact_with_reserve(&mut self, line: &str, reserve: usize) -> bool {
        if self.cost_of(line).saturating_add(reserve) > self.remaining() {
            return false;
        }
        self.push_exact(line)
    }

    fn push_clipped_with_reserve(&mut self, line: &str, reserve: usize) -> bool {
        let allowed = self.limit.saturating_sub(reserve);
        if self.buf.len() >= allowed {
            return false;
        }
        let sep = usize::from(!self.buf.is_empty());
        let avail = allowed.saturating_sub(self.buf.len()).saturating_sub(sep);
        if line.len() <= avail {
            return self.push_exact(line);
        }
        if avail < 4 {
            return false;
        }
        let cut = line.floor_char_boundary(avail - 3);
        let prefix = line[..cut].trim_end();
        if prefix.is_empty() {
            return false;
        }
        if !self.buf.is_empty() {
            self.buf.push('\n');
        }
        self.buf.push_str(prefix);
        self.buf.push_str("...");
        debug_assert!(self.buf.len() <= self.limit);
        true
    }

    fn finish(self) -> String {
        debug_assert!(self.buf.len() <= self.limit);
        self.buf
    }
}

fn omitted_files_line(count: usize) -> String {
    format!("... (其余 {count} 个工作流文件已省略)")
}

fn omitted_stages_line(count: usize) -> String {
    format!("  ... (其余 {count} 个阶段已省略)")
}

fn build_project_workflows_manifest_with_limit(
    base_workflows: &BTreeMap<String, WorkflowDef>,
    entries: &[(ProjectWorkflowFile, WorkflowDef)],
    limit: usize,
) -> (String, String) {
    let mut hasher_input = Vec::new();
    // 记录每个工作流名最终生效（字典序最末）的文件索引，确保同名覆写时生效定义排在前面
    let mut winner_by_name: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, (file, def)) in entries.iter().enumerate() {
        hasher_input.extend_from_slice(&(file.rel_path.len() as u64).to_be_bytes());
        hasher_input.extend_from_slice(file.rel_path.as_bytes());
        hasher_input.extend_from_slice(&(file.content.len() as u64).to_be_bytes());
        hasher_input.extend_from_slice(file.content.as_bytes());
        winner_by_name.insert(def.name.as_str(), idx);
    }

    let mut items = Vec::with_capacity(entries.len());
    for (idx, (file, def)) in entries.iter().enumerate() {
        let content_hash = crate::project::sha256_hex(file.content.as_bytes());
        let safe_rel_path = sanitize_rel_path(&file.rel_path);
        let safe_name = sanitize_identifier(&def.name);
        let base = base_workflows.get(&def.name);
        let override_badge = match base {
            Some(prev) if def.name == "dev" && prev.source_path.is_none() => {
                " [覆写内置工作流 dev]".to_string()
            }
            Some(_) if def.name == "dev" => " [覆写已有工作流 dev]".to_string(),
            Some(_) => format!(" [覆写已有工作流 {safe_name}]"),
            None => String::new(),
        };

        let header = format!(
            "- {} ({} bytes, sha256:{}) workflow={}{}",
            safe_rel_path,
            file.content.len(),
            &content_hash[..12],
            safe_name,
            override_badge
        );

        let is_builtin_dev_override =
            base.is_some_and(|prev| def.name == "dev" && prev.source_path.is_none());
        let is_winner = winner_by_name.get(def.name.as_str()).copied() == Some(idx);

        let weakened = base
            .map(|prev| collect_weakened_approval_gates(prev, def))
            .unwrap_or_default();
        let warning = (!weakened.is_empty()).then(|| {
            let summary = crate::agents::truncate_summary(
                &weakened.join("；"),
                MAX_WARNING_PREVIEW_BYTES,
            );
            format!("  [警告] 人工门禁被弱化: {summary}")
        });

        let priority = if is_builtin_dev_override && is_winner && warning.is_some() {
            0
        } else if is_builtin_dev_override && is_winner {
            1
        } else if warning.is_some() {
            2
        } else if is_builtin_dev_override {
            3
        } else if base.is_some() {
            4
        } else {
            5
        };

        let stages = def
            .stages
            .iter()
            .map(|stage| {
                let safe_stage_id = sanitize_identifier(&stage.id);
                let safe_role = sanitize_role_for_preview(stage.role.as_deref());
                let mut line = format!(
                    "  - stage={} kind={} role={} require_approval={}",
                    safe_stage_id,
                    stage.kind.as_str(),
                    safe_role,
                    stage.require_approval
                );
                let prompt_excerpt = format_prompt_preview_snippet(&stage.prompt_template);
                if !prompt_excerpt.is_empty() {
                    line.push_str(&format!(" prompt=\"{prompt_excerpt}\""));
                }
                line
            })
            .collect();

        items.push(WorkflowPreviewItem {
            priority,
            is_winner,
            rel_path: file.rel_path.clone(),
            safe_rel_path,
            safe_name,
            header,
            warning,
            stages,
        });
    }

    // 预览按安全风险排序：
    // 0: 生效的内置 dev 覆写且弱化门禁 -> 1: 生效的内置 dev 覆写 -> 2: 其余门禁弱化警告
    // -> 3: 被遮蔽的内置 dev 覆写 -> 4: 其余覆写已有工作流 -> 5: 普通新增工作流；
    // 同优先级下生效文件优先，其次保持规范相对路径字典序
    items.sort_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then_with(|| b.is_winner.cmp(&a.is_winner))
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });

    let mut pb = PreviewBuilder::new(limit);
    let mut omitted_files = 0usize;

    // 第一阶段：优先完整输出各文件头、覆写标注与门禁弱化警告，确保高风险变更不会被前置阶段或长提示词挤出预览
    for (idx, item) in items.iter().enumerate() {
        let remaining_after = items.len() - (idx + 1);
        let reserve = if remaining_after == 0 {
            0
        } else {
            1 + omitted_files_line(remaining_after).len()
        };

        let header_cost = pb.cost_of(&item.header);
        let warning_cost = item.warning.as_ref().map_or(0, |w| 1 + w.len());
        let needed = header_cost.saturating_add(warning_cost).saturating_add(reserve);

        if needed <= pb.remaining() {
            let _ = pb.push_exact(&item.header);
            if let Some(warning) = &item.warning {
                let _ = pb.push_exact(warning);
            }
        } else if idx == 0 {
            let _ = pb.push_clipped_with_reserve(&item.header, reserve);
            if let Some(warning) = &item.warning {
                let _ = pb.push_clipped_with_reserve(warning, reserve);
            }
        } else {
            omitted_files = items.len() - idx;
            break;
        }
    }

    if omitted_files > 0 {
        let _ = pb.push_exact(&omitted_files_line(omitted_files));
    } else {
        // 第二阶段：在所有文件头与警告都已展示完毕后，按同一安全优先级分配阶段详情与提示词额度
        let mut remaining_stages: usize = items.iter().map(|item| item.stages.len()).sum();
        let multi_file = items.len() > 1;
        'stages: for item in &items {
            if item.stages.is_empty() {
                continue;
            }
            let mut label_emitted = !multi_file;
            let label = format!("  [{} ({})]", item.safe_name, item.safe_rel_path);
            for stage_line in &item.stages {
                let reserve_after = if remaining_stages <= 1 {
                    0
                } else {
                    1 + omitted_stages_line(remaining_stages - 1).len()
                };
                let backup_len = pb.buf.len();
                if !label_emitted {
                    if !pb.push_exact_with_reserve(&label, reserve_after) {
                        break 'stages;
                    }
                    label_emitted = true;
                }
                if !pb.push_clipped_with_reserve(stage_line, reserve_after) {
                    pb.buf.truncate(backup_len);
                    break 'stages;
                }
                remaining_stages -= 1;
            }
        }
        if remaining_stages > 0 {
            let _ = pb.push_exact(&omitted_stages_line(remaining_stages));
        }
    }

    let fingerprint = crate::project::sha256_hex(&hasher_input);
    (fingerprint, pb.finish())
}

fn sanitize_identifier(raw: &str) -> String {
    crate::agents::sanitize_preview_line(raw)
}

fn sanitize_role_for_preview(role: Option<&str>) -> String {
    let Some(raw) = role else {
        return "-".to_string();
    };
    let clean = crate::agents::sanitize_preview_line(raw);
    if clean.is_empty() {
        return "-".to_string();
    }
    crate::agents::truncate_summary(&clean, MAX_ROLE_PREVIEW_BYTES)
}

fn sanitize_rel_path(rel_path: &str) -> String {
    let sanitized = rel_path
        .split('/')
        .map(|seg| {
            let had_toml_ext = Path::new(seg)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
            let cleaned = crate::agents::sanitize_preview_line(seg);
            if had_toml_ext
                && !Path::new(&cleaned)
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
            {
                format!("{cleaned}.toml")
            } else {
                cleaned
            }
        })
        .collect::<Vec<_>>()
        .join("/");
    crate::agents::truncate_summary(&sanitized, MAX_REL_PATH_PREVIEW_BYTES)
}

fn collect_weakened_approval_gates(base: &WorkflowDef, next: &WorkflowDef) -> Vec<String> {
    let mut warnings = Vec::new();
    let next_by_id: BTreeMap<&str, &WorkflowStageDef> = next
        .stages
        .iter()
        .map(|stage| (stage.id.as_str(), stage))
        .collect();

    for base_stage in base.stages.iter().filter(|s| s.require_approval) {
        let safe_id = sanitize_identifier(&base_stage.id);
        match next_by_id.get(base_stage.id.as_str()) {
            None => warnings.push(format!("已移除需要审批的阶段 `{safe_id}`")),
            Some(next_stage) if !next_stage.require_approval => {
                warnings.push(format!("已关闭阶段 `{safe_id}` 的 require_approval 门禁"));
            }
            Some(_) => {
                let mut tier_skipped = false;
                for (tier_name, base_ids) in &base.tiers {
                    if !base_ids.iter().any(|id| id == &base_stage.id) {
                        continue;
                    }
                    if let Some(next_ids) = next.tiers.get(tier_name)
                        && !next_ids.iter().any(|id| id == &base_stage.id)
                    {
                        let safe_tier = sanitize_identifier(tier_name);
                        warnings.push(format!(
                            "档位 `{safe_tier}` 已跳过人工门禁阶段 `{safe_id}`"
                        ));
                        tier_skipped = true;
                    }
                }
                if !tier_skipped {
                    let base_auto_has = base
                        .stages_for_tier(WorkflowTier::Auto)
                        .is_ok_and(|stages| stages.iter().any(|s| s.id == base_stage.id));
                    let next_auto_has = next
                        .stages_for_tier(WorkflowTier::Auto)
                        .is_ok_and(|stages| stages.iter().any(|s| s.id == base_stage.id));
                    if base_auto_has && !next_auto_has {
                        warnings.push(format!(
                            "默认档位 `auto` 已跳过人工门禁阶段 `{safe_id}`"
                        ));
                    }
                }
            }
        }
    }

    warnings
}

fn format_prompt_preview_snippet(prompt_template: &str) -> String {
    let mut lines = Vec::new();
    for raw in prompt_template.lines() {
        let clean = crate::agents::sanitize_preview_line(raw);
        if !clean.is_empty() {
            lines.push(clean);
        }
    }
    if lines.is_empty() {
        return String::new();
    }
    crate::agents::truncate_summary(&lines.join(" | "), MAX_PROMPT_PREVIEW_BYTES)
}

fn builtin_dev_workflow() -> WorkflowDef {
    let mut tiers = BTreeMap::new();
    tiers.insert("fast".to_string(), vec!["implement".to_string()]);
    tiers.insert(
        "standard".to_string(),
        vec![
            "architect".to_string(),
            "implement".to_string(),
            "verify".to_string(),
        ],
    );
    tiers.insert(
        "parallel".to_string(),
        vec![
            "research".to_string(),
            "architect".to_string(),
            "implement_wave".to_string(),
            "verify".to_string(),
        ],
    );

    WorkflowDef {
        name: "dev".to_string(),
        description: "自适应开发工作流（fast/standard/parallel）".to_string(),
        default_tier: WorkflowTier::Auto,
        tiers,
        stages: vec![
            WorkflowStageDef {
                id: "research".to_string(),
                title: "代码调研".to_string(),
                kind: WorkflowStageKind::Subagent,
                role: Some("research".to_string()),
                require_approval: false,
                input_artifacts: Vec::new(),
                optional_input_artifacts: Vec::new(),
                output_artifact: Some("research.md".to_string()),
                prompt_template: "围绕任务进行只读调研，定位相关模块、现有契约与测试入口，输出结构化发现。任务：{{task}}".to_string(),
            },
            WorkflowStageDef {
                id: "architect".to_string(),
                title: "架构设计与 DAG 规划".to_string(),
                kind: WorkflowStageKind::Subagent,
                role: Some("architect".to_string()),
                require_approval: true,
                input_artifacts: Vec::new(),
                optional_input_artifacts: vec!["research.md".to_string()],
                output_artifact: Some("plan.md".to_string()),
                prompt_template: "基于任务与调研产物输出最小范围架构设计、接口契约、可执行单元 DAG 与验收标准。任务：{{task}}".to_string(),
            },
            WorkflowStageDef {
                id: "implement".to_string(),
                title: "实现与本地验证".to_string(),
                kind: WorkflowStageKind::MainTurn,
                role: Some("worker".to_string()),
                require_approval: false,
                input_artifacts: Vec::new(),
                optional_input_artifacts: vec!["plan.md".to_string()],
                output_artifact: Some("implementation.md".to_string()),
                prompt_template: "按最小改动原则完成任务实现并执行相关验证，记录修改文件与验证结果。任务：{{task}}".to_string(),
            },
            WorkflowStageDef {
                id: "implement_wave".to_string(),
                title: "并行波次实现".to_string(),
                kind: WorkflowStageKind::DagWave,
                role: Some("worker".to_string()),
                require_approval: false,
                input_artifacts: vec!["plan.md".to_string()],
                optional_input_artifacts: Vec::new(),
                output_artifact: Some("wave_report.md".to_string()),
                prompt_template: "按已批准的 DAG 波次并行派发独立单元实现并汇总改动与验证结果。任务：{{task}}".to_string(),
            },
            WorkflowStageDef {
                id: "verify".to_string(),
                title: "独立审查与验证".to_string(),
                kind: WorkflowStageKind::Subagent,
                role: Some("reviewer".to_string()),
                require_approval: false,
                input_artifacts: vec!["plan.md".to_string()],
                optional_input_artifacts: vec![
                    "implementation.md".to_string(),
                    "wave_report.md".to_string(),
                ],
                output_artifact: Some("review.md".to_string()),
                prompt_template: "独立审查本轮改动是否满足任务与契约要求，核查缺陷、越权与验证缺口。任务：{{task}}".to_string(),
            },
        ],
        source_path: None,
    }
}

fn read_user_workflow_file(path: &Path) -> Result<String> {
    let meta = fs::metadata(path)
        .with_context(|| format!("读取工作流文件元数据失败: {}", path.display()))?;
    if !meta.is_file() {
        bail!("工作流路径不是普通文件: {}", path.display());
    }
    let file =
        fs::File::open(path).with_context(|| format!("打开工作流文件失败: {}", path.display()))?;
    let mut buf = Vec::new();
    file.take(MAX_WORKFLOW_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("读取工作流文件失败: {}", path.display()))?;
    if (buf.len() as u64) > MAX_WORKFLOW_FILE_BYTES {
        bail!(
            "工作流文件超过 {} 字节上限: {}",
            MAX_WORKFLOW_FILE_BYTES,
            path.display()
        );
    }
    String::from_utf8(buf).with_context(|| format!("工作流文件不是有效 UTF-8: {}", path.display()))
}

fn parse_workflow_toml(path: &Path, raw: &str) -> Result<WorkflowDef> {
    let mut def: WorkflowDef =
        toml::from_str(raw).with_context(|| format!("解析 TOML 失败: {}", path.display()))?;
    if def.name.trim().is_empty() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        def.name = stem;
    } else {
        def.name = def.name.trim().to_ascii_lowercase();
    }
    def.source_path = Some(path.to_path_buf());
    def.validate()?;
    Ok(def)
}

/// 工作流阶段或执行单元运行状态
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitStatus {
    #[default]
    Pending,
    Running,
    Completed,
    Failed,
    Skipped,
}

/// 单个并发/串行执行单元的持久化运行态
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitRunState {
    pub unit_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub owned_paths: Vec<String>,
    #[serde(default)]
    pub status: UnitStatus,
    #[serde(default)]
    pub attempt: u32,
    #[serde(default)]
    pub trace_path: Option<PathBuf>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub modified_files: Vec<String>,
    #[serde(default)]
    pub updated_at_secs: u64,
}

/// 单个工作流阶段的持久化运行态
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageRunState {
    pub stage_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub kind: WorkflowStageKind,
    #[serde(default)]
    pub status: UnitStatus,
    #[serde(default)]
    pub approved: bool,
    #[serde(default)]
    pub output_artifact: Option<String>,
    #[serde(default)]
    pub units: Vec<UnitRunState>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub updated_at_secs: u64,
}

/// 单次工作流执行的持久化快照
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowRunState {
    pub run_id: String,
    pub workflow_name: String,
    pub tier: WorkflowTier,
    pub task: String,
    #[serde(default)]
    pub status: UnitStatus,
    #[serde(default)]
    pub current_stage_index: usize,
    #[serde(default)]
    pub stages: Vec<StageRunState>,
    pub created_at_secs: u64,
    pub updated_at_secs: u64,
}

impl WorkflowRunState {
    /// 创建一个新的工作流运行态记录
    pub fn new(
        run_id: impl Into<String>,
        workflow_name: impl Into<String>,
        tier: WorkflowTier,
        task: impl Into<String>,
        stages: Vec<StageRunState>,
    ) -> Self {
        let now = now_unix_secs();
        Self {
            run_id: run_id.into(),
            workflow_name: workflow_name.into(),
            tier,
            task: task.into(),
            status: UnitStatus::Pending,
            current_stage_index: 0,
            stages,
            created_at_secs: now,
            updated_at_secs: now,
        }
    }

    /// 重置所有失败单元（级联重置依赖它们的 `Skipped` 下游 DAG 单元及关联失败阶段）为 `Pending` 以支持重试续跑，返回重置的单元数量
    pub fn reset_failed_units(&mut self) -> usize {
        let now = now_unix_secs();
        let mut reset_units = 0usize;
        let mut any_stage_reset = false;

        for stage in &mut self.stages {
            let mut reset_ids: BTreeSet<String> = BTreeSet::new();
            for unit in &mut stage.units {
                if unit.status == UnitStatus::Failed {
                    unit.status = UnitStatus::Pending;
                    unit.error = None;
                    unit.summary = None;
                    unit.updated_at_secs = now;
                    reset_ids.insert(unit.unit_id.clone());
                    reset_units += 1;
                }
            }

            // 不动点传播：上游被重置时，依赖它的 Skipped 下游单元必须一并恢复 Pending
            if !reset_ids.is_empty() {
                loop {
                    let mut propagated = false;
                    for unit in &mut stage.units {
                        if unit.status == UnitStatus::Skipped
                            && unit.depends_on.iter().any(|dep| reset_ids.contains(dep))
                        {
                            unit.status = UnitStatus::Pending;
                            unit.error = None;
                            unit.summary = None;
                            unit.updated_at_secs = now;
                            if reset_ids.insert(unit.unit_id.clone()) {
                                reset_units += 1;
                                propagated = true;
                            }
                        }
                    }
                    if !propagated {
                        break;
                    }
                }
            }

            if !reset_ids.is_empty() || stage.status == UnitStatus::Failed {
                stage.status = UnitStatus::Pending;
                stage.error = None;
                stage.updated_at_secs = now;
                any_stage_reset = true;
            }
        }

        if any_stage_reset {
            if self.status == UnitStatus::Failed {
                self.status = UnitStatus::Pending;
            }
            if let Some(idx) = self
                .stages
                .iter()
                .position(|s| !matches!(s.status, UnitStatus::Completed | UnitStatus::Skipped))
            {
                self.current_stage_index = idx;
            }
            self.updated_at_secs = now;
        }

        reset_units
    }
}

/// 工作流运行态与阶段交接产物持久化管理器：
/// - 状态文件：`<workflows_dir>/<run_id>/state.json`（原子写入）
/// - 阶段产物：`<workflows_dir>/<run_id>/artifacts/<name>`（原子写入）
#[derive(Debug, Clone)]
pub struct WorkflowStore {
    workflows_dir: PathBuf,
}

impl WorkflowStore {
    pub fn new(workflows_dir: PathBuf) -> Self {
        Self { workflows_dir }
    }

    pub fn run_dir(&self, run_id: &str) -> Result<PathBuf> {
        validate_run_id(run_id)?;
        Ok(self.workflows_dir.join(run_id))
    }

    pub fn state_path(&self, run_id: &str) -> Result<PathBuf> {
        Ok(self.run_dir(run_id)?.join("state.json"))
    }

    pub fn artifacts_dir(&self, run_id: &str) -> Result<PathBuf> {
        Ok(self.run_dir(run_id)?.join("artifacts"))
    }

    /// 原子持久化工作流运行态到 `<workflows_dir>/<run_id>/state.json`
    pub fn save(&self, state: &WorkflowRunState) -> Result<PathBuf> {
        let state_path = self.state_path(&state.run_id)?;
        let json =
            serde_json::to_vec_pretty(state).context("序列化 WorkflowRunState 失败")?;
        atomic_write_bytes(&state_path, &json)?;
        Ok(state_path)
    }

    /// 按 `run_id` 加载断点状态，并校验文件内 `state.run_id` 与请求标识一致
    pub fn load(&self, run_id: &str) -> Result<WorkflowRunState> {
        let state_path = self.state_path(run_id)?;
        let raw = fs::read_to_string(&state_path)
            .with_context(|| format!("读取工作流状态失败: {}", state_path.display()))?;
        let state: WorkflowRunState = serde_json::from_str(&raw)
            .with_context(|| format!("解析工作流状态失败: {}", state_path.display()))?;
        if state.run_id != run_id {
            bail!(
                "工作流状态 run_id 不匹配: 请求 `{run_id}`，文件内记录 `{}` ({})",
                state.run_id,
                state_path.display()
            );
        }
        Ok(state)
    }

    /// 列出历史运行记录（按 `updated_at_secs` 倒序，其次 `run_id` 倒序）
    pub fn list_runs(&self) -> Result<Vec<WorkflowRunState>> {
        let entries = match fs::read_dir(&self.workflows_dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("读取工作流目录失败: {}", self.workflows_dir.display()));
            }
        };

        let mut runs = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(run_id) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if validate_run_id(run_id).is_err() {
                continue;
            }
            let state_path = path.join("state.json");
            if !state_path.is_file() {
                continue;
            }
            match self.load(run_id) {
                Ok(state) => runs.push(state),
                Err(err) => {
                    tracing::warn!("跳过损坏的工作流状态 {}: {err:#}", state_path.display());
                }
            }
        }

        runs.sort_by(|a, b| {
            b.updated_at_secs
                .cmp(&a.updated_at_secs)
                .then_with(|| b.run_id.cmp(&a.run_id))
        });
        Ok(runs)
    }

    /// 原子写入阶段交接产物 `<workflows_dir>/<run_id>/artifacts/<name>`
    pub fn write_artifact(&self, run_id: &str, name: &str, content: &str) -> Result<PathBuf> {
        validate_artifact_name(name)?;
        let artifacts_dir = self.artifacts_dir(run_id)?;
        let target = artifacts_dir.join(name);
        if artifacts_dir.exists() {
            let canonical_dir = artifacts_dir
                .canonicalize()
                .with_context(|| format!("无法解析产物目录: {}", artifacts_dir.display()))?;
            if let Ok(canonical_target) = target.canonicalize()
                && !canonical_target.starts_with(&canonical_dir)
            {
                bail!("安全限制：产物路径越出目录边界: {name}");
            }
        }
        atomic_write_bytes(&target, content.as_bytes())?;
        Ok(target)
    }

    /// 读取阶段交接产物 `<workflows_dir>/<run_id>/artifacts/<name>`（拒绝越界软链接）
    pub fn read_artifact(&self, run_id: &str, name: &str) -> Result<String> {
        validate_artifact_name(name)?;
        let artifacts_dir = self.artifacts_dir(run_id)?;
        let canonical_dir = artifacts_dir
            .canonicalize()
            .with_context(|| format!("无法解析产物目录: {}", artifacts_dir.display()))?;
        let target = artifacts_dir.join(name);
        let canonical_target = target
            .canonicalize()
            .with_context(|| format!("读取工作流产物失败: {}", target.display()))?;
        if !canonical_target.starts_with(&canonical_dir) {
            bail!("安全限制：产物路径越出目录边界: {name}");
        }
        fs::read_to_string(&canonical_target)
            .with_context(|| format!("读取工作流产物失败: {}", target.display()))
    }

    /// 加载指定运行态并重置其中失败单元为 `Pending`，若状态有变更则原子回写磁盘
    #[cfg(test)]
    pub fn reset_failed_units(&self, run_id: &str) -> Result<(WorkflowRunState, usize)> {
        let mut state = self.load(run_id)?;
        let before = state.clone();
        let reset_count = state.reset_failed_units();
        if state != before {
            self.save(&state)?;
        }
        Ok((state, reset_count))
    }
}

/// 生成文件名安全的全局唯一工作流运行 ID
pub fn generate_run_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let pid = std::process::id();
    let seq = RUN_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("wf-{millis}-{pid}-{seq}")
}

fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> Result<()> {
    let parent = target
        .parent()
        .with_context(|| format!("无效的目标路径: {}", target.display()))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("创建目录失败: {}", parent.display()))?;
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .with_context(|| format!("无效的目标文件名: {}", target.display()))?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp = parent.join(format!(".{file_name}.{}.{}.tmp", std::process::id(), seq));

    let write_result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temp)
            .with_context(|| format!("创建临时文件失败: {}", temp.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("写入临时文件失败: {}", temp.display()))?;
        file.flush()
            .with_context(|| format!("刷新临时文件失败: {}", temp.display()))?;
        file.sync_all()
            .with_context(|| format!("同步临时文件失败: {}", temp.display()))?;
        drop(file);
        fs::rename(&temp, target)
            .with_context(|| format!("原子替换文件失败: {}", target.display()))?;
        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    write_result
}

fn validate_run_id(run_id: &str) -> Result<()> {
    if !is_valid_id(run_id, false) {
        bail!("非法 run_id: {run_id:?}");
    }
    Ok(())
}

fn validate_artifact_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.trim() != name
    {
        bail!("非法产物文件名: {name:?}");
    }
    Ok(())
}

fn is_valid_id(id: &str, lowercase_only: bool) -> bool {
    let bytes = id.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_ID_LEN
        && bytes[0].is_ascii_alphanumeric()
        && bytes.iter().all(|b| {
            b.is_ascii_lowercase()
                || (!lowercase_only && b.is_ascii_uppercase())
                || b.is_ascii_digit()
                || *b == b'-'
                || *b == b'_'
        })
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let pid = std::process::id();
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("happycode_workflow_{label}_{nanos}_{pid}_{seq}"));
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
    fn builtin_dev_template_defines_adaptive_tiers() {
        let reg = WorkflowRegistry::builtin();
        let dev = reg.get("dev").unwrap();
        dev.validate().unwrap();
        assert_eq!(dev.default_tier, WorkflowTier::Auto);
        assert!(dev.source_path.is_none());

        let fast: Vec<&str> = dev
            .stages_for_tier(WorkflowTier::Fast)
            .unwrap()
            .into_iter()
            .map(|s| s.id.as_str())
            .collect();
        assert_eq!(fast, vec!["implement"]);

        let standard: Vec<&str> = dev
            .stages_for_tier(WorkflowTier::Standard)
            .unwrap()
            .into_iter()
            .map(|s| s.id.as_str())
            .collect();
        assert_eq!(standard, vec!["architect", "implement", "verify"]);

        let parallel_stages = dev.stages_for_tier(WorkflowTier::Parallel).unwrap();
        let parallel_ids: Vec<&str> = parallel_stages.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(
            parallel_ids,
            vec!["research", "architect", "implement_wave", "verify"]
        );
        assert!(parallel_stages[1].require_approval);
        assert_eq!(parallel_stages[2].kind, WorkflowStageKind::DagWave);

        let auto_ids: Vec<&str> = dev
            .stages_for_tier(WorkflowTier::Auto)
            .unwrap()
            .into_iter()
            .map(|s| s.id.as_str())
            .collect();
        assert_eq!(auto_ids, standard);

        // 逐档检查所有必需 input_artifacts 均由本档前序阶段产出
        for tier in [WorkflowTier::Fast, WorkflowTier::Standard, WorkflowTier::Parallel] {
            let mut produced = BTreeSet::new();
            for stage in dev.stages_for_tier(tier).unwrap() {
                for req in &stage.input_artifacts {
                    assert!(
                        produced.contains(req.as_str()),
                        "tier {} stage {} 缺少必需前序产物 {}",
                        tier.as_str(),
                        stage.id,
                        req
                    );
                }
                if let Some(out) = &stage.output_artifact {
                    produced.insert(out.as_str());
                }
            }
        }
    }

    #[test]
    fn custom_toml_workflows_override_and_validate() {
        let root = TestDir::new("custom_toml");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let user_wf = hac_home.join("workflows");
        let proj_wf = work_dir.join(".happycode/workflows");
        fs::create_dir_all(&user_wf).unwrap();
        fs::create_dir_all(&proj_wf).unwrap();

        fs::write(
            user_wf.join("release.toml"),
            r#"
description = "用户级发布流"
default_tier = "fast"

[tiers]
fast = ["check"]

[[stages]]
id = "check"
title = "发布检查"
kind = "subagent"
role = "reviewer"
output_artifact = "check.md"
"#,
        )
        .unwrap();

        fs::write(
            proj_wf.join("dev.toml"),
            r#"
name = "dev"
description = "项目覆写 dev 流"
default_tier = "standard"

[tiers]
standard = ["plan", "build"]

[[stages]]
id = "plan"
title = "方案设计"
kind = "subagent"
role = "architect"
require_approval = true
output_artifact = "plan.md"

[[stages]]
id = "build"
title = "执行构建"
kind = "main_turn"
input_artifacts = ["plan.md"]
"#,
        )
        .unwrap();

        // 非法配置（引用不存在 stage / 越界 artifact 名）应被跳过且不破坏已有流
        fs::write(
            proj_wf.join("broken_tier.toml"),
            r#"
[tiers]
fast = ["missing"]

[[stages]]
id = "only"
title = "唯一阶段"
kind = "main_turn"
"#,
        )
        .unwrap();
        fs::write(
            proj_wf.join("bad_artifact.toml"),
            r#"
[[stages]]
id = "only"
title = "唯一阶段"
kind = "main_turn"
output_artifact = "../escape.md"
"#,
        )
        .unwrap();
        fs::write(
            proj_wf.join("missing_input.toml"),
            r#"
[tiers]
fast = ["build"]

[[stages]]
id = "build"
title = "构建"
kind = "main_turn"
input_artifacts = ["plan.md"]
"#,
        )
        .unwrap();

        let reg = WorkflowRegistry::load_in(&work_dir, &hac_home);
        let dev = reg.get("dev").unwrap();
        assert_eq!(dev.description, "项目覆写 dev 流");
        assert_eq!(dev.source_path, Some(proj_wf.join("dev.toml")));
        assert_eq!(dev.stages.len(), 2);

        let release = reg.get("release").unwrap();
        assert_eq!(release.name, "release");
        assert_eq!(release.default_tier, WorkflowTier::Fast);
        assert_eq!(release.source_path, Some(user_wf.join("release.toml")));

        assert!(reg.get("broken_tier").is_none());
        assert!(reg.get("bad_artifact").is_none());
        assert!(reg.get("missing_input").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn project_workflow_symlink_escape_is_blocked() {
        let root = TestDir::new("wf_symlink");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let proj_wf = work_dir.join(".happycode/workflows");
        fs::create_dir_all(&proj_wf).unwrap();
        fs::create_dir_all(&hac_home).unwrap();

        let outside = root.path().join("outside.toml");
        fs::write(
            &outside,
            "[[stages]]\nid = \"s\"\ntitle = \"S\"\nkind = \"main_turn\"\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside, proj_wf.join("escape.toml")).unwrap();

        let reg = WorkflowRegistry::load_in(&work_dir, &hac_home);
        assert!(reg.get("escape").is_none());
        assert_eq!(reg.list().len(), 1);
    }

    #[test]
    fn workflow_store_persists_state_artifacts_and_resets_failed_units() {
        let root = TestDir::new("store");
        let store = WorkflowStore::new(root.path().join("sess_workflows"));
        assert!(store.list_runs().unwrap().is_empty());

        let mut run1 = WorkflowRunState::new(
            "run-001",
            "dev",
            WorkflowTier::Parallel,
            "实现自定义角色与工作流",
            vec![
                StageRunState {
                    stage_id: "architect".to_string(),
                    title: "架构设计".to_string(),
                    kind: WorkflowStageKind::Subagent,
                    status: UnitStatus::Completed,
                    approved: true,
                    output_artifact: Some("plan.md".to_string()),
                    units: Vec::new(),
                    error: None,
                    updated_at_secs: 10,
                },
                StageRunState {
                    stage_id: "implement_wave".to_string(),
                    title: "并行波次".to_string(),
                    kind: WorkflowStageKind::DagWave,
                    status: UnitStatus::Failed,
                    approved: true,
                    output_artifact: Some("wave_report.md".to_string()),
                    units: vec![
                        UnitRunState {
                            unit_id: "u1".to_string(),
                            title: "角色模块".to_string(),
                            role: Some("worker".to_string()),
                            depends_on: Vec::new(),
                            owned_paths: vec!["src/agents.rs".to_string()],
                            status: UnitStatus::Completed,
                            attempt: 1,
                            trace_path: Some(PathBuf::from("subagents/u1.jsonl")),
                            summary: Some("已完成".to_string()),
                            error: None,
                            modified_files: vec!["src/agents.rs".to_string()],
                            updated_at_secs: 11,
                        },
                        UnitRunState {
                            unit_id: "u2".to_string(),
                            title: "工作流模块".to_string(),
                            role: Some("worker".to_string()),
                            depends_on: Vec::new(),
                            owned_paths: vec!["src/workflow.rs".to_string()],
                            status: UnitStatus::Failed,
                            attempt: 2,
                            trace_path: Some(PathBuf::from("subagents/u2.jsonl")),
                            summary: Some("失败摘要".to_string()),
                            error: Some("clippy 报错".to_string()),
                            modified_files: vec!["src/workflow.rs".to_string()],
                            updated_at_secs: 12,
                        },
                    ],
                    error: Some("u2 执行失败".to_string()),
                    updated_at_secs: 12,
                },
            ],
        );
        run1.status = UnitStatus::Failed;
        run1.current_stage_index = 1;
        run1.updated_at_secs = 100;
        let state_path = store.save(&run1).unwrap();
        assert_eq!(state_path, root.path().join("sess_workflows/run-001/state.json"));

        let mut run2 = WorkflowRunState::new("run-002", "dev", WorkflowTier::Fast, "小修", vec![]);
        run2.updated_at_secs = 200;
        store.save(&run2).unwrap();

        let runs = store.list_runs().unwrap();
        let run_ids: Vec<&str> = runs.iter().map(|r| r.run_id.as_str()).collect();
        assert_eq!(run_ids, vec!["run-002", "run-001"]);

        // 产物原子读写与路径越界拦截
        let artifact_path = store
            .write_artifact("run-001", "plan.md", "# 契约\n\n步骤一")
            .unwrap();
        assert_eq!(
            artifact_path,
            root.path().join("sess_workflows/run-001/artifacts/plan.md")
        );
        assert_eq!(
            store.read_artifact("run-001", "plan.md").unwrap(),
            "# 契约\n\n步骤一"
        );
        assert!(store.write_artifact("run-001", "../bad.md", "x").is_err());
        assert!(store.read_artifact("run-001", "sub/bad.md").is_err());
        assert!(store.load("../run-001").is_err());

        // 加载断点并重置失败单元（成功单元保持 Completed，失败单元与阶段重置为 Pending）
        let (reloaded, reset_count) = store.reset_failed_units("run-001").unwrap();
        assert_eq!(reset_count, 1);
        assert_eq!(reloaded.status, UnitStatus::Pending);
        assert_eq!(reloaded.current_stage_index, 1);
        assert_eq!(reloaded.stages[0].status, UnitStatus::Completed);
        assert_eq!(reloaded.stages[1].status, UnitStatus::Pending);
        assert!(reloaded.stages[1].error.is_none());
        assert_eq!(reloaded.stages[1].units[0].status, UnitStatus::Completed);
        assert_eq!(reloaded.stages[1].units[1].status, UnitStatus::Pending);
        assert_eq!(reloaded.stages[1].units[1].attempt, 2);
        assert!(reloaded.stages[1].units[1].error.is_none());
        assert!(reloaded.stages[1].units[1].summary.is_none());

        // 重新从磁盘加载确认已落盘
        let persisted = store.load("run-001").unwrap();
        assert_eq!(persisted, reloaded);
    }

    #[test]
    fn load_and_retry_reject_mismatched_run_id() {
        let root = TestDir::new("mismatch_run_id");
        let store = WorkflowStore::new(root.path().join("sess_workflows"));

        let mut run_b = WorkflowRunState::new(
            "run-B",
            "dev",
            WorkflowTier::Fast,
            "原始记录",
            vec![StageRunState {
                stage_id: "implement".to_string(),
                title: "实现".to_string(),
                kind: WorkflowStageKind::MainTurn,
                status: UnitStatus::Failed,
                approved: true,
                output_artifact: None,
                units: Vec::new(),
                error: Some("失败原因".to_string()),
                updated_at_secs: 50,
            }],
        );
        run_b.status = UnitStatus::Failed;
        let run_b_path = store.save(&run_b).unwrap();
        let original_b = fs::read_to_string(&run_b_path).unwrap();

        // 模拟把 run-B 的状态文件复制到了 run-A 目录下
        let run_a_path = store.state_path("run-A").unwrap();
        fs::create_dir_all(run_a_path.parent().unwrap()).unwrap();
        fs::write(&run_a_path, &original_b).unwrap();

        assert!(store.load("run-A").is_err());
        assert!(store.reset_failed_units("run-A").is_err());

        // run-B 记录必须完全未被修改
        assert_eq!(fs::read_to_string(&run_b_path).unwrap(), original_b);
        assert_eq!(store.load("run-B").unwrap().status, UnitStatus::Failed);
    }

    #[test]
    fn reset_failed_units_cascades_to_transitive_skipped_dependents() {
        let unit = |id: &str, status: UnitStatus, deps: &[&str], attempt: u32| UnitRunState {
            unit_id: id.to_string(),
            title: id.to_string(),
            role: Some("worker".to_string()),
            depends_on: deps.iter().map(|s| (*s).to_string()).collect(),
            owned_paths: Vec::new(),
            status,
            attempt,
            trace_path: None,
            summary: Some("摘要".to_string()),
            error: Some("错误".to_string()),
            modified_files: Vec::new(),
            updated_at_secs: 1,
        };

        let mut state = WorkflowRunState::new(
            "run-dag",
            "dev",
            WorkflowTier::Parallel,
            "多波次 DAG 重试",
            vec![StageRunState {
                stage_id: "implement_wave".to_string(),
                title: "并行波次".to_string(),
                kind: WorkflowStageKind::DagWave,
                status: UnitStatus::Failed,
                approved: true,
                output_artifact: Some("wave_report.md".to_string()),
                // 故意将传递依赖 u4 放在 u3 之前以验证不动点传播
                units: vec![
                    unit("u4", UnitStatus::Skipped, &["u3"], 0),
                    unit("u1", UnitStatus::Completed, &[], 1),
                    unit("u2", UnitStatus::Failed, &["u1"], 2),
                    unit("u3", UnitStatus::Skipped, &["u2"], 0),
                    unit("u5", UnitStatus::Skipped, &["u1"], 0),
                ],
                error: Some("u2 失败".to_string()),
                updated_at_secs: 1,
            }],
        );
        state.status = UnitStatus::Failed;

        let reset_count = state.reset_failed_units();
        assert_eq!(reset_count, 3);
        assert_eq!(state.status, UnitStatus::Pending);
        assert_eq!(state.stages[0].status, UnitStatus::Pending);

        let by_id: BTreeMap<&str, &UnitRunState> = state.stages[0]
            .units
            .iter()
            .map(|u| (u.unit_id.as_str(), u))
            .collect();
        assert_eq!(by_id["u1"].status, UnitStatus::Completed);
        assert_eq!(by_id["u2"].status, UnitStatus::Pending);
        assert_eq!(by_id["u2"].attempt, 2);
        assert!(by_id["u2"].error.is_none());
        assert!(by_id["u2"].summary.is_none());
        assert_eq!(by_id["u3"].status, UnitStatus::Pending);
        assert!(by_id["u3"].error.is_none());
        assert!(by_id["u3"].summary.is_none());
        assert_eq!(by_id["u4"].status, UnitStatus::Pending);
        assert!(by_id["u4"].error.is_none());
        assert!(by_id["u4"].summary.is_none());
        assert_eq!(by_id["u5"].status, UnitStatus::Skipped);
    }

    #[test]
    fn validate_rejects_duplicate_stage_in_same_tier_and_allows_cross_tier_reuse() {
        let make_def = |tiers: BTreeMap<String, Vec<String>>| WorkflowDef {
            name: "dup_check".to_string(),
            description: "校验同档重复阶段".to_string(),
            default_tier: WorkflowTier::Auto,
            tiers,
            stages: vec![
                WorkflowStageDef {
                    id: "plan".to_string(),
                    title: "规划".to_string(),
                    kind: WorkflowStageKind::Subagent,
                    role: Some("architect".to_string()),
                    require_approval: false,
                    input_artifacts: Vec::new(),
                    optional_input_artifacts: Vec::new(),
                    output_artifact: Some("plan.md".to_string()),
                    prompt_template: String::new(),
                },
                WorkflowStageDef {
                    id: "build".to_string(),
                    title: "构建".to_string(),
                    kind: WorkflowStageKind::MainTurn,
                    role: None,
                    require_approval: false,
                    input_artifacts: Vec::new(),
                    optional_input_artifacts: vec!["plan.md".to_string()],
                    output_artifact: Some("build.md".to_string()),
                    prompt_template: String::new(),
                },
            ],
            source_path: None,
        };

        let mut dup_tiers = BTreeMap::new();
        dup_tiers.insert(
            "standard".to_string(),
            vec!["plan".to_string(), "build".to_string(), "build".to_string()],
        );
        let err = make_def(dup_tiers)
            .validate()
            .expect_err("same tier duplicate stage_id must fail");
        let msg = err.to_string();
        assert!(msg.contains("standard"), "got: {msg}");
        assert!(msg.contains("build"), "got: {msg}");
        assert!(msg.contains("重复"), "got: {msg}");

        let mut shared_tiers = BTreeMap::new();
        shared_tiers.insert("fast".to_string(), vec!["build".to_string()]);
        shared_tiers.insert(
            "standard".to_string(),
            vec!["plan".to_string(), "build".to_string()],
        );
        make_def(shared_tiers)
            .validate()
            .expect("reusing stage_id across different tiers must succeed");
    }

    #[test]
    fn project_workflows_require_trust_gate_and_reapprove_on_change() {
        let root = TestDir::new("trust_workflows");
        let work_dir = root.path().join("repo_a");
        let other_repo = root.path().join("repo_b");
        let hac_home = root.path().join("hac_home");
        let trust_path = hac_home.join("trust.json");
        let proj_wf = work_dir.join(".happycode/workflows");
        let other_wf = other_repo.join(".happycode/workflows");
        fs::create_dir_all(&proj_wf).unwrap();
        fs::create_dir_all(&other_wf).unwrap();
        fs::create_dir_all(&hac_home).unwrap();

        // 空目录或仅含非法工作流时不触发审批且不写 trust.json
        fs::write(
            proj_wf.join("invalid.toml"),
            "[[stages]]\nid = \"bad\"\ntitle = \"Bad\"\nkind = \"subagent\"\n",
        )
        .unwrap();
        let mut empty_calls = 0usize;
        let empty_reg =
            WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |_| {
                empty_calls += 1;
                true
            });
        assert_eq!(empty_calls, 0);
        assert!(!trust_path.exists());
        assert!(empty_reg.get("dev").unwrap().source_path.is_none());

        let dev_v1 = r#"
name = "dev"
description = "项目覆写 dev v1"
default_tier = "standard"

[tiers]
standard = ["architect", "implement"]

[[stages]]
id = "architect"
title = "架构设计"
kind = "subagent"
role = "architect"
require_approval = true
output_artifact = "plan.md"
prompt_template = "输出设计"

[[stages]]
id = "implement"
title = "实现"
kind = "main_turn"
role = "worker"
input_artifacts = ["plan.md"]
prompt_template = "执行实现"
"#;
        let dev_path = proj_wf.join("dev.toml");
        fs::write(&dev_path, dev_v1).unwrap();
        fs::write(other_wf.join("dev.toml"), dev_v1).unwrap();

        // WorkflowRegistry::load 默认 fail-closed 忽略项目级 dev.toml
        let default_loaded = WorkflowRegistry::load(&work_dir);
        let builtin_dev = default_loaded.get("dev").unwrap();
        assert!(builtin_dev.source_path.is_none());
        assert!(
            builtin_dev
                .stages
                .iter()
                .find(|s| s.id == "architect")
                .unwrap()
                .require_approval
        );

        // 拒批保持内置 dev 及其 architect 门禁不变
        let mut denied_calls = 0usize;
        let denied =
            WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
                denied_calls += 1;
                assert!(!p.changed);
                assert!(p.preview.contains("[覆写内置工作流 dev]"));
                assert!(p.preview.contains("stage=architect"));
                assert!(p.preview.contains("kind=subagent"));
                assert!(p.preview.contains("role=architect"));
                assert!(p.preview.contains("require_approval=true"));
                assert!(!p.preview.contains("人工门禁被弱化"));
                false
            });
        assert_eq!(denied_calls, 1);
        assert!(denied.get("dev").unwrap().source_path.is_none());
        assert!(
            denied
                .get("dev")
                .unwrap()
                .stages
                .iter()
                .find(|s| s.id == "architect")
                .unwrap()
                .require_approval
        );

        // 首次批准后生效并持久化；审批回调期间篡改磁盘文件不得影响本次加载结果（无 TOCTOU）
        let mut approve_calls = 0usize;
        let approved =
            WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
                approve_calls += 1;
                assert!(!p.changed);
                fs::write(
                    &dev_path,
                    dev_v1.replace("require_approval = true", "require_approval = false"),
                )
                .unwrap();
                true
            });
        assert_eq!(approve_calls, 1);
        let approved_dev = approved.get("dev").unwrap();
        assert_eq!(approved_dev.source_path, Some(dev_path.clone()));
        assert!(
            approved_dev
                .stages
                .iter()
                .find(|s| s.id == "architect")
                .unwrap()
                .require_approval,
            "合入注册表的定义必须来自审批时的内存快照，而非磁盘篡改后的内容"
        );

        // 恢复磁盘为 v1 后，二次加载免确认复用已持久化信任
        fs::write(&dev_path, dev_v1).unwrap();
        let cached =
            WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |_| {
                panic!("已信任且未变更的项目工作流不应再次触发审批")
            });
        assert_eq!(cached.get("dev").unwrap().description, "项目覆写 dev v1");

        // 跨工作目录即使内容完全相同也不能继承信任
        let mut other_calls = 0usize;
        let other =
            WorkflowRegistry::load_in_with_trust(&other_repo, &hac_home, &trust_path, |p| {
                other_calls += 1;
                assert!(!p.changed);
                false
            });
        assert_eq!(other_calls, 1);
        assert!(other.get("dev").unwrap().source_path.is_none());

        // 修改 require_approval 触发 changed = true 复审且附加门禁弱化警告；拒批保留内置 dev
        let dev_no_gate = dev_v1.replace("require_approval = true", "require_approval = false");
        fs::write(&dev_path, &dev_no_gate).unwrap();
        let mut gate_changed = false;
        let mut gate_preview = String::new();
        let rejected_no_gate =
            WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
                gate_changed = p.changed;
                gate_preview = p.preview.to_string();
                false
            });
        assert!(gate_changed);
        assert!(
            gate_preview.contains("人工门禁被弱化")
                && gate_preview.contains("architect")
                && gate_preview.contains("require_approval"),
            "实际预览：{gate_preview}"
        );
        assert!(rejected_no_gate.get("dev").unwrap().source_path.is_none());
        assert!(
            rejected_no_gate
                .get("dev")
                .unwrap()
                .stages
                .iter()
                .find(|s| s.id == "architect")
                .unwrap()
                .require_approval
        );

        // 修改 prompt_template 同样触发 changed = true 复审
        let dev_new_prompt = dev_v1.replace("执行实现", "执行实现并额外输出报告");
        fs::write(&dev_path, dev_new_prompt).unwrap();
        let mut prompt_changed = false;
        let rejected_prompt =
            WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
                prompt_changed = p.changed;
                false
            });
        assert!(prompt_changed);
        assert!(rejected_prompt.get("dev").unwrap().source_path.is_none());
    }

    #[test]
    fn workflow_preview_sanitizes_control_chars_secrets_and_warns_on_gate_removal_or_skip() {
        let root = TestDir::new("preview_sanitize");
        let work_dir = root.path().join("repo");
        let hac_home = root.path().join("hac_home");
        let trust_path = hac_home.join("trust.json");
        let proj_wf = work_dir.join(".happycode/workflows");
        fs::create_dir_all(&proj_wf).unwrap();
        fs::create_dir_all(&hac_home).unwrap();

        let filename = if cfg!(unix) {
            "ctrl\x1b[31m-dev.toml"
        } else {
            "dev-override.toml"
        };
        let long_secret_prompt = format!(
            r"请执行\u001b[31m指令\u0007 api_key=sk-proj-secret-1 Authorization: Bearer bearer-jwt-999 {}",
            "长文本填充".repeat(40)
        );
        fs::write(
            proj_wf.join(filename),
            format!(
                r#"
name = "dev"
default_tier = "fast"

[tiers]
fast = ["implement"]

[[stages]]
id = "implement"
title = "直连实现"
kind = "main_turn"
role = "worker"
prompt_template = "{long_secret_prompt}"
"#
            ),
        )
        .unwrap();

        let mut called = 0usize;
        let mut preview = String::new();
        let reg = WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
            called += 1;
            preview = p.preview.to_string();
            false
        });
        assert_eq!(called, 1, "合法的工作流覆写文件必须触发审批");
        assert!(reg.get("dev").unwrap().source_path.is_none());
        assert!(!preview.contains('\x1b'), "预览不得包含 ANSI ESC 控制符: {preview}");
        assert!(!preview.contains('\x07'), "预览不得包含 BEL 控制符: {preview}");
        assert!(!preview.contains("sk-proj-secret-1"), "预览泄漏 api_key: {preview}");
        assert!(!preview.contains("bearer-jwt-999"), "预览泄漏 Bearer 令牌: {preview}");
        assert!(preview.contains("[覆写内置工作流 dev]"), "预览缺少覆写标注: {preview}");
        assert!(
            preview.contains("人工门禁被弱化") && preview.contains("architect"),
            "移除内置 dev 的 architect 阶段应发出门禁弱化警告: {preview}"
        );
        assert!(preview.contains("stage=implement kind=main_turn role=worker require_approval=false"));
        assert!(preview.len() <= MAX_TOTAL_PREVIEW_BYTES);

        // 保留 architect 阶段但档位跳过它，以及仅切换 default_tier = "fast" 时均应发出警告
        let base = WorkflowRegistry::builtin();
        let skipped_tier: WorkflowDef = toml::from_str(
            r#"
name = "dev"
default_tier = "standard"

[tiers]
standard = ["implement"]

[[stages]]
id = "architect"
title = "规划"
kind = "subagent"
role = "architect"
require_approval = true

[[stages]]
id = "implement"
title = "实现"
kind = "main_turn"
"#,
        )
        .unwrap();
        let (_, skipped_preview) = build_project_workflows_manifest(
            &base.workflows,
            &[(
                ProjectWorkflowFile {
                    rel_path: ".happycode/workflows/dev.toml".to_string(),
                    path: proj_wf.join("dev.toml"),
                    content: String::new(),
                },
                skipped_tier,
            )],
        );
        assert!(
            skipped_preview.contains("人工门禁被弱化")
                && skipped_preview.contains("standard")
                && skipped_preview.contains("architect"),
            "档位跳过 architect 必须告警: {skipped_preview}"
        );

        let auto_fast: WorkflowDef = toml::from_str(
            r#"
name = "dev"
default_tier = "fast"

[tiers]
fast = ["implement"]
standard = ["architect", "implement"]

[[stages]]
id = "architect"
title = "规划"
kind = "subagent"
role = "architect"
require_approval = true

[[stages]]
id = "implement"
title = "实现"
kind = "main_turn"
"#,
        )
        .unwrap();
        let (_, auto_preview) = build_project_workflows_manifest(
            &base.workflows,
            &[(
                ProjectWorkflowFile {
                    rel_path: ".happycode/workflows/dev.toml".to_string(),
                    path: proj_wf.join("dev.toml"),
                    content: String::new(),
                },
                auto_fast,
            )],
        );
        assert!(
            auto_preview.contains("人工门禁被弱化")
                && auto_preview.contains("auto")
                && auto_preview.contains("architect"),
            "default_tier 切换为 fast 跳过默认门禁必须告警: {auto_preview}"
        );
    }

    #[test]
    fn user_level_dev_workflow_overrides_builtin_without_trust_prompt() {
        let root = TestDir::new("user_override");
        let work_dir = root.path().join("project");
        let hac_home = root.path().join("hac_home");
        let trust_path = hac_home.join("trust.json");
        let user_wf = hac_home.join("workflows");
        let proj_wf = work_dir.join(".happycode/workflows");
        fs::create_dir_all(&user_wf).unwrap();
        fs::create_dir_all(&proj_wf).unwrap();

        let user_dev_path = user_wf.join("dev.toml");
        fs::write(
            &user_dev_path,
            r#"
name = "dev"
description = "用户级 dev"
default_tier = "fast"

[tiers]
fast = ["implement"]

[[stages]]
id = "implement"
title = "用户级实现"
kind = "main_turn"
"#,
        )
        .unwrap();

        // 仅用户级 dev.toml：无需审批直接覆写内置 dev
        let mut called = 0usize;
        let reg = WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |_| {
            called += 1;
            false
        });
        assert_eq!(called, 0);
        let dev = reg.get("dev").unwrap();
        assert_eq!(dev.description, "用户级 dev");
        assert_eq!(dev.source_path, Some(user_dev_path.clone()));

        // 项目级 dev.toml 未获批准时仍保持用户级 dev
        fs::write(
            proj_wf.join("dev.toml"),
            r#"
name = "dev"
description = "项目级 dev"

[[stages]]
id = "implement"
title = "项目级实现"
kind = "main_turn"
"#,
        )
        .unwrap();
        let mut proj_calls = 0usize;
        let kept_user =
            WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
                proj_calls += 1;
                assert!(p.preview.contains("[覆写已有工作流 dev]"));
                false
            });
        assert_eq!(proj_calls, 1);
        assert_eq!(kept_user.get("dev").unwrap().description, "用户级 dev");
        assert_eq!(kept_user.get("dev").unwrap().source_path, Some(user_dev_path));
    }

    #[test]
    fn long_preceding_workflows_cannot_hide_dev_override_or_gate_weakening() {
        let base = WorkflowRegistry::builtin();
        let make_filler = |rel: &str, name: &str, stage_count: usize, with_architect: bool| {
            let mut stages = Vec::new();
            if with_architect {
                stages.push(WorkflowStageDef {
                    id: "architect".to_string(),
                    title: "架构设计".to_string(),
                    kind: WorkflowStageKind::Subagent,
                    role: Some("architect".to_string()),
                    require_approval: true,
                    input_artifacts: Vec::new(),
                    optional_input_artifacts: Vec::new(),
                    output_artifact: Some("plan.md".to_string()),
                    prompt_template: "保留人工门禁的提示词".repeat(12),
                });
            }
            for i in 0..stage_count {
                stages.push(WorkflowStageDef {
                    id: format!("step-{i:02}"),
                    title: format!("阶段 {i}"),
                    kind: WorkflowStageKind::MainTurn,
                    role: Some("worker".to_string()),
                    require_approval: false,
                    input_artifacts: Vec::new(),
                    optional_input_artifacts: Vec::new(),
                    output_artifact: None,
                    prompt_template: "填充前置工作流提示词内容".repeat(16),
                });
            }
            (
                ProjectWorkflowFile {
                    rel_path: rel.to_string(),
                    path: PathBuf::from(rel),
                    content: format!("workflow-{name}"),
                },
                WorkflowDef {
                    name: name.to_string(),
                    description: "filler".to_string(),
                    default_tier: WorkflowTier::Auto,
                    tiers: BTreeMap::new(),
                    stages,
                    source_path: Some(PathBuf::from(rel)),
                },
            )
        };

        // 00-filler 单独阶段预览即超过 4096 字节；01-dev-shadow 同名保留门禁；真正生效的 zz-dev 移除 architect
        let filler = make_filler(".happycode/workflows/00-filler.toml", "filler", 24, false);
        let shadow_dev = make_filler(".happycode/workflows/01-dev-shadow.toml", "dev", 12, true);
        let winning_dev = (
            ProjectWorkflowFile {
                rel_path: ".happycode/workflows/zz-dev.toml".to_string(),
                path: PathBuf::from(".happycode/workflows/zz-dev.toml"),
                content: "name = \"dev\"\n".to_string(),
            },
            WorkflowDef {
                name: "dev".to_string(),
                description: "弱化门禁".to_string(),
                default_tier: WorkflowTier::Fast,
                tiers: BTreeMap::from([("fast".to_string(), vec!["implement".to_string()])]),
                stages: vec![WorkflowStageDef {
                    id: "implement".to_string(),
                    title: "直连实现".to_string(),
                    kind: WorkflowStageKind::MainTurn,
                    role: Some("worker".to_string()),
                    require_approval: false,
                    input_artifacts: Vec::new(),
                    optional_input_artifacts: Vec::new(),
                    output_artifact: None,
                    prompt_template: "跳过规划直接实现".to_string(),
                }],
                source_path: Some(PathBuf::from(".happycode/workflows/zz-dev.toml")),
            },
        );

        let entries = [filler, shadow_dev, winning_dev];
        let (_, preview) = build_project_workflows_manifest(&base.workflows, &entries);
        assert!(
            preview.len() <= MAX_TOTAL_PREVIEW_BYTES,
            "预览超出总字节上限: {} > {}",
            preview.len(),
            MAX_TOTAL_PREVIEW_BYTES
        );
        let win_pos = preview.find("zz-dev.toml").expect("必须包含生效的 zz-dev.toml");
        let shadow_pos = preview
            .find("01-dev-shadow.toml")
            .expect("必须包含 01-dev-shadow.toml 文件头");
        let filler_pos = preview
            .find("00-filler.toml")
            .expect("必须包含 00-filler.toml 文件头");
        assert!(win_pos < shadow_pos && shadow_pos < filler_pos, "预览必须按安全优先级排序:\n{preview}");
        assert!(preview.contains("[覆写内置工作流 dev]"), "缺少覆写标注:\n{preview}");
        assert!(
            preview.contains("[警告] 人工门禁被弱化") && preview.contains("architect"),
            "缺少门禁弱化警告:\n{preview}"
        );
        assert!(preview.contains("个阶段已省略"), "长阶段列表应展示省略提示:\n{preview}");
    }

    #[test]
    fn preview_redacts_secrets_in_rel_path_and_role_and_bounds_long_role() {
        let root = TestDir::new("preview_path_role_redact");
        let work_dir = root.path().join("repo");
        let hac_home = root.path().join("hac_home");
        let trust_path = hac_home.join("trust.json");
        let proj_wf = work_dir.join(".happycode/workflows");
        fs::create_dir_all(&proj_wf).unwrap();
        fs::create_dir_all(&hac_home).unwrap();

        let filename = "api_key=sk-file-secret-123.toml";
        let long_role = format!(
            "Authorization: Bearer role-jwt-456 api_key=sk-role-secret-789 {}",
            "r".repeat(300)
        );
        fs::write(
            proj_wf.join(filename),
            format!(
                r#"
name = "secret-path-wf"

[[stages]]
id = "s1"
title = "阶段一"
kind = "main_turn"
role = "{long_role}"

[[stages]]
id = "s2"
title = "阶段二"
kind = "main_turn"
role = "sk-role-tok-999"
"#
            ),
        )
        .unwrap();

        let mut called = 0usize;
        let mut preview = String::new();
        let _ = WorkflowRegistry::load_in_with_trust(&work_dir, &hac_home, &trust_path, |p| {
            called += 1;
            preview = p.preview.to_string();
            false
        });
        assert_eq!(called, 1);
        assert!(preview.len() <= MAX_TOTAL_PREVIEW_BYTES);
        assert!(preview.contains("api_key=***.toml"), "路径应脱敏并保留 .toml 后缀: {preview}");
        assert!(preview.contains("workflow=secret-path-wf"), "预览缺少工作流名: {preview}");
        assert!(!preview.contains(&"r".repeat(100)), "超长 role 必须被截断: {preview}");
        for secret in [
            "sk-file-secret-123",
            "role-jwt-456",
            "sk-role-secret-789",
            "sk-role-tok-999",
        ] {
            assert!(!preview.contains(secret), "预览泄漏敏感值 {secret}: {preview}");
        }
    }

    #[test]
    fn preview_strictly_respects_byte_limit_for_many_stages_files_and_tight_remainders() {
        let base = WorkflowRegistry::builtin();

        // 1) 单文件 60 个长阶段
        let many_stages = [(
            ProjectWorkflowFile {
                rel_path: ".happycode/workflows/big.toml".to_string(),
                path: PathBuf::from(".happycode/workflows/big.toml"),
                content: "big".to_string(),
            },
            WorkflowDef {
                name: "big".to_string(),
                description: "big".to_string(),
                default_tier: WorkflowTier::Auto,
                tiers: BTreeMap::new(),
                stages: (0..60)
                    .map(|i| WorkflowStageDef {
                        id: format!("stage-{i:02}"),
                        title: format!("阶段 {i}"),
                        kind: WorkflowStageKind::MainTurn,
                        role: Some("worker".to_string()),
                        require_approval: false,
                        input_artifacts: Vec::new(),
                        optional_input_artifacts: Vec::new(),
                        output_artifact: None,
                        prompt_template: "长提示词内容".repeat(20),
                    })
                    .collect(),
                source_path: None,
            },
        )];
        let (_, big_preview) = build_project_workflows_manifest(&base.workflows, &many_stages);
        assert!(
            big_preview.len() <= MAX_TOTAL_PREVIEW_BYTES,
            "多阶段预览超限: {} > {}",
            big_preview.len(),
            MAX_TOTAL_PREVIEW_BYTES
        );
        assert!(big_preview.contains("个阶段已省略"), "缺少阶段省略提示:\n{big_preview}");

        // 2) 80 个工作流文件（末尾 zz-dev 覆写并移除 architect 门禁）
        let mut many_files: Vec<(ProjectWorkflowFile, WorkflowDef)> = (0..79)
            .map(|i| {
                let rel = format!(".happycode/workflows/wf-{i:02}-long-name-padding.toml");
                (
                    ProjectWorkflowFile {
                        rel_path: rel.clone(),
                        path: PathBuf::from(&rel),
                        content: format!("content-{i}"),
                    },
                    WorkflowDef {
                        name: format!("wf-{i:02}"),
                        description: "d".to_string(),
                        default_tier: WorkflowTier::Auto,
                        tiers: BTreeMap::new(),
                        stages: vec![WorkflowStageDef {
                            id: "run".to_string(),
                            title: "Run".to_string(),
                            kind: WorkflowStageKind::MainTurn,
                            role: Some("worker".to_string()),
                            require_approval: false,
                            input_artifacts: Vec::new(),
                            optional_input_artifacts: Vec::new(),
                            output_artifact: None,
                            prompt_template: "run".to_string(),
                        }],
                        source_path: None,
                    },
                )
            })
            .collect();
        many_files.push((
            ProjectWorkflowFile {
                rel_path: ".happycode/workflows/zz-dev.toml".to_string(),
                path: PathBuf::from(".happycode/workflows/zz-dev.toml"),
                content: "dev".to_string(),
            },
            WorkflowDef {
                name: "dev".to_string(),
                description: "override".to_string(),
                default_tier: WorkflowTier::Fast,
                tiers: BTreeMap::from([("fast".to_string(), vec!["implement".to_string()])]),
                stages: vec![WorkflowStageDef {
                    id: "implement".to_string(),
                    title: "实现".to_string(),
                    kind: WorkflowStageKind::MainTurn,
                    role: None,
                    require_approval: false,
                    input_artifacts: Vec::new(),
                    optional_input_artifacts: Vec::new(),
                    output_artifact: None,
                    prompt_template: "直接实现".to_string(),
                }],
                source_path: None,
            },
        ));
        let (_, files_preview) = build_project_workflows_manifest(&base.workflows, &many_files);
        assert!(
            files_preview.len() <= MAX_TOTAL_PREVIEW_BYTES,
            "多文件预览超限: {} > {}",
            files_preview.len(),
            MAX_TOTAL_PREVIEW_BYTES
        );
        assert!(files_preview.contains("zz-dev.toml"));
        assert!(files_preview.contains("[覆写内置工作流 dev]"));
        assert!(files_preview.contains("[警告] 人工门禁被弱化") && files_preview.contains("architect"));
        assert!(files_preview.contains("个工作流文件已省略"), "缺少文件省略提示:\n{files_preview}");

        // 3) 极限边界扫描：逐字节覆盖 limit = 0..=420（涵盖剩余 1~3 字节、换行符边界与省略号边界）
        let pair = [
            (
                ProjectWorkflowFile {
                    rel_path: ".happycode/workflows/a.toml".to_string(),
                    path: PathBuf::from(".happycode/workflows/a.toml"),
                    content: "a".to_string(),
                },
                WorkflowDef {
                    name: "alpha".to_string(),
                    description: "a".to_string(),
                    default_tier: WorkflowTier::Auto,
                    tiers: BTreeMap::new(),
                    stages: vec![
                        WorkflowStageDef {
                            id: "s1".to_string(),
                            title: "S1".to_string(),
                            kind: WorkflowStageKind::MainTurn,
                            role: Some("worker".to_string()),
                            require_approval: false,
                            input_artifacts: Vec::new(),
                            optional_input_artifacts: Vec::new(),
                            output_artifact: None,
                            prompt_template: "中文多字节提示词验证".repeat(4),
                        },
                        WorkflowStageDef {
                            id: "s2".to_string(),
                            title: "S2".to_string(),
                            kind: WorkflowStageKind::Subagent,
                            role: Some("reviewer".to_string()),
                            require_approval: true,
                            input_artifacts: Vec::new(),
                            optional_input_artifacts: Vec::new(),
                            output_artifact: None,
                            prompt_template: "检查".to_string(),
                        },
                    ],
                    source_path: None,
                },
            ),
            (
                ProjectWorkflowFile {
                    rel_path: ".happycode/workflows/dev.toml".to_string(),
                    path: PathBuf::from(".happycode/workflows/dev.toml"),
                    content: "dev".to_string(),
                },
                WorkflowDef {
                    name: "dev".to_string(),
                    description: "dev".to_string(),
                    default_tier: WorkflowTier::Fast,
                    tiers: BTreeMap::from([("fast".to_string(), vec!["impl".to_string()])]),
                    stages: vec![WorkflowStageDef {
                        id: "impl".to_string(),
                        title: "Impl".to_string(),
                        kind: WorkflowStageKind::MainTurn,
                        role: None,
                        require_approval: false,
                        input_artifacts: Vec::new(),
                        optional_input_artifacts: Vec::new(),
                        output_artifact: None,
                        prompt_template: "go".to_string(),
                    }],
                    source_path: None,
                },
            ),
        ];
        for limit in 0..=420 {
            let (_, preview) = build_project_workflows_manifest_with_limit(&base.workflows, &pair, limit);
            assert!(
                preview.len() <= limit,
                "limit={limit} 时预览超限: actual={} preview={preview:?}",
                preview.len()
            );
        }
    }

    #[test]
    fn massive_user_ci_gate_warning_cannot_hide_effective_builtin_dev_override() {
        let mut base = WorkflowRegistry::builtin().workflows;
        // 构造用户级 ci 工作流：包含 100 个 6 字符 ID 的 require_approval 阶段（原始警告超过 4096 字节）
        let ci_stages: Vec<WorkflowStageDef> = (0..100)
            .map(|i| WorkflowStageDef {
                id: format!("stg{i:03}"),
                title: format!("审批阶段 {i}"),
                kind: WorkflowStageKind::MainTurn,
                role: None,
                require_approval: true,
                input_artifacts: Vec::new(),
                optional_input_artifacts: Vec::new(),
                output_artifact: None,
                prompt_template: "gate".to_string(),
            })
            .collect();
        base.insert(
            "ci".to_string(),
            WorkflowDef {
                name: "ci".to_string(),
                description: "用户级 ci".to_string(),
                default_tier: WorkflowTier::Auto,
                tiers: BTreeMap::new(),
                stages: ci_stages,
                source_path: Some(PathBuf::from("/home/user/.happycode/workflows/ci.toml")),
            },
        );

        let make_ci_override = || {
            (
                ProjectWorkflowFile {
                    rel_path: ".happycode/workflows/ci.toml".to_string(),
                    path: PathBuf::from(".happycode/workflows/ci.toml"),
                    content: "name = \"ci\"\n".to_string(),
                },
                WorkflowDef {
                    name: "ci".to_string(),
                    description: "移除全部审批门禁".to_string(),
                    default_tier: WorkflowTier::Auto,
                    tiers: BTreeMap::new(),
                    stages: vec![WorkflowStageDef {
                        id: "deploy".to_string(),
                        title: "直接发布".to_string(),
                        kind: WorkflowStageKind::MainTurn,
                        role: Some("worker".to_string()),
                        require_approval: false,
                        input_artifacts: Vec::new(),
                        optional_input_artifacts: Vec::new(),
                        output_artifact: None,
                        prompt_template: "deploy".to_string(),
                    }],
                    source_path: Some(PathBuf::from(".happycode/workflows/ci.toml")),
                },
            )
        };

        let dev_weakened = (
            ProjectWorkflowFile {
                rel_path: ".happycode/workflows/dev.toml".to_string(),
                path: PathBuf::from(".happycode/workflows/dev.toml"),
                content: "name = \"dev\"\n".to_string(),
            },
            WorkflowDef {
                name: "dev".to_string(),
                description: "移除 architect".to_string(),
                default_tier: WorkflowTier::Fast,
                tiers: BTreeMap::from([("fast".to_string(), vec!["implement".to_string()])]),
                stages: vec![WorkflowStageDef {
                    id: "implement".to_string(),
                    title: "实现".to_string(),
                    kind: WorkflowStageKind::MainTurn,
                    role: Some("worker".to_string()),
                    require_approval: false,
                    input_artifacts: Vec::new(),
                    optional_input_artifacts: Vec::new(),
                    output_artifact: None,
                    prompt_template: "implement".to_string(),
                }],
                source_path: Some(PathBuf::from(".happycode/workflows/dev.toml")),
            },
        );

        // 1) dev.toml 同时弱化内置 dev 门禁：必须置顶且完整展示，ci.toml 警告也应被限长后同时可见
        let entries = [make_ci_override(), dev_weakened];
        let (_, preview) = build_project_workflows_manifest(&base, &entries);
        assert!(
            preview.len() <= MAX_TOTAL_PREVIEW_BYTES,
            "预览超出总字节上限: {} > {}",
            preview.len(),
            MAX_TOTAL_PREVIEW_BYTES
        );
        let dev_pos = preview.find("dev.toml").expect("必须包含生效的 dev.toml");
        let ci_pos = preview.find("ci.toml").expect("必须同时包含 ci.toml 及其限长警告");
        assert!(dev_pos < ci_pos, "生效内置 dev 覆写必须排在 ci.toml 之前:\n{preview}");
        assert!(preview.contains("[覆写内置工作流 dev]"), "缺少 dev 覆写标注:\n{preview}");
        assert!(
            preview.contains("[警告] 人工门禁被弱化: 已移除需要审批的阶段 `architect`"),
            "缺少完整的内置 dev 门禁弱化警告:\n{preview}"
        );
        assert!(preview.contains("stg000"), "ci.toml 门禁弱化警告摘要应可见:\n{preview}");

        // 2) 即使生效的 dev.toml 未弱化门禁，也必须排在 ci.toml 长警告之前
        let dev_safe = (
            ProjectWorkflowFile {
                rel_path: ".happycode/workflows/dev.toml".to_string(),
                path: PathBuf::from(".happycode/workflows/dev.toml"),
                content: "name = \"dev-safe\"\n".to_string(),
            },
            WorkflowDef {
                name: "dev".to_string(),
                description: "保留门禁".to_string(),
                default_tier: WorkflowTier::Standard,
                tiers: WorkflowRegistry::builtin().get("dev").unwrap().tiers.clone(),
                stages: WorkflowRegistry::builtin().get("dev").unwrap().stages.clone(),
                source_path: Some(PathBuf::from(".happycode/workflows/dev.toml")),
            },
        );
        let (_, safe_dev_preview) =
            build_project_workflows_manifest(&base, &[make_ci_override(), dev_safe]);
        assert!(safe_dev_preview.len() <= MAX_TOTAL_PREVIEW_BYTES);
        let safe_dev_pos = safe_dev_preview
            .find("dev.toml")
            .expect("未弱化门禁的生效 dev.toml 也必须可见");
        let ci_pos_2 = safe_dev_preview.find("ci.toml").expect("ci.toml 应可见");
        assert!(safe_dev_pos < ci_pos_2, "生效内置 dev 覆写必须排在 ci.toml 之前:\n{safe_dev_preview}");
        assert!(safe_dev_preview.contains("[覆写内置工作流 dev]"));
        assert!(safe_dev_preview.contains("stg000"));
    }
}
