//! 基础设施层：声明式工作流解析、路由与状态持久化。

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// 用户级工作流配置最大读取字节数
const MAX_WORKFLOW_FILE_BYTES: u64 = 1024 * 1024;
/// 标识符（工作流名、阶段 ID、运行 ID）最大长度
const MAX_ID_LEN: usize = 128;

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

    /// 按默认路径加载工作流：`~/.happycode/workflows/*.toml` 与 `<work_dir>/.happycode/workflows/*.toml`
    pub fn load(work_dir: &Path) -> Self {
        Self::load_in(work_dir, &crate::config::default_home_dir())
    }

    /// 可测试版本：显式指定 `hac_home`，依次加载内置、用户级与项目级工作流定义
    pub fn load_in(work_dir: &Path, hac_home: &Path) -> Self {
        let mut registry = Self::builtin();
        registry.load_dir(&hac_home.join("workflows"), None);
        registry.load_dir(&work_dir.join(".happycode").join("workflows"), Some(work_dir));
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

    fn load_dir(&mut self, dir: &Path, project_work_dir: Option<&Path>) {
        if !dir.exists() {
            return;
        }
        if let Some(work_dir) = project_work_dir {
            let Ok(canonical_root) = work_dir.canonicalize() else {
                tracing::warn!("无法解析项目根目录，跳过项目级工作流目录: {}", dir.display());
                return;
            };
            let Ok(canonical_dir) = dir.canonicalize() else {
                tracing::warn!("无法解析项目级工作流目录，已跳过: {}", dir.display());
                return;
            };
            if !canonical_dir.starts_with(&canonical_root) {
                tracing::warn!(
                    "安全限制：项目级工作流目录越出工作目录边界，已跳过: {}",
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
            tracing::warn!("读取工作流目录失败，已跳过: {}", dir.display());
            return;
        };

        let mut paths: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        paths.sort();

        for path in paths {
            let is_toml = path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"));
            if !is_toml {
                continue;
            }
            if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_dir()) {
                continue;
            }

            let raw = match project_work_dir {
                Some(work_dir) => crate::project::read_shared_file(work_dir, &path),
                None => read_user_workflow_file(&path),
            };
            let raw = match raw {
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
}
