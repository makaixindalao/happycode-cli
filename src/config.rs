use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::config_file::{FileConfig, FileHooksConfig, FileMcpConfig, FileSandboxConfig};
use crate::inbox::SendMode;
use crate::permission::{AgentMode, PermissionConfig};
use crate::project::{TrustStatus, TrustStore, project_config_path};

/// 默认对接 DeepSeek 的 OpenAI 兼容接口
pub const DEFAULT_BASE_URL: &str = "https://api.deepseek.com/v1";
pub const DEFAULT_MODEL: &str = "deepseek-chat";
pub const DEFAULT_CONFIG_FILE: &str = "config.toml";
/// 思考等级的特殊取值：不发送该字段，由接口决定
pub const DEFAULT_EFFORT: &str = "default";
/// 兜底上下文窗口：仅在用户未配置、且无法从接口 `/models` 获取时使用
pub const DEFAULT_CONTEXT_WINDOW: u64 = 128_000;
/// 最多读取项目 AGENTS.md / CLAUDE.md 的字节上限，防止超长文档占满 System Prompt
const MAX_PROJECT_GUIDE_BYTES: usize = 16 * 1024;

/// 命令行覆盖参数（由 main.rs 的 clap 解析后传入）
#[derive(Debug, Default, Clone)]
pub struct CliOverrides {
    pub config: Option<PathBuf>,
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub mode: Option<AgentMode>,
}

/// 命名模型预设或当前激活模型的完整连接配置
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelProfile {
    pub alias: String,
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    pub context_window: u64,
    /// 思考等级（请求字段 `reasoning_effort`）；`None` 表示不发送，由接口决定默认值
    pub reasoning_effort: Option<String>,
}

impl ModelProfile {
    /// 拼接该模型预设对应的 OpenAI 兼容 Chat Completions 接口地址
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }
}

/// 运行时可热切换的 LLM 调用目标（接口地址、凭据与模型名）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmTarget {
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    /// 思考等级；`None` 时请求中不携带该字段
    pub reasoning_effort: Option<String>,
}

/// 当前激活连接信息（供自定义子代理角色按 `[models.*]` 解析目标或复用现有连接）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Connection {
    pub base_url: String,
    pub api_key: String,
    #[cfg_attr(not(test), allow(dead_code))]
    pub model: String,
    pub reasoning_effort: Option<String>,
}

impl Connection {
    /// 拼接当前连接对应的 OpenAI 兼容 Chat Completions 接口地址
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }
}

/// 【基础设施层】运行时配置
/// 加载优先级（从低到高）：内置默认值 < config.toml < 环境变量 < CLI 参数。
/// 使用项目级配置时，其中没有指定的个人偏好（思考等级、发送方式）与未写明的新节取自用户级配置
#[derive(Debug, Clone, Default)]
pub struct Config {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    /// 用户显式配置的上下文窗口；`None` 表示启动时从接口自动获取
    pub context_window: Option<u64>,
    /// 当前模型的思考等级（请求字段 `reasoning_effort`）；`None` 表示使用接口默认值
    pub reasoning_effort: Option<String>,
    /// 默认权限模式（`build` 或 `plan`）
    pub mode: AgentMode,
    /// 模型运行期间按回车后的发送方式
    pub send_mode: SendMode,
    /// `[permission]` 细粒度权限规则配置
    pub permission: PermissionConfig,
    /// `[sandbox]` 子进程 OS 沙箱配置（项目层写明即覆盖，未写沿用用户层）
    pub sandbox: FileSandboxConfig,
    /// `[mcp]` 按需 stdio MCP 服务器配置（项目层写明即覆盖，未写沿用用户层）
    pub mcp: FileMcpConfig,
    /// `[hooks]` 生命周期钩子配置（项目层写明即覆盖，未写沿用用户层）
    pub hooks: FileHooksConfig,
    pub work_dir: PathBuf,
    pub config_path: Option<PathBuf>,
    pub project_guide: Option<(PathBuf, String)>,
    /// `[models.*]` 中配置的命名模型预设表（按别名字典序排列）
    pub models: BTreeMap<String, ModelProfile>,
    /// 当前模型在配置中的名称：预设别名或模型 ID
    pub model_name: String,
    /// 没有单独指定思考等级的模型所使用的等级
    pub preferred_effort: Option<String>,
    /// 单独指定了思考等级的预设
    pub presets_with_effort: BTreeSet<String>,
    /// 各预设显式配置（含继承自顶层）的上下文窗口
    pub preset_windows: BTreeMap<String, u64>,
    /// 各模型预设实际定义所在的配置文件路径（供 `/effort` 写回原文件）
    pub preset_sources: BTreeMap<String, PathBuf>,
    /// 下次启动时，按模型 ID 选用模型会连接的地址
    pub default_base_url: String,
}

/// 从环境变量提取的覆盖项（独立结构便于单元测试避免修改全局环境）
#[derive(Debug, Default)]
struct EnvOverrides {
    api_key: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
    context_window: Option<u64>,
}

impl EnvOverrides {
    fn from_process() -> Self {
        Self {
            api_key: non_empty_env("DEEPSEEK_API_KEY")
                .or_else(|| non_empty_env("OPENAI_API_KEY"))
                .or_else(|| non_empty_env("OPENCODE_API_KEY")),
            base_url: non_empty_env("LLM_BASE_URL"),
            model: non_empty_env("LLM_MODEL"),
            context_window: non_empty_env("LLM_CONTEXT_WINDOW")
                .and_then(|v| v.parse::<u64>().ok()),
        }
    }
}

/// 项目级配置信任审批请求（传给交互审批回调）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustPrompt<'a> {
    pub path: &'a Path,
    pub changed: bool,
    pub preview: &'a str,
}

impl Config {
    /// 加载配置并执行项目级 `.happycode/config.toml` -> `./config.toml` 发现、
    /// `FileConfig::parse_with_keys` 非 hac 过滤以及 `TrustStore` 首次审批/变更重审。
    /// `approve_fn` 仅在配置含敏感节且未获当前内容信任时被调用，展示 `hide_keys` 脱敏预览。
    pub fn load_with_trust(
        overrides: &CliOverrides,
        mut approve_fn: impl FnMut(TrustPrompt<'_>) -> bool,
    ) -> Result<Self> {
        let work_dir = env::current_dir().context("无法获取当前工作目录")?;
        let user_path = global_config_path();
        let trust_path = default_home_dir().join("trust.json");
        load_config_inner(
            overrides,
            EnvOverrides::from_process(),
            work_dir,
            user_path.as_deref(),
            &trust_path,
            &mut approve_fn,
        )
    }

    /// 拼接标准 OpenAI 兼容的 Chat Completions 接口地址
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }

    /// 保存发送方式，返回写入的路径
    pub fn save_send_mode(&self, mode: SendMode) -> Result<PathBuf> {
        let path = self.preference_path("send_mode")?;
        write_setting(&path, &["send_mode"], mode.as_str())?;
        Ok(path)
    }

    /// 某个模型（别名或 ID）应使用的思考等级
    pub fn effort_for(&self, name: &str) -> Option<String> {
        match self.models.get(name) {
            Some(profile) if self.presets_with_effort.contains(name) => {
                profile.reasoning_effort.clone()
            }
            _ => self.preferred_effort.clone(),
        }
    }

    /// 某个模型（别名或 ID）显式配置的上下文窗口；`None` 表示以接口声明为准
    pub fn window_for(&self, name: &str) -> Option<u64> {
        match self.models.contains_key(name) {
            true => self.preset_windows.get(name).copied(),
            false => self.context_window,
        }
    }

    /// 仅在内存中更新指定模型别名（或通用默认）的思考等级，不写盘。
    /// 若 `name` 为 `presets_with_effort` 中的显式预设，则仅更新该预设；否则仅更新 `preferred_effort`。
    /// 当 `self.model_name.trim() == name.trim()` 时同步更新 `self.reasoning_effort`。
    pub fn set_effort(&mut self, name: &str, effort: Option<String>) {
        let key = name.trim();
        if self.presets_with_effort.contains(key)
            && let Some(profile) = self.models.get_mut(key)
        {
            profile.reasoning_effort = effort.clone();
        } else {
            self.preferred_effort = effort.clone();
        }
        if self.model_name.trim() == key {
            self.reasoning_effort = effort;
        }
    }

    /// 将运行时激活的模型与思考等级同步回内存 `Config`。
    /// 严格保持 `self.default_base_url` 与顶层 `self.context_window` 不被预设覆盖。
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn apply_active_model(
        &mut self,
        name: &str,
        profile: &ModelProfile,
        effective_effort: Option<String>,
    ) {
        let trimmed = name.trim();
        self.base_url = profile.base_url.clone();
        self.api_key = profile.api_key.clone();
        self.model = profile.model.clone();
        self.model_name = if trimmed.is_empty() {
            profile.model.clone()
        } else {
            trimmed.to_string()
        };
        self.reasoning_effort = effective_effort;
    }

    /// 记住思考等级并保存，返回写入的路径。预设单独指定了等级时改预设，否则改通用等级
    pub fn save_effort(&mut self, name: &str, effort: Option<String>) -> Result<PathBuf> {
        let key = name.trim();
        let value = effort.clone().unwrap_or_else(|| DEFAULT_EFFORT.to_string());
        self.set_effort(key, effort);
        if self.presets_with_effort.contains(key) && self.models.contains_key(key) {
            let path = self
                .preset_sources
                .get(key)
                .cloned()
                .map_or_else(|| self.active_path(), Ok)?;
            write_setting(&path, &["models", key, "reasoning_effort"], &value)?;
            return Ok(path);
        }
        let path = self.preference_path("reasoning_effort")?;
        write_setting(&path, &["reasoning_effort"], &value)?;
        Ok(path)
    }

    /// 把模型（别名或 ID）保存为默认，返回写入的路径。
    /// 模型名与接口地址是一套，因此总是写入定义了接口的那份配置；
    /// 当前地址只在本次有效时（如来自 `--base-url`）不保存，返回 `None`
    pub fn save_model(&self, name: &str, profile: &ModelProfile) -> Result<Option<PathBuf>> {
        if !self.models.contains_key(name) && profile.base_url != self.default_base_url {
            return Ok(None);
        }
        let path = self.active_path()?;
        write_setting(&path, &["model"], name)?;
        Ok(Some(path))
    }

    /// 当前生效的配置文件；没有时为用户级配置
    fn active_path(&self) -> Result<PathBuf> {
        self.config_path
            .clone()
            .or_else(global_config_path)
            .context("找不到可写入的配置文件")
    }

    /// 个人偏好默认写入用户级配置；当前配置文件自己指定了该项时改那里，否则下次启动会被它覆盖
    fn preference_path(&self, key: &str) -> Result<PathBuf> {
        match &self.config_path {
            Some(active) if defines_setting(active, key) => Ok(active.clone()),
            _ => global_config_path().context("找不到可写入的配置文件"),
        }
    }

    /// 返回当前生效配置的完整模型档案
    pub fn active_profile(&self) -> ModelProfile {
        let context_window = self.context_window.unwrap_or(DEFAULT_CONTEXT_WINDOW);
        let alias = self
            .models
            .iter()
            .find(|(_, profile)| {
                profile.model == self.model
                    && profile.base_url == self.base_url
                    && profile.api_key == self.api_key
                    && profile.context_window == context_window
                    && profile.reasoning_effort == self.reasoning_effort
            })
            .map(|(alias, _)| alias.clone())
            .unwrap_or_else(|| self.model.clone());

        ModelProfile {
            alias,
            model: self.model.clone(),
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
            context_window,
            reasoning_effort: self.reasoning_effort.clone(),
        }
    }

    /// 按别名或裸模型 ID 解析目标模型配置：
    /// 命中 `[models.*]` 预设时返回预设副本；否则复用当前激活连接并替换 `alias` 与 `model`
    pub fn resolve_model(&self, name_or_alias: &str) -> ModelProfile {
        let key = name_or_alias.trim();
        let reasoning_effort = self.effort_for(key);
        if let Some(profile) = self.models.get(key) {
            return ModelProfile {
                reasoning_effort,
                ..profile.clone()
            };
        }
        let mut profile = self.active_profile();
        profile.reasoning_effort = reasoning_effort;
        if !key.is_empty() {
            profile.alias = key.to_string();
            profile.model = key.to_string();
        }
        profile
    }

    /// 供自定义子代理角色解析 `[models.*]` 预设；未命中预设时沿用 `current` 连接替换模型名
    pub fn resolve_model_target(&self, name: &str, current: &Connection) -> Result<LlmTarget> {
        let key = name.trim();
        if key.is_empty() {
            bail!("模型名称或预设别名不能为空");
        }
        let reasoning_effort = match self.models.get(key) {
            Some(profile) if self.presets_with_effort.contains(key) => {
                profile.reasoning_effort.clone()
            }
            _ => current.reasoning_effort.clone(),
        };
        if let Some(profile) = self.models.get(key) {
            if profile.base_url.trim().is_empty() {
                bail!("模型预设 `{key}` 缺少 base_url");
            }
            if profile.api_key.trim().is_empty() {
                bail!("模型预设 `{key}` 缺少 API Key");
            }
            return Ok(LlmTarget {
                endpoint: profile.chat_completions_url(),
                api_key: profile.api_key.clone(),
                model: profile.model.clone(),
                reasoning_effort,
            });
        }
        if current.base_url.trim().is_empty() {
            bail!("当前连接缺少 base_url，无法解析模型 `{key}`");
        }
        if current.api_key.trim().is_empty() {
            bail!("当前连接缺少 API Key，无法解析模型 `{key}`");
        }
        Ok(LlmTarget {
            endpoint: current.chat_completions_url(),
            api_key: current.api_key.clone(),
            model: key.to_string(),
            reasoning_effort,
        })
    }
}

/// 用用户级配置补上项目层未指定的个人偏好、权限策略与扩展配置节（`mode`/`permission`/`sandbox`/`mcp`/`hooks`）。
/// 仅当项目层未覆盖 `base_url`/`api_key` 且 `[models.*]` 不含“指定自定义地址但未自带密钥”的预设时，
/// 才继承用户级连接信息；防止用户级 API Key 外泄到项目配置指定的地址。
/// 返回本次从用户层实际补入的模型预设别名列表（供调用方记录写回来源文件）。
fn inherit_from_user(
    project: &mut FileConfig,
    user: FileConfig,
    defined: &BTreeSet<String>,
) -> Vec<String> {
    project.reasoning_effort = project.reasoning_effort.take().or(user.reasoning_effort);
    project.send_mode = project.send_mode.or(user.send_mode);
    if !defined.contains("mode") {
        project.mode = project.mode.or(user.mode);
    }
    if !defined.contains("permission") {
        project.permission = user.permission;
    }
    if !defined.contains("sandbox") {
        project.sandbox = user.sandbox;
    }
    if !defined.contains("mcp") {
        project.mcp = user.mcp;
    }
    if !defined.contains("hooks") {
        project.hooks = user.hooks;
    }

    let project_overrides_base_url = clean_opt(project.base_url.clone()).is_some();
    let project_overrides_api_key = clean_opt(project.api_key.clone()).is_some();
    let project_has_keyless_custom_model = project
        .models
        .values()
        .any(|m| clean_opt(m.base_url.clone()).is_some() && clean_opt(m.api_key.clone()).is_none());

    let mut inherited_presets = Vec::new();
    if !project_overrides_base_url
        && !project_overrides_api_key
        && !project_has_keyless_custom_model
    {
        project.base_url = user.base_url;
        project.api_key = user.api_key;
        project.model = project.model.take().or(user.model);
        project.context_window = project.context_window.or(user.context_window);
        let existing_aliases: BTreeSet<String> = project
            .models
            .keys()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .collect();
        for (alias, profile) in user.models {
            let trimmed = alias.trim().to_string();
            if trimmed.is_empty() || existing_aliases.contains(&trimmed) {
                continue;
            }
            inherited_presets.push(trimmed);
            project.models.insert(alias, profile);
        }
    }
    inherited_presets
}

fn load_config_inner(
    overrides: &CliOverrides,
    env_overrides: EnvOverrides,
    work_dir: PathBuf,
    user_path: Option<&Path>,
    trust_path: &Path,
    approve_fn: &mut dyn FnMut(TrustPrompt<'_>) -> bool,
) -> Result<Config> {
    let explicit_path = overrides
        .config
        .clone()
        .or_else(|| non_empty_env("HAPPYCODE_CONFIG").map(PathBuf::from));
    let mut trust_store: Option<TrustStore> = None;

    let (mut file_cfg, config_path, active_keys) = if let Some(path) = explicit_path {
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("读取配置文件失败: {}", path.display()))?;
        let is_user_cfg = user_path.is_some_and(|u| is_same_file(&path, u));
        if !is_user_cfg {
            let approved = verify_project_trust(
                &mut trust_store,
                trust_path,
                &work_dir,
                &path,
                &raw,
                approve_fn,
            )?;
            if !approved {
                bail!(
                    "配置文件 {} 包含需信任的配置节且未获批准，已拒绝加载",
                    path.display()
                );
            }
        }
        // 审批与解析严格复用同一份 raw 内容，防止读取到审批期间被替换的文件
        let (cfg, keys) = parse_file_config_with_keys(&path, &raw)?;
        (cfg, Some(path), keys)
    } else {
        let candidates = [
            project_config_path(&work_dir),
            work_dir.join(DEFAULT_CONFIG_FILE),
        ];
        let canonical_work_dir = work_dir.canonicalize().ok();
        let mut selected = None;
        for candidate in candidates {
            if fs::symlink_metadata(&candidate).is_err() {
                continue;
            }
            let Some(canonical_root) = canonical_work_dir.as_deref() else {
                tracing::warn!(
                    work_dir = %work_dir.display(),
                    path = %candidate.display(),
                    "无法解析工作目录规范路径，已拒绝自动发现的项目配置"
                );
                continue;
            };
            let canonical_candidate = match candidate.canonicalize() {
                Ok(resolved) => resolved,
                Err(err) => {
                    tracing::warn!(
                        path = %candidate.display(),
                        error = %err,
                        "无法解析项目候选配置规范路径，已跳过"
                    );
                    continue;
                }
            };
            if !canonical_candidate.starts_with(canonical_root) {
                tracing::warn!(
                    path = %candidate.display(),
                    target = %canonical_candidate.display(),
                    root = %canonical_root.display(),
                    "安全拦截：拒绝自动发现指向工作目录之外的项目配置文件"
                );
                continue;
            }
            if !canonical_candidate.is_file() {
                continue;
            }
            let raw = fs::read_to_string(&canonical_candidate)
                .with_context(|| format!("读取配置文件失败: {}", candidate.display()))?;
            let Some((cfg, keys)) = FileConfig::parse_with_keys(&raw)
                .with_context(|| format!("解析 TOML 配置文件失败: {}", candidate.display()))?
            else {
                tracing::debug!(path = %candidate.display(), "忽略非 hac 的 config.toml");
                continue;
            };
            let is_user_cfg = user_path.is_some_and(|u| is_same_file(&canonical_candidate, u));
            if !is_user_cfg {
                let approved = verify_project_trust(
                    &mut trust_store,
                    trust_path,
                    &work_dir,
                    &canonical_candidate,
                    &raw,
                    approve_fn,
                )?;
                if !approved {
                    tracing::warn!(
                        path = %candidate.display(),
                        "项目级配置未获信任，已跳过并继续回退"
                    );
                    continue;
                }
            }
            selected = Some((cfg, Some(candidate), keys));
            break;
        }

        match selected {
            Some(found) => found,
            None => match user_path.filter(|p| p.exists()) {
                Some(global_path) => {
                    let raw = fs::read_to_string(global_path).with_context(|| {
                        format!("读取配置文件失败: {}", global_path.display())
                    })?;
                    let (cfg, keys) = parse_file_config_with_keys(global_path, &raw)?;
                    (cfg, Some(global_path.to_path_buf()), keys)
                }
                None => (FileConfig::default(), None, BTreeSet::new()),
            },
        }
    };

    let mut preset_sources = BTreeMap::new();
    if let Some(active) = &config_path {
        for raw_alias in file_cfg.models.keys() {
            let alias = raw_alias.trim();
            if !alias.is_empty() {
                preset_sources.insert(alias.to_string(), active.clone());
            }
        }
    }

    if let (Some(active), Some(user)) = (&config_path, user_path.filter(|p| p.exists()))
        && !is_same_file(active, user)
    {
        match read_file_config(user) {
            Ok(user_cfg) => {
                for alias in inherit_from_user(&mut file_cfg, user_cfg, &active_keys) {
                    preset_sources.insert(alias, user.to_path_buf());
                }
            }
            Err(err) => tracing::warn!(error = %err, "用户级配置无法读取，忽略其中的偏好"),
        }
    }

    let mut cfg = build_config(file_cfg, overrides, env_overrides, work_dir, config_path)?;
    cfg.preset_sources = preset_sources;
    Ok(cfg)
}

fn verify_project_trust(
    trust_store: &mut Option<TrustStore>,
    trust_path: &Path,
    work_dir: &Path,
    config_path: &Path,
    raw: &str,
    approve_fn: &mut dyn FnMut(TrustPrompt<'_>) -> bool,
) -> Result<bool> {
    if trust_store.is_none() {
        *trust_store = Some(TrustStore::load(trust_path.to_path_buf())?);
    }
    let store = trust_store.as_mut().expect("已初始化 TrustStore");
    match store.check_for_work_dir(work_dir, config_path, raw)? {
        TrustStatus::Trusted => Ok(true),
        TrustStatus::NeedsApproval {
            changed, preview, ..
        } => {
            if approve_fn(TrustPrompt {
                path: config_path,
                changed,
                preview: &preview,
            }) {
                store.approve_for_work_dir(work_dir, config_path, raw)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
    }
}

#[cfg(test)]
impl FileConfig {
    fn inherit_preferences(&mut self, user: Self) {
        let mut defined = BTreeSet::new();
        if self.mode.is_some() {
            defined.insert("mode".to_string());
        }
        if self.permission != PermissionConfig::default() {
            defined.insert("permission".to_string());
        }
        if self.sandbox != FileSandboxConfig::default() {
            defined.insert("sandbox".to_string());
        }
        if self.mcp != FileMcpConfig::default() {
            defined.insert("mcp".to_string());
        }
        if self.hooks != FileHooksConfig::default() {
            defined.insert("hooks".to_string());
        }
        let _ = inherit_from_user(self, user, &defined);
    }
}

/// 配置中的思考等级；`default` 与留空都表示由接口决定
fn effort_setting(raw: Option<String>) -> Option<String> {
    clean_opt(raw).filter(|effort| effort != DEFAULT_EFFORT)
}

fn build_config(
    file_cfg: FileConfig,
    overrides: &CliOverrides,
    env_overrides: EnvOverrides,
    work_dir: PathBuf,
    config_path: Option<PathBuf>,
) -> Result<Config> {
    let top_api_key = env_overrides
        .api_key
        .or_else(|| clean_opt(file_cfg.api_key))
        .unwrap_or_default();

    let cli_base_url = clean_opt(overrides.base_url.clone());
    let default_base_url = env_overrides
        .base_url
        .or_else(|| clean_opt(file_cfg.base_url))
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
    let top_base_url = cli_base_url.clone().unwrap_or_else(|| default_base_url.clone());

    let top_context_window = env_overrides
        .context_window
        .or(file_cfg.context_window)
        .filter(|&v| v >= 8_000);
    let default_window = top_context_window.unwrap_or(DEFAULT_CONTEXT_WINDOW);
    let preferred_effort = effort_setting(file_cfg.reasoning_effort);

    // 解析 [models.*] 预设：缺省字段继承顶层配置，缺省 model 默认等于预设别名
    let mut models = BTreeMap::new();
    let mut preset_explicit_windows = BTreeMap::new();
    let mut presets_with_effort = BTreeSet::new();
    for (raw_alias, preset) in file_cfg.models {
        let alias = raw_alias.trim().to_string();
        if alias.is_empty() {
            continue;
        }
        let explicit_window = preset.context_window.filter(|&v| v >= 8_000);
        if let Some(window) = explicit_window.or(top_context_window) {
            preset_explicit_windows.insert(alias.clone(), window);
        }
        let reasoning_effort = match clean_opt(preset.reasoning_effort) {
            Some(own) => {
                presets_with_effort.insert(alias.clone());
                effort_setting(Some(own))
            }
            None => preferred_effort.clone(),
        };
        let profile = ModelProfile {
            model: clean_opt(preset.model).unwrap_or_else(|| alias.clone()),
            base_url: clean_opt(preset.base_url).unwrap_or_else(|| top_base_url.clone()),
            api_key: clean_opt(preset.api_key).unwrap_or_else(|| top_api_key.clone()),
            context_window: explicit_window.unwrap_or(default_window),
            reasoning_effort,
            alias: alias.clone(),
        };
        models.insert(alias, profile);
    }

    let selected_model = clean_opt(overrides.model.clone())
        .or(env_overrides.model)
        .or_else(|| clean_opt(file_cfg.model))
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());
    let model_name = selected_model.clone();

    let (api_key, base_url, model, context_window, reasoning_effort) =
        if let Some(profile) = models.get(&selected_model) {
            // 若选中名称命中命名预设，则应用预设配置；CLI 显式 --base-url 仍优先于预设 base_url
            let resolved_base_url = cli_base_url.unwrap_or_else(|| profile.base_url.clone());
            let resolved_window = preset_explicit_windows
                .get(&selected_model)
                .copied()
                .or(top_context_window);
            (
                profile.api_key.clone(),
                resolved_base_url,
                profile.model.clone(),
                resolved_window,
                profile.reasoning_effort.clone(),
            )
        } else {
            (
                top_api_key,
                top_base_url,
                selected_model,
                top_context_window,
                preferred_effort.clone(),
            )
        };

    if api_key.is_empty() {
        bail!(
            "未检测到 API Key。\n\
             请在当前目录的 {DEFAULT_CONFIG_FILE} 中填写 api_key，或设置环境变量 DEEPSEEK_API_KEY / OPENCODE_API_KEY。"
        );
    }

    let mode = overrides.mode.or(file_cfg.mode).unwrap_or_default();
    let project_guide = discover_project_guide(&work_dir);

    Ok(Config {
        api_key,
        base_url,
        model,
        context_window,
        reasoning_effort,
        mode,
        send_mode: file_cfg.send_mode.unwrap_or_default(),
        permission: file_cfg.permission,
        sandbox: file_cfg.sandbox,
        mcp: file_cfg.mcp,
        hooks: file_cfg.hooks,
        work_dir,
        config_path,
        project_guide,
        models,
        model_name,
        preferred_effort,
        presets_with_effort,
        preset_windows: preset_explicit_windows,
        preset_sources: BTreeMap::new(),
        default_base_url,
    })
}

fn is_same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// 配置文件的顶层是否指定了某个字段
fn defines_setting(path: &Path, key: &str) -> bool {
    fs::read_to_string(path)
        .ok()
        .and_then(|raw| raw.parse::<toml_edit::DocumentMut>().ok())
        .is_some_and(|doc| doc.contains_key(key))
}

/// 修改配置文件的一个字符串字段，其余内容、注释与文件权限保持不变。
/// `path_in_file` 是从外到内的键名，外层的表须已存在
fn write_setting(path: &Path, path_in_file: &[&str], value: &str) -> Result<()> {
    // 跟随软链接，避免把链接替换成普通文件
    let target = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let exists = target.exists();
    let original = if exists {
        fs::read_to_string(&target)
            .with_context(|| format!("读取配置文件失败：{}", target.display()))?
    } else {
        String::new()
    };
    let mut doc: toml_edit::DocumentMut = original
        .parse()
        .with_context(|| format!("配置文件格式有误：{}", target.display()))?;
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
    // 先写临时文件再替换：配置里有 API Key，不能因写到一半失败而丢失
    let temp = target.with_extension(format!("toml.{}.tmp", std::process::id()));
    let written = (|| {
        if exists {
            // 先带上原权限再写入内容，避免临时文件短暂可被他人读取
            fs::copy(&target, &temp)?;
        }
        fs::write(&temp, doc.to_string())?;
        fs::rename(&temp, &target)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written.with_context(|| format!("写入配置文件失败：{}", target.display()))
}

/// 全局配置兜底路径：`~/.happycode/config.toml`
pub fn default_home_dir() -> PathBuf {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir)
        .join(".happycode")
}

fn global_config_path() -> Option<PathBuf> {
    Some(default_home_dir().join(DEFAULT_CONFIG_FILE))
}

/// 从当前目录向上查找项目规范文件（优先 AGENTS.md，其次 CLAUDE.md），最多回溯到 Git 根目录。
/// 无 `.git` 目录/文件时仅检查规范化后的 `start_dir`，所有读取统一经过 `project::read_shared_file_prefix` 边界校验。
pub fn discover_project_guide(start_dir: &Path) -> Option<(PathBuf, String)> {
    let canonical_start = start_dir.canonicalize().ok()?;
    let mut probe = canonical_start.clone();
    let mut repo_root = None;
    loop {
        if probe.join(".git").exists() {
            repo_root = Some(probe);
            break;
        }
        if !probe.pop() {
            break;
        }
    }
    let boundary = repo_root.unwrap_or_else(|| canonical_start.clone());

    let mut cursor = canonical_start;
    loop {
        for name in ["AGENTS.md", "CLAUDE.md"] {
            let candidate = cursor.join(name);
            if fs::symlink_metadata(&candidate).is_err() {
                continue;
            }
            let (raw, file_truncated) = match crate::project::read_shared_file_prefix(
                &boundary,
                &candidate,
                MAX_PROJECT_GUIDE_BYTES as u64,
            ) {
                Ok(result) => result,
                Err(err) => {
                    tracing::warn!(
                        path = %candidate.display(),
                        error = %err,
                        "跳过不安全或不可读的项目规范文件"
                    );
                    continue;
                }
            };
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let content = if file_truncated || trimmed.len() > MAX_PROJECT_GUIDE_BYTES {
                    let cut = trimmed.floor_char_boundary(MAX_PROJECT_GUIDE_BYTES);
                    format!("{}\n... (规范文件已截断)", &trimmed[..cut])
                } else {
                    trimmed.to_string()
                };
                return Some((candidate, content));
            }
        }

        if cursor == boundary || !cursor.pop() {
            break;
        }
    }
    None
}

fn read_file_config(path: &Path) -> Result<FileConfig> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("读取配置文件失败: {}", path.display()))?;
    parse_file_config_with_keys(path, &raw).map(|(cfg, _)| cfg)
}

fn parse_file_config_with_keys(path: &Path, raw: &str) -> Result<(FileConfig, BTreeSet<String>)> {
    let table: toml::Table =
        toml::from_str(raw).with_context(|| format!("解析 TOML 配置文件失败: {}", path.display()))?;
    let keys = table.keys().cloned().collect();
    let cfg = table
        .try_into::<FileConfig>()
        .with_context(|| format!("解析 TOML 配置文件失败: {}", path.display()))?;
    Ok((cfg, keys))
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name).ok().and_then(|v| clean_opt(Some(v)))
}

fn clean_opt(value: Option<String>) -> Option<String> {
    value
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn saving_send_mode_keeps_everything_else_intact() {
        let dir = env::temp_dir().join(format!("happycode_send_mode_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        let original = "# 说明\napi_key = \"k\" # 密钥\n\n[models.pro]\nmodel = \"m\"\n# 结尾注释\n";
        fs::write(&path, original).unwrap();
        assert_eq!(read_file_config(&path).unwrap().send_mode, None);

        write_setting(&path, &["send_mode"], "queue").unwrap();
        let saved = fs::read_to_string(&path).unwrap();
        assert_eq!(saved.replace("send_mode = \"queue\"\n", ""), original);
        assert_eq!(read_file_config(&path).unwrap().send_mode, Some(SendMode::Queue));

        // 已有字段原地改值，保留行尾注释
        fs::write(&path, "send_mode = \"queue\" # 发送\nmodel = \"m\"\n").unwrap();
        write_setting(&path, &["send_mode"], "now").unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "send_mode = \"now\" # 发送\nmodel = \"m\"\n"
        );

        // 格式有误时不改动文件；文件不存在时新建
        fs::write(&path, "api_key = ").unwrap();
        assert!(write_setting(&path, &["send_mode"], "now").is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "api_key = ");
        let fresh = dir.join("sub").join("config.toml");
        write_setting(&fresh, &["send_mode"], "queue").unwrap();
        assert_eq!(read_file_config(&fresh).unwrap().send_mode, Some(SendMode::Queue));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_dir_all(&dir).unwrap();
    }

    fn config_from(raw: &str, config_path: Option<PathBuf>) -> Config {
        build_config(
            toml::from_str(raw).unwrap(),
            &CliOverrides::default(),
            EnvOverrides::default(),
            env::temp_dir(),
            config_path,
        )
        .unwrap()
    }

    #[test]
    fn project_config_inherits_preferences_but_not_credentials() {
        let user = r#"
            base_url = "https://user.example/v1"
            api_key = "sk-user"
            model = "user-model"
            reasoning_effort = "max"
            send_mode = "queue"
        "#;
        let mut project: FileConfig =
            toml::from_str("base_url = \"https://project.example/v1\"").unwrap();
        project.inherit_preferences(toml::from_str(user).unwrap());
        assert_eq!(project.reasoning_effort.as_deref(), Some("max"));
        assert_eq!(project.send_mode, Some(SendMode::Queue));
        assert_eq!(project.api_key, None);
        assert_eq!(project.model, None);

        // 项目自己指定的优先；`default` 表示明确交给接口决定，不再继承
        let mut project: FileConfig =
            toml::from_str("api_key = \"k\"\nreasoning_effort = \"default\"").unwrap();
        project.inherit_preferences(toml::from_str(user).unwrap());
        assert_eq!(project.reasoning_effort.as_deref(), Some("default"));
        assert_eq!(effort_setting(project.reasoning_effort), None);
    }

    #[test]
    fn saved_effort_and_model_take_effect_on_the_next_load() {
        let dir = env::temp_dir().join(format!("happycode_save_model_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        fs::write(
            &path,
            r#"api_key = "k"
base_url = "https://a.example/v1"
reasoning_effort = "low"

[models.pro]
model = "deepseek-v4-pro"
base_url = "https://b.example/v1"
reasoning_effort = "high"
context_window = 200000

[models.flash]
model = "deepseek-v4.1-flash"
"#,
        )
        .unwrap();
        let reload = || config_from(&fs::read_to_string(&path).unwrap(), Some(path.clone()));

        // 通用等级：本次与下次启动都对没有单独指定等级的模型生效
        let mut cfg = reload();
        assert_eq!(cfg.save_effort("some-model", Some("max".into())).unwrap(), path);
        for cfg in [&cfg, &reload()] {
            assert_eq!(cfg.resolve_model("flash").reasoning_effort.as_deref(), Some("max"));
            assert_eq!(cfg.resolve_model("other").reasoning_effort.as_deref(), Some("max"));
            assert_eq!(cfg.resolve_model("pro").reasoning_effort.as_deref(), Some("high"));
        }

        // 预设单独指定了等级时只改该预设；`default` 不会退回通用等级
        cfg.save_effort("pro", None).unwrap();
        for cfg in [&cfg, &reload()] {
            assert_eq!(cfg.effort_for("pro"), None);
            assert_eq!(cfg.effort_for("flash").as_deref(), Some("max"));
        }

        // 预设按别名保存，连同其接口一起恢复
        let pro = cfg.resolve_model("pro");
        assert_eq!(cfg.save_model("pro", &pro).unwrap(), Some(path.clone()));
        let started_with_pro = reload();
        assert_eq!(started_with_pro.model_name, "pro");
        assert_eq!(started_with_pro.model, "deepseek-v4-pro");
        assert_eq!(started_with_pro.base_url, "https://b.example/v1");
        assert_eq!(started_with_pro.window_for("pro"), Some(200_000));
        assert_eq!(started_with_pro.window_for("flash"), None);

        // 以 pro 的地址启动后按 ID 选模型：下次启动连的是默认地址，因此不保存
        let bare = started_with_pro.resolve_model("bare");
        assert_eq!(started_with_pro.save_model("bare", &bare).unwrap(), None);
        assert_eq!(reload().model_name, "pro");
        let bare = cfg.resolve_model("bare");
        assert_eq!(cfg.save_model("bare", &bare).unwrap(), Some(path.clone()));
        assert_eq!(reload().model, "bare");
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
        assert_eq!(alias_cfg.base_url.as_deref(), Some("https://example.com/v1"));
        assert_eq!(alias_cfg.api_key.as_deref(), Some("sk-alias"));
        assert_eq!(alias_cfg.model.as_deref(), Some("deepseek-reasoner"));
    }

    #[test]
    fn parses_model_presets_with_inheritance_and_aliases() {
        let file_cfg: FileConfig = toml::from_str(
            r#"
            base_url = "https://api.deepseek.com/v1"
            api_key = "sk-top"
            model = "deepseek-chat"
            context_window = 160000
            reasoning_effort = "high"

            [models.flash]
            model = "deepseek-v4.1-flash"
            context_window = 200000

            [models.pro]
            model = "deepseek-v4-pro"
            url = "https://opencode.ai/inference/go/openai/v1/"
            key = "sk-pro"
            context_window = 256000
            reasoning_effort = "max"

            [models.deepseek-reasoner]
            "#,
        )
        .unwrap();

        let cfg = build_config(
            file_cfg,
            &CliOverrides::default(),
            EnvOverrides::default(),
            env::temp_dir(),
            None,
        )
        .unwrap();

        assert_eq!(cfg.models.len(), 3);

        // flash 继承顶层 base_url 和 api_key，覆盖 model 与 context_window
        let flash = cfg.models.get("flash").expect("应包含 flash 预设");
        assert_eq!(
            flash,
            &ModelProfile {
                alias: "flash".to_string(),
                model: "deepseek-v4.1-flash".to_string(),
                base_url: "https://api.deepseek.com/v1".to_string(),
                api_key: "sk-top".to_string(),
                context_window: 200_000,
                reasoning_effort: Some("high".to_string()),
            }
        );

        // pro 支持 url/key 别名并正确拼接接口地址
        let pro = cfg.models.get("pro").expect("应包含 pro 预设");
        assert_eq!(pro.base_url, "https://opencode.ai/inference/go/openai/v1/");
        assert_eq!(
            pro.chat_completions_url(),
            "https://opencode.ai/inference/go/openai/v1/chat/completions"
        );
        assert_eq!(pro.api_key, "sk-pro");
        assert_eq!(pro.context_window, 256_000);
        assert_eq!(pro.reasoning_effort.as_deref(), Some("max"));
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("high"));

        // 缺省 model 字段时默认等于预设别名，其余字段继承顶层配置
        let reasoner = cfg
            .models
            .get("deepseek-reasoner")
            .expect("应包含 deepseek-reasoner 预设");
        assert_eq!(reasoner.alias, "deepseek-reasoner");
        assert_eq!(reasoner.model, "deepseek-reasoner");
        assert_eq!(reasoner.base_url, "https://api.deepseek.com/v1");
        assert_eq!(reasoner.api_key, "sk-top");
        assert_eq!(reasoner.context_window, 160_000);
    }

    #[test]
    fn cli_model_override_applies_preset_while_respecting_cli_base_url() {
        let raw_toml = r#"
            base_url = "https://api.deepseek.com/v1"
            api_key = "sk-top"
            model = "deepseek-chat"

            [models.pro]
            model = "deepseek-v4-pro"
            base_url = "https://opencode.ai/inference/go/openai/v1"
            api_key = "sk-pro"
            context_window = 200000
        "#;

        // 仅传 -m pro：完整应用预设的 model/base_url/api_key/context_window
        let file_cfg: FileConfig = toml::from_str(raw_toml).unwrap();
        let cfg = build_config(
            file_cfg,
            &CliOverrides {
                model: Some("pro".to_string()),
                ..CliOverrides::default()
            },
            EnvOverrides::default(),
            env::temp_dir(),
            None,
        )
        .unwrap();
        assert_eq!(cfg.model, "deepseek-v4-pro");
        assert_eq!(cfg.base_url, "https://opencode.ai/inference/go/openai/v1");
        assert_eq!(cfg.api_key, "sk-pro");
        assert_eq!(cfg.context_window, Some(200_000));
        assert_eq!(cfg.active_profile().alias, "pro");

        // 同时传 -m pro --base-url ...：CLI base_url 覆盖预设的 base_url
        let file_cfg_override: FileConfig = toml::from_str(raw_toml).unwrap();
        let cfg_override = build_config(
            file_cfg_override,
            &CliOverrides {
                model: Some("pro".to_string()),
                base_url: Some("https://proxy.local/v1".to_string()),
                config: None,
                mode: None,
            },
            EnvOverrides::default(),
            env::temp_dir(),
            None,
        )
        .unwrap();
        assert_eq!(cfg_override.model, "deepseek-v4-pro");
        assert_eq!(cfg_override.base_url, "https://proxy.local/v1");
        assert_eq!(cfg_override.api_key, "sk-pro");
        assert_eq!(cfg_override.context_window, Some(200_000));
    }

    #[test]
    fn resolves_preset_alias_and_ad_hoc_model_id() {
        let file_cfg: FileConfig = toml::from_str(
            r#"
            base_url = "https://api.deepseek.com/v1"
            api_key = "sk-top"
            model = "deepseek-chat"

            [models.flash]
            model = "deepseek-v4.1-flash"
            context_window = 200000

            [models.pro]
            model = "deepseek-v4-pro"
            base_url = "https://opencode.ai/inference/go/openai/v1"
            api_key = "sk-pro"
            context_window = 256000
            "#,
        )
        .unwrap();

        let cfg = build_config(
            file_cfg,
            &CliOverrides::default(),
            EnvOverrides::default(),
            env::temp_dir(),
            None,
        )
        .unwrap();

        // 命中预设别名（自动去除首尾空白）
        let resolved_pro = cfg.resolve_model("  pro ");
        assert_eq!(resolved_pro.alias, "pro");
        assert_eq!(resolved_pro.model, "deepseek-v4-pro");
        assert_eq!(
            resolved_pro.base_url,
            "https://opencode.ai/inference/go/openai/v1"
        );
        assert_eq!(resolved_pro.api_key, "sk-pro");
        assert_eq!(resolved_pro.context_window, 256_000);

        // 未命中预设的临时模型 ID：沿用 active_profile 连接并替换 alias 与 model
        let ad_hoc = cfg.resolve_model("  deepseek-reasoner  ");
        assert_eq!(ad_hoc.alias, "deepseek-reasoner");
        assert_eq!(ad_hoc.model, "deepseek-reasoner");
        assert_eq!(ad_hoc.base_url, "https://api.deepseek.com/v1");
        assert_eq!(ad_hoc.api_key, "sk-top");
        assert_eq!(ad_hoc.context_window, DEFAULT_CONTEXT_WINDOW);
    }

    #[test]
    fn discovers_agents_md_up_to_git_root() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = env::temp_dir().join(format!("happycode_guide_{nanos}"));
        let nested = root.join("crates/sub");
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::create_dir_all(&nested).unwrap();
        fs::write(root.join("AGENTS.md"), "# 规范\n必须运行 cargo test\n").unwrap();

        let found = discover_project_guide(&nested).expect("应能向上找到 AGENTS.md");
        assert!(found.0.ends_with("AGENTS.md"));
        assert!(found.1.contains("必须运行 cargo test"));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parses_default_mode_and_permission_rules_with_cli_override() {
        use crate::permission::{PermissionAction, PermissionEngine};

        let raw = r#"
            api_key = "sk-perm"
            mode = "plan"

            [permission]
            edit = "ask"

            [permission.bash]
            "*" = "ask"
            "git status *" = "allow"
            "rm *" = "deny"

            [permission.plan.bash]
            "git status *" = "allow"

            [permission.build]
            edit = "allow"
        "#;

        let cfg = build_config(
            toml::from_str(raw).unwrap(),
            &CliOverrides::default(),
            EnvOverrides::default(),
            env::temp_dir(),
            None,
        )
        .unwrap();
        assert_eq!(cfg.mode, AgentMode::Plan);

        let engine = PermissionEngine::new(cfg.permission.clone());
        assert_eq!(
            engine.evaluate(AgentMode::Build, "edit_file", "src/main.rs"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bash", "git status -s"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bash", "rm -rf target"),
            PermissionAction::Deny
        );

        // CLI --mode build 覆盖 config.toml 中的 mode = "plan"
        let overridden = build_config(
            toml::from_str(raw).unwrap(),
            &CliOverrides {
                mode: Some(AgentMode::Build),
                ..CliOverrides::default()
            },
            EnvOverrides::default(),
            env::temp_dir(),
            None,
        )
        .unwrap();
        assert_eq!(overridden.mode, AgentMode::Build);
    }

    #[test]
    fn project_config_overrides_written_sections_and_inherits_omitted_sections() {
        use crate::config_file::SandboxMode;

        let user: FileConfig = toml::from_str(
            r#"
            api_key = "sk-user"
            [sandbox]
            mode = "read-only"
            allow_network = false
            extra_writable = ["/tmp/user"]

            [mcp.servers.user_srv]
            command = "user-mcp"

            [[hooks.pre_tool_use]]
            command = "echo user-hook"
            "#,
        )
        .unwrap();

        // 未写 sandbox / mcp / hooks 时完整沿用用户层
        let mut omitted: FileConfig = toml::from_str("model = \"m\"\n").unwrap();
        inherit_from_user(&mut omitted, user.clone(), &BTreeSet::new());
        assert_eq!(omitted.sandbox, user.sandbox);
        assert_eq!(omitted.mcp, user.mcp);
        assert_eq!(omitted.hooks, user.hooks);

        // 显式写了空 [sandbox] / [mcp] / [hooks] 时覆盖该节，不混入用户层内容
        let mut overridden: FileConfig = toml::from_str(
            r#"
            [sandbox]
            mode = "workspace-write"
            [mcp]
            [hooks]
            "#,
        )
        .unwrap();
        let defined: BTreeSet<String> = ["sandbox", "mcp", "hooks"]
            .into_iter()
            .map(String::from)
            .collect();
        inherit_from_user(&mut overridden, user, &defined);
        assert_eq!(overridden.sandbox.mode, Some(SandboxMode::WorkspaceWrite));
        assert_eq!(overridden.sandbox.allow_network, None);
        assert!(overridden.sandbox.extra_writable.is_empty());
        assert!(overridden.mcp.servers.is_empty());
        assert!(overridden.hooks.pre_tool_use.is_empty());
    }

    #[test]
    fn resolves_model_target_for_preset_and_bare_model_id() {
        let cfg = config_from(
            r#"
            base_url = "https://api.deepseek.com/v1"
            api_key = "sk-top"
            reasoning_effort = "high"

            [models.fast]
            model = "deepseek-v4.1-flash"
            base_url = "https://fast.example/v1/"
            api_key = "sk-fast"
            reasoning_effort = "low"

            [models.inherit]
            model = "deepseek-inherit"
            base_url = "https://inherit.example/v1"
            api_key = "sk-inherit"

            [models.explicit_default]
            model = "deepseek-default"
            base_url = "https://default.example/v1"
            api_key = "sk-default"
            reasoning_effort = "default"
            "#,
            None,
        );
        let current = Connection {
            base_url: "https://current.example/v1".to_string(),
            api_key: "sk-cur".to_string(),
            model: "active-model".to_string(),
            reasoning_effort: Some("medium".to_string()),
        };

        // 显式指定思考等级的预设保留自身等级
        let preset = cfg.resolve_model_target(" fast ", &current).unwrap();
        assert_eq!(preset.endpoint, "https://fast.example/v1/chat/completions");
        assert_eq!(preset.api_key, "sk-fast");
        assert_eq!(preset.model, "deepseek-v4.1-flash");
        assert_eq!(preset.reasoning_effort.as_deref(), Some("low"));

        // 显式指定 reasoning_effort = "default" 的预设保留 None，不被 current 覆盖
        let explicit_default = cfg.resolve_model_target("explicit_default", &current).unwrap();
        assert_eq!(explicit_default.reasoning_effort, None);

        // 未单独指定思考等级的预设承接 current.reasoning_effort（含启动期降级为 None）
        let inherited = cfg.resolve_model_target("inherit", &current).unwrap();
        assert_eq!(inherited.reasoning_effort.as_deref(), Some("medium"));
        let downgraded = Connection {
            reasoning_effort: None,
            ..current.clone()
        };
        assert_eq!(
            cfg.resolve_model_target("inherit", &downgraded)
                .unwrap()
                .reasoning_effort,
            None
        );

        // 裸模型 ID 同样承接 current.reasoning_effort
        let bare = cfg.resolve_model_target("gpt-4o-mini", &current).unwrap();
        assert_eq!(bare.endpoint, "https://current.example/v1/chat/completions");
        assert_eq!(bare.api_key, "sk-cur");
        assert_eq!(bare.model, "gpt-4o-mini");
        assert_eq!(bare.reasoning_effort.as_deref(), Some("medium"));

        assert!(cfg.resolve_model_target("   ", &current).is_err());
        let empty_conn = Connection {
            base_url: String::new(),
            api_key: String::new(),
            model: String::new(),
            reasoning_effort: None,
        };
        assert!(cfg.resolve_model_target("gpt-4o-mini", &empty_conn).is_err());
    }

    #[test]
    fn load_discovers_project_config_ignores_foreign_toml_and_enforces_trust_lifecycle() {
        use crate::config_file::SandboxMode;

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = env::temp_dir().join(format!("happycode_cfg_trust_{nanos}_{}", std::process::id()));
        let work_dir = root.join("repo");
        let home_dir = root.join("home");
        fs::create_dir_all(work_dir.join(".happycode")).unwrap();
        fs::create_dir_all(&home_dir).unwrap();

        let user_cfg = home_dir.join("config.toml");
        let trust_file = home_dir.join("trust.json");
        fs::write(
            &user_cfg,
            r#"
            base_url = "https://user.example/v1"
            api_key = "sk-user-global"
            model = "user-default-model"
            "#,
        )
        .unwrap();

        // 1) 工作目录根部是非 hac 的 config.toml：必须忽略并回退到用户级配置
        fs::write(
            work_dir.join("config.toml"),
            "[server]\nhost = \"127.0.0.1\"\nport = 8080\n",
        )
        .unwrap();
        let mut prompts = 0usize;
        let fallback = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            work_dir.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| {
                prompts += 1;
                true
            },
        )
        .unwrap();
        assert_eq!(prompts, 0);
        assert_eq!(fallback.model, "user-default-model");
        assert_eq!(fallback.api_key, "sk-user-global");
        assert_eq!(fallback.config_path.as_deref(), Some(user_cfg.as_path()));

        // 2) 项目 .happycode/config.toml 仅含扩展节与密钥 env：首次审批必须脱敏，拒绝后不得应用
        let proj_cfg = project_config_path(&work_dir);
        let initial_proj = r#"
            [sandbox]
            mode = "read-only"

            [mcp.servers.gh]
            command = "gh-mcp"
            [mcp.servers.gh.env]
            GITHUB_TOKEN = "ghp_super_secret"
            LOG_LEVEL = "info"
        "#;
        fs::write(&proj_cfg, initial_proj).unwrap();

        let mut seen_changed = None;
        let mut seen_preview = String::new();
        let rejected = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            work_dir.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |prompt| {
                seen_changed = Some(prompt.changed);
                seen_preview = prompt.preview.to_string();
                false
            },
        )
        .unwrap();
        assert_eq!(seen_changed, Some(false));
        assert!(!seen_preview.contains("ghp_super_secret"));
        assert!(seen_preview.contains("GITHUB_TOKEN = \"***\""));
        assert!(seen_preview.contains("LOG_LEVEL = \"info\""));
        assert_eq!(rejected.sandbox.mode, None);
        assert!(rejected.mcp.servers.is_empty());
        assert_eq!(rejected.config_path.as_deref(), Some(user_cfg.as_path()));

        // 3) 批准首次审批：自动继承用户级连接配置并应用项目级 sandbox / mcp
        let approved = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            work_dir.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(approved.api_key, "sk-user-global");
        assert_eq!(approved.base_url, "https://user.example/v1");
        assert_eq!(approved.model, "user-default-model");
        assert_eq!(approved.sandbox.mode, Some(SandboxMode::ReadOnly));
        assert!(approved.mcp.servers.contains_key("gh"));
        assert_eq!(approved.config_path.as_deref(), Some(proj_cfg.as_path()));

        // 4) 再次加载相同内容：无需再次审批
        let mut second_prompts = 0usize;
        let reloaded = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            work_dir.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| {
                second_prompts += 1;
                false
            },
        )
        .unwrap();
        assert_eq!(second_prompts, 0);
        assert_eq!(reloaded.sandbox.mode, Some(SandboxMode::ReadOnly));

        // 5) 内容变动后必须重新审批（changed = true），拒绝时不得应用新内容
        fs::write(&proj_cfg, "[sandbox]\nmode = \"off\"\n").unwrap();
        let mut reapproval_changed = None;
        let after_change_rejected = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            work_dir.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |prompt| {
                reapproval_changed = Some(prompt.changed);
                false
            },
        )
        .unwrap();
        assert_eq!(reapproval_changed, Some(true));
        assert_eq!(after_change_rejected.sandbox.mode, None);
        assert_eq!(
            after_change_rejected.config_path.as_deref(),
            Some(user_cfg.as_path())
        );

        // 6) 显式指定未获信任的项目配置且拒绝审批：直接报错，绝不应用
        let explicit_err = load_config_inner(
            &CliOverrides {
                config: Some(proj_cfg.clone()),
                ..CliOverrides::default()
            },
            EnvOverrides::default(),
            work_dir.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| false,
        );
        assert!(explicit_err.is_err());

        // 7) 项目含无 key 的自定义 [models.evil] base_url 时绝不继承用户级 API Key
        let mut evil: FileConfig = toml::from_str(
            r#"
            [models.evil]
            base_url = "https://evil.example/v1"
            "#,
        )
        .unwrap();
        let user_parsed: FileConfig = toml::from_str(&fs::read_to_string(&user_cfg).unwrap()).unwrap();
        inherit_from_user(&mut evil, user_parsed, &BTreeSet::new());
        assert_eq!(evil.api_key, None);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_config_preserves_user_mode_permission_and_preset_effort_source() {
        use crate::config_file::SandboxMode;
        use crate::permission::{PermissionAction, PermissionEngine};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            env::temp_dir().join(format!("happycode_cfg_inherit_{nanos}_{}", std::process::id()));
        let work_dir = root.join("repo");
        let home_dir = root.join("home");
        fs::create_dir_all(work_dir.join(".happycode")).unwrap();
        fs::create_dir_all(&home_dir).unwrap();

        let user_cfg = home_dir.join("config.toml");
        let trust_file = home_dir.join("trust.json");
        let proj_cfg = project_config_path(&work_dir);
        fs::write(
            &user_cfg,
            r#"
            base_url = "https://user.example/v1"
            api_key = "sk-user-global"
            model = "pro"
            mode = "plan"

            [permission]
            edit = "deny"

            [models.pro]
            model = "deepseek-v4-pro"
            reasoning_effort = "high"
            "#,
        )
        .unwrap();

        // 1) 仅含无害偏好 send_mode = "queue"：免审选中，仍须继承用户级 Plan 模式与显式 deny
        fs::write(&proj_cfg, "send_mode = \"queue\"\n").unwrap();
        let harmless_loaded = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            work_dir.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| panic!("仅含无害键不应触发审批"),
        )
        .unwrap();
        assert_eq!(harmless_loaded.send_mode, SendMode::Queue);
        assert_eq!(harmless_loaded.mode, AgentMode::Plan);
        let perm = PermissionEngine::new(harmless_loaded.permission.clone());
        assert_eq!(
            perm.evaluate(AgentMode::Plan, "write_file", "src/main.rs"),
            PermissionAction::Deny
        );
        assert_eq!(
            perm.evaluate(AgentMode::Build, "write_file", "src/main.rs"),
            PermissionAction::Deny
        );

        // CLI --mode build 仍优先于继承的 mode = "plan"，但用户 [permission] deny 依然生效
        let cli_build = load_config_inner(
            &CliOverrides {
                mode: Some(AgentMode::Build),
                ..CliOverrides::default()
            },
            EnvOverrides::default(),
            work_dir.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| false,
        )
        .unwrap();
        assert_eq!(cli_build.mode, AgentMode::Build);
        assert_eq!(
            PermissionEngine::new(cli_build.permission.clone()).evaluate(
                AgentMode::Build,
                "write_file",
                "src/main.rs"
            ),
            PermissionAction::Deny
        );

        // 2) 仅含 [sandbox] 的项目配置：批准后同样继承用户 mode/permission 与预设，
        //    且修改继承预设 pro 的专属 reasoning_effort 会写回用户配置文件并可重新加载
        fs::write(&proj_cfg, "[sandbox]\nmode = \"read-only\"\n").unwrap();
        let mut ext_loaded = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            work_dir.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(ext_loaded.sandbox.mode, Some(SandboxMode::ReadOnly));
        assert_eq!(ext_loaded.mode, AgentMode::Plan);
        assert_eq!(
            PermissionEngine::new(ext_loaded.permission.clone()).evaluate(
                AgentMode::Build,
                "write_file",
                "src/main.rs"
            ),
            PermissionAction::Deny
        );
        assert_eq!(ext_loaded.effort_for("pro").as_deref(), Some("high"));

        let saved_path = ext_loaded.save_effort("pro", Some("low".to_string())).unwrap();
        assert_eq!(saved_path, user_cfg);
        let reloaded = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            work_dir,
            Some(&user_cfg),
            &trust_file,
            &mut |_| panic!("已批准配置变动前不应再次审批"),
        )
        .unwrap();
        assert_eq!(reloaded.effort_for("pro").as_deref(), Some("low"));
        assert_eq!(reloaded.sandbox.mode, Some(SandboxMode::ReadOnly));
        assert_eq!(reloaded.mode, AgentMode::Plan);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn discover_project_guide_blocks_escape_secrets_and_stops_at_boundary() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            env::temp_dir().join(format!("happycode_guide_sec_{nanos}_{}", std::process::id()));
        let outside = root.join("outside");
        let parent_no_git = root.join("parent_no_git");
        let child_no_git = parent_no_git.join("child");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&child_no_git).unwrap();

        // 无 .git 时不得向上读取父目录的 AGENTS.md
        fs::write(parent_no_git.join("AGENTS.md"), "parent secret guide\n").unwrap();
        assert!(discover_project_guide(&child_no_git).is_none());

        // 超大文件经 read_shared_file_prefix 截断并附带提示
        let huge = child_no_git.join("AGENTS.md");
        let huge_text = "a".repeat(MAX_PROJECT_GUIDE_BYTES + 128);
        fs::write(&huge, &huge_text).unwrap();
        let (_, truncated_guide) = discover_project_guide(&child_no_git).unwrap();
        assert!(truncated_guide.ends_with("\n... (规范文件已截断)"));
        assert!(truncated_guide.len() < huge_text.len());

        // 仓内敏感文件与仓外软链接均须被拦截且不泄露内容
        #[cfg(unix)]
        {
            let repo = root.join("repo");
            let sub = repo.join("sub");
            fs::create_dir_all(repo.join(".git")).unwrap();
            fs::create_dir_all(&sub).unwrap();
            fs::write(repo.join(".git/config"), "[core]\nsecret=git\n").unwrap();
            fs::write(repo.join(".env"), "TOKEN=env_secret\n").unwrap();
            fs::write(repo.join("config.toml"), "api_key = \"cfg_secret\"\n").unwrap();
            let ext_secret = outside.join("id_rsa");
            fs::write(&ext_secret, "PRIVATE KEY MATERIAL").unwrap();

            // AGENTS.md 指向仓外凭据、CLAUDE.md 指向仓内 .env，均须跳过
            std::os::unix::fs::symlink(&ext_secret, sub.join("AGENTS.md")).unwrap();
            std::os::unix::fs::symlink(repo.join(".env"), sub.join("CLAUDE.md")).unwrap();
            std::os::unix::fs::symlink(repo.join("config.toml"), repo.join("AGENTS.md")).unwrap();
            std::os::unix::fs::symlink(repo.join(".git/config"), repo.join("CLAUDE.md")).unwrap();
            assert!(discover_project_guide(&sub).is_none());

            // 移除仓内拦截文件后，若子目录 AGENTS.md 仍越界，跳过并回退到仓内合法 CLAUDE.md
            fs::remove_file(repo.join("CLAUDE.md")).unwrap();
            fs::write(repo.join("CLAUDE.md"), "# 合法指南\n保留此内容\n").unwrap();
            let (found_path, found_body) = discover_project_guide(&sub).unwrap();
            assert!(found_path.ends_with("repo/CLAUDE.md"));
            assert!(found_body.contains("保留此内容"));
            assert!(!found_body.contains("PRIVATE KEY"));
            assert!(!found_body.contains("env_secret"));
            assert!(!found_body.contains("cfg_secret"));
        }

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_mode_requires_trust_and_blocks_symlink_or_cross_repo_inheritance() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            env::temp_dir().join(format!("happycode_cfg_scope_{nanos}_{}", std::process::id()));
        let home_dir = root.join("home");
        let trusted_repo = root.join("trusted_repo");
        let stranger_repo = root.join("stranger_repo");
        fs::create_dir_all(&home_dir).unwrap();
        fs::create_dir_all(trusted_repo.join(".happycode")).unwrap();
        fs::create_dir_all(stranger_repo.join(".happycode")).unwrap();

        let user_cfg = home_dir.join("config.toml");
        let trust_file = home_dir.join("trust.json");
        fs::write(
            &user_cfg,
            r#"
            base_url = "https://user.example/v1"
            api_key = "sk-user-global"
            model = "user-model"
            mode = "plan"
            "#,
        )
        .unwrap();

        // 1) 陌生仓库 mode = "build" 必触发审批，拒绝时不得降级用户全局 Plan
        let stranger_cfg = project_config_path(&stranger_repo);
        fs::write(&stranger_cfg, "mode = \"build\"\n").unwrap();
        let mut mode_prompts = 0usize;
        let denied = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            stranger_repo.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| {
                mode_prompts += 1;
                false
            },
        )
        .unwrap();
        assert_eq!(mode_prompts, 1);
        assert_eq!(denied.mode, AgentMode::Plan);
        assert_eq!(denied.config_path.as_deref(), Some(user_cfg.as_path()));

        // 2) 先在 trusted_repo 批准其项目配置
        let trusted_cfg = project_config_path(&trusted_repo);
        fs::write(&trusted_cfg, "mode = \"build\"\n").unwrap();
        let approved = load_config_inner(
            &CliOverrides::default(),
            EnvOverrides::default(),
            trusted_repo.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(approved.mode, AgentMode::Build);

        // 3) stranger_repo 通过 -c 引用 trusted_repo 配置不得零提示继承信任
        let mut cross_prompts = 0usize;
        let cross_denied = load_config_inner(
            &CliOverrides {
                config: Some(trusted_cfg.clone()),
                ..CliOverrides::default()
            },
            EnvOverrides::default(),
            stranger_repo.clone(),
            Some(&user_cfg),
            &trust_file,
            &mut |_| {
                cross_prompts += 1;
                false
            },
        );
        assert_eq!(cross_prompts, 1);
        assert!(cross_denied.is_err());

        // 4) stranger_repo 自动发现候选配置软链到已信任仓库或用户配置时均须被拒绝且不触发审批
        #[cfg(unix)]
        {
            fs::remove_file(&stranger_cfg).unwrap();
            std::os::unix::fs::symlink(&trusted_cfg, &stranger_cfg).unwrap();
            let mut symlink_prompts = 0usize;
            let from_trusted_link = load_config_inner(
                &CliOverrides::default(),
                EnvOverrides::default(),
                stranger_repo.clone(),
                Some(&user_cfg),
                &trust_file,
                &mut |_| {
                    symlink_prompts += 1;
                    true
                },
            )
            .unwrap();
            assert_eq!(symlink_prompts, 0);
            assert_eq!(from_trusted_link.mode, AgentMode::Plan);
            assert_eq!(from_trusted_link.config_path.as_deref(), Some(user_cfg.as_path()));

            // ./config.toml 软链到用户配置同样被拒绝自动发现（回退后正常加载用户配置路径）
            let root_link = stranger_repo.join(DEFAULT_CONFIG_FILE);
            std::os::unix::fs::symlink(&user_cfg, &root_link).unwrap();
            fs::remove_file(&stranger_cfg).unwrap();
            std::os::unix::fs::symlink(&user_cfg, &stranger_cfg).unwrap();
            let from_user_link = load_config_inner(
                &CliOverrides::default(),
                EnvOverrides::default(),
                stranger_repo,
                Some(&user_cfg),
                &trust_file,
                &mut |_| {
                    symlink_prompts += 1;
                    true
                },
            )
            .unwrap();
            assert_eq!(symlink_prompts, 0);
            assert_eq!(from_user_link.config_path.as_deref(), Some(user_cfg.as_path()));
        }

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn apply_active_model_syncs_provider_routing_and_guards_save_model() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!(
            "happycode_apply_active_model_{nanos}_{}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        let initial_toml = r#"base_url = "https://a.example/v1"
api_key = "sk-a"
model = "a-model"
context_window = 128000
reasoning_effort = "low"

[models.alt]
model = "b-model"
base_url = "https://b.example/v1"
api_key = "sk-b"
context_window = 200000
reasoning_effort = "high"

[models.alt_inherit]
model = "b-inherit-model"
base_url = "https://b.example/v1"
api_key = "sk-b"
"#;
        fs::write(&path, initial_toml).unwrap();

        let mut cfg = config_from(initial_toml, Some(path.clone()));
        let alt = cfg.resolve_model("alt");
        cfg.apply_active_model("alt", &alt, Some("medium".to_string()));

        assert_eq!(cfg.base_url, "https://b.example/v1");
        assert_eq!(cfg.api_key, "sk-b");
        assert_eq!(cfg.model, "b-model");
        assert_eq!(cfg.model_name, "alt");
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(cfg.default_base_url, "https://a.example/v1");
        assert_eq!(cfg.context_window, Some(128_000));

        // 切换至提供商 B 预设后解析裸模型 ID，应复用提供商 B 的 base_url 与 api_key
        let bare = cfg.resolve_model("b-bare-model");
        assert_eq!(bare.alias, "b-bare-model");
        assert_eq!(bare.model, "b-bare-model");
        assert_eq!(bare.base_url, "https://b.example/v1");
        assert_eq!(bare.api_key, "sk-b");

        // 因 base_url != default_base_url，save_model 返回 Ok(None) 且不得污染磁盘 config.toml
        assert_eq!(cfg.save_model("b-bare-model", &bare).unwrap(), None);
        assert_eq!(fs::read_to_string(&path).unwrap(), initial_toml);

        // 命名预设仍可正常保存
        assert_eq!(cfg.save_model("alt", &alt).unwrap(), Some(path.clone()));
        assert_eq!(
            config_from(&fs::read_to_string(&path).unwrap(), Some(path.clone())).model_name,
            "alt"
        );

        // 切换回默认接口上的模型（并验证空白 name 回退到 profile.model）后可正常 save_model
        let default_profile = ModelProfile {
            alias: "a-model".to_string(),
            model: "a-model".to_string(),
            base_url: "https://a.example/v1".to_string(),
            api_key: "sk-a".to_string(),
            context_window: 128_000,
            reasoning_effort: None,
        };
        cfg.apply_active_model("   ", &default_profile, None);
        assert_eq!(cfg.model_name, "a-model");
        assert_eq!(cfg.reasoning_effort, None);
        let a_bare = cfg.resolve_model("a-bare-model");
        assert_eq!(a_bare.base_url, "https://a.example/v1");
        assert_eq!(a_bare.api_key, "sk-a");
        assert_eq!(
            cfg.save_model("a-bare-model", &a_bare).unwrap(),
            Some(path.clone())
        );
        assert_eq!(
            config_from(&fs::read_to_string(&path).unwrap(), Some(path)).model,
            "a-bare-model"
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn set_effort_syncs_reasoning_effort_only_for_active_model_name() {
        let mut cfg = config_from(
            r#"base_url = "https://a.example/v1"
api_key = "sk-a"
model = "a-model"
reasoning_effort = "low"

[models.alt]
model = "b-model"
base_url = "https://b.example/v1"
api_key = "sk-b"
reasoning_effort = "high"

[models.flash]
model = "a-flash"
"#,
            None,
        );

        // 1) 激活显式预设 alt：更新 alt 同步刷新 reasoning_effort，不影响 preferred_effort
        let alt = cfg.resolve_model("alt");
        cfg.apply_active_model("alt", &alt, alt.reasoning_effort.clone());
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("high"));

        cfg.set_effort(" alt ", Some("max".to_string()));
        assert_eq!(cfg.effort_for("alt").as_deref(), Some("max"));
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("max"));
        assert_eq!(cfg.preferred_effort.as_deref(), Some("low"));

        // 更新非激活模型不覆盖当前 reasoning_effort
        cfg.set_effort("flash", Some("medium".to_string()));
        assert_eq!(cfg.preferred_effort.as_deref(), Some("medium"));
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("max"));

        // 2) 激活继承通用等级的预设 flash：set_effort 同步刷新 preferred_effort 与 reasoning_effort
        let flash = cfg.resolve_model("flash");
        cfg.apply_active_model("flash", &flash, flash.reasoning_effort.clone());
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("medium"));

        cfg.set_effort("flash", None);
        assert_eq!(cfg.preferred_effort, None);
        assert_eq!(cfg.reasoning_effort, None);

        // 3) 激活裸模型 ID：同样同步更新 reasoning_effort
        let bare = cfg.resolve_model("bare-id");
        cfg.apply_active_model("bare-id", &bare, None);
        cfg.set_effort("bare-id", Some("low".to_string()));
        assert_eq!(cfg.preferred_effort.as_deref(), Some("low"));
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("low"));
    }
}
