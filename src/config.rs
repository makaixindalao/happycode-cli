use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// 默认对接 DeepSeek 的 OpenAI 兼容接口
pub const DEFAULT_BASE_URL: &str = "https://api.deepseek.com/v1";
pub const DEFAULT_MODEL: &str = "deepseek-chat";
pub const DEFAULT_CONFIG_FILE: &str = "config.toml";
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
}

/// 命名模型预设或当前激活模型的完整连接配置
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelProfile {
    pub alias: String,
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    pub context_window: u64,
}

impl ModelProfile {
    /// 拼接该模型预设对应的 OpenAI 兼容 Chat Completions 接口地址
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }
}

/// 【基础设施层】运行时配置
/// 加载优先级（从低到高）：内置默认值 < config.toml < 环境变量 < CLI 参数
#[derive(Debug, Clone)]
pub struct Config {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    /// 用户显式配置的上下文窗口；`None` 表示启动时从接口自动获取
    pub context_window: Option<u64>,
    pub work_dir: PathBuf,
    pub config_path: Option<PathBuf>,
    pub project_guide: Option<(PathBuf, String)>,
    /// `[models.*]` 中配置的命名模型预设表（按别名字典序排列）
    pub models: BTreeMap<String, ModelProfile>,
}

/// 对应 config.toml 的文件结构（同时兼容 url/key 简写字段名）
#[derive(Debug, Default, Deserialize)]
struct FileConfig {
    #[serde(default, alias = "url")]
    base_url: Option<String>,
    #[serde(default, alias = "key")]
    api_key: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    context_window: Option<u64>,
    #[serde(default)]
    models: BTreeMap<String, FileModelProfile>,
}

/// 对应 `[models.<alias>]` 单条预设配置，缺省字段继承顶层解析值
#[derive(Debug, Default, Deserialize)]
struct FileModelProfile {
    #[serde(default)]
    model: Option<String>,
    #[serde(default, alias = "url")]
    base_url: Option<String>,
    #[serde(default, alias = "key")]
    api_key: Option<String>,
    #[serde(default)]
    context_window: Option<u64>,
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

impl Config {
    pub fn load(overrides: &CliOverrides) -> Result<Self> {
        let work_dir = env::current_dir().context("无法获取当前工作目录")?;
        let explicit_path = overrides
            .config
            .clone()
            .or_else(|| non_empty_env("HAPPYCODE_CONFIG").map(PathBuf::from));
        let default_path = work_dir.join(DEFAULT_CONFIG_FILE);

        let (file_cfg, config_path) = if let Some(path) = explicit_path {
            let cfg = read_file_config(&path)?;
            (cfg, Some(path))
        } else if default_path.exists() {
            let cfg = read_file_config(&default_path)?;
            (cfg, Some(default_path))
        } else if let Some(global_path) = global_config_path().filter(|p| p.exists()) {
            let cfg = read_file_config(&global_path)?;
            (cfg, Some(global_path))
        } else {
            (FileConfig::default(), None)
        };

        build_config(
            file_cfg,
            overrides,
            EnvOverrides::from_process(),
            work_dir,
            config_path,
        )
    }

    /// 拼接标准 OpenAI 兼容的 Chat Completions 接口地址
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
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
            })
            .map(|(alias, _)| alias.clone())
            .unwrap_or_else(|| self.model.clone());

        ModelProfile {
            alias,
            model: self.model.clone(),
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
            context_window,
        }
    }

    /// 按别名或裸模型 ID 解析目标模型配置：
    /// 命中 `[models.*]` 预设时返回预设副本；否则复用当前激活连接并替换 `alias` 与 `model`
    pub fn resolve_model(&self, name_or_alias: &str) -> ModelProfile {
        let key = name_or_alias.trim();
        if let Some(profile) = self.models.get(key) {
            return profile.clone();
        }
        let mut profile = self.active_profile();
        if !key.is_empty() {
            profile.alias = key.to_string();
            profile.model = key.to_string();
        }
        profile
    }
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
    let top_base_url = cli_base_url
        .clone()
        .or(env_overrides.base_url)
        .or_else(|| clean_opt(file_cfg.base_url))
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());

    let top_context_window = env_overrides
        .context_window
        .or(file_cfg.context_window)
        .filter(|&v| v >= 8_000);
    let default_window = top_context_window.unwrap_or(DEFAULT_CONTEXT_WINDOW);

    // 解析 [models.*] 预设：缺省字段继承顶层配置，缺省 model 默认等于预设别名
    let mut models = BTreeMap::new();
    let mut preset_explicit_windows = BTreeMap::new();
    for (raw_alias, preset) in file_cfg.models {
        let alias = raw_alias.trim().to_string();
        if alias.is_empty() {
            continue;
        }
        let explicit_window = preset.context_window.filter(|&v| v >= 8_000);
        if let Some(window) = explicit_window {
            preset_explicit_windows.insert(alias.clone(), window);
        }
        let profile = ModelProfile {
            model: clean_opt(preset.model).unwrap_or_else(|| alias.clone()),
            base_url: clean_opt(preset.base_url).unwrap_or_else(|| top_base_url.clone()),
            api_key: clean_opt(preset.api_key).unwrap_or_else(|| top_api_key.clone()),
            context_window: explicit_window.unwrap_or(default_window),
            alias: alias.clone(),
        };
        models.insert(alias, profile);
    }

    let selected_model = clean_opt(overrides.model.clone())
        .or(env_overrides.model)
        .or_else(|| clean_opt(file_cfg.model))
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());

    let (api_key, base_url, model, context_window) =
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
            )
        } else {
            (top_api_key, top_base_url, selected_model, top_context_window)
        };

    if api_key.is_empty() {
        bail!(
            "未检测到 API Key。\n\
             请在当前目录的 {DEFAULT_CONFIG_FILE} 中填写 api_key，或设置环境变量 DEEPSEEK_API_KEY / OPENCODE_API_KEY。"
        );
    }

    let project_guide = discover_project_guide(&work_dir);

    Ok(Config {
        api_key,
        base_url,
        model,
        context_window,
        work_dir,
        config_path,
        project_guide,
        models,
    })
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

/// 从当前目录向上查找项目规范文件（优先 AGENTS.md，其次 CLAUDE.md），最多回溯到 Git 根目录
pub fn discover_project_guide(start_dir: &Path) -> Option<(PathBuf, String)> {
    let mut cursor = start_dir.canonicalize().ok()?;
    loop {
        for name in ["AGENTS.md", "CLAUDE.md"] {
            let candidate = cursor.join(name);
            if candidate.is_file()
                && let Ok(raw) = fs::read_to_string(&candidate)
            {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    let content = if trimmed.len() > MAX_PROJECT_GUIDE_BYTES {
                        let cut = trimmed.floor_char_boundary(MAX_PROJECT_GUIDE_BYTES);
                        format!("{}\n... (规范文件已截断)", &trimmed[..cut])
                    } else {
                        trimmed.to_string()
                    };
                    return Some((candidate, content));
                }
            }
        }

        // 到 Git 仓库根目录就停止向上查找，避免误读系统上级无关文件
        if cursor.join(".git").exists() {
            break;
        }
        if !cursor.pop() {
            break;
        }
    }
    None
}

fn read_file_config(path: &Path) -> Result<FileConfig> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("读取配置文件失败: {}", path.display()))?;
    toml::from_str(&raw).with_context(|| format!("解析 TOML 配置文件失败: {}", path.display()))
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

            [models.flash]
            model = "deepseek-v4.1-flash"
            context_window = 200000

            [models.pro]
            model = "deepseek-v4-pro"
            url = "https://opencode.ai/inference/go/openai/v1/"
            key = "sk-pro"
            context_window = 256000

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
}
