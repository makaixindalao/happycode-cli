use anyhow::{Context, Result, bail};
use serde::Deserialize;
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

        let api_key = non_empty_env("DEEPSEEK_API_KEY")
            .or_else(|| non_empty_env("OPENAI_API_KEY"))
            .or_else(|| non_empty_env("OPENCODE_API_KEY"))
            .or_else(|| clean_opt(file_cfg.api_key))
            .unwrap_or_default();

        if api_key.is_empty() {
            bail!(
                "未检测到 API Key。\n\
                 请在当前目录的 {DEFAULT_CONFIG_FILE} 中填写 api_key，或设置环境变量 DEEPSEEK_API_KEY / OPENCODE_API_KEY。"
            );
        }

        let base_url = clean_opt(overrides.base_url.clone())
            .or_else(|| non_empty_env("LLM_BASE_URL"))
            .or_else(|| clean_opt(file_cfg.base_url))
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());

        let model = clean_opt(overrides.model.clone())
            .or_else(|| non_empty_env("LLM_MODEL"))
            .or_else(|| clean_opt(file_cfg.model))
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());

        let context_window = non_empty_env("LLM_CONTEXT_WINDOW")
            .and_then(|v| v.parse::<u64>().ok())
            .or(file_cfg.context_window)
            .filter(|&v| v >= 8_000);

        let project_guide = discover_project_guide(&work_dir);

        Ok(Self {
            api_key,
            base_url,
            model,
            context_window,
            work_dir,
            config_path,
            project_guide,
        })
    }

    /// 拼接标准 OpenAI 兼容的 Chat Completions 接口地址
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }

    /// 拼接模型列表接口地址（用于自动获取上下文窗口）
    pub fn models_url(&self) -> String {
        format!("{}/models", self.base_url.trim_end_matches('/'))
    }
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
