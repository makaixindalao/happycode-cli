use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// 默认对接 DeepSeek 的 OpenAI 兼容接口
pub const DEFAULT_BASE_URL: &str = "https://api.deepseek.com/v1";
pub const DEFAULT_MODEL: &str = "deepseek-chat";
pub const DEFAULT_CONFIG_FILE: &str = "config.toml";

/// 【基础设施层】运行时配置
/// 加载优先级（从低到高）：内置默认值 < config.toml < 环境变量
#[derive(Debug, Clone)]
pub struct Config {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    pub work_dir: PathBuf,
    pub config_path: Option<PathBuf>,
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
}

impl Config {
    pub fn load() -> Result<Self> {
        let work_dir = env::current_dir().context("无法获取当前工作目录")?;
        let explicit_path = non_empty_env("HAPPYCODE_CONFIG").map(PathBuf::from);
        let default_path = work_dir.join(DEFAULT_CONFIG_FILE);

        let (file_cfg, config_path) = if let Some(path) = explicit_path {
            let cfg = read_file_config(&path)?;
            (cfg, Some(path))
        } else if default_path.exists() {
            let cfg = read_file_config(&default_path)?;
            (cfg, Some(default_path))
        } else {
            (FileConfig::default(), None)
        };

        let api_key = non_empty_env("DEEPSEEK_API_KEY")
            .or_else(|| non_empty_env("OPENAI_API_KEY"))
            .or_else(|| clean_opt(file_cfg.api_key))
            .unwrap_or_default();

        if api_key.is_empty() {
            bail!(
                "未检测到 API Key。\n\
                 请在当前目录的 {DEFAULT_CONFIG_FILE} 中填写 api_key，或设置环境变量 DEEPSEEK_API_KEY。"
            );
        }

        let base_url = non_empty_env("LLM_BASE_URL")
            .or_else(|| clean_opt(file_cfg.base_url))
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());

        let model = non_empty_env("LLM_MODEL")
            .or_else(|| clean_opt(file_cfg.model))
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());

        Ok(Self {
            api_key,
            base_url,
            model,
            work_dir,
            config_path,
        })
    }

    /// 拼接标准 OpenAI 兼容的 Chat Completions 接口地址
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }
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

    #[test]
    fn parses_standard_and_alias_fields() {
        let std_cfg: FileConfig = toml::from_str(
            r#"
            base_url = "https://api.deepseek.com/v1"
            api_key = "sk-demo"
            model = "deepseek-chat"
            "#,
        )
        .unwrap();
        assert_eq!(
            std_cfg.base_url.as_deref(),
            Some("https://api.deepseek.com/v1")
        );
        assert_eq!(std_cfg.api_key.as_deref(), Some("sk-demo"));
        assert_eq!(std_cfg.model.as_deref(), Some("deepseek-chat"));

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
}
