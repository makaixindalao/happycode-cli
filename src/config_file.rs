//! 基础设施层：配置文件的结构、读取与改写。各层配置如何合成由 [`crate::config`] 决定。

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::atomic_file;
use crate::inbox::SendMode;
use crate::memory::MemoryRecallMode;
use crate::permission::{AgentMode, PermissionConfig};

/// 对应 config.toml 的文件结构（同时兼容 url/key 简写字段名）
#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
pub struct FileConfig {
    #[serde(default, alias = "url")]
    pub base_url: Option<String>,
    #[serde(default, alias = "key")]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub mode: Option<AgentMode>,
    #[serde(default)]
    pub send_mode: Option<SendMode>,
    #[serde(default)]
    pub memory_recall: Option<MemoryRecallMode>,
    #[serde(default)]
    pub memory_recall_model: Option<String>,
    #[serde(default)]
    pub permission: PermissionConfig,
    #[serde(default)]
    pub models: BTreeMap<String, FileModelProfile>,
}

/// 对应 `[models.<alias>]` 单条预设配置，缺省字段继承顶层配置
#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
pub struct FileModelProfile {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default, alias = "url")]
    pub base_url: Option<String>,
    #[serde(default, alias = "key")]
    pub api_key: Option<String>,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

impl FileConfig {
    /// 解析原文。`Ok(None)` 表示其中没有任何 hac 的字段，是别的工具的文件
    pub fn parse(raw: &str) -> Result<Option<Self>, toml::de::Error> {
        let file: Self = toml::from_str(raw)?;
        Ok((file != Self::default()).then_some(file))
    }

    pub fn read(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("读取配置文件失败：{}", path.display()))?;
        let parsed =
            Self::parse(&raw).with_context(|| format!("配置文件格式有误：{}", path.display()))?;
        Ok(parsed.unwrap_or_default())
    }
}

fn read_document(path: &Path) -> Result<toml_edit::DocumentMut> {
    fs::read_to_string(path)
        .with_context(|| format!("读取配置文件失败：{}", path.display()))?
        .parse()
        .with_context(|| format!("配置文件格式有误：{}", path.display()))
}

/// 修改配置文件的一个字符串字段，其余内容、注释与文件权限保持不变。
/// `path_in_file` 是从外到内的键名，外层的表须已存在
pub fn write_setting(path: &Path, path_in_file: &[&str], value: &str) -> Result<()> {
    // 跟随软链接，避免把链接替换成普通文件
    let target = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let exists = target.exists();
    let mut doc = match exists {
        true => read_document(&target)?,
        false => toml_edit::DocumentMut::new(),
    };
    // 启动之后文件可能已换成别的工具的（如切换了分支），不能往里写
    if !doc.is_empty() && !matches!(FileConfig::parse(&doc.to_string()), Ok(Some(_))) {
        bail!("{} 已不是 hac 的配置", target.display());
    }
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
    atomic_file::replace(&target, doc.to_string().as_bytes())
        .with_context(|| format!("写入配置文件失败：{}", target.display()))
}

/// 去掉首尾空白；空串视为没有填写
pub fn clean(value: &Option<String>) -> Option<String> {
    let value = value.as_deref()?.trim();
    (!value.is_empty()).then(|| value.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn saving_send_mode_keeps_everything_else_intact() {
        let dir = env::temp_dir().join(format!("happycode_send_mode_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        let original =
            "# 说明\napi_key = \"k\" # 密钥\n\n[models.pro]\nmodel = \"m\"\n# 结尾注释\n";
        fs::write(&path, original).unwrap();
        assert_eq!(FileConfig::read(&path).unwrap().send_mode, None);

        write_setting(&path, &["send_mode"], "queue").unwrap();
        let saved = fs::read_to_string(&path).unwrap();
        assert_eq!(saved.replace("send_mode = \"queue\"\n", ""), original);
        assert_eq!(
            FileConfig::read(&path).unwrap().send_mode,
            Some(SendMode::Queue)
        );

        // 已有字段原地改值，保留行尾注释
        fs::write(&path, "send_mode = \"queue\" # 发送\nmodel = \"m\"\n").unwrap();
        write_setting(&path, &["send_mode"], "now").unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "send_mode = \"now\" # 发送\nmodel = \"m\"\n"
        );

        // 已换成其他工具的文件时不写入
        for foreign in ["title = \"站点\"\n", "[model]\nname = \"x\"\n"] {
            fs::write(&path, foreign).unwrap();
            assert!(write_setting(&path, &["send_mode"], "now").is_err());
            assert_eq!(fs::read_to_string(&path).unwrap(), foreign);
        }

        // 格式有误时不改动文件；文件不存在时新建
        fs::write(&path, "api_key = ").unwrap();
        assert!(write_setting(&path, &["send_mode"], "now").is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "api_key = ");
        let fresh = dir.join("sub").join("config.toml");
        write_setting(&fresh, &["send_mode"], "queue").unwrap();
        assert_eq!(
            FileConfig::read(&fresh).unwrap().send_mode,
            Some(SendMode::Queue)
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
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
        assert_eq!(
            alias_cfg.base_url.as_deref(),
            Some("https://example.com/v1")
        );
        assert_eq!(alias_cfg.api_key.as_deref(), Some("sk-alias"));
        assert_eq!(alias_cfg.model.as_deref(), Some("deepseek-reasoner"));
    }
}
