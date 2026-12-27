//! 能力层：模型目录。解析接口 `/models` 声明的容量与思考等级；接口没有说明等级时，用内置资料补充。

use anyhow::{Context, Result};
use serde_json::Value;

use crate::protocol::ModelLimits;

/// 已知的思考等级与说明，由低到高
pub const REASONING_EFFORTS: [(&str, &str); 8] = [
    ("none", "不思考"),
    ("minimal", "几乎不思考"),
    ("low", "少量思考，回复快"),
    ("medium", "适中"),
    ("high", "深入思考"),
    ("xhigh", "更深入"),
    ("max", "最深入，回复慢"),
    ("ultra", "超深入"),
];

/// 各厂商官方接口支持的思考等级（整理自 <https://models.dev>，2026-12）；等级为空表示不可调
const BUILTIN: [(&[&str], &[&str]); 15] = [
    (
        &["low", "high", "max"],
        &[
            "deepseek-flash", "deepseek-v4-flash", "deepseek-v4.1-flash", "deepseek-v4-pro",
            "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx", "glm-5.4", "kimi-k3", "kimi-k3.1-pro",
            "kimi-k3.1-pro-highspeed", "kimi-k3.2-flash", "mistral-5-flash", "mistral-5-nano",
        ],
    ),
    (&["high", "max"], &["glm-5.2"]),
    (
        &["none", "low", "medium", "high", "xhigh", "max"],
        &["gpt-5.6", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-luna", "gpt-6-sol", "gpt-6.1-terra"],
    ),
    (
        &["low", "medium", "high", "xhigh", "max"],
        &[
            "gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra",
            "claude-opus-4.7", "claude-opus-4.8", "claude-opus-5", "claude-opus-5.5", "claude-opus-5.6",
            "claude-sonnet-5", "claude-sonnet-5.5", "claude-sonnet-5.6", "claude-haiku-5.5",
            "claude-fable-5", "claude-fable-5.1", "claude-fable-5.2",
            "minimax-m3.1-flash", "minimax-m4", "minimax-m4-highspeed", "step-5",
        ],
    ),
    (&["none", "low", "medium", "high", "xhigh"], &["gpt-5.2", "gpt-5.4", "gpt-5.4-mini", "gpt-5.5", "grok-4.3"]),
    (&["medium", "high", "xhigh"], &["gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro"]),
    (&["low", "medium", "high", "max"], &["claude-opus-4.6", "claude-sonnet-4.6"]),
    (
        &["low", "medium", "high", "xhigh"],
        &["grok-4.5", "grok-4.6", "grok-4.7", "gemini-4-neon", "gemini-4-hydrogen"],
    ),
    (
        &["low", "medium", "high"],
        &["gemini-3.1-pro", "gemini-3.8-flash", "gemini-4-carbon", "gemini-4-argon", "mistral-large-4", "step-3.7-flash"],
    ),
    (
        &["minimal", "low", "medium", "high"],
        &["gemini-3-flash", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.6-flash"],
    ),
    (
        &["minimal", "low", "medium", "high", "xhigh", "max"],
        &["muse-ember-1.0", "muse-ember-1.1", "muse-wonder-1.0", "muse-spark-1.3"],
    ),
    (&["low", "medium", "xhigh"], &["qwen3.8-flash", "qwen3.8-max"]),
    (&["none", "low", "high", "xhigh"], &["qwen4-max"]),
    (&["low", "high"], &["step-3.5-flash"]),
    (
        &[],
        &[
            "claude-haiku-4.5", "glm-4.7", "glm-4.7-flash", "glm-5", "glm-5.1", "mimo-v2.6-flash",
            "mimo-v2.6-pro", "minimax-m3", "qwen3.6-flash", "qwen3.6-plus", "qwen3.7-flash",
            "qwen3.7-max", "qwen3.7-plus",
        ],
    ),
];

/// 接口 `/models` 返回的模型目录；查询失败时为空目录
#[derive(Debug, Clone, Default)]
pub struct ModelCatalog(Vec<ModelInfo>);

#[derive(Debug, Clone)]
struct ModelInfo {
    id: String,
    limits: Option<ModelLimits>,
    /// 支持的思考等级；`None` 表示接口没有说明
    efforts: Option<Vec<String>>,
}

impl ModelCatalog {
    pub const EMPTY: Self = Self(Vec::new());

    pub fn parse(body: &str) -> Result<Self> {
        let parsed: Value = serde_json::from_str(body).context("/models 返回的不是合法 JSON")?;
        let models = parsed["data"]
            .as_array()
            .context("/models 响应中没有模型列表")?
            .iter()
            .filter_map(|entry| {
                Some(ModelInfo {
                    id: entry["id"].as_str().filter(|id| !id.trim().is_empty())?.to_string(),
                    limits: parse_limits(entry),
                    efforts: parse_efforts(entry),
                })
            })
            .collect();
        Ok(Self(models))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn contains(&self, model: &str) -> bool {
        self.find(model).is_some()
    }

    pub fn limits(&self, model: &str) -> Option<ModelLimits> {
        self.find(model)?.limits
    }

    fn find(&self, model: &str) -> Option<&ModelInfo> {
        self.0.iter().find(|info| info.id == model)
    }
}

/// 窗口大小不属于 OpenAI 标准字段，目前兼容三种写法：
/// - DeepSeek 官方：`context_window` / `max_output_tokens`
/// - OpenCode Go：`limit.context` / `limit.output`
/// - Anthropic `/v1/models`：`max_input_tokens` / `max_tokens`
fn parse_limits(entry: &Value) -> Option<ModelLimits> {
    let positive = |value: &Value| value.as_u64().filter(|&n| n > 0);
    Some(ModelLimits {
        context_window: positive(&entry["context_window"])
            .or_else(|| positive(&entry["limit"]["context"]))
            .or_else(|| positive(&entry["max_input_tokens"]))?,
        max_output: positive(&entry["max_output_tokens"])
            .or_else(|| positive(&entry["limit"]["output"]))
            .or_else(|| positive(&entry["max_tokens"])),
    })
}

/// 思考等级同样没有标准字段，目前兼容三种写法：
/// - OpenCode Go：`capabilities.reasoning.effort`，不可调的模型没有 `effort`
/// - OpenRouter：`reasoning.supported_efforts`
/// - Vercel AI Gateway：`reasoning_options` 中 `type` 为 `effort` 的一项
fn parse_efforts(entry: &Value) -> Option<Vec<String>> {
    let declared = if let Some(reasoning) = entry["capabilities"]["reasoning"].as_object() {
        reasoning.get("effort").and_then(Value::as_array)
    } else if let Some(options) = entry["reasoning_options"].as_array() {
        options
            .iter()
            .find(|option| option["type"] == "effort")
            .and_then(|option| option["values"].as_array())
    } else {
        Some(entry["reasoning"]["supported_efforts"].as_array()?)
    };
    let mut efforts: Vec<String> = declared
        .into_iter()
        .flatten()
        .filter_map(|value| value.as_str().map(str::to_string))
        .collect();
    // 各接口的排列方向不一，统一为由低到高
    efforts.sort_by_key(|effort| {
        REASONING_EFFORTS
            .iter()
            .position(|(name, _)| name == effort)
            .unwrap_or(REASONING_EFFORTS.len())
    });
    Some(efforts)
}

/// 思考等级清单的依据
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortSource {
    /// 接口声明
    Endpoint,
    /// 内置资料
    Builtin,
    /// 无从得知，清单为全部常见取值
    Unknown,
}

/// 某个模型支持的思考等级
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffortSupport {
    pub levels: Vec<String>,
    pub source: EffortSource,
}

impl EffortSupport {
    pub fn resolve(catalog: &ModelCatalog, model: &str) -> Self {
        if let Some(levels) = catalog.find(model).and_then(|info| info.efforts.clone()) {
            return Self {
                levels,
                source: EffortSource::Endpoint,
            };
        }
        let owned = |names: &[&str]| names.iter().map(|name| name.to_string()).collect();
        match builtin_efforts(model) {
            Some(levels) => Self {
                levels: owned(levels),
                source: EffortSource::Builtin,
            },
            None => Self {
                levels: owned(&REASONING_EFFORTS.map(|(name, _)| name)),
                source: EffortSource::Unknown,
            },
        }
    }

    pub fn allows(&self, effort: &str) -> bool {
        self.levels.iter().any(|level| level == effort)
    }
}

fn builtin_efforts(model: &str) -> Option<&'static [&'static str]> {
    let wanted = signature(model);
    BUILTIN
        .iter()
        .find(|(_, models)| models.iter().any(|known| signature(known) == wanted))
        .map(|(levels, _)| *levels)
}

/// 模型名的归一化特征，忽略各网关常见的写法差异：厂商前缀、词序、`4-5` 与 `4.5`、`v` 前缀、
/// 日期与「只影响速度或计费」的后缀。如 `deepseek-flash-v4.1` 与 `deepseek/deepseek-v4.1-flash-1214` 相同
fn signature(model: &str) -> Vec<String> {
    let name = model.rsplit('/').next().unwrap_or(model).to_ascii_lowercase();
    let mut words: Vec<String> = Vec::new();
    let mut after_digit = false;
    let mut after_date = false;
    for word in name.split(['-', '_', ':', ' ']).filter(|word| !word.is_empty()) {
        let word = match word.strip_prefix('v') {
            Some(rest) if rest.starts_with(|ch: char| ch.is_ascii_digit()) => rest,
            _ => word,
        };
        let is_number = word.bytes().all(|b| b.is_ascii_digit());
        if is_number && (word.len() >= 4 || after_date) {
            after_date = true;
            after_digit = false;
            continue;
        }
        after_date = false;
        match words.last_mut() {
            Some(last) if is_number && after_digit => {
                last.push('.');
                last.push_str(word);
                after_digit = false;
            }
            _ => {
                after_digit = is_number;
                if !matches!(word, "latest" | "preview" | "fast" | "free") {
                    words.push(word.to_string());
                }
            }
        }
    }
    words.sort();
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    fn support(body: &str, model: &str) -> EffortSupport {
        EffortSupport::resolve(&ModelCatalog::parse(body).unwrap(), model)
    }

    #[test]
    fn parses_limits_from_both_provider_formats() {
        let catalog = ModelCatalog::parse(
            r#"{"data":[
            {"id":"opencode","limit":{"context":1000000,"output":384000}},
            {"id":"no-output","limit":{"context":64000}},
            {"id":"deepseek","context_window":1048576,"max_output_tokens":393216},
            {"id":"plain","object":"model"},
            {"id":"zero","limit":{"context":0,"output":0}}
        ]}"#,
        )
        .unwrap();
        let limits = |model| {
            catalog
                .limits(model)
                .map(|limits| (limits.context_window, limits.max_output))
        };
        assert_eq!(limits("opencode"), Some((1_000_000, Some(384_000))));
        assert_eq!(limits("no-output"), Some((64_000, None)));
        assert_eq!(limits("deepseek"), Some((1_048_576, Some(393_216))));
        // 标准 OpenAI 格式不含窗口字段；0 视为未声明
        for model in ["plain", "zero", "missing"] {
            assert_eq!(limits(model), None, "{model}");
        }
        assert!(catalog.contains("plain") && !catalog.contains("missing"));

        assert!(ModelCatalog::parse(r#"{"error":"nope"}"#).is_err());
        assert!(ModelCatalog::parse("<html></html>").is_err());
    }

    #[test]
    fn parses_limits_from_anthropic_models_format() {
        let catalog = ModelCatalog::parse(
            r#"{"data":[
            {"type":"model","id":"claude-sonnet-4-6","max_input_tokens":200000,"max_tokens":64000},
            {"type":"model","id":"claude-input-only","max_input_tokens":100000},
            {"type":"model","id":"claude-zero","max_input_tokens":0,"max_tokens":4096},
            {"type":"model","id":"claude-legacy","display_name":"Legacy"}
        ]}"#,
        )
        .unwrap();
        assert_eq!(
            catalog.limits("claude-sonnet-4-6"),
            Some(ModelLimits {
                context_window: 200_000,
                max_output: Some(64_000),
            })
        );
        assert_eq!(
            catalog.limits("claude-input-only"),
            Some(ModelLimits {
                context_window: 100_000,
                max_output: None,
            })
        );
        assert_eq!(catalog.limits("claude-zero"), None);
        assert_eq!(catalog.limits("claude-legacy"), None);
        assert!(catalog.contains("claude-legacy"));
    }

    #[test]
    fn endpoint_declared_efforts_take_precedence() {
        let body = r#"{"data":[
            {"id":"deepseek-v4-pro","capabilities":{"reasoning":{"supported":true,"effort":["high","max"]}}},
            {"id":"mimo","capabilities":{"reasoning":{"supported":true}}},
            {"id":"router","reasoning":{"supported_efforts":["max","high","low"]}},
            {"id":"gateway","reasoning_options":[{"type":"toggle"},{"type":"effort","values":["low","high"]}]},
            {"id":"deepseek-flash-v4.1","object":"model"},
            {"id":"private-model","reasoning":{"supported_efforts":null}}
        ]}"#;
        for (model, levels) in [
            ("deepseek-v4-pro", vec!["high", "max"]),
            ("mimo", vec![]),
            ("router", vec!["low", "high", "max"]),
            ("gateway", vec!["low", "high"]),
        ] {
            let found = support(body, model);
            assert_eq!(found.levels, levels, "{model}");
            assert_eq!(found.source, EffortSource::Endpoint, "{model}");
        }

        // 接口只给出名称时查内置资料，仍无结果才列出全部常见取值
        let builtin = support(body, "deepseek-flash-v4.1");
        assert_eq!(builtin.levels, ["low", "high", "max"]);
        assert_eq!(builtin.source, EffortSource::Builtin);
        assert!(builtin.allows("max") && !builtin.allows("medium"));
        let unknown = support(body, "private-model");
        assert_eq!(unknown.levels.len(), REASONING_EFFORTS.len());
        assert_eq!(unknown.source, EffortSource::Unknown);
    }

    #[test]
    fn builtin_lookup_tolerates_naming_differences_but_not_versions() {
        let same = [
            ("deepseek/deepseek-v4.1-flash-1214", "deepseek-v4.1-flash"),
            ("DeepSeek-Flash-4.1", "deepseek-v4.1-flash"),
            ("anthropic/claude-sonnet-4-6-20260217", "claude-sonnet-4.6"),
            ("gpt-5.4-2026-03-05", "gpt-5.4"),
            ("deepseek-v4.1-flash-fast", "deepseek-v4.1-flash"),
            ("gemini-3.1-pro-preview", "gemini-3.1-pro"),
        ];
        for (model, known) in same {
            assert_eq!(signature(model), signature(known), "{model}");
            assert!(builtin_efforts(model).is_some(), "{model}");
        }
        assert_ne!(signature("gpt-5-4"), signature("gpt-4-5"));
        assert_ne!(signature("deepseek-v4-flash"), signature("deepseek-v4.1-flash"));
        assert_ne!(signature("gpt-5.4-mini"), signature("gpt-5.4"));
        assert_eq!(builtin_efforts("my-model"), None);
    }

    #[test]
    fn builtin_table_is_consistent() {
        let mut seen = std::collections::BTreeSet::new();
        for (levels, models) in BUILTIN {
            assert!(levels.iter().all(|level| REASONING_EFFORTS.iter().any(|(name, _)| name == level)));
            for model in models {
                assert!(seen.insert(signature(model)), "{model} 重复");
            }
        }
    }
}
