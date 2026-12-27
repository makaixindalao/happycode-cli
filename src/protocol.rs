//! 基础设施层：LLM 协议、响应模型与调用目标的纯数据结构（零外部 I/O、零 `unsafe`）。
//!
//! 供 `config`、`memory`、`session`、`skills`、`models`、`anthropic`、`llm` 及上层编排共用，
//! 彻底消除基础设施层反向依赖与能力层同层循环依赖。

use anyhow::{anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::path::{Path, PathBuf};

/// 上游 LLM 通信协议类型
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApiProtocol {
    #[default]
    OpenAi,
    Anthropic,
}

impl ApiProtocol {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
        }
    }

    /// 未显式配置协议时，按 `base_url` 自动识别（`*.anthropic.com` 或以 `/messages` 结尾视为 Anthropic）。
    /// 对 FQDN 末尾 `.` 做归一化，避免 `api.anthropic.com.` 绕过识别。
    pub fn infer_from_base_url(base_url: &str) -> Self {
        let trimmed = base_url.trim().trim_end_matches('/');
        if trimmed.ends_with("/messages") {
            return Self::Anthropic;
        }
        if let Ok(url) = reqwest::Url::parse(trimmed)
            && let Some(raw_host) = url.host_str()
        {
            let host = raw_host.trim_end_matches('.');
            if host
                .strip_suffix("anthropic.com")
                .is_some_and(|rest| rest.is_empty() || rest.ends_with('.'))
            {
                return Self::Anthropic;
            }
        }
        Self::OpenAi
    }
}

/// 一次模型请求的调用目标（纯数据，不含网络客户端依赖）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmTarget {
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    /// 思考等级；`None` 时请求中不携带该字段
    pub reasoning_effort: Option<String>,
    /// 上游通信协议（默认 `OpenAi`，支持原生 `Anthropic`）
    pub protocol: ApiProtocol,
    /// 可选：模型单次响应最大输出 token 上限（用于 Anthropic `max_tokens` 安全钳制）
    pub max_output: Option<u64>,
}

/// 模型的 token 容量
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelLimits {
    /// 上下文窗口总量（输入与输出共用）
    pub context_window: u64,
    /// 单次响应的最大输出；未知时为 `None`
    pub max_output: Option<u64>,
}

/// 单次 LLM 调用的 Token 用量统计
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    /// 命中 Prompt Cache 的输入 token 数（缓存读）
    #[serde(default)]
    pub cached_tokens: u64,
    /// 服务端显式上报的缓存写入 / 未命中输入 token 数
    #[serde(default)]
    pub cache_write_tokens: u64,
}

impl Usage {
    /// 本次请求未命中缓存的输入 token 数（缓存写 / 冷输入）：
    /// 优先采用服务端显式上报值，未上报时退回 `prompt_tokens - cached_tokens`
    pub fn effective_cache_write_tokens(&self) -> u64 {
        if self.cache_write_tokens > 0 {
            self.cache_write_tokens
        } else {
            self.prompt_tokens.saturating_sub(self.cached_tokens)
        }
    }
}

/// 会话级累计 Token 用量与 Prompt Cache 命中统计
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionUsageStats {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub cached_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
}

impl SessionUsageStats {
    pub fn record(&mut self, usage: &Usage) {
        self.requests = self.requests.saturating_add(1);
        self.prompt_tokens = self.prompt_tokens.saturating_add(usage.prompt_tokens);
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(usage.completion_tokens);
        self.total_tokens = self.total_tokens.saturating_add(usage.total_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(usage.cached_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(usage.effective_cache_write_tokens());
    }

    pub fn cache_hit_rate(&self) -> Option<f64> {
        if self.prompt_tokens == 0 {
            None
        } else {
            Some((self.cached_tokens as f64 / self.prompt_tokens as f64).clamp(0.0, 1.0))
        }
    }

    /// 累计缓存读/写比（`cached_tokens / cache_write_tokens`）；无写入量时返回 `None`
    pub fn cache_read_write_ratio(&self) -> Option<f64> {
        if self.cache_write_tokens == 0 {
            None
        } else {
            Some(self.cached_tokens as f64 / self.cache_write_tokens as f64)
        }
    }
}

/// 模型提前停下的原因
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cut {
    Length,
    Filtered,
}

impl fmt::Display for Cut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Length => "达到输出长度上限",
            Self::Filtered => "被接口的内容审查截断",
        })
    }
}

/// 模型的一次回复。没有收完或没有内容的回复不会走到这里，而是报错
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatOutcome {
    pub message: Message,
    pub usage: Option<Usage>,
    /// 模型没有把话说完的原因；`None` 表示完整
    pub cut: Option<Cut>,
}

/// 流式输出增量片段（区分推理过程与正文输出）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDelta<'a> {
    Reasoning(&'a str),
    Text(&'a str),
}

/// 上下文窗口超限哨兵错误，供上层编排触发自动压缩续跑
#[derive(Debug)]
pub struct ContextLengthExceeded(pub String);

impl fmt::Display for ContextLengthExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ContextLengthExceeded {}

/// 判断错误链中是否包含上下文超限哨兵
pub fn is_context_length_exceeded(err: &anyhow::Error) -> bool {
    err.downcast_ref::<ContextLengthExceeded>().is_some()
}

#[derive(Debug, Default)]
struct ErrorPayloadMeta {
    codes: Vec<String>,
    message: Option<String>,
}

fn extract_error_meta(body: &str) -> ErrorPayloadMeta {
    let Ok(val) = serde_json::from_str::<Value>(body) else {
        return ErrorPayloadMeta::default();
    };
    let mut codes = Vec::new();
    let mut push_field = |obj: &serde_json::Map<String, Value>, key: &str| {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                codes.push(trimmed.to_ascii_lowercase());
            }
        }
    };

    let message = if let Some(err_obj) = val.get("error").and_then(Value::as_object) {
        push_field(err_obj, "code");
        push_field(err_obj, "type");
        err_obj
            .get("message")
            .and_then(Value::as_str)
            .map(|s| s.to_ascii_lowercase())
    } else if let Some(err_str) = val.get("error").and_then(Value::as_str) {
        Some(err_str.to_ascii_lowercase())
    } else if let Some(root_obj) = val.as_object() {
        push_field(root_obj, "code");
        push_field(root_obj, "type");
        root_obj
            .get("message")
            .or_else(|| root_obj.get("detail"))
            .and_then(Value::as_str)
            .map(|s| s.to_ascii_lowercase())
    } else {
        None
    };

    ErrorPayloadMeta { codes, message }
}

fn is_rate_limit_text(lower: &str) -> bool {
    lower.contains("rate limit")
        || lower.contains("rate_limit")
        || lower.contains("tokens per min")
        || lower.contains("tokens per sec")
        || lower.contains("requests per min")
        || lower.contains("per minute")
        || lower.contains("per second")
        || lower.contains("too many requests")
}

/// 统一判断错误响应是否属于上下文超限：
/// 1. 优先判定明确的结构化错误码/类型（限流/鉴权等非上下文错误码先排除，明确超限错误码跨所有非 2xx 生效）；
/// 2. 排除鉴权/未找到状态码（401/403/404/407）与限流/TPM 文案；
/// 3. 对所有其余非 2xx 响应识别高置信度超限文案（含 Anthropic 的 `exceed context limit`）；
/// 4. 对模糊短语仅在常见上下文超限状态码（400/413/422）或无状态码的 SSE error 载荷下生效。
pub fn is_context_length_error(status: Option<u16>, body: &str) -> bool {
    let meta = extract_error_meta(body);

    const NON_CONTEXT_CODES: &[&str] = &[
        "rate_limit_exceeded",
        "rate_limit_error",
        "rate_limited",
        "too_many_requests",
        "quota_exceeded",
        "insufficient_quota",
        "authentication_error",
        "invalid_api_key",
        "overloaded_error",
    ];
    if meta
        .codes
        .iter()
        .any(|c| NON_CONTEXT_CODES.contains(&c.as_str()))
    {
        return false;
    }

    const CONTEXT_LENGTH_CODES: &[&str] = &[
        "context_length_exceeded",
        "context_window_exceeded",
        "model_context_window_exceeded",
        "prompt_too_long",
        "input_too_long",
        "context_too_long",
    ];
    if meta
        .codes
        .iter()
        .any(|c| CONTEXT_LENGTH_CODES.contains(&c.as_str()))
    {
        return true;
    }

    if let Some(code) = status
        && matches!(code, 401 | 403 | 404 | 407)
    {
        return false;
    }

    let lower_body;
    let text = match meta.message.as_deref() {
        Some(msg) => msg,
        None => {
            lower_body = body.to_ascii_lowercase();
            &lower_body
        }
    };

    if is_rate_limit_text(text) {
        return false;
    }

    const HIGH_CONFIDENCE_PATTERNS: &[&str] = &[
        "context_length_exceeded",
        "context_window_exceeded",
        "model_context_window_exceeded",
        "context length exceeded",
        "maximum context length",
        "max_context_length",
        "maximum prompt length",
        "prompt is too long",
        "prompt too long",
        "input is too long",
        "input too long",
        "exceeds the maximum number of tokens",
        "exceeds the context window",
        "exceeds model context window",
        "exceeds the context",
        "exceed context limit",
        "exceeds context limit",
        "context window exceeded",
        "reduce the length of the messages",
    ];
    if HIGH_CONFIDENCE_PATTERNS.iter().any(|p| text.contains(p)) {
        return true;
    }

    if let Some(code) = status
        && !matches!(code, 400 | 413 | 422)
    {
        return false;
    }

    const AMBIGUOUS_PATTERNS: &[&str] = &[
        "context window",
        "token limit exceeded",
        "too many tokens",
    ];
    AMBIGUOUS_PATTERNS.iter().any(|p| text.contains(p))
}

pub fn classify_error_payload(prefix: &str, payload: &str) -> anyhow::Error {
    let message = format!("{prefix}: {payload}");
    if is_context_length_error(None, payload) {
        ContextLengthExceeded(message).into()
    } else {
        anyhow!(message)
    }
}

pub fn error_from_stream_payload(payload: &str) -> anyhow::Error {
    classify_error_payload("LLM 流式接口返回错误", payload)
}

/// 判断收到的回复能否使用，OpenAI 与 Anthropic 响应解析共用
pub fn conclude(
    message: Message,
    usage: Option<Usage>,
    finish_reason: Option<&str>,
) -> anyhow::Result<ChatOutcome> {
    let cut = match finish_reason.map(str::trim) {
        Some("length" | "max_tokens") => Some(Cut::Length),
        Some("content_filter") => Some(Cut::Filtered),
        Some(reason @ ("error" | "insufficient_system_resource")) => {
            bail!("接口中途停止了回复（{reason}），请重试")
        }
        _ => None,
    };
    let has_text = message
        .content
        .as_deref()
        .is_some_and(|text| !text.trim().is_empty());
    if !has_text && message.tool_calls.is_none() {
        match cut {
            Some(cut) => bail!("模型还没有给出回答，就{cut}"),
            None => bail!("模型返回了空回复，请重试"),
        }
    }
    Ok(ChatOutcome {
        message,
        usage,
        cut,
    })
}

/// Anthropic 扩展思考块（含加密 `signature` 或 `redacted_thinking` 密文），
/// 用于多轮工具调用时原样回传给 Anthropic `/v1/messages`。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThinkingBlock {
    Thinking { thinking: String, signature: String },
    RedactedThinking { data: String },
}

/// 用户消息附带的本地图片（支持内联 base64 或外置归档路径 `stored_path`，
/// 兼容 OpenAI `image_url` 与 Anthropic `image` 块）
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageAttachment {
    pub media_type: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub data_base64: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    /// 外置归档路径（落盘至 `<session_id>_images/` 后 `.jsonl` 仅存路径，避免数 MB base64 膨胀）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stored_path: Option<PathBuf>,
}

/// 单张本地图片附件的体积上限（5 MiB，匹配主流多模态接口安全限制）
pub const MAX_IMAGE_ATTACHMENT_BYTES: usize = 5 * 1024 * 1024;
/// 单轮用户消息最多自动附带的本地图片张数
pub const MAX_IMAGES_PER_MESSAGE: usize = 4;

/// 判断文件扩展名是否属于支持的常见图片格式
pub fn is_supported_image_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .is_some_and(|ext| matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "gif" | "webp"))
}

/// 根据 MIME 类型返回标准扩展名（供图片外置归档命名使用）
pub fn extension_for_media_type(media_type: &str) -> &'static str {
    match media_type {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => "bin",
    }
}

/// 结合魔数校验真实图片 MIME 类型，防止把伪装后缀的文本/二进制文件当图片发送
pub fn detect_image_media_type(path: &Path, bytes: &[u8]) -> Option<&'static str> {
    if !is_supported_image_extension(path) {
        return None;
    }
    if bytes.len() >= 8 && bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if bytes.len() >= 3 && bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.len() >= 6 && (bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// 零外部依赖的标准 RFC 4648 Base64 编码器
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// 零外部依赖的标准 Base64 解码器（供外置归档或离线核验使用）
pub fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if !clean.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return None;
        }
    }
    Some(out)
}

/// 从用户输入中提取形如 `@path/to/shot.png` 或 `@"path with space.webp"` 的本地图片引用路径
pub fn extract_image_at_refs(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            let preceded_by_ident = i > 0
                && (bytes[i - 1].is_ascii_alphanumeric()
                    || matches!(bytes[i - 1], b'_' | b'.' | b'-'));
            if !preceded_by_ident {
                let start = i + 1;
                if start < bytes.len() && bytes[start] == b'"' {
                    if let Some(end_rel) = input[start + 1..].find('"') {
                        let candidate = input[start + 1..start + 1 + end_rel].trim();
                        if is_supported_image_extension(Path::new(candidate))
                            && !out.iter().any(|p| p == candidate)
                        {
                            out.push(candidate.to_string());
                        }
                        i = start + 1 + end_rel + 1;
                        continue;
                    }
                } else {
                    let rest = &input[start..];
                    let raw_len = rest
                        .find(|c: char| {
                            c.is_whitespace()
                                || matches!(
                                    c,
                                    ',' | ';'
                                        | ')'
                                        | ']'
                                        | '}'
                                        | '>'
                                        | '`'
                                        | '\''
                                        | '"'
                                        | '，'
                                        | '。'
                                        | '；'
                                        | '？'
                                        | '！'
                                        | '、'
                                        | '：'
                                        | '「'
                                        | '」'
                                        | '『'
                                        | '』'
                                        | '（'
                                        | '）'
                                        | '【'
                                        | '】'
                                        | '”'
                                        | '’'
                                )
                        })
                        .unwrap_or(rest.len());
                    let candidate = rest[..raw_len].trim_end_matches(['.', ':', '?', '!']);
                    if !candidate.is_empty()
                        && is_supported_image_extension(Path::new(candidate))
                        && !out.iter().any(|p| p == candidate)
                    {
                        out.push(candidate.to_string());
                    }
                    i = start + raw_len;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

/// 对话消息（统一数据模型，兼容 OpenAI Chat Completions 与 Anthropic Messages 协议）
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// 兼容 DeepSeek / Anthropic 思考模型在多轮调用中的推理内容
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Anthropic 扩展思考块（含加密 `signature` 或 `redacted_thinking`），多轮工具调用时原样回传
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub thinking_blocks: Vec<ThinkingBlock>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// 可选本地图片附件（向后兼容旧 `.jsonl` 会话文件）
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageAttachment>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            thinking_blocks: Vec::new(),
            tool_calls: None,
            tool_call_id: None,
            images: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::user_with_images(content, Vec::new())
    }

    pub fn user_with_images(content: impl Into<String>, images: Vec<ImageAttachment>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            thinking_blocks: Vec::new(),
            tool_calls: None,
            tool_call_id: None,
            images,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            thinking_blocks: Vec::new(),
            tool_calls: None,
            tool_call_id: None,
            images: Vec::new(),
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            thinking_blocks: Vec::new(),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            images: Vec::new(),
        }
    }
}

/// 模型发起的一次工具调用请求
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FunctionCall {
    pub name: String,
    /// OpenAI 协议规定：工具参数以 JSON 字符串形式返回
    pub arguments: String,
}

/// 发送给模型的工具清单描述（Function Calling Schema）
#[derive(Debug, Clone, Serialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, Serialize)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl ToolDefinition {
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
    ) -> Self {
        Self {
            kind: "function".to_string(),
            function: FunctionDefinition {
                name: name.into(),
                description: description.into(),
                parameters,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::Path;

    /// 静态守卫：确保全部源码模块严格遵守：
    /// 1. 四层单向依赖（L1 交互 → L2 编排 → L3 能力 → L4 基础设施），零跨层反向依赖；
    /// 2. 词法剥离注释与字符串并解析 `use crate::{...}` 分组导入，杜绝绕过；
    /// 3. 全模块依赖图（含同层依赖）通过 Tarjan SCC 校验完全无环（0 循环依赖）。
    #[test]
    fn enforces_four_layer_unidirectional_dependencies_and_acyclic_graph() {
        let layers: BTreeMap<&str, u8> = BTreeMap::from([
            // L1 交互层
            ("main", 1),
            ("repl", 1),
            ("headless", 1),
            ("input", 1),
            ("screen", 1),
            ("menu", 1),
            ("composer", 1),
            ("status", 1),
            ("style", 1),
            ("ui", 1),
            // L2 编排层
            ("agent", 2),
            ("history", 2),
            ("compact", 2),
            ("switcher", 2),
            ("subagent", 2),
            ("orchestrator", 2),
            // L3 能力层
            ("anthropic", 3),
            ("models", 3),
            ("llm", 3),
            ("tools", 3),
            ("mcp", 3),
            // L4 基础设施层
            ("agents", 4),
            ("atomic_file", 4),
            ("checkpoint", 4),
            ("commands", 4),
            ("config", 4),
            ("config_file", 4),
            ("hooks", 4),
            ("inbox", 4),
            ("logging", 4),
            ("memory", 4),
            ("permission", 4),
            ("project", 4),
            ("protocol", 4),
            ("sandbox", 4),
            ("session", 4),
            ("shell", 4),
            ("skills", 4),
            ("workflow", 4),
            ("worktree", 4),
        ]);

        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        collect_rs_files(&src_dir, &mut files);

        let mut violations = Vec::new();
        let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        for file in files {
            let rel = file.strip_prefix(&src_dir).unwrap();
            let top_mod = rel
                .components()
                .next()
                .and_then(|c| c.as_os_str().to_str())
                .unwrap()
                .trim_end_matches(".rs");
            let Some(&my_layer) = layers.get(top_mod) else {
                violations.push(format!("未登记分层的模块: {}", rel.display()));
                continue;
            };

            let raw = fs::read_to_string(&file).unwrap();
            let prod_code = strip_cfg_test_blocks(&raw);
            let clean = strip_comments_and_strings(&prod_code);
            let deps = extract_crate_deps(&clean);

            for dep in deps {
                if dep == top_mod {
                    continue;
                }
                let Some(&dep_layer) = layers.get(dep.as_str()) else {
                    // 非已登记顶层模块名（例如子模块经 `crate::fn_name` 反向依赖根模块 `main`）
                    if top_mod != "main" {
                        graph
                            .entry(top_mod.to_string())
                            .or_default()
                            .insert("main".to_string());
                        if my_layer > 1 {
                            violations.push(format!(
                                "{} (L{my_layer}) 引用未知顶层符号 crate::{dep}",
                                rel.display()
                            ));
                        }
                    }
                    continue;
                };
                graph
                    .entry(top_mod.to_string())
                    .or_default()
                    .insert(dep.clone());
                if dep_layer < my_layer {
                    violations.push(format!(
                        "{} (L{my_layer}) 反向依赖上层模块 crate::{dep} (L{dep_layer})",
                        rel.display()
                    ));
                }
            }
        }

        // Tarjan SCC 检测任意同层或跨层循环依赖
        for scc in find_cycles(&graph) {
            violations.push(format!("发现模块循环依赖环: {}", scc.join(" -> ")));
        }

        assert!(
            violations.is_empty(),
            "发现架构分层或循环依赖违规：\n{}",
            violations.join("\n")
        );
    }

    #[test]
    fn encodes_decodes_base64_extracts_image_refs_and_infers_protocol() {
        for sample in [b"".as_slice(), b"f", b"fo", b"foo", b"foobar", &[0, 255, 128, 1]] {
            let encoded = super::encode_base64(sample);
            assert_eq!(super::decode_base64(&encoded).as_deref(), Some(sample));
        }

        assert_eq!(
            super::ApiProtocol::infer_from_base_url("https://api.anthropic.com/v1"),
            super::ApiProtocol::Anthropic
        );
        assert_eq!(
            super::ApiProtocol::infer_from_base_url("https://api.anthropic.com./v1"),
            super::ApiProtocol::Anthropic
        );
        assert_eq!(
            super::ApiProtocol::infer_from_base_url("https://proxy.local/anthropic/v1/messages"),
            super::ApiProtocol::Anthropic
        );
        assert_eq!(
            super::ApiProtocol::infer_from_base_url("https://api.deepseek.com/v1"),
            super::ApiProtocol::OpenAi
        );

        let refs = super::extract_image_at_refs(
            "看看 `@docs/ui.png`、@\"assets/my shot.webp\" 和「@pic.jpg」？别管 user@example.png 与 @src/main.rs",
        );
        assert_eq!(refs, vec!["docs/ui.png", "assets/my shot.webp", "pic.jpg"]);
    }

    fn collect_rs_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    /// 剥离底部 `mod tests { ... }` 以及带 `#[cfg(test)]` 标注的测试专用项
    fn strip_cfg_test_blocks(src: &str) -> String {
        let lines: Vec<&str> = src.lines().collect();
        let mut out = Vec::with_capacity(lines.len());
        let mut i = 0;
        while i < lines.len() {
            let trimmed = lines[i].trim();
            if trimmed.starts_with("#[cfg(")
                && trimmed.contains("test")
                && !trimmed.contains("not(test)")
            {
                i += 1;
                while i < lines.len()
                    && (lines[i].trim().starts_with('#')
                        || lines[i].trim().is_empty()
                        || lines[i].trim().starts_with("//"))
                {
                    i += 1;
                }
                let mut depth = 0i32;
                let mut opened = false;
                while i < lines.len() {
                    let clean_line = strip_comments_and_strings(lines[i]);
                    for ch in clean_line.chars() {
                        match ch {
                            '{' => {
                                opened = true;
                                depth += 1;
                            }
                            '}' => depth -= 1,
                            ';' if !opened => {
                                depth = -999;
                                break;
                            }
                            _ => {}
                        }
                    }
                    i += 1;
                    if depth == -999 || (opened && depth <= 0) {
                        break;
                    }
                }
                continue;
            }
            out.push(lines[i]);
            i += 1;
        }
        out.join("\n")
    }

    /// 词法剥离行注释、块注释与字符串/原始字符串/字符字面量，保留空格避免词元粘连
    fn strip_comments_and_strings(text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                let mut depth = 1usize;
                i += 2;
                out.push(' ');
                while i < bytes.len() && depth > 0 {
                    if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                    } else {
                        if bytes[i] == b'\n' {
                            out.push('\n');
                        }
                        i += 1;
                    }
                }
                continue;
            }
            if (b == b'r' || (b == b'b' && i + 1 < bytes.len() && bytes[i + 1] == b'r'))
                && i + 1 < bytes.len()
            {
                let mut j = i + if b == b'b' { 2 } else { 1 };
                let mut hashes = 0usize;
                while j < bytes.len() && bytes[j] == b'#' {
                    hashes += 1;
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    i = j + 1;
                    out.push(' ');
                    while i < bytes.len() {
                        if bytes[i] == b'"'
                            && i + 1 + hashes <= bytes.len()
                            && bytes[i + 1..i + 1 + hashes].iter().all(|&h| h == b'#')
                        {
                            i += 1 + hashes;
                            break;
                        }
                        if bytes[i] == b'\n' {
                            out.push('\n');
                        }
                        i += 1;
                    }
                    continue;
                }
            }
            if b == b'"' {
                i += 1;
                out.push(' ');
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        if bytes[i] == b'\n' {
                            out.push('\n');
                        }
                        i += 1;
                    }
                }
                continue;
            }
            if b == b'\'' {
                if i + 2 < bytes.len() && bytes[i + 1] == b'\\' {
                    let mut k = i + 2;
                    while k < bytes.len() && k < i + 12 && bytes[k] != b'\'' {
                        k += 1;
                    }
                    if k < bytes.len() && bytes[k] == b'\'' {
                        out.push(' ');
                        i = k + 1;
                        continue;
                    }
                } else if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                    out.push(' ');
                    i += 3;
                    continue;
                }
            }
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }

    /// 提取全部 `crate::foo` 与分组 `crate::{foo::..., bar}` 的顶层标识符
    fn extract_crate_deps(clean_src: &str) -> Vec<String> {
        let mut deps = Vec::new();
        let mut rest = clean_src;
        while let Some(idx) = rest.find("crate::") {
            let after = rest[idx + "crate::".len()..].trim_start();
            if let Some(group_start) = after.strip_prefix('{') {
                if let Some(end) = find_matching_brace(group_start) {
                    let inside = &group_start[..end];
                    for part in split_top_level_commas(inside) {
                        let ident: String = part
                            .trim()
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        if !ident.is_empty() && ident != "self" && !deps.contains(&ident) {
                            deps.push(ident);
                        }
                    }
                    rest = &group_start[end..];
                    continue;
                }
            } else {
                let ident: String = after
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !ident.is_empty() && !deps.contains(&ident) {
                    deps.push(ident);
                }
            }
            rest = after;
        }
        deps
    }

    fn find_matching_brace(s: &str) -> Option<usize> {
        let mut depth = 1usize;
        for (i, ch) in s.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn split_top_level_commas(s: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut depth = 0usize;
        let mut start = 0usize;
        for (i, ch) in s.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    out.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        if start < s.len() {
            out.push(&s[start..]);
        }
        out
    }

    /// Tarjan 强连通分量算法，返回全部节点数 > 1 的依赖环
    fn find_cycles(graph: &BTreeMap<String, BTreeSet<String>>) -> Vec<Vec<String>> {
        struct State<'a> {
            graph: &'a BTreeMap<String, BTreeSet<String>>,
            index: usize,
            indices: BTreeMap<String, usize>,
            lowlink: BTreeMap<String, usize>,
            stack: Vec<String>,
            on_stack: BTreeSet<String>,
            cycles: Vec<Vec<String>>,
        }
        fn strongconnect(v: &str, st: &mut State<'_>) {
            let idx = st.index;
            st.index += 1;
            st.indices.insert(v.to_string(), idx);
            st.lowlink.insert(v.to_string(), idx);
            st.stack.push(v.to_string());
            st.on_stack.insert(v.to_string());

            if let Some(neighbors) = st.graph.get(v) {
                for w in neighbors {
                    if !st.indices.contains_key(w) {
                        strongconnect(w, st);
                        let lw = st.lowlink[w];
                        let lv = st.lowlink.get_mut(v).unwrap();
                        if lw < *lv {
                            *lv = lw;
                        }
                    } else if st.on_stack.contains(w) {
                        let iw = st.indices[w];
                        let lv = st.lowlink.get_mut(v).unwrap();
                        if iw < *lv {
                            *lv = iw;
                        }
                    }
                }
            }

            if st.lowlink[v] == st.indices[v] {
                let mut scc = Vec::new();
                while let Some(w) = st.stack.pop() {
                    st.on_stack.remove(&w);
                    let done = w == v;
                    scc.push(w);
                    if done {
                        break;
                    }
                }
                if scc.len() > 1 {
                    scc.sort();
                    st.cycles.push(scc);
                }
            }
        }

        let mut st = State {
            graph,
            index: 0,
            indices: BTreeMap::new(),
            lowlink: BTreeMap::new(),
            stack: Vec::new(),
            on_stack: BTreeSet::new(),
            cycles: Vec::new(),
        };
        let mut nodes: BTreeSet<String> = graph.keys().cloned().collect();
        for targets in graph.values() {
            nodes.extend(targets.iter().cloned());
        }
        for node in nodes {
            if !st.indices.contains_key(&node) {
                strongconnect(&node, &mut st);
            }
        }
        st.cycles
    }
}
