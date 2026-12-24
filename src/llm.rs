use anyhow::{Context, Result, anyhow, bail};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::pin::pin;
use std::sync::{PoisonError, RwLock};
use std::time::{Duration, Instant, SystemTime};
use tokio_util::sync::CancellationToken;

use crate::config::Config;
pub use crate::config::LlmTarget;
use crate::models::ModelCatalog;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// 启动时查询模型列表的总超时；失败会回退默认窗口，因此宁短勿长
const MODELS_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_MAX_RETRIES: u32 = 4;
const DEFAULT_BASE_RETRY_DELAY: Duration = Duration::from_secs(1);
const DEFAULT_MAX_RETRY_DELAY: Duration = Duration::from_secs(30);
/// `Retry-After` 头允许等待的安全上限，防止服务端异常头值拖死请求
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

/// 用户主动中断当前 LLM 请求或流式输出时的取消哨兵错误
#[derive(Debug)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("已取消")
    }
}

impl std::error::Error for Cancelled {}

/// 判断错误链中是否包含取消哨兵
pub fn is_cancelled_error(err: &anyhow::Error) -> bool {
    err.downcast_ref::<Cancelled>().is_some()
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
#[allow(dead_code)] // 由后续编排层单元接入自动压缩续跑
pub fn is_context_length_exceeded(err: &anyhow::Error) -> bool {
    err.downcast_ref::<ContextLengthExceeded>().is_some()
}

/// LLM 请求重试前向调用方发出的状态通知
#[allow(dead_code)] // 由后续编排层/交互层单元读取展示
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryNotice<'a> {
    pub attempt: u32,
    pub max_attempts: u32,
    pub delay_ms: u64,
    pub reason: &'a str,
}

/// 指数退避重试策略（支持确定性轻量抖动与 `Retry-After` 上限钳制）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    pub max_retries: u32,
    pub base_delay: Duration,
    pub max_delay: Duration,
    pub max_retry_after: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            base_delay: DEFAULT_BASE_RETRY_DELAY,
            max_delay: DEFAULT_MAX_RETRY_DELAY,
            max_retry_after: MAX_RETRY_AFTER,
        }
    }
}

impl RetryPolicy {
    /// 计算第 `attempt` 次重试（从 1 开始）前需等待的时长。
    /// 若服务端返回 `Retry-After`，优先遵循并钳制到 `max_retry_after`；
    /// 否则使用 `base_delay * 2^(attempt - 1)` 叠加 ±15% 确定性抖动并钳制到 `max_delay`。
    pub fn delay_for_attempt(
        &self,
        attempt: u32,
        retry_after: Option<Duration>,
        jitter_seed: u64,
    ) -> Duration {
        if let Some(after) = retry_after {
            return after.min(self.max_retry_after);
        }

        let base_ms = self.base_delay.as_millis();
        let max_ms = self.max_delay.as_millis();
        if base_ms == 0 || max_ms == 0 {
            return Duration::ZERO;
        }

        let shift = attempt.saturating_sub(1).min(63);
        let exp_ms = base_ms.saturating_mul(1u128 << shift).min(max_ms);
        let mixed = splitmix64(jitter_seed ^ u64::from(attempt).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        // 850..=1150‰（±15%），既分散并发重试，又保证相邻退避档位严格单调递增
        let factor_permille = 850 + (mixed % 301);
        let jittered_ms = exp_ms
            .saturating_mul(u128::from(factor_permille))
            .checked_div(1000)
            .unwrap_or(0)
            .min(max_ms);
        Duration::from_millis(u64::try_from(jittered_ms).unwrap_or(u64::MAX))
    }
}

/// 解析 HTTP `Retry-After` 头（支持非负整数秒与标准 HTTP-date），钳制到 60s 安全上限
#[allow(dead_code)]
pub fn parse_retry_after(value: &str) -> Option<Duration> {
    parse_retry_after_at(value, SystemTime::now(), MAX_RETRY_AFTER)
}

fn extract_retry_after(headers: &HeaderMap, max_delay: Duration) -> Option<Duration> {
    let raw = headers.get(RETRY_AFTER)?.to_str().ok()?;
    parse_retry_after_at(raw, SystemTime::now(), max_delay)
}

fn parse_retry_after_at(value: &str, now: SystemTime, max_delay: Duration) -> Option<Duration> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }

    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let secs = trimmed.parse::<u64>().unwrap_or(u64::MAX);
        return Some(Duration::from_secs(secs).min(max_delay));
    }

    let unix_secs = parse_http_date(trimmed, now)?;
    let wait = if unix_secs <= 0 {
        Duration::ZERO
    } else {
        match SystemTime::UNIX_EPOCH.checked_add(Duration::from_secs(unix_secs as u64)) {
            Some(target) => target.duration_since(now).unwrap_or(Duration::ZERO),
            None => max_delay,
        }
    };
    Some(wait.min(max_delay))
}

/// 解析 RFC 9110 允许的三种 HTTP-date 格式，返回 UTC Unix 秒时间戳
fn parse_http_date(input: &str, now: SystemTime) -> Option<i64> {
    let parts: Vec<&str> = input.split_whitespace().collect();
    let (day, month, year, hms) = match parts.as_slice() {
        // IMF-fixdate: Sun, 06 Nov 1994 08:49:37 GMT
        [dow, day_s, mon_s, year_s, hms, tz]
            if dow.ends_with(',') && tz.eq_ignore_ascii_case("GMT") =>
        {
            if day_s.len() > 2 || year_s.len() != 4 {
                return None;
            }
            (
                parse_ascii_u32(day_s)?,
                parse_http_month(mon_s)?,
                i64::from(parse_ascii_u32(year_s)?),
                *hms,
            )
        }
        // RFC 850: Sunday, 06-Nov-94 08:49:37 GMT
        [dow, dmy, hms, tz] if dow.ends_with(',') && tz.eq_ignore_ascii_case("GMT") => {
            let mut segs = dmy.split('-');
            let day_s = segs.next()?;
            let mon_s = segs.next()?;
            let year_s = segs.next()?;
            if segs.next().is_some() || day_s.len() > 2 || year_s.len() != 2 {
                return None;
            }
            let two_digit = i64::from(parse_ascii_u32(year_s)?);
            let current_year = now
                .duration_since(SystemTime::UNIX_EPOCH)
                .ok()
                .map_or(1970, |d| {
                    year_from_unix_days(i64::try_from(d.as_secs() / 86_400).unwrap_or(0))
                });
            let year = resolve_two_digit_year(two_digit, current_year);
            (parse_ascii_u32(day_s)?, parse_http_month(mon_s)?, year, *hms)
        }
        // ANSI C asctime(): Sun Nov  6 08:49:37 1994
        [_dow, mon_s, day_s, hms, year_s] if day_s.len() <= 2 && year_s.len() == 4 => (
            parse_ascii_u32(day_s)?,
            parse_http_month(mon_s)?,
            i64::from(parse_ascii_u32(year_s)?),
            *hms,
        ),
        _ => return None,
    };

    let (hour, minute, second) = parse_hms(hms)?;
    let days = days_from_civil(year, month, day)?;
    let secs_of_day = i64::from(hour) * 3_600 + i64::from(minute) * 60 + i64::from(second);
    days.checked_mul(86_400)?.checked_add(secs_of_day)
}

fn parse_ascii_u32(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u32>().ok()
}

fn parse_hms(s: &str) -> Option<(u32, u32, u32)> {
    let mut segs = s.split(':');
    let h_s = segs.next()?;
    let m_s = segs.next()?;
    let s_s = segs.next()?;
    if segs.next().is_some() || h_s.len() != 2 || m_s.len() != 2 || s_s.len() != 2 {
        return None;
    }
    let h = parse_ascii_u32(h_s)?;
    let m = parse_ascii_u32(m_s)?;
    let sec = parse_ascii_u32(s_s)?;
    if h >= 24 || m >= 60 || sec >= 60 {
        return None;
    }
    Some((h, m, sec))
}

fn parse_http_month(mon: &str) -> Option<u32> {
    if mon.eq_ignore_ascii_case("jan") {
        Some(1)
    } else if mon.eq_ignore_ascii_case("feb") {
        Some(2)
    } else if mon.eq_ignore_ascii_case("mar") {
        Some(3)
    } else if mon.eq_ignore_ascii_case("apr") {
        Some(4)
    } else if mon.eq_ignore_ascii_case("may") {
        Some(5)
    } else if mon.eq_ignore_ascii_case("jun") {
        Some(6)
    } else if mon.eq_ignore_ascii_case("jul") {
        Some(7)
    } else if mon.eq_ignore_ascii_case("aug") {
        Some(8)
    } else if mon.eq_ignore_ascii_case("sep") {
        Some(9)
    } else if mon.eq_ignore_ascii_case("oct") {
        Some(10)
    } else if mon.eq_ignore_ascii_case("nov") {
        Some(11)
    } else if mon.eq_ignore_ascii_case("dec") {
        Some(12)
    } else {
        None
    }
}

fn resolve_two_digit_year(two_digit: i64, current_year: i64) -> i64 {
    let century = current_year.div_euclid(100) * 100;
    let mut candidate = century + two_digit;
    if candidate > current_year + 50 {
        candidate -= 100;
    } else if candidate + 50 < current_year {
        candidate += 100;
    }
    candidate
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant 公历日期转 Unix 天数算法（1970-01-01 为 0）
fn days_from_civil(year: i64, month: u32, day: u32) -> Option<i64> {
    if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return None;
    }
    let m = i64::from(month);
    let d = i64::from(day);
    let y = year - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

fn year_from_unix_days(days: i64) -> i64 {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    y + i64::from(m <= 2)
}

fn fnv1a_seed(session_id: &str, model: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in session_id
        .bytes()
        .chain(std::iter::once(0xff))
        .chain(model.bytes())
    {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 429 | 500 | 502 | 503 | 529)
}

fn retry_reason_for_status(status: reqwest::StatusCode) -> String {
    match status.as_u16() {
        429 => "HTTP 429 限流".to_string(),
        500 => "HTTP 500 服务端错误".to_string(),
        502 => "HTTP 502 网关错误".to_string(),
        503 => "HTTP 503 服务暂不可用".to_string(),
        529 => "HTTP 529 服务过载".to_string(),
        code => format!("HTTP {code}"),
    }
}

fn is_retryable_reqwest_error(err: &reqwest::Error) -> bool {
    if err.is_builder() || err.is_redirect() {
        return false;
    }
    err.is_connect() || err.is_timeout() || err.is_body() || err.is_request()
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
/// 3. 对所有其余非 2xx 响应识别高置信度超限文案；
/// 4. 对模糊短语仅在常见上下文超限状态码（400/413/422）或无状态码的 SSE error 载荷下生效。
fn is_context_length_error(status: Option<reqwest::StatusCode>, body: &str) -> bool {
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

    if let Some(status) = status
        && matches!(status.as_u16(), 401 | 403 | 404 | 407)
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
        "maximum prompt length",
        "prompt is too long",
        "prompt too long",
        "input is too long",
        "input too long",
        "exceeds the maximum number of tokens",
        "exceeds the context window",
        "exceeds model context window",
        "exceeds the context",
        "reduce the length of the messages",
    ];
    if HIGH_CONFIDENCE_PATTERNS.iter().any(|p| text.contains(p)) {
        return true;
    }

    if let Some(status) = status
        && !matches!(status.as_u16(), 400 | 413 | 422)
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

fn classify_http_error(status: reqwest::StatusCode, body: &str) -> anyhow::Error {
    let message = format!("LLM 接口返回错误 ({status}): {body}");
    if is_context_length_error(Some(status), body) {
        ContextLengthExceeded(message).into()
    } else {
        anyhow!(message)
    }
}

fn classify_error_payload(prefix: &str, payload: &str) -> anyhow::Error {
    let message = format!("{prefix}: {payload}");
    if is_context_length_error(None, payload) {
        ContextLengthExceeded(message).into()
    } else {
        anyhow!(message)
    }
}

fn error_from_stream_payload(payload: &str) -> anyhow::Error {
    classify_error_payload("LLM 流式接口返回错误", payload)
}

/// 对话消息（OpenAI Chat Completions 兼容协议，适用于 DeepSeek / OpenCode Go 等主流接口）
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// 兼容 DeepSeek 思考模型（deepseek-reasoner）在多轮工具调用中需回传的推理字段
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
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

/// 单次 LLM 调用的 Token 用量统计
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
}

/// 会话级累计 Token 用量与 Prompt Cache 命中统计
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionUsageStats {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub cached_tokens: u64,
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
    }

    pub fn cache_hit_rate(&self) -> Option<f64> {
        if self.prompt_tokens == 0 {
            None
        } else {
            Some((self.cached_tokens as f64 / self.prompt_tokens as f64).clamp(0.0, 1.0))
        }
    }
}

/// 单次 LLM 调用返回结果（消息体 + 可选 Token 用量）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatOutcome {
    pub message: Message,
    pub usage: Option<Usage>,
}

/// 模型的 token 容量
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelLimits {
    /// 上下文窗口总量（输入与输出共用）
    pub context_window: u64,
    /// 单次响应的最大输出；未知时为 `None`
    pub max_output: Option<u64>,
}

/// 流式输出增量片段（区分推理过程与正文输出）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDelta<'a> {
    Reasoning(&'a str),
    Text(&'a str),
}

/// 【能力层抽象】将模型调用抽成 trait，便于后续替换模型或做离线单元测试
#[allow(async_fn_in_trait)]
pub trait LlmClient {
    async fn chat_stream(
        &self,
        session_id: &str,
        messages: &[Message],
        tools: &[ToolDefinition],
        cancel: &CancellationToken,
        on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
    ) -> Result<ChatOutcome>;

    /// 面向指定调用目标与重试通知回调的流式调用；默认转发至 `chat_stream`，保持旧测试桩零破坏
    #[allow(clippy::too_many_arguments)]
    async fn chat_stream_for(
        &self,
        session_id: &str,
        target: Option<&LlmTarget>,
        messages: &[Message],
        tools: &[ToolDefinition],
        cancel: &CancellationToken,
        on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
        on_retry: &mut (impl FnMut(RetryNotice<'_>) + Send),
    ) -> Result<ChatOutcome> {
        let _ = (target, on_retry);
        self.chat_stream(session_id, messages, tools, cancel, on_delta)
            .await
    }

    async fn chat_once(
        &self,
        session_id: &str,
        messages: &[Message],
        cancel: &CancellationToken,
    ) -> Result<ChatOutcome>;

    /// 运行时热切换底层模型、接口地址或 API Key（默认空实现，便于测试桩忽略）
    fn switch_target(&self, _target: LlmTarget) {}

    /// 仅调整当前目标的思考等级；`None` 表示恢复接口默认值
    fn set_reasoning_effort(&self, _effort: Option<String>) {}
}

/// OpenAI 兼容协议的极薄 HTTP / SSE 客户端
pub struct OpenAiClient {
    http: reqwest::Client,
    target: RwLock<LlmTarget>,
    retry_policy: RetryPolicy,
}

impl OpenAiClient {
    pub fn new(config: &Config) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("happycode/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(CONNECT_TIMEOUT)
            .build()
            .context("初始化 HTTP 客户端失败")?;

        let target = LlmTarget {
            endpoint: config.chat_completions_url(),
            api_key: config.api_key.clone(),
            model: config.model.clone(),
            reasoning_effort: config.reasoning_effort.clone(),
        };

        Ok(Self {
            http,
            target: RwLock::new(target),
            retry_policy: RetryPolicy::default(),
        })
    }

    /// 覆盖默认指数退避重试策略（测试中用于缩短退避耗时）
    #[cfg(test)]
    pub fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// 读取当前生效的 LLM 目标快照（锁中毒时安全恢复）
    pub fn active_target(&self) -> LlmTarget {
        self.target
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// 从 `GET {base_url}/models` 查询 `target` 所在接口的模型目录
    pub async fn fetch_models(&self, target: &LlmTarget) -> Result<ModelCatalog> {
        let models_url = derive_models_url(&target.endpoint);

        let response = self
            .http
            .get(&models_url)
            .bearer_auth(&target.api_key)
            .timeout(MODELS_TIMEOUT)
            .send()
            .await
            .context("请求 /models 失败或超时")?;

        let status = response.status();
        if !status.is_success() {
            tracing::debug!(
                model = %target.model,
                models_url = %models_url,
                status = status.as_u16(),
                "查询 /models 返回非成功状态"
            );
            bail!("/models 返回 {status}");
        }

        let body = response
            .text()
            .await
            .context("读取 /models 响应失败或超时")?;
        let catalog = ModelCatalog::parse(&body)?;
        tracing::debug!(
            model = %target.model,
            models_url = %models_url,
            limits = ?catalog.limits(&target.model),
            "获取模型目录成功"
        );
        Ok(catalog)
    }

    fn build_request(
        &self,
        target: &LlmTarget,
        session_id: &str,
        payload: &ChatRequest<'_>,
    ) -> reqwest::RequestBuilder {
        let mut request = self
            .http
            .post(&target.endpoint)
            .bearer_auth(&target.api_key)
            .json(payload);

        // OpenCode Go 规范要求：每个会话携带稳定的 x-opencode-session 以便路由与缓存
        if target.endpoint.contains("opencode.ai") {
            request = request.header("x-opencode-session", session_id);
        }

        request
    }
}

/// 根据 Chat Completions 地址推导对应的 `/models` 接口地址
fn derive_models_url(endpoint: &str) -> String {
    let trimmed = endpoint.trim_end_matches('/');
    if let Some(base) = trimmed.strip_suffix("/chat/completions") {
        format!("{base}/models")
    } else {
        format!("{trimmed}/models")
    }
}

fn slice_is_empty<T>(slice: &[T]) -> bool {
    slice.is_empty()
}

fn non_empty_string(s: String) -> Option<String> {
    if s.is_empty() { None } else { Some(s) }
}

#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    #[serde(skip_serializing_if = "slice_is_empty")]
    tools: &'a [ToolDefinition],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
}

/// 兼容 OpenAI / OpenCode Go (`prompt_tokens_details.cached_tokens`) 与 DeepSeek (`prompt_cache_hit_tokens`)
#[derive(Debug, Deserialize)]
struct RawUsage {
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    completion_tokens: Option<u64>,
    #[serde(default)]
    total_tokens: Option<u64>,
    #[serde(default)]
    prompt_tokens_details: Option<RawPromptTokensDetails>,
    #[serde(default)]
    prompt_cache_hit_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct RawPromptTokensDetails {
    #[serde(default)]
    cached_tokens: Option<u64>,
}

impl RawUsage {
    fn has_any_field(&self) -> bool {
        self.prompt_tokens.is_some()
            || self.completion_tokens.is_some()
            || self.total_tokens.is_some()
            || self.prompt_tokens_details.is_some()
            || self.prompt_cache_hit_tokens.is_some()
    }
}

impl From<RawUsage> for Usage {
    fn from(raw: RawUsage) -> Self {
        let prompt_tokens = raw.prompt_tokens.unwrap_or(0);
        let completion_tokens = raw.completion_tokens.unwrap_or(0);
        let total_tokens = raw
            .total_tokens
            .unwrap_or_else(|| prompt_tokens.saturating_add(completion_tokens));
        let detail_cached = raw.prompt_tokens_details.and_then(|d| d.cached_tokens);
        let cached_tokens = detail_cached
            .unwrap_or(0)
            .max(raw.prompt_cache_hit_tokens.unwrap_or(0));
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cached_tokens,
        }
    }
}

#[derive(Deserialize)]
struct ChatResponse {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<RawUsage>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    usage: Option<RawUsage>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: Option<StreamDeltaPayload>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct StreamDeltaPayload {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<StreamToolCallDelta>>,
}

#[derive(Deserialize)]
struct StreamToolCallDelta {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    function: Option<StreamFunctionDelta>,
}

#[derive(Deserialize)]
struct StreamFunctionDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Default)]
struct PartialToolCall {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

/// 负责拼接 OpenAI 兼容 SSE 流式分片（思考过程、正文、拆分的 tool_calls 与 usage）
#[derive(Debug, Default)]
struct SseAccumulator {
    content: String,
    reasoning_content: String,
    tool_calls: BTreeMap<usize, PartialToolCall>,
    usage: Option<Usage>,
    saw_finish_reason: bool,
}

impl SseAccumulator {
    /// 处理单条 SSE `data` 载荷；收到 `[DONE]` 时返回 `Ok(true)` 表示流已正常结束
    fn push_data(
        &mut self,
        data: &str,
        on_delta: &mut impl FnMut(StreamDelta<'_>),
    ) -> Result<bool> {
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        if trimmed == "[DONE]" {
            return Ok(true);
        }

        let chunk: StreamChunk = serde_json::from_str(trimmed)
            .with_context(|| format!("解析 LLM SSE 分片 JSON 失败，原始分片：{trimmed}"))?;

        if let Some(err) = chunk.error {
            let raw = err.to_string();
            return Err(error_from_stream_payload(&raw));
        }

        if let Some(choice) = chunk.choices.into_iter().next() {
            if choice
                .finish_reason
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            {
                self.saw_finish_reason = true;
            }
            if let Some(delta) = choice.delta {
            if let Some(reasoning) = delta
                .reasoning_content
                .as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| delta.reasoning.as_deref().filter(|s| !s.is_empty()))
            {
                self.reasoning_content.push_str(reasoning);
                on_delta(StreamDelta::Reasoning(reasoning));
            }

            if let Some(text) = delta.content.as_deref().filter(|s| !s.is_empty()) {
                self.content.push_str(text);
                on_delta(StreamDelta::Text(text));
            }

            if let Some(calls) = delta.tool_calls {
                for call_delta in calls {
                    let entry = self.tool_calls.entry(call_delta.index).or_default();
                    if let Some(id) = call_delta.id.as_deref().filter(|s| !s.is_empty()) {
                        entry.id.push_str(id);
                    }
                    if entry.kind != "function"
                        && let Some(kind) = call_delta.kind.as_deref().filter(|s| !s.is_empty())
                    {
                        entry.kind.push_str(kind);
                    }
                    if let Some(func) = call_delta.function {
                        if let Some(name) = func.name.as_deref().filter(|s| !s.is_empty()) {
                            entry.name.push_str(name);
                        }
                        if let Some(args) = func.arguments.as_deref().filter(|s| !s.is_empty()) {
                            entry.arguments.push_str(args);
                        }
                    }
                }
            }
            }
        }

        if let Some(raw_usage) = chunk.usage.filter(RawUsage::has_any_field) {
            self.usage = Some(Usage::from(raw_usage));
        }

        Ok(false)
    }

    fn finish(self) -> ChatOutcome {
        let tool_calls = if self.tool_calls.is_empty() {
            None
        } else {
            Some(
                self.tool_calls
                    .into_values()
                    .map(|partial| ToolCall {
                        id: partial.id,
                        kind: if partial.kind.is_empty() {
                            "function".to_string()
                        } else {
                            partial.kind
                        },
                        function: FunctionCall {
                            name: partial.name,
                            arguments: partial.arguments,
                        },
                    })
                    .collect(),
            )
        };

        ChatOutcome {
            message: Message {
                role: "assistant".to_string(),
                content: non_empty_string(self.content),
                reasoning_content: non_empty_string(self.reasoning_content),
                tool_calls,
                tool_call_id: None,
            },
            usage: self.usage,
        }
    }
}

fn parse_chat_response(body: &str) -> Result<ChatOutcome> {
    let parsed: ChatResponse = serde_json::from_str(body)
        .with_context(|| format!("解析 LLM 响应 JSON 失败，原始返回：{body}"))?;

    if let Some(err) = parsed.error {
        return Err(classify_error_payload("LLM 接口返回错误", &err.to_string()));
    }

    let mut message = parsed
        .choices
        .into_iter()
        .next()
        .map(|c| c.message)
        .context("LLM 响应中没有 choices")?;

    // 归一化：某些兼容接口在无正文或无工具调用时会返回空串/空数组，统一收口为 None
    if message.content.as_deref().is_some_and(str::is_empty) {
        message.content = None;
    }
    if message
        .reasoning_content
        .as_deref()
        .is_some_and(str::is_empty)
    {
        message.reasoning_content = None;
    }
    if message.tool_calls.as_ref().is_some_and(Vec::is_empty) {
        message.tool_calls = None;
    }

    let usage = parsed
        .usage
        .filter(RawUsage::has_any_field)
        .map(Usage::from);

    Ok(ChatOutcome { message, usage })
}

async fn read_text_cancellable(
    response: reqwest::Response,
    cancel: &CancellationToken,
) -> Result<String> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(Cancelled.into()),
        res = tokio::time::timeout(REQUEST_TIMEOUT, response.text()) => {
            res.map_err(|_| anyhow!("读取 LLM 响应体超时"))?
                .context("读取 LLM 响应体失败")
        }
    }
}

fn elapsed_millis(started_at: Instant) -> u64 {
    u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn log_chat_outcome(
    kind: &'static str,
    session_id: &str,
    target: &LlmTarget,
    status: u16,
    started_at: Instant,
    outcome: &ChatOutcome,
) {
    let elapsed_ms = elapsed_millis(started_at);
    let tool_calls = outcome.message.tool_calls.as_ref().map_or(0, Vec::len);
    let usage = outcome.usage.as_ref();
    tracing::info!(
        kind,
        session_id,
        model = %target.model,
        endpoint = %target.endpoint,
        status,
        elapsed_ms,
        tool_calls,
        prompt_tokens = usage.map(|u| u.prompt_tokens),
        completion_tokens = usage.map(|u| u.completion_tokens),
        total_tokens = usage.map(|u| u.total_tokens),
        cached_tokens = usage.map(|u| u.cached_tokens),
        "LLM 请求完成"
    );
}

enum AttemptError {
    Fatal(anyhow::Error),
    Retryable {
        err: anyhow::Error,
        reason: String,
        retry_after: Option<Duration>,
    },
}

impl OpenAiClient {
    async fn run_with_retry<T>(
        &self,
        kind: &'static str,
        session_id: &str,
        target: &LlmTarget,
        cancel: &CancellationToken,
        on_retry: &mut (impl FnMut(RetryNotice<'_>) + Send),
        mut attempt_fn: impl AsyncFnMut() -> std::result::Result<T, AttemptError>,
    ) -> Result<T> {
        let seed = fnv1a_seed(session_id, &target.model);
        let max_retries = self.retry_policy.max_retries;
        let mut retries_done = 0u32;

        loop {
            if cancel.is_cancelled() {
                return Err(Cancelled.into());
            }

            match attempt_fn().await {
                Ok(outcome) => return Ok(outcome),
                Err(AttemptError::Fatal(err)) => return Err(err),
                Err(AttemptError::Retryable {
                    err,
                    reason,
                    retry_after,
                }) => {
                    if cancel.is_cancelled() {
                        return Err(Cancelled.into());
                    }
                    if retries_done >= max_retries {
                        tracing::warn!(
                            kind,
                            session_id,
                            model = %target.model,
                            endpoint = %target.endpoint,
                            retries_done,
                            reason = %reason,
                            "LLM 请求重试次数耗尽"
                        );
                        return Err(err);
                    }

                    retries_done += 1;
                    let delay =
                        self.retry_policy
                            .delay_for_attempt(retries_done, retry_after, seed);
                    let delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX);
                    tracing::warn!(
                        kind,
                        session_id,
                        model = %target.model,
                        endpoint = %target.endpoint,
                        attempt = retries_done,
                        max_attempts = max_retries,
                        delay_ms,
                        reason = %reason,
                        "LLM 请求失败，准备退避重试"
                    );
                    on_retry(RetryNotice {
                        attempt: retries_done,
                        max_attempts: max_retries,
                        delay_ms,
                        reason: &reason,
                    });

                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            tracing::debug!(
                                kind,
                                session_id,
                                model = %target.model,
                                attempt = retries_done,
                                "LLM 请求在退避等待期间被取消"
                            );
                            return Err(Cancelled.into());
                        }
                        _ = tokio::time::sleep(delay) => {}
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_cancellable(
        &self,
        kind: &'static str,
        session_id: &str,
        target: &LlmTarget,
        payload: &ChatRequest<'_>,
        timeout: Duration,
        cancel: &CancellationToken,
        started_at: Instant,
    ) -> std::result::Result<reqwest::Response, AttemptError> {
        let request = self.build_request(target, session_id, payload);
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                tracing::debug!(
                    kind,
                    session_id,
                    model = %target.model,
                    elapsed_ms = elapsed_millis(started_at),
                    "LLM 请求在建立连接阶段被取消"
                );
                Err(AttemptError::Fatal(Cancelled.into()))
            }
            res = tokio::time::timeout(timeout, request.send()) => {
                match res {
                    Ok(Ok(resp)) => Ok(resp),
                    Ok(Err(err)) => {
                        tracing::warn!(
                            kind,
                            session_id,
                            model = %target.model,
                            endpoint = %target.endpoint,
                            elapsed_ms = elapsed_millis(started_at),
                            error = %err,
                            "LLM 请求发送失败"
                        );
                        let retryable = is_retryable_reqwest_error(&err);
                        let reason = if err.is_timeout() {
                            "请求超时".to_string()
                        } else if err.is_connect() {
                            "连接失败".to_string()
                        } else {
                            "请求发送失败".to_string()
                        };
                        let wrapped = anyhow::Error::new(err).context(format!(
                            "请求 LLM 接口失败: {}",
                            target.endpoint
                        ));
                        if retryable {
                            Err(AttemptError::Retryable {
                                err: wrapped,
                                reason,
                                retry_after: None,
                            })
                        } else {
                            Err(AttemptError::Fatal(wrapped))
                        }
                    }
                    Err(_) => {
                        tracing::warn!(
                            kind,
                            session_id,
                            model = %target.model,
                            endpoint = %target.endpoint,
                            elapsed_ms = elapsed_millis(started_at),
                            "LLM 请求超时"
                        );
                        Err(AttemptError::Retryable {
                            err: anyhow!("请求 LLM 接口超时: {}", target.endpoint),
                            reason: "请求超时".to_string(),
                            retry_after: None,
                        })
                    }
                }
            }
        }
    }

    async fn classify_non_success_response(
        &self,
        kind: &'static str,
        session_id: &str,
        target: &LlmTarget,
        response: reqwest::Response,
        cancel: &CancellationToken,
        started_at: Instant,
    ) -> AttemptError {
        let status = response.status();
        let retryable_status = is_retryable_status(status);
        let retry_after = if retryable_status {
            extract_retry_after(response.headers(), self.retry_policy.max_retry_after)
        } else {
            None
        };
        let body = match read_text_cancellable(response, cancel).await {
            Ok(text) => text,
            Err(err) if is_cancelled_error(&err) => {
                return AttemptError::Fatal(err);
            }
            Err(err) if retryable_status => {
                tracing::warn!(
                    kind,
                    session_id,
                    model = %target.model,
                    endpoint = %target.endpoint,
                    status = status.as_u16(),
                    elapsed_ms = elapsed_millis(started_at),
                    error = %err,
                    "读取可重试非成功响应体失败，按状态码继续重试"
                );
                return AttemptError::Retryable {
                    err: anyhow!("LLM 接口返回错误 ({status}): 读取响应体失败"),
                    reason: retry_reason_for_status(status),
                    retry_after,
                };
            }
            Err(err) => return AttemptError::Fatal(err),
        };

        let classified = classify_http_error(status, &body);
        if is_context_length_exceeded(&classified) {
            tracing::warn!(
                kind,
                session_id,
                model = %target.model,
                endpoint = %target.endpoint,
                status = status.as_u16(),
                elapsed_ms = elapsed_millis(started_at),
                "LLM 接口返回上下文超限错误"
            );
            return AttemptError::Fatal(classified);
        }
        if retryable_status {
            tracing::warn!(
                kind,
                session_id,
                model = %target.model,
                endpoint = %target.endpoint,
                status = status.as_u16(),
                elapsed_ms = elapsed_millis(started_at),
                "LLM 接口返回可重试状态"
            );
            return AttemptError::Retryable {
                err: classified,
                reason: retry_reason_for_status(status),
                retry_after,
            };
        }

        tracing::warn!(
            kind,
            session_id,
            model = %target.model,
            endpoint = %target.endpoint,
            status = status.as_u16(),
            elapsed_ms = elapsed_millis(started_at),
            "LLM 接口返回非成功状态"
        );
        AttemptError::Fatal(classified)
    }

    async fn read_success_body_cancellable(
        response: reqwest::Response,
        cancel: &CancellationToken,
    ) -> std::result::Result<String, AttemptError> {
        match read_text_cancellable(response, cancel).await {
            Ok(text) => Ok(text),
            Err(err) if is_cancelled_error(&err) => Err(AttemptError::Fatal(err)),
            Err(err) => Err(AttemptError::Retryable {
                err,
                reason: "读取响应体失败".to_string(),
                retry_after: None,
            }),
        }
    }

    /// 针对显式 `target` 发起流式请求，并内置指数退避重试、`Retry-After` 与取消支持。
    /// 调用期间不读写全局 `active_target`，便于多个子代理并发调用不同模型预设。
    #[allow(clippy::too_many_arguments)]
    pub async fn chat_stream_target(
        &self,
        session_id: &str,
        target: &LlmTarget,
        messages: &[Message],
        tools: &[ToolDefinition],
        cancel: &CancellationToken,
        on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
        on_retry: &mut (impl FnMut(RetryNotice<'_>) + Send),
    ) -> Result<ChatOutcome> {
        self.run_with_retry(
            "chat_stream",
            session_id,
            target,
            cancel,
            on_retry,
            async || {
                self.chat_stream_target_once(session_id, target, messages, tools, cancel, on_delta)
                    .await
            },
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn chat_stream_target_once(
        &self,
        session_id: &str,
        target: &LlmTarget,
        messages: &[Message],
        tools: &[ToolDefinition],
        cancel: &CancellationToken,
        on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
    ) -> std::result::Result<ChatOutcome, AttemptError> {
        let started_at = Instant::now();
        tracing::info!(
            session_id,
            model = %target.model,
            endpoint = %target.endpoint,
            messages = messages.len(),
            tools = tools.len(),
            "发起 LLM 流式请求"
        );

        let payload = ChatRequest {
            model: &target.model,
            messages,
            tools,
            stream: true,
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
            reasoning_effort: target.reasoning_effort.as_deref(),
        };

        let response = self
            .send_cancellable(
                "chat_stream",
                session_id,
                target,
                &payload,
                STREAM_IDLE_TIMEOUT,
                cancel,
                started_at,
            )
            .await?;

        let status = response.status();
        tracing::debug!(
            session_id,
            model = %target.model,
            status = status.as_u16(),
            elapsed_ms = elapsed_millis(started_at),
            "收到 LLM 流式响应头"
        );

        if !status.is_success() {
            return Err(self
                .classify_non_success_response(
                    "chat_stream",
                    session_id,
                    target,
                    response,
                    cancel,
                    started_at,
                )
                .await);
        }

        // 兜底兼容：若服务端忽略 stream=true 直接返回 application/json，按普通响应解析并补发回调
        let is_json = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| {
                ct.trim()
                    .to_ascii_lowercase()
                    .starts_with("application/json")
            });

        if is_json {
            tracing::debug!(
                session_id,
                model = %target.model,
                "服务端返回 application/json，回退为非流式解析"
            );
            let body = Self::read_success_body_cancellable(response, cancel).await?;
            let outcome = parse_chat_response(&body).map_err(AttemptError::Fatal)?;
            if let Some(reasoning) = outcome
                .message
                .reasoning_content
                .as_deref()
                .filter(|s| !s.is_empty())
            {
                on_delta(StreamDelta::Reasoning(reasoning));
            }
            if let Some(text) = outcome.message.content.as_deref().filter(|s| !s.is_empty()) {
                on_delta(StreamDelta::Text(text));
            }
            log_chat_outcome(
                "chat_stream",
                session_id,
                target,
                status.as_u16(),
                started_at,
                &outcome,
            );
            return Ok(outcome);
        }

        let mut stream = pin!(response.bytes_stream().eventsource());
        let mut accumulator = SseAccumulator::default();
        let mut emitted_any_delta = false;
        let mut saw_done = false;
        let mut tracking_delta = |delta: StreamDelta<'_>| {
            emitted_any_delta = true;
            on_delta(delta);
        };

        loop {
            let next_item = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    tracing::debug!(
                        session_id,
                        model = %target.model,
                        elapsed_ms = elapsed_millis(started_at),
                        "LLM 流式读取中途被取消"
                    );
                    return Err(AttemptError::Fatal(Cancelled.into()));
                }
                res = tokio::time::timeout(STREAM_IDLE_TIMEOUT, stream.next()) => {
                    match res {
                        Ok(item) => item,
                        Err(_) => {
                            tracing::warn!(
                                session_id,
                                model = %target.model,
                                endpoint = %target.endpoint,
                                elapsed_ms = elapsed_millis(started_at),
                                "等待 LLM 流式响应超时"
                            );
                            let err = anyhow!("等待 LLM 流式响应超时");
                            return if !emitted_any_delta {
                                Err(AttemptError::Retryable {
                                    err,
                                    reason: "流式响应超时".to_string(),
                                    retry_after: None,
                                })
                            } else {
                                Err(AttemptError::Fatal(err))
                            };
                        }
                    }
                }
            };

            let Some(event_result) = next_item else {
                break;
            };

            let event = match event_result {
                Ok(ev) => ev,
                Err(err) => {
                    tracing::warn!(
                        session_id,
                        model = %target.model,
                        endpoint = %target.endpoint,
                        elapsed_ms = elapsed_millis(started_at),
                        error = %err,
                        emitted_any_delta,
                        "读取 LLM SSE 事件流失败"
                    );
                    let wrapped = anyhow::Error::new(err).context("读取 LLM SSE 事件流失败");
                    // 仅在尚未向调用方输出任何增量前重试，避免正文/推理重复输出
                    return if !emitted_any_delta {
                        Err(AttemptError::Retryable {
                            err: wrapped,
                            reason: "流式连接中断".to_string(),
                            retry_after: None,
                        })
                    } else {
                        Err(AttemptError::Fatal(wrapped))
                    };
                }
            };
            if event.event == "error" {
                tracing::warn!(
                    session_id,
                    model = %target.model,
                    endpoint = %target.endpoint,
                    elapsed_ms = elapsed_millis(started_at),
                    "LLM SSE 事件流返回 error 事件"
                );
                return Err(AttemptError::Fatal(error_from_stream_payload(&event.data)));
            }
            if accumulator
                .push_data(&event.data, &mut tracking_delta)
                .map_err(AttemptError::Fatal)?
            {
                saw_done = true;
                break;
            }
        }

        if !saw_done && !accumulator.saw_finish_reason {
            let err = anyhow!("LLM 流式响应在收到结束标记前断开");
            return if !emitted_any_delta {
                Err(AttemptError::Retryable {
                    err,
                    reason: "流式未完整结束".to_string(),
                    retry_after: None,
                })
            } else {
                Err(AttemptError::Fatal(err))
            };
        }

        let outcome = accumulator.finish();
        log_chat_outcome(
            "chat_stream",
            session_id,
            target,
            status.as_u16(),
            started_at,
            &outcome,
        );
        Ok(outcome)
    }

    async fn chat_once_target_once(
        &self,
        session_id: &str,
        target: &LlmTarget,
        messages: &[Message],
        cancel: &CancellationToken,
    ) -> std::result::Result<ChatOutcome, AttemptError> {
        let started_at = Instant::now();
        tracing::info!(
            session_id,
            model = %target.model,
            endpoint = %target.endpoint,
            messages = messages.len(),
            "发起 LLM 单次请求"
        );

        let payload = ChatRequest {
            model: &target.model,
            messages,
            tools: &[],
            stream: false,
            stream_options: None,
            reasoning_effort: target.reasoning_effort.as_deref(),
        };

        let response = self
            .send_cancellable(
                "chat_once",
                session_id,
                target,
                &payload,
                REQUEST_TIMEOUT,
                cancel,
                started_at,
            )
            .await?;

        let status = response.status();
        tracing::debug!(
            session_id,
            model = %target.model,
            status = status.as_u16(),
            elapsed_ms = elapsed_millis(started_at),
            "收到 LLM 单次响应头"
        );

        if !status.is_success() {
            return Err(self
                .classify_non_success_response(
                    "chat_once",
                    session_id,
                    target,
                    response,
                    cancel,
                    started_at,
                )
                .await);
        }

        let body = Self::read_success_body_cancellable(response, cancel).await?;
        let outcome = parse_chat_response(&body).map_err(AttemptError::Fatal)?;
        log_chat_outcome(
            "chat_once",
            session_id,
            target,
            status.as_u16(),
            started_at,
            &outcome,
        );
        Ok(outcome)
    }
}

impl LlmClient for OpenAiClient {
    async fn chat_stream(
        &self,
        session_id: &str,
        messages: &[Message],
        tools: &[ToolDefinition],
        cancel: &CancellationToken,
        on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
    ) -> Result<ChatOutcome> {
        let mut ignore_retry = |_notice: RetryNotice<'_>| {};
        self.chat_stream_for(
            session_id,
            None,
            messages,
            tools,
            cancel,
            on_delta,
            &mut ignore_retry,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn chat_stream_for(
        &self,
        session_id: &str,
        target: Option<&LlmTarget>,
        messages: &[Message],
        tools: &[ToolDefinition],
        cancel: &CancellationToken,
        on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
        on_retry: &mut (impl FnMut(RetryNotice<'_>) + Send),
    ) -> Result<ChatOutcome> {
        let resolved;
        let effective_target = match target {
            Some(t) => t,
            None => {
                resolved = self.active_target();
                &resolved
            }
        };
        self.chat_stream_target(
            session_id,
            effective_target,
            messages,
            tools,
            cancel,
            on_delta,
            on_retry,
        )
        .await
    }

    async fn chat_once(
        &self,
        session_id: &str,
        messages: &[Message],
        cancel: &CancellationToken,
    ) -> Result<ChatOutcome> {
        let target = self.active_target();
        let mut ignore_retry = |_notice: RetryNotice<'_>| {};
        self.run_with_retry(
            "chat_once",
            session_id,
            &target,
            cancel,
            &mut ignore_retry,
            async || self.chat_once_target_once(session_id, &target, messages, cancel).await,
        )
        .await
    }

    fn switch_target(&self, target: LlmTarget) {
        let model = target.model.clone();
        let endpoint = target.endpoint.clone();
        {
            let mut guard = self.target.write().unwrap_or_else(PoisonError::into_inner);
            *guard = target;
        }
        tracing::info!(model = %model, endpoint = %endpoint, "已热切换 LLM 目标");
    }

    fn set_reasoning_effort(&self, effort: Option<String>) {
        tracing::info!(effort = effort.as_deref().unwrap_or("default"), "已调整思考等级");
        self.target
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .reasoning_effort = effort;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_accumulator_streams_reasoning_and_text_deltas() {
        let mut acc = SseAccumulator::default();
        let mut emitted: Vec<(&'static str, String)> = Vec::new();
        let mut on_delta = |delta: StreamDelta<'_>| match delta {
            StreamDelta::Reasoning(s) => emitted.push(("reasoning", s.to_string())),
            StreamDelta::Text(s) => emitted.push(("text", s.to_string())),
        };

        assert!(
            !acc.push_data(
                r#"{"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"先检查"}}]}"#,
                &mut on_delta,
            )
            .unwrap()
        );
        assert!(
            !acc.push_data(
                r#"{"choices":[{"index":0,"delta":{"reasoning_content":"代码结构","content":""}}]}"#,
                &mut on_delta,
            )
            .unwrap()
        );
        assert!(
            !acc.push_data(
                r#"{"choices":[{"index":0,"delta":{"content":"你好，"}}]}"#,
                &mut on_delta,
            )
            .unwrap()
        );
        assert!(
            !acc.push_data(
                r#"{"choices":[{"index":0,"delta":{"content":"世界！"}}]}"#,
                &mut on_delta,
            )
            .unwrap()
        );
        assert!(acc.push_data("[DONE]", &mut on_delta).unwrap());

        assert_eq!(
            emitted,
            vec![
                ("reasoning", "先检查".to_string()),
                ("reasoning", "代码结构".to_string()),
                ("text", "你好，".to_string()),
                ("text", "世界！".to_string()),
            ]
        );

        let outcome = acc.finish();
        assert_eq!(outcome.message.role, "assistant");
        assert_eq!(
            outcome.message.reasoning_content.as_deref(),
            Some("先检查代码结构")
        );
        assert_eq!(outcome.message.content.as_deref(), Some("你好，世界！"));
        assert!(outcome.message.tool_calls.is_none());
        assert!(outcome.usage.is_none());
    }

    #[test]
    fn sse_accumulator_reassembles_fragmented_multi_tool_calls_and_usage() {
        let mut acc = SseAccumulator::default();
        let mut delta_count = 0usize;
        let mut on_delta = |_delta: StreamDelta<'_>| {
            delta_count += 1;
        };

        let chunks = [
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_","type":"function","function":{"name":"read_","arguments":"{\"path\":"}}]}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"001","function":{"name":"file","arguments":"\"Cargo.toml\"}"}}]}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_002","function":{"name":"grep","arguments":"{\"pattern\":"}}]}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"LlmClient\",\"path\":\"src\"}"}}]}}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":85,"total_tokens":1285,"prompt_tokens_details":{"cached_tokens":900}}}"#,
        ];

        for chunk in chunks {
            assert!(!acc.push_data(chunk, &mut on_delta).unwrap());
        }
        assert!(acc.push_data("  [DONE]  ", &mut on_delta).unwrap());
        assert_eq!(delta_count, 0);

        let outcome = acc.finish();
        assert_eq!(outcome.message.role, "assistant");
        assert!(outcome.message.content.is_none());
        assert!(outcome.message.reasoning_content.is_none());

        let calls = outcome.message.tool_calls.expect("应拼接出两个工具调用");
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[0],
            ToolCall {
                id: "call_001".to_string(),
                kind: "function".to_string(),
                function: FunctionCall {
                    name: "read_file".to_string(),
                    arguments: r#"{"path":"Cargo.toml"}"#.to_string(),
                },
            }
        );
        assert_eq!(
            calls[1],
            ToolCall {
                id: "call_002".to_string(),
                kind: "function".to_string(),
                function: FunctionCall {
                    name: "grep".to_string(),
                    arguments: r#"{"pattern":"LlmClient","path":"src"}"#.to_string(),
                },
            }
        );
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap()["path"],
            "Cargo.toml"
        );
        assert_eq!(
            serde_json::from_str::<Value>(&calls[1].function.arguments).unwrap()["pattern"],
            "LlmClient"
        );

        assert_eq!(
            outcome.usage,
            Some(Usage {
                prompt_tokens: 1200,
                completion_tokens: 85,
                total_tokens: 1285,
                cached_tokens: 900,
            })
        );
    }

    #[test]
    fn parses_deepseek_prompt_cache_hit_tokens_usage() {
        let body = r#"{
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "完成",
                        "tool_calls": []
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 2048,
                "completion_tokens": 64,
                "total_tokens": 2112,
                "prompt_cache_hit_tokens": 1536,
                "prompt_cache_miss_tokens": 512
            }
        }"#;

        let outcome = parse_chat_response(body).unwrap();
        assert_eq!(outcome.message.content.as_deref(), Some("完成"));
        assert!(outcome.message.tool_calls.is_none());
        assert_eq!(
            outcome.usage,
            Some(Usage {
                prompt_tokens: 2048,
                completion_tokens: 64,
                total_tokens: 2112,
                cached_tokens: 1536,
            })
        );

        let mut acc = SseAccumulator::default();
        let mut noop = |_delta: StreamDelta<'_>| {};
        assert!(
            !acc.push_data(
                r#"{"choices":[],"usage":{"prompt_tokens":500,"completion_tokens":20,"total_tokens":520,"prompt_cache_hit_tokens":384}}"#,
                &mut noop,
            )
            .unwrap()
        );
        assert!(acc.push_data("[DONE]", &mut noop).unwrap());
        assert_eq!(
            acc.finish().usage,
            Some(Usage {
                prompt_tokens: 500,
                completion_tokens: 20,
                total_tokens: 520,
                cached_tokens: 384,
            })
        );
    }

    #[test]
    fn chat_request_carries_reasoning_effort_only_when_configured() {
        let payload = |reasoning_effort| {
            serde_json::to_value(ChatRequest {
                model: "m1",
                messages: &[],
                tools: &[],
                stream: false,
                stream_options: None,
                reasoning_effort,
            })
            .unwrap()
        };
        assert_eq!(payload(Some("high"))["reasoning_effort"], "high");
        assert!(payload(None).get("reasoning_effort").is_none());
    }

    /// 启动只应答一次请求的本地 HTTP 服务，返回 base_url 与收到的请求头
    fn serve_once(
        status: &'static str,
        body: &'static str,
    ) -> (String, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base_url = format!("http://{}/v1/", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 1024];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = stream.read(&mut buf).unwrap();
                assert!(n > 0, "请求头未发送完整");
                request.extend_from_slice(&buf[..n]);
            }
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            String::from_utf8(request).unwrap()
        });
        (base_url, handle)
    }

    fn client_for(base_url: String) -> OpenAiClient {
        OpenAiClient::new(&Config {
            api_key: "sk-test".into(),
            base_url,
            model: "m1".into(),
            ..Config::default()
        })
        .unwrap()
    }

    #[tokio::test]
    async fn fetches_model_catalog_over_http() {
        let (base_url, server) = serve_once(
            "200 OK",
            r#"{"data":[{"id":"m1","limit":{"context":500000,"output":8000}}]}"#,
        );
        let client = client_for(base_url);
        let catalog = client.fetch_models(&client.active_target()).await.unwrap();
        let limits = catalog.limits("m1").unwrap();
        assert_eq!(limits.context_window, 500_000);
        assert_eq!(limits.max_output, Some(8_000));

        let request = server.join().unwrap().to_ascii_lowercase();
        assert!(request.starts_with("get /v1/models http/1.1"));
        assert!(request.contains("authorization: bearer sk-test"));

        let (base_url, server) = serve_once("404 Not Found", "{}");
        let client = client_for(base_url);
        let err = client.fetch_models(&client.active_target()).await.unwrap_err();
        assert!(err.to_string().contains("404"));
        server.join().unwrap();
    }

    #[test]
    fn cancelled_error_helper_detects_sentinel() {
        let direct: anyhow::Error = Cancelled.into();
        assert_eq!(direct.to_string(), "已取消");
        assert!(is_cancelled_error(&direct));

        let wrapped = anyhow::Error::new(Cancelled).context("流式调用中断");
        assert!(is_cancelled_error(&wrapped));

        let other = anyhow!("网络超时");
        assert!(!is_cancelled_error(&other));
    }

    #[test]
    fn switch_target_atomically_updates_model_and_endpoint() {
        let client = client_for("https://api.deepseek.com/v1/".to_string());
        assert_eq!(
            client.active_target(),
            LlmTarget {
                endpoint: "https://api.deepseek.com/v1/chat/completions".to_string(),
                api_key: "sk-test".to_string(),
                model: "m1".to_string(),
                reasoning_effort: None,
            }
        );

        let updated = LlmTarget {
            endpoint: "https://opencode.ai/zen/go/v1/chat/completions".to_string(),
            api_key: "sk-new".to_string(),
            model: "deepseek-reasoner".to_string(),
            reasoning_effort: Some("max".to_string()),
        };
        client.switch_target(updated.clone());

        assert_eq!(client.active_target(), updated);

        // 单独调整思考等级不影响其余连接信息
        client.set_reasoning_effort(None);
        assert_eq!(
            client.active_target(),
            LlmTarget {
                reasoning_effort: None,
                ..updated
            }
        );
        assert_eq!(
            derive_models_url(&client.active_target().endpoint),
            "https://opencode.ai/zen/go/v1/models"
        );
    }

    #[tokio::test]
    async fn switch_target_takes_effect_for_subsequent_requests() {
        let client = client_for("http://127.0.0.1:1/v1".to_string());
        let (new_base_url, server) = serve_once(
            "200 OK",
            r#"{"data":[{"id":"m2","limit":{"context":256000,"output":16000}}]}"#,
        );
        let new_endpoint = format!("{}/chat/completions", new_base_url.trim_end_matches('/'));

        client.switch_target(LlmTarget {
            endpoint: new_endpoint,
            api_key: "sk-switched".to_string(),
            model: "m2".to_string(),
            reasoning_effort: None,
        });

        let catalog = client.fetch_models(&client.active_target()).await.unwrap();
        let limits = catalog.limits("m2").unwrap();
        assert_eq!(limits.context_window, 256_000);
        assert_eq!(limits.max_output, Some(16_000));

        let request = server.join().unwrap().to_ascii_lowercase();
        assert!(request.starts_with("get /v1/models http/1.1"));
        assert!(request.contains("authorization: bearer sk-switched"));
    }

    #[derive(Clone)]
    enum MockHttpAction {
        Full {
            status: &'static str,
            headers: Vec<(&'static str, &'static str)>,
            body: String,
        },
        /// 返回 chunked SSE 响应头与可选前缀分片后直接断开连接（不发送结束块 `0\r\n\r\n`）
        TruncatedChunkedSse { prefix_chunks: Vec<String> },
        /// 直接关闭连接，不返回任何 HTTP 响应头
        DropBeforeHeaders,
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> String {
        use std::io::Read;

        let mut buf = Vec::new();
        let mut tmp = [0u8; 2048];
        let header_end = loop {
            let n = stream.read(&mut tmp).unwrap();
            assert!(n > 0, "请求头未发送完整");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };

        let headers = String::from_utf8_lossy(&buf[..header_end]);
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                if name.trim().eq_ignore_ascii_case("content-length") {
                    value.trim().parse::<usize>().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);

        while buf.len() < header_end + content_length {
            let n = stream.read(&mut tmp).unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }

        String::from_utf8_lossy(&buf).into_owned()
    }

    fn write_mock_action(stream: &mut std::net::TcpStream, action: MockHttpAction) {
        use std::io::Write;

        match action {
            MockHttpAction::Full {
                status,
                headers,
                body,
            } => {
                let mut raw = format!("HTTP/1.1 {status}\r\n");
                for (k, v) in headers {
                    raw.push_str(&format!("{k}: {v}\r\n"));
                }
                raw.push_str(&format!(
                    "Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                ));
                let _ = stream.write_all(raw.as_bytes());
                let _ = stream.flush();
            }
            MockHttpAction::TruncatedChunkedSse { prefix_chunks } => {
                let mut raw = String::from(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                );
                for chunk in prefix_chunks {
                    raw.push_str(&format!("{:x}\r\n{chunk}\r\n", chunk.len()));
                }
                let _ = stream.write_all(raw.as_bytes());
                let _ = stream.flush();
            }
            MockHttpAction::DropBeforeHeaders => {}
        }
    }

    fn serve_sequence(
        actions: Vec<MockHttpAction>,
    ) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base_url = format!("http://{}/v1/", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut requests = Vec::with_capacity(actions.len());
            for action in actions {
                let (mut stream, _) = listener.accept().unwrap();
                let req = read_http_request(&mut stream);
                requests.push(req);
                write_mock_action(&mut stream, action);
            }
            requests
        });
        (base_url, handle)
    }

    fn sse_text_response(text: &str) -> MockHttpAction {
        let body = format!(
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n\
             data: [DONE]\n\n"
        );
        MockHttpAction::Full {
            status: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            body,
        }
    }

    fn fast_retry_policy(max_retries: u32) -> RetryPolicy {
        RetryPolicy {
            max_retries,
            base_delay: Duration::from_millis(20),
            max_delay: Duration::from_millis(200),
            max_retry_after: Duration::from_secs(60),
        }
    }

    #[test]
    fn context_length_exceeded_helper_detects_common_gateway_errors() {
        let positive_cases = [
            (
                reqwest::StatusCode::BAD_REQUEST,
                r#"{"error":{"code":"context_length_exceeded","message":"This model's maximum context length is 128000 tokens."}}"#,
            ),
            (
                reqwest::StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"Maximum context length exceeded, please reduce the length of the messages."}}"#,
            ),
            (
                reqwest::StatusCode::PAYLOAD_TOO_LARGE,
                r#"{"error":{"message":"prompt is too long: 210000 tokens > 200000 maximum"}}"#,
            ),
            (
                reqwest::StatusCode::UNPROCESSABLE_ENTITY,
                r#"{"error":{"message":"Input exceeds model context window"}}"#,
            ),
            (
                reqwest::StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"Too many tokens in request payload"}}"#,
            ),
            (
                reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                r#"{"error":{"code":"context_length_exceeded","message":"prompt exceeded limit"}}"#,
            ),
            (
                reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                r#"{"error":{"message":"This model's maximum context length is 8192 tokens. However, you requested 10000 tokens."}}"#,
            ),
            (
                reqwest::StatusCode::BAD_GATEWAY,
                r#"{"error":{"code":"context_window_exceeded","message":"upstream rejected"}}"#,
            ),
            (
                reqwest::StatusCode::PAYLOAD_TOO_LARGE,
                r#"{"error":{"type":"prompt_too_long","message":"too long"}}"#,
            ),
        ];

        for (status, body) in positive_cases {
            let err = classify_http_error(status, body);
            assert!(
                is_context_length_exceeded(&err),
                "应识别为上下文超限: status={status}, body={body}"
            );
            let wrapped = err.context("上层调用失败");
            assert!(is_context_length_exceeded(&wrapped));
        }

        let negative_cases = [
            (
                reqwest::StatusCode::TOO_MANY_REQUESTS,
                r#"{"error":{"message":"too many tokens per minute"}}"#,
            ),
            (
                reqwest::StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"Rate limit exceeded: too many tokens per minute"}}"#,
            ),
            (
                reqwest::StatusCode::BAD_REQUEST,
                r#"{"error":{"code":"rate_limit_exceeded","message":"Token limit exceeded for tokens per minute"}}"#,
            ),
            (
                reqwest::StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"Token limit exceeded for tokens per minute"}}"#,
            ),
            (
                reqwest::StatusCode::TOO_MANY_REQUESTS,
                r#"{"error":{"code":"rate_limit_exceeded","message":"context window TPM limit reached"}}"#,
            ),
            (
                reqwest::StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"invalid parameter: temperature"}}"#,
            ),
            (
                reqwest::StatusCode::UNAUTHORIZED,
                r#"{"error":{"message":"context_length_exceeded"}}"#,
            ),
            (
                reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                r#"{"error":{"message":"Rate limit: maximum context length per minute"}}"#,
            ),
            (
                reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                r#"{"error":{"message":"context window cache unavailable"}}"#,
            ),
            (
                reqwest::StatusCode::TOO_MANY_REQUESTS,
                r#"{"error":{"message":"too many tokens"}}"#,
            ),
        ];

        for (status, body) in negative_cases {
            let err = classify_http_error(status, body);
            assert!(
                !is_context_length_exceeded(&err),
                "不应误判为上下文超限: status={status}, body={body}"
            );
        }

        assert!(is_context_length_exceeded(&error_from_stream_payload(
            r#"{"code":"context_length_exceeded","message":"too long"}"#
        )));
        assert!(!is_context_length_exceeded(&error_from_stream_payload(
            r#"{"code":"rate_limit_exceeded","message":"Token limit exceeded for tokens per minute"}"#
        )));
    }

    #[test]
    fn parse_retry_after_supports_seconds_http_dates_and_clamps() {
        assert_eq!(parse_retry_after("5"), Some(Duration::from_secs(5)));
        assert_eq!(parse_retry_after("120"), Some(Duration::from_secs(60)));
        assert_eq!(parse_retry_after("invalid"), None);

        let base_secs = days_from_civil(2026, 12, 24).unwrap() * 86_400 + 12 * 3_600;
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(base_secs as u64);

        assert_eq!(
            parse_retry_after_at("0", now, Duration::from_secs(60)),
            Some(Duration::ZERO)
        );
        assert_eq!(
            parse_retry_after_at(" 12 ", now, Duration::from_secs(60)),
            Some(Duration::from_secs(12))
        );
        assert_eq!(
            parse_retry_after_at("120", now, Duration::from_secs(60)),
            Some(Duration::from_secs(60))
        );
        assert_eq!(
            parse_retry_after_at("9999999999999999999999999", now, Duration::from_secs(60)),
            Some(Duration::from_secs(60))
        );
        assert_eq!(
            parse_retry_after_at("-5", now, Duration::from_secs(60)),
            None
        );
        assert_eq!(
            parse_retry_after_at("not-a-date", now, Duration::from_secs(60)),
            None
        );

        // IMF-fixdate (+15s)
        assert_eq!(
            parse_retry_after_at(
                "Thu, 24 Dec 2026 12:00:15 GMT",
                now,
                Duration::from_secs(60)
            ),
            Some(Duration::from_secs(15))
        );
        // RFC 850 (+20s)
        assert_eq!(
            parse_retry_after_at(
                "Thursday, 24-Dec-26 12:00:20 GMT",
                now,
                Duration::from_secs(60)
            ),
            Some(Duration::from_secs(20))
        );
        // ANSI C asctime()（单日双空格，且远期日期钳制到 60s）
        assert_eq!(
            parse_retry_after_at("Mon Jan  4 12:00:00 2027", now, Duration::from_secs(60)),
            Some(Duration::from_secs(60))
        );
        // 过期日期回落为 0s
        assert_eq!(
            parse_retry_after_at(
                "Sun, 06 Nov 1994 08:49:37 GMT",
                now,
                Duration::from_secs(60)
            ),
            Some(Duration::ZERO)
        );
        // 闰年日期校验
        assert_eq!(
            parse_retry_after_at(
                "Thu, 29 Feb 2026 12:00:00 GMT",
                now,
                Duration::from_secs(60)
            ),
            None
        );
    }

    #[test]
    fn retry_policy_exponential_backoff_is_monotonic_and_capped() {
        let defaults = RetryPolicy::default();
        assert_eq!(defaults.max_retries, 4);
        assert_eq!(defaults.base_delay, Duration::from_secs(1));
        assert_eq!(defaults.max_delay, Duration::from_secs(30));
        assert_eq!(defaults.max_retry_after, Duration::from_secs(60));

        let d1 = defaults.delay_for_attempt(1, None, 42);
        let d2 = defaults.delay_for_attempt(2, None, 42);
        let d3 = defaults.delay_for_attempt(3, None, 42);
        let d4 = defaults.delay_for_attempt(4, None, 42);
        assert!(d1 < d2 && d2 < d3 && d3 < d4);
        assert!((850..=1150).contains(&d1.as_millis()));
        assert!((1700..=2300).contains(&d2.as_millis()));
        assert!((3400..=4600).contains(&d3.as_millis()));
        assert!((6800..=9200).contains(&d4.as_millis()));
        // 确定性
        assert_eq!(d1, defaults.delay_for_attempt(1, None, 42));
        // 上限钳制
        assert!(defaults.delay_for_attempt(20, None, 42) <= Duration::from_secs(30));
        // Retry-After 优先并钳制到 60s
        assert_eq!(
            defaults.delay_for_attempt(1, Some(Duration::from_secs(7)), 42),
            Duration::from_secs(7)
        );
        assert_eq!(
            defaults.delay_for_attempt(1, Some(Duration::from_secs(999)), 42),
            Duration::from_secs(60)
        );
    }

    #[tokio::test]
    async fn chat_stream_retries_on_429_with_retry_after_and_succeeds() {
        let (base_url, server) = serve_sequence(vec![
            MockHttpAction::Full {
                status: "429 Too Many Requests",
                headers: vec![("Retry-After", "1")],
                body: r#"{"error":{"message":"rate limited"}}"#.to_string(),
            },
            sse_text_response("重试成功"),
        ]);
        let client = client_for(base_url);
        let cancel = CancellationToken::new();
        let mut deltas = String::new();
        let mut notices = Vec::new();
        let started = Instant::now();

        let outcome = client
            .chat_stream_for(
                "sess-429",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |d| {
                    if let StreamDelta::Text(s) = d {
                        deltas.push_str(s);
                    }
                },
                &mut |n| notices.push((n.attempt, n.max_attempts, n.delay_ms, n.reason.to_owned())),
            )
            .await
            .unwrap();

        let elapsed = started.elapsed();
        assert_eq!(outcome.message.content.as_deref(), Some("重试成功"));
        assert_eq!(deltas, "重试成功");
        assert!(elapsed >= Duration::from_millis(900), "实际耗时 {elapsed:?}");
        assert_eq!(notices.len(), 1);
        assert_eq!(notices[0].0, 1);
        assert_eq!(notices[0].1, 4);
        assert_eq!(notices[0].2, 1000);
        assert!(notices[0].3.contains("429"));
        assert_eq!(server.join().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn chat_stream_retries_on_503_with_exponential_backoff_and_other_retryable_codes() {
        let (base_url, server) = serve_sequence(vec![
            MockHttpAction::Full {
                status: "503 Service Unavailable",
                headers: vec![],
                body: "busy".to_string(),
            },
            MockHttpAction::Full {
                status: "503 Service Unavailable",
                headers: vec![],
                body: "busy".to_string(),
            },
            MockHttpAction::Full {
                status: "503 Service Unavailable",
                headers: vec![],
                body: "busy".to_string(),
            },
            sse_text_response("恢复"),
        ]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(4));
        let cancel = CancellationToken::new();
        let mut notices = Vec::new();

        let outcome = client
            .chat_stream_for(
                "sess-503",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |n| notices.push((n.attempt, n.max_attempts, n.delay_ms, n.reason.to_owned())),
            )
            .await
            .unwrap();

        assert_eq!(outcome.message.content.as_deref(), Some("恢复"));
        assert_eq!(notices.len(), 3);
        assert_eq!(notices[0].0, 1);
        assert_eq!(notices[1].0, 2);
        assert_eq!(notices[2].0, 3);
        assert!(notices[0].2 < notices[1].2 && notices[1].2 < notices[2].2);
        assert!(notices.iter().all(|n| n.3.contains("503")));
        assert_eq!(server.join().unwrap().len(), 4);

        // 覆盖 500 / 502 / 529 全部重试状态码
        let (base_url, server) = serve_sequence(vec![
            MockHttpAction::Full {
                status: "500 Internal Server Error",
                headers: vec![],
                body: "boom".to_string(),
            },
            MockHttpAction::Full {
                status: "502 Bad Gateway",
                headers: vec![],
                body: "bad gw".to_string(),
            },
            MockHttpAction::Full {
                status: "529 Overloaded",
                headers: vec![],
                body: "overloaded".to_string(),
            },
            sse_text_response("ok"),
        ]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(4));
        let mut codes = Vec::new();
        let outcome = client
            .chat_stream_for(
                "sess-codes",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |n| codes.push(n.reason.to_owned()),
            )
            .await
            .unwrap();
        assert_eq!(outcome.message.content.as_deref(), Some("ok"));
        assert_eq!(codes.len(), 3);
        assert!(codes[0].contains("500"));
        assert!(codes[1].contains("502"));
        assert!(codes[2].contains("529"));
        assert_eq!(server.join().unwrap().len(), 4);

        // 超过重试上限后返回错误
        let (base_url, server) = serve_sequence(vec![
            MockHttpAction::Full {
                status: "503 Service Unavailable",
                headers: vec![],
                body: "down".to_string(),
            },
            MockHttpAction::Full {
                status: "503 Service Unavailable",
                headers: vec![],
                body: "down".to_string(),
            },
            MockHttpAction::Full {
                status: "503 Service Unavailable",
                headers: vec![],
                body: "down".to_string(),
            },
        ]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(2));
        let mut retries = 0usize;
        let err = client
            .chat_stream_for(
                "sess-exhaust",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |_| retries += 1,
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("503"));
        assert_eq!(retries, 2);
        assert_eq!(server.join().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn chat_stream_retries_before_delta_but_not_after_delta() {
        let cancel = CancellationToken::new();

        // 场景 A：建连前断开 + 尚未产出增量前断流 -> 自动重试并干净返回
        let (base_url, server) = serve_sequence(vec![
            MockHttpAction::DropBeforeHeaders,
            MockHttpAction::TruncatedChunkedSse {
                prefix_chunks: vec![
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n"
                        .to_string(),
                ],
            },
            MockHttpAction::Full {
                status: "200 OK",
                headers: vec![("Content-Type", "text/event-stream")],
                body: String::new(),
            },
            sse_text_response("完整输出"),
        ]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(4));
        let mut emitted = String::new();
        let mut retries = 0usize;
        let outcome = client
            .chat_stream_for(
                "sess-drop-before",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |d| {
                    if let StreamDelta::Text(s) = d {
                        emitted.push_str(s);
                    }
                },
                &mut |_| retries += 1,
            )
            .await
            .unwrap();
        assert_eq!(outcome.message.content.as_deref(), Some("完整输出"));
        assert_eq!(emitted, "完整输出");
        assert_eq!(retries, 3);
        assert_eq!(server.join().unwrap().len(), 4);

        // 场景 B：已向调用方产出正文增量后断流 -> 严禁重试
        let (base_url, server) = serve_sequence(vec![MockHttpAction::TruncatedChunkedSse {
            prefix_chunks: vec![
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"一半\"}}]}\n\n"
                    .to_string(),
            ],
        }]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(4));
        let mut emitted = String::new();
        let mut retries = 0usize;
        let err = client
            .chat_stream_for(
                "sess-drop-after",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |d| {
                    if let StreamDelta::Text(s) = d {
                        emitted.push_str(s);
                    }
                },
                &mut |_| retries += 1,
            )
            .await
            .unwrap_err();
        assert!(!is_cancelled_error(&err));
        assert_eq!(emitted, "一半");
        assert_eq!(retries, 0);
        assert_eq!(server.join().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn chat_stream_handles_incomplete_eof_for_tool_calls_usage_and_finish_reason() {
        let cancel = CancellationToken::new();

        // 1. 仅收到部分 tool_calls 片段后正常 EOF（无 finish_reason / [DONE]）-> 重试成功
        let (base_url, server) = serve_sequence(vec![
            MockHttpAction::Full {
                status: "200 OK",
                headers: vec![("Content-Type", "text/event-stream")],
                body: "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n".to_string(),
            },
            sse_text_response("重试完成"),
        ]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(3));
        let mut retries = 0usize;
        let outcome = client
            .chat_stream_for(
                "sess-eof-tool",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |_| retries += 1,
            )
            .await
            .unwrap();
        assert_eq!(outcome.message.content.as_deref(), Some("重试完成"));
        assert!(outcome.message.tool_calls.is_none());
        assert_eq!(retries, 1);
        assert_eq!(server.join().unwrap().len(), 2);

        // 2. 仅收到 usage 分片后正常 EOF（无 finish_reason / [DONE]）-> 重试成功
        let (base_url, server) = serve_sequence(vec![
            MockHttpAction::Full {
                status: "200 OK",
                headers: vec![("Content-Type", "text/event-stream")],
                body: "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0,\"total_tokens\":10}}\n\n".to_string(),
            },
            sse_text_response("usage重试完成"),
        ]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(3));
        let mut retries = 0usize;
        let outcome = client
            .chat_stream_for(
                "sess-eof-usage",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |_| retries += 1,
            )
            .await
            .unwrap();
        assert_eq!(outcome.message.content.as_deref(), Some("usage重试完成"));
        assert_eq!(retries, 1);
        assert_eq!(server.join().unwrap().len(), 2);

        // 3. 已输出正文增量但正常 EOF 且缺少 finish_reason / [DONE] -> 返回错误且不重放
        let (base_url, server) = serve_sequence(vec![MockHttpAction::Full {
            status: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            body: "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"截断\"}}]}\n\n"
                .to_string(),
        }]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(3));
        let mut emitted = String::new();
        let mut retries = 0usize;
        let err = client
            .chat_stream_for(
                "sess-eof-after-delta",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |d| {
                    if let StreamDelta::Text(s) = d {
                        emitted.push_str(s);
                    }
                },
                &mut |_| retries += 1,
            )
            .await
            .unwrap_err();
        assert!(!is_cancelled_error(&err));
        assert_eq!(emitted, "截断");
        assert_eq!(retries, 0);
        assert_eq!(server.join().unwrap().len(), 1);

        // 4. 收到 finish_reason 后省略 [DONE] 正常 EOF -> 兼容并直接返回成功
        let (base_url, server) = serve_sequence(vec![MockHttpAction::Full {
            status: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            body: "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_string(),
        }]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(3));
        let mut retries = 0usize;
        let outcome = client
            .chat_stream_for(
                "sess-eof-finish-reason",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |_| retries += 1,
            )
            .await
            .unwrap();
        assert_eq!(retries, 0);
        let calls = outcome.message.tool_calls.expect("应返回完整工具调用");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(server.join().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn chat_stream_cancels_immediately_during_retry_backoff() {
        let (base_url, server) = serve_sequence(vec![MockHttpAction::Full {
            status: "429 Too Many Requests",
            headers: vec![("Retry-After", "30")],
            body: "rate limit".to_string(),
        }]);
        let client = client_for(base_url);
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            cancel_trigger.cancel();
        });

        let started = Instant::now();
        let mut retries = 0usize;
        let err = client
            .chat_stream_for(
                "sess-cancel-backoff",
                None,
                &[Message::user("hi")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |_| retries += 1,
            )
            .await
            .unwrap_err();

        let elapsed = started.elapsed();
        assert!(is_cancelled_error(&err), "应返回取消哨兵，实际: {err:#}");
        assert!(
            elapsed < Duration::from_secs(2),
            "退避等待应秒断，实际耗时 {elapsed:?}"
        );
        assert_eq!(retries, 1);
        assert_eq!(server.join().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn chat_stream_returns_context_length_exceeded_without_retrying() {
        let (base_url, server) = serve_sequence(vec![MockHttpAction::Full {
            status: "400 Bad Request",
            headers: vec![("Content-Type", "application/json")],
            body: r#"{"error":{"code":"context_length_exceeded","message":"This model's maximum context length is 128000 tokens."}}"#.to_string(),
        }]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(4));
        let cancel = CancellationToken::new();
        let mut retries = 0usize;
        let err = client
            .chat_stream_for(
                "sess-ctx",
                None,
                &[Message::user("very long")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |_| retries += 1,
            )
            .await
            .unwrap_err();

        assert!(is_context_length_exceeded(&err));
        assert_eq!(retries, 0);
        assert_eq!(server.join().unwrap().len(), 1);

        // HTTP 500 携带明确结构化上下文超限错误码时也应直接返回，不得无效重试
        let (base_url, server) = serve_sequence(vec![MockHttpAction::Full {
            status: "500 Internal Server Error",
            headers: vec![("Content-Type", "application/json")],
            body: r#"{"error":{"code":"context_length_exceeded","message":"prompt too long"}}"#
                .to_string(),
        }]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(4));
        let mut retries = 0usize;
        let err = client
            .chat_stream_for(
                "sess-ctx-500",
                None,
                &[Message::user("very long")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |_| retries += 1,
            )
            .await
            .unwrap_err();

        assert!(is_context_length_exceeded(&err));
        assert_eq!(retries, 0);
        assert_eq!(server.join().unwrap().len(), 1);

        // HTTP 500 仅含明确超限文案（无 code/type）时也应直接返回哨兵错误，不得无效重试
        let (base_url, server) = serve_sequence(vec![MockHttpAction::Full {
            status: "500 Internal Server Error",
            headers: vec![("Content-Type", "application/json")],
            body: r#"{"error":{"message":"This model's maximum context length is 8192 tokens. However, you requested 10000 tokens."}}"#
                .to_string(),
        }]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(4));
        let mut retries = 0usize;
        let err = client
            .chat_stream_for(
                "sess-ctx-500-msg",
                None,
                &[Message::user("very long")],
                &[],
                &cancel,
                &mut |_| {},
                &mut |_| retries += 1,
            )
            .await
            .unwrap_err();

        assert!(is_context_length_exceeded(&err));
        assert_eq!(retries, 0);
        assert_eq!(server.join().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn chat_stream_for_supports_concurrent_targets_without_mutating_active_target() {
        use std::sync::{Arc, Barrier};

        let barrier = Arc::new(Barrier::new(2));
        let spawn_server = |reply: &'static str, barrier: Arc<Barrier>| {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = format!("http://{}/v1/chat/completions", listener.local_addr().unwrap());
            let handle = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let req = read_http_request(&mut stream);
                // 等待另一路请求同时到达，证明两路不同目标真正并发在飞
                barrier.wait();
                write_mock_action(&mut stream, sse_text_response(reply));
                req
            });
            (endpoint, handle)
        };

        let (endpoint_a, server_a) = spawn_server("from-a", Arc::clone(&barrier));
        let (endpoint_b, server_b) = spawn_server("from-b", barrier);

        let client = client_for("http://127.0.0.1:1/v1".to_string());
        let original_target = client.active_target();
        let target_a = LlmTarget {
            endpoint: endpoint_a,
            api_key: "sk-a".to_string(),
            model: "model-a".to_string(),
            reasoning_effort: None,
        };
        let target_b = LlmTarget {
            endpoint: endpoint_b,
            api_key: "sk-b".to_string(),
            model: "model-b".to_string(),
            reasoning_effort: Some("high".to_string()),
        };
        let cancel = CancellationToken::new();
        let msgs = [Message::user("hello")];
        let mut on_delta_a = |_d: StreamDelta<'_>| {};
        let mut on_retry_a = |_n: RetryNotice<'_>| {};
        let mut on_delta_b = |_d: StreamDelta<'_>| {};
        let mut on_retry_b = |_n: RetryNotice<'_>| {};

        let (res_a, res_b) = tokio::join!(
            client.chat_stream_for(
                "sub-a",
                Some(&target_a),
                &msgs,
                &[],
                &cancel,
                &mut on_delta_a,
                &mut on_retry_a,
            ),
            client.chat_stream_for(
                "sub-b",
                Some(&target_b),
                &msgs,
                &[],
                &cancel,
                &mut on_delta_b,
                &mut on_retry_b,
            ),
        );

        assert_eq!(res_a.unwrap().message.content.as_deref(), Some("from-a"));
        assert_eq!(res_b.unwrap().message.content.as_deref(), Some("from-b"));
        assert_eq!(client.active_target(), original_target);

        let req_a = server_a.join().unwrap().to_ascii_lowercase();
        let req_b = server_b.join().unwrap().to_ascii_lowercase();
        assert!(req_a.contains("authorization: bearer sk-a"));
        assert!(req_a.contains(r#""model":"model-a""#));
        assert!(req_b.contains("authorization: bearer sk-b"));
        assert!(req_b.contains(r#""model":"model-b""#));
        assert!(req_b.contains(r#""reasoning_effort":"high""#));
    }

    #[test]
    fn session_usage_stats_accumulates_and_computes_cache_hit_rate() {
        let mut stats = SessionUsageStats::default();
        assert_eq!(stats.requests, 0);
        assert_eq!(stats.cache_hit_rate(), None);

        // prompt_tokens 为 0 时缓存命中率仍为 None
        stats.record(&Usage {
            prompt_tokens: 0,
            completion_tokens: 10,
            total_tokens: 10,
            cached_tokens: 0,
        });
        assert_eq!(stats.requests, 1);
        assert_eq!(stats.cache_hit_rate(), None);

        stats.record(&Usage {
            prompt_tokens: 1000,
            completion_tokens: 200,
            total_tokens: 1200,
            cached_tokens: 600,
        });
        stats.record(&Usage {
            prompt_tokens: 3000,
            completion_tokens: 400,
            total_tokens: 3400,
            cached_tokens: 2400,
        });
        assert_eq!(
            stats,
            SessionUsageStats {
                requests: 3,
                prompt_tokens: 4000,
                completion_tokens: 610,
                total_tokens: 4610,
                cached_tokens: 3000,
            }
        );
        let rate = stats.cache_hit_rate().unwrap();
        assert!((rate - 0.75).abs() < 1e-9);

        // 异常网关上报 cached > prompt 时钳制到 1.0
        let mut clamped = SessionUsageStats::default();
        clamped.record(&Usage {
            prompt_tokens: 100,
            completion_tokens: 10,
            total_tokens: 110,
            cached_tokens: 250,
        });
        assert_eq!(clamped.cache_hit_rate(), Some(1.0));
    }

    fn json_chat_response(content: &str) -> MockHttpAction {
        let body = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": content
                }
            }]
        })
        .to_string();
        MockHttpAction::Full {
            status: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            body,
        }
    }

    #[tokio::test]
    async fn chat_once_retries_on_429_retry_after_and_503_and_transient_errors() {
        let cancel = CancellationToken::new();

        // 1. 429 + Retry-After: 1 -> 退避至少 ~900ms 后重试成功
        let (base_url, server) = serve_sequence(vec![
            MockHttpAction::Full {
                status: "429 Too Many Requests",
                headers: vec![("Retry-After", "1")],
                body: r#"{"error":{"message":"rate limited"}}"#.to_string(),
            },
            json_chat_response("429恢复"),
        ]);
        let client = client_for(base_url);
        let started = Instant::now();
        let outcome = client
            .chat_once("sess-once-429", &[Message::user("hi")], &cancel)
            .await
            .unwrap();
        let elapsed = started.elapsed();
        assert_eq!(outcome.message.content.as_deref(), Some("429恢复"));
        assert!(elapsed >= Duration::from_millis(900), "实际耗时 {elapsed:?}");
        assert_eq!(server.join().unwrap().len(), 2);

        // 2. 建连断开 + 503 + 读响应体中断 -> 自动退避重试成功
        let (base_url, server) = serve_sequence(vec![
            MockHttpAction::DropBeforeHeaders,
            MockHttpAction::Full {
                status: "503 Service Unavailable",
                headers: vec![],
                body: "busy".to_string(),
            },
            MockHttpAction::Full {
                status: "500 Internal Server Error",
                headers: vec![],
                body: "boom".to_string(),
            },
            MockHttpAction::Full {
                status: "502 Bad Gateway",
                headers: vec![],
                body: "bad gw".to_string(),
            },
            MockHttpAction::Full {
                status: "529 Overloaded",
                headers: vec![],
                body: "overloaded".to_string(),
            },
            json_chat_response("全部恢复"),
        ]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(5));
        let outcome = client
            .chat_once("sess-once-503", &[Message::user("hi")], &cancel)
            .await
            .unwrap();
        assert_eq!(outcome.message.content.as_deref(), Some("全部恢复"));
        assert_eq!(server.join().unwrap().len(), 6);

        // 3. 200 OK 响应体按声明长度截断导致读响应体失败 -> 自动重试成功
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base_url = format!("http://{}/v1/", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            use std::io::Write;
            let (mut s1, _) = listener.accept().unwrap();
            let _ = read_http_request(&mut s1);
            let partial = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 500\r\nConnection: close\r\n\r\n{\"choices\":[";
            let _ = s1.write_all(partial.as_bytes());
            let _ = s1.flush();
            drop(s1);

            let (mut s2, _) = listener.accept().unwrap();
            let _ = read_http_request(&mut s2);
            write_mock_action(&mut s2, json_chat_response("读体恢复"));
        });
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(2));
        let outcome = client
            .chat_once("sess-once-body", &[Message::user("hi")], &cancel)
            .await
            .unwrap();
        assert_eq!(outcome.message.content.as_deref(), Some("读体恢复"));
        server.join().unwrap();
    }

    #[tokio::test]
    async fn chat_once_cancels_immediately_during_retry_backoff() {
        let (base_url, server) = serve_sequence(vec![MockHttpAction::Full {
            status: "429 Too Many Requests",
            headers: vec![("Retry-After", "30")],
            body: "rate limit".to_string(),
        }]);
        let client = client_for(base_url);
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            cancel_trigger.cancel();
        });

        let started = Instant::now();
        let err = client
            .chat_once("sess-once-cancel", &[Message::user("hi")], &cancel)
            .await
            .unwrap_err();
        let elapsed = started.elapsed();
        assert!(is_cancelled_error(&err), "应返回取消哨兵，实际: {err:#}");
        assert!(
            elapsed < Duration::from_secs(2),
            "退避等待应秒断，实际耗时 {elapsed:?}"
        );
        assert_eq!(server.join().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn parse_chat_response_and_chat_once_classify_context_length_error_payloads() {
        let body_code = r#"{"error":{"code":"context_length_exceeded","message":"This model's maximum context length is 128000 tokens."}}"#;
        let err = parse_chat_response(body_code).unwrap_err();
        assert!(is_context_length_exceeded(&err), "实际错误: {err:#}");

        let body_msg = r#"{"error":{"message":"prompt is too long: 210000 tokens > 200000 maximum"}}"#;
        let err = parse_chat_response(body_msg).unwrap_err();
        assert!(is_context_length_exceeded(&err), "实际错误: {err:#}");

        let body_rate = r#"{"error":{"code":"rate_limit_exceeded","message":"Token limit exceeded for tokens per minute"}}"#;
        let err = parse_chat_response(body_rate).unwrap_err();
        assert!(!is_context_length_exceeded(&err), "不应误判限流为超限: {err:#}");

        // HTTP 200 返回上下文超限 JSON error 时 chat_once 应直接返回 ContextLengthExceeded 且不重试
        let (base_url, server) = serve_sequence(vec![MockHttpAction::Full {
            status: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            body: body_code.to_string(),
        }]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(3));
        let err = client
            .chat_once(
                "sess-once-200-ctx",
                &[Message::user("too long")],
                &CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(is_context_length_exceeded(&err), "实际错误: {err:#}");
        assert_eq!(server.join().unwrap().len(), 1);

        // HTTP 500 携带上下文超限错误码时也不应重试
        let (base_url, server) = serve_sequence(vec![MockHttpAction::Full {
            status: "500 Internal Server Error",
            headers: vec![("Content-Type", "application/json")],
            body: body_code.to_string(),
        }]);
        let client = client_for(base_url).with_retry_policy(fast_retry_policy(3));
        let err = client
            .chat_once(
                "sess-once-500-ctx",
                &[Message::user("too long")],
                &CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(is_context_length_exceeded(&err), "实际错误: {err:#}");
        assert_eq!(server.join().unwrap().len(), 1);
    }
}
