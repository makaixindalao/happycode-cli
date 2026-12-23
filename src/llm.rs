use anyhow::{Context, Result, anyhow, bail};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::pin::pin;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

use crate::config::Config;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// 启动时查询模型列表的总超时；失败会回退默认窗口，因此宁短勿长
const MODELS_TIMEOUT: Duration = Duration::from_secs(3);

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

    async fn chat_once(
        &self,
        session_id: &str,
        messages: &[Message],
        cancel: &CancellationToken,
    ) -> Result<ChatOutcome>;
}

/// OpenAI 兼容协议的极薄 HTTP / SSE 客户端
pub struct OpenAiClient {
    http: reqwest::Client,
    api_key: String,
    endpoint: String,
    models_url: String,
    model: String,
}

impl OpenAiClient {
    pub fn new(config: &Config) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("happycode/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(CONNECT_TIMEOUT)
            .build()
            .context("初始化 HTTP 客户端失败")?;

        Ok(Self {
            http,
            api_key: config.api_key.clone(),
            endpoint: config.chat_completions_url(),
            models_url: config.models_url(),
            model: config.model.clone(),
        })
    }

    /// 从 `GET {base_url}/models` 查询当前模型的上下文窗口与最大输出
    pub async fn fetch_model_limits(&self) -> Result<ModelLimits> {
        let response = self
            .http
            .get(&self.models_url)
            .bearer_auth(&self.api_key)
            .timeout(MODELS_TIMEOUT)
            .send()
            .await
            .context("请求 /models 失败或超时")?;

        let status = response.status();
        if !status.is_success() {
            bail!("/models 返回 {status}");
        }

        let body = response
            .text()
            .await
            .context("读取 /models 响应失败或超时")?;
        parse_model_limits(&body, &self.model)
    }

    fn build_request(
        &self,
        session_id: &str,
        payload: &ChatRequest<'_>,
    ) -> reqwest::RequestBuilder {
        let mut request = self
            .http
            .post(&self.endpoint)
            .bearer_auth(&self.api_key)
            .json(payload);

        // OpenCode Go 规范要求：每个会话携带稳定的 x-opencode-session 以便路由与缓存
        if self.endpoint.contains("opencode.ai") {
            request = request.header("x-opencode-session", session_id);
        }

        request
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
            bail!("LLM 流式接口返回错误: {err}");
        }

        if let Some(delta) = chunk.choices.into_iter().next().and_then(|c| c.delta) {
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
        bail!("LLM 接口返回错误: {err}");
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

/// 从模型列表响应中提取指定模型的容量。
/// 窗口大小不属于 OpenAI 标准字段，目前兼容两种写法：
/// - DeepSeek 官方：`context_window` / `max_output_tokens`
/// - OpenCode Go：`limit.context` / `limit.output`
fn parse_model_limits(body: &str, model: &str) -> Result<ModelLimits> {
    let parsed: Value = serde_json::from_str(body).context("/models 返回的不是合法 JSON")?;
    let entry = parsed["data"]
        .as_array()
        .context("/models 响应中没有模型列表")?
        .iter()
        .find(|item| item["id"] == model)
        .with_context(|| format!("/models 中没有模型 {model}"))?;

    let positive = |value: &Value| value.as_u64().filter(|&n| n > 0);
    let context_window = positive(&entry["context_window"])
        .or_else(|| positive(&entry["limit"]["context"]))
        .with_context(|| format!("/models 未声明 {model} 的窗口大小"))?;
    let max_output = positive(&entry["max_output_tokens"])
        .or_else(|| positive(&entry["limit"]["output"]));

    Ok(ModelLimits {
        context_window,
        max_output,
    })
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

impl LlmClient for OpenAiClient {
    async fn chat_stream(
        &self,
        session_id: &str,
        messages: &[Message],
        tools: &[ToolDefinition],
        cancel: &CancellationToken,
        on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
    ) -> Result<ChatOutcome> {
        if cancel.is_cancelled() {
            return Err(Cancelled.into());
        }

        let payload = ChatRequest {
            model: &self.model,
            messages,
            tools,
            stream: true,
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
        };

        let request = self.build_request(session_id, &payload);
        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Cancelled.into()),
            res = tokio::time::timeout(STREAM_IDLE_TIMEOUT, request.send()) => {
                res.map_err(|_| anyhow!("请求 LLM 接口超时: {}", self.endpoint))?
                    .with_context(|| format!("请求 LLM 接口失败: {}", self.endpoint))?
            }
        };

        let status = response.status();
        if !status.is_success() {
            let body = read_text_cancellable(response, cancel).await?;
            bail!("LLM 接口返回错误 ({status}): {body}");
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
            let body = read_text_cancellable(response, cancel).await?;
            let outcome = parse_chat_response(&body)?;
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
            return Ok(outcome);
        }

        let mut stream = pin!(response.bytes_stream().eventsource());
        let mut accumulator = SseAccumulator::default();

        loop {
            let next_item = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(Cancelled.into()),
                res = tokio::time::timeout(STREAM_IDLE_TIMEOUT, stream.next()) => {
                    res.map_err(|_| anyhow!("等待 LLM 流式响应超时"))?
                }
            };

            let Some(event_result) = next_item else {
                break;
            };

            let event = event_result.context("读取 LLM SSE 事件流失败")?;
            if event.event == "error" {
                bail!("LLM 流式接口返回错误: {}", event.data);
            }
            if accumulator.push_data(&event.data, on_delta)? {
                break;
            }
        }

        Ok(accumulator.finish())
    }

    async fn chat_once(
        &self,
        session_id: &str,
        messages: &[Message],
        cancel: &CancellationToken,
    ) -> Result<ChatOutcome> {
        if cancel.is_cancelled() {
            return Err(Cancelled.into());
        }

        let payload = ChatRequest {
            model: &self.model,
            messages,
            tools: &[],
            stream: false,
            stream_options: None,
        };

        let request = self.build_request(session_id, &payload);
        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Cancelled.into()),
            res = tokio::time::timeout(REQUEST_TIMEOUT, request.send()) => {
                res.map_err(|_| anyhow!("请求 LLM 接口超时: {}", self.endpoint))?
                    .with_context(|| format!("请求 LLM 接口失败: {}", self.endpoint))?
            }
        };

        let status = response.status();
        let body = read_text_cancellable(response, cancel).await?;

        if !status.is_success() {
            bail!("LLM 接口返回错误 ({status}): {body}");
        }

        parse_chat_response(&body)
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
    fn parses_model_limits_from_both_provider_formats() {
        let opencode = r#"{"object":"list","data":[
            {"id":"other","limit":{"context":64000}},
            {"id":"deepseek-v4.1-flash","limit":{"context":1000000,"output":384000}}
        ]}"#;
        assert_eq!(
            parse_model_limits(opencode, "deepseek-v4.1-flash").unwrap(),
            ModelLimits {
                context_window: 1_000_000,
                max_output: Some(384_000),
            }
        );
        assert_eq!(
            parse_model_limits(opencode, "other").unwrap(),
            ModelLimits {
                context_window: 64_000,
                max_output: None,
            }
        );

        let deepseek = r#"{"object":"list","data":[
            {"id":"deepseek-v4-pro","context_window":1048576,"max_output_tokens":393216}
        ]}"#;
        assert_eq!(
            parse_model_limits(deepseek, "deepseek-v4-pro").unwrap(),
            ModelLimits {
                context_window: 1_048_576,
                max_output: Some(393_216),
            }
        );
    }

    #[test]
    fn model_limits_errors_when_window_is_unavailable() {
        // 标准 OpenAI 格式不含窗口字段；0 视为未声明
        let body = r#"{"data":[
            {"id":"plain","object":"model","owned_by":"x"},
            {"id":"zero","limit":{"context":0,"output":0}}
        ]}"#;
        for model in ["plain", "zero", "missing"] {
            assert!(parse_model_limits(body, model).is_err(), "{model}");
        }
        assert!(parse_model_limits(r#"{"error":"nope"}"#, "plain").is_err());
        assert!(parse_model_limits("<html></html>", "plain").is_err());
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
            context_window: None,
            work_dir: std::env::temp_dir(),
            config_path: None,
            project_guide: None,
        })
        .unwrap()
    }

    #[tokio::test]
    async fn fetches_model_limits_over_http() {
        let (base_url, server) = serve_once(
            "200 OK",
            r#"{"data":[{"id":"m1","limit":{"context":500000,"output":8000}}]}"#,
        );
        let limits = client_for(base_url).fetch_model_limits().await.unwrap();
        assert_eq!(limits.context_window, 500_000);
        assert_eq!(limits.max_output, Some(8_000));

        let request = server.join().unwrap().to_ascii_lowercase();
        assert!(request.starts_with("get /v1/models http/1.1"));
        assert!(request.contains("authorization: bearer sk-test"));

        let (base_url, server) = serve_once("404 Not Found", "{}");
        let err = client_for(base_url).fetch_model_limits().await.unwrap_err();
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
}
