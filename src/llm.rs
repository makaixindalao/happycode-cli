use anyhow::{Context, Result, anyhow, bail};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::pin::pin;
use std::sync::{PoisonError, RwLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

use crate::config::Config;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// 启动时查询模型列表的总超时；失败会回退默认窗口，因此宁短勿长
const MODELS_TIMEOUT: Duration = Duration::from_secs(5);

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

/// 运行时可热切换的 LLM 调用目标（接口地址、凭据与模型名）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmTarget {
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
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

    /// 运行时热切换底层模型、接口地址或 API Key（默认空实现，便于测试桩忽略）
    fn switch_target(&self, _target: LlmTarget) {}
}

/// OpenAI 兼容协议的极薄 HTTP / SSE 客户端
pub struct OpenAiClient {
    http: reqwest::Client,
    target: RwLock<LlmTarget>,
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
        };

        Ok(Self {
            http,
            target: RwLock::new(target),
        })
    }

    /// 读取当前生效的 LLM 目标快照（锁中毒时安全恢复）
    pub fn active_target(&self) -> LlmTarget {
        self.target
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// 从 `GET {base_url}/models` 查询当前模型的上下文窗口与最大输出
    pub async fn fetch_model_limits(&self) -> Result<ModelLimits> {
        let target = self.active_target();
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
        let limits = parse_model_limits(&body, &target.model)?;
        tracing::debug!(
            model = %target.model,
            models_url = %models_url,
            context_window = limits.context_window,
            max_output = limits.max_output,
            "获取模型上下文窗口成功"
        );
        Ok(limits)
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

        let target = self.active_target();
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
        };

        let request = self.build_request(&target, session_id, &payload);
        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                tracing::debug!(
                    session_id,
                    model = %target.model,
                    elapsed_ms = elapsed_millis(started_at),
                    "LLM 流式请求在建立连接阶段被取消"
                );
                return Err(Cancelled.into());
            }
            res = tokio::time::timeout(STREAM_IDLE_TIMEOUT, request.send()) => {
                match res {
                    Ok(Ok(resp)) => resp,
                    Ok(Err(err)) => {
                        tracing::warn!(
                            session_id,
                            model = %target.model,
                            endpoint = %target.endpoint,
                            elapsed_ms = elapsed_millis(started_at),
                            error = %err,
                            "LLM 流式请求发送失败"
                        );
                        return Err(anyhow::Error::new(err).context(format!(
                            "请求 LLM 接口失败: {}",
                            target.endpoint
                        )));
                    }
                    Err(_) => {
                        tracing::warn!(
                            session_id,
                            model = %target.model,
                            endpoint = %target.endpoint,
                            elapsed_ms = elapsed_millis(started_at),
                            "LLM 流式请求超时"
                        );
                        bail!("请求 LLM 接口超时: {}", target.endpoint);
                    }
                }
            }
        };

        let status = response.status();
        tracing::debug!(
            session_id,
            model = %target.model,
            status = status.as_u16(),
            elapsed_ms = elapsed_millis(started_at),
            "收到 LLM 流式响应头"
        );

        if !status.is_success() {
            let body = read_text_cancellable(response, cancel).await?;
            tracing::warn!(
                session_id,
                model = %target.model,
                endpoint = %target.endpoint,
                status = status.as_u16(),
                elapsed_ms = elapsed_millis(started_at),
                "LLM 流式接口返回非成功状态"
            );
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
            tracing::debug!(
                session_id,
                model = %target.model,
                "服务端返回 application/json，回退为非流式解析"
            );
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
            log_chat_outcome(
                "chat_stream",
                session_id,
                &target,
                status.as_u16(),
                started_at,
                &outcome,
            );
            return Ok(outcome);
        }

        let mut stream = pin!(response.bytes_stream().eventsource());
        let mut accumulator = SseAccumulator::default();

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
                    return Err(Cancelled.into());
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
                            bail!("等待 LLM 流式响应超时");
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
                        "读取 LLM SSE 事件流失败"
                    );
                    return Err(anyhow::Error::new(err).context("读取 LLM SSE 事件流失败"));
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
                bail!("LLM 流式接口返回错误: {}", event.data);
            }
            if accumulator.push_data(&event.data, on_delta)? {
                break;
            }
        }

        let outcome = accumulator.finish();
        log_chat_outcome(
            "chat_stream",
            session_id,
            &target,
            status.as_u16(),
            started_at,
            &outcome,
        );
        Ok(outcome)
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

        let target = self.active_target();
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
        };

        let request = self.build_request(&target, session_id, &payload);
        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                tracing::debug!(
                    session_id,
                    model = %target.model,
                    elapsed_ms = elapsed_millis(started_at),
                    "LLM 单次请求被取消"
                );
                return Err(Cancelled.into());
            }
            res = tokio::time::timeout(REQUEST_TIMEOUT, request.send()) => {
                match res {
                    Ok(Ok(resp)) => resp,
                    Ok(Err(err)) => {
                        tracing::warn!(
                            session_id,
                            model = %target.model,
                            endpoint = %target.endpoint,
                            elapsed_ms = elapsed_millis(started_at),
                            error = %err,
                            "LLM 单次请求发送失败"
                        );
                        return Err(anyhow::Error::new(err).context(format!(
                            "请求 LLM 接口失败: {}",
                            target.endpoint
                        )));
                    }
                    Err(_) => {
                        tracing::warn!(
                            session_id,
                            model = %target.model,
                            endpoint = %target.endpoint,
                            elapsed_ms = elapsed_millis(started_at),
                            "LLM 单次请求超时"
                        );
                        bail!("请求 LLM 接口超时: {}", target.endpoint);
                    }
                }
            }
        };

        let status = response.status();
        tracing::debug!(
            session_id,
            model = %target.model,
            status = status.as_u16(),
            elapsed_ms = elapsed_millis(started_at),
            "收到 LLM 单次响应头"
        );

        let body = read_text_cancellable(response, cancel).await?;

        if !status.is_success() {
            tracing::warn!(
                session_id,
                model = %target.model,
                endpoint = %target.endpoint,
                status = status.as_u16(),
                elapsed_ms = elapsed_millis(started_at),
                "LLM 单次接口返回非成功状态"
            );
            bail!("LLM 接口返回错误 ({status}): {body}");
        }

        let outcome = parse_chat_response(&body)?;
        log_chat_outcome(
            "chat_once",
            session_id,
            &target,
            status.as_u16(),
            started_at,
            &outcome,
        );
        Ok(outcome)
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
            models: BTreeMap::new(),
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

    #[test]
    fn switch_target_atomically_updates_model_and_endpoint() {
        let client = client_for("https://api.deepseek.com/v1/".to_string());
        assert_eq!(
            client.active_target(),
            LlmTarget {
                endpoint: "https://api.deepseek.com/v1/chat/completions".to_string(),
                api_key: "sk-test".to_string(),
                model: "m1".to_string(),
            }
        );

        let updated = LlmTarget {
            endpoint: "https://opencode.ai/zen/go/v1/chat/completions".to_string(),
            api_key: "sk-new".to_string(),
            model: "deepseek-reasoner".to_string(),
        };
        client.switch_target(updated.clone());

        assert_eq!(client.active_target(), updated);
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
        });

        let limits = client.fetch_model_limits().await.unwrap();
        assert_eq!(limits.context_window, 256_000);
        assert_eq!(limits.max_output, Some(16_000));

        let request = server.join().unwrap().to_ascii_lowercase();
        assert!(request.starts_with("get /v1/models http/1.1"));
        assert!(request.contains("authorization: bearer sk-switched"));
    }
}
