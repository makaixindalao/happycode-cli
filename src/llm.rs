use anyhow::{Context, Result, anyhow, bail};
use eventsource_stream::{EventStreamError, Eventsource};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::pin::pin;
use std::sync::{PoisonError, RwLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

use crate::models::ModelCatalog;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// 接口多久没有发来任何数据算断线。服务商排队时会持续发送注释行保活，那也算有数据
const IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// 只有保活、迟迟没有内容时最多等多久；略长于 DeepSeek 排队的 10 分钟上限
const SILENCE_TIMEOUT: Duration = Duration::from_secs(12 * 60);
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

/// 模型的一次回复。没有收完或没有内容的回复不会走到这里，而是报错
#[derive(Debug, Clone)]
pub struct ChatOutcome {
    pub message: Message,
    pub usage: Option<Usage>,
    /// 模型没有把话说完的原因；`None` 表示完整
    pub cut: Option<Cut>,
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
    /// 思考等级；`None` 时请求中不携带该字段
    pub reasoning_effort: Option<String>,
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

    /// 不带工具、不需要逐字显示的单次提问
    async fn chat_once(
        &self,
        session_id: &str,
        messages: &[Message],
        cancel: &CancellationToken,
    ) -> Result<ChatOutcome> {
        self.chat_stream(session_id, messages, &[], cancel, &mut |_| {})
            .await
    }

    /// 指定目标的一次性轻请求（用于记忆召回等辅助调用）；`target` 为 `None` 时复用当前模型且不带高思考等级
    async fn chat_once_for(
        &self,
        session_id: &str,
        target: Option<&LlmTarget>,
        messages: &[Message],
        cancel: &CancellationToken,
    ) -> Result<ChatOutcome> {
        let _ = target;
        self.chat_once(session_id, messages, cancel).await
    }

    /// 运行时热切换底层模型、接口地址或 API Key（默认空实现，便于测试桩忽略）
    fn switch_target(&self, _target: LlmTarget) {}

    /// 仅调整当前目标的思考等级；`None` 表示恢复接口默认值
    fn set_reasoning_effort(&self, _effort: Option<String>) {}
}

/// OpenAI 兼容协议的极薄 HTTP / SSE 客户端
pub struct OpenAiClient {
    http: reqwest::Client,
    target: RwLock<LlmTarget>,
}

impl OpenAiClient {
    pub fn new(target: LlmTarget) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("happycode/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(IDLE_TIMEOUT)
            .build()
            .context("初始化 HTTP 客户端失败")?;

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
    stream_options: StreamOptions,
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
    #[serde(default)]
    finish_reason: Option<String>,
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
    /// 模型停下的原因；收到它就说明回复已经完整送达
    finish_reason: Option<String>,
}

impl SseAccumulator {
    /// 已收到多少内容
    fn received(&self) -> usize {
        let calls = self.tool_calls.values().map(|call| call.name.len() + call.arguments.len());
        self.content.len() + self.reasoning_content.len() + calls.sum::<usize>()
    }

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

        let choice = chunk.choices.into_iter().next();
        let (delta, reason) = choice.map_or((None, None), |c| (c.delta, c.finish_reason));
        // 有的服务在每个分片里都带着空的结束原因
        if let Some(reason) = reason.filter(|reason| !reason.trim().is_empty()) {
            self.finish_reason = Some(reason);
        }
        if let Some(delta) = delta {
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

    fn finish(self) -> Result<ChatOutcome> {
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

        let message = Message {
            role: "assistant".to_string(),
            content: non_empty_string(self.content),
            reasoning_content: non_empty_string(self.reasoning_content),
            tool_calls,
            tool_call_id: None,
        };
        conclude(message, self.usage, self.finish_reason.as_deref())
    }
}

/// 判断收到的回复能否使用，两种响应格式共用
fn conclude(
    message: Message,
    usage: Option<Usage>,
    finish_reason: Option<&str>,
) -> Result<ChatOutcome> {
    let cut = match finish_reason.map(str::trim) {
        Some("length" | "max_tokens") => Some(Cut::Length),
        Some("content_filter") => Some(Cut::Filtered),
        Some(reason @ ("error" | "insufficient_system_resource")) => {
            bail!("接口中途停止了回复（{reason}），请重试")
        }
        _ => None,
    };
    let has_text = message.content.as_deref().is_some_and(|text| !text.trim().is_empty());
    if !has_text && message.tool_calls.is_none() {
        match cut {
            Some(cut) => bail!("模型还没有给出回答，就{cut}"),
            None => bail!("模型返回了空回复，请重试"),
        }
    }
    Ok(ChatOutcome { message, usage, cut })
}

fn parse_chat_response(body: &str) -> Result<ChatOutcome> {
    let parsed: ChatResponse = serde_json::from_str(body)
        .with_context(|| format!("解析 LLM 响应 JSON 失败，原始返回：{body}"))?;

    if let Some(err) = parsed.error {
        bail!("LLM 接口返回错误: {err}");
    }

    let choice = parsed.choices.into_iter().next();
    let choice = choice.context("LLM 响应中没有 choices")?;
    let mut message = choice.message;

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

    conclude(message, usage, choice.finish_reason.as_deref())
}

async fn read_text_cancellable(
    response: reqwest::Response,
    cancel: &CancellationToken,
) -> Result<String> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(Cancelled.into()),
        res = tokio::time::timeout(SILENCE_TIMEOUT, response.text()) => {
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

impl OpenAiClient {
    async fn chat_stream_target(
        &self,
        target: &LlmTarget,
        session_id: &str,
        messages: &[Message],
        tools: &[ToolDefinition],
        cancel: &CancellationToken,
        on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
    ) -> Result<ChatOutcome> {
        if cancel.is_cancelled() {
            return Err(Cancelled.into());
        }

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
            stream_options: StreamOptions {
                include_usage: true,
            },
            reasoning_effort: target.reasoning_effort.as_deref(),
        };

        let request = self.build_request(target, session_id, &payload);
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
            res = request.send() => match res {
                Ok(resp) => resp,
                Err(err) => {
                    tracing::warn!(
                        session_id,
                        model = %target.model,
                        endpoint = %target.endpoint,
                        elapsed_ms = elapsed_millis(started_at),
                        error = %err,
                        "LLM 流式请求发送失败"
                    );
                    let what = if err.is_timeout() { "超时" } else { "失败" };
                    return Err(anyhow::Error::new(err)
                        .context(format!("请求 LLM 接口{what}: {}", target.endpoint)));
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
                target,
                status.as_u16(),
                started_at,
                &outcome,
            );
            return Ok(outcome);
        }

        let mut stream = pin!(response.bytes_stream().eventsource());
        let mut accumulator = SseAccumulator::default();
        let mut deadline = tokio::time::Instant::now() + SILENCE_TIMEOUT;

        loop {
            let next = tokio::select! {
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
                next = tokio::time::timeout_at(deadline, stream.next()) => next,
            };
            let failure = match next {
                Ok(Some(Ok(event))) if event.event == "error" => {
                    anyhow!("LLM 流式接口返回错误: {}", event.data)
                }
                Ok(Some(Ok(event))) => {
                    let received = accumulator.received();
                    if accumulator.push_data(&event.data, on_delta)? {
                        break;
                    }
                    // 空的分片只是保活
                    if accumulator.received() > received {
                        deadline = tokio::time::Instant::now() + SILENCE_TIMEOUT;
                    }
                    continue;
                }
                Ok(Some(Err(EventStreamError::Transport(err)))) if err.is_timeout() => {
                    anyhow!("等待 LLM 流式响应超时")
                }
                Ok(Some(Err(err))) => anyhow::Error::new(err).context("读取 LLM SSE 事件流失败"),
                Ok(None) => anyhow!("回答还没有收完，连接就断开了，请重试"),
                Err(_) => anyhow!("等待 LLM 流式响应超时"),
            };
            // 模型已经说完，只差收尾的用量信息或结束标记，不影响回复
            if accumulator.finish_reason.is_some() {
                break;
            }
            tracing::warn!(
                session_id,
                model = %target.model,
                endpoint = %target.endpoint,
                elapsed_ms = elapsed_millis(started_at),
                error = %format!("{failure:#}"),
                "LLM 流式回复没有收完"
            );
            return Err(failure);
        }

        let outcome = accumulator.finish()?;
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
        let target = self.active_target();
        self.chat_stream_target(&target, session_id, messages, tools, cancel, on_delta)
            .await
    }

    async fn chat_once_for(
        &self,
        session_id: &str,
        target: Option<&LlmTarget>,
        messages: &[Message],
        cancel: &CancellationToken,
    ) -> Result<ChatOutcome> {
        let resolved = match target {
            Some(custom) => custom.clone(),
            None => {
                let mut current = self.active_target();
                current.reasoning_effort = None;
                current
            }
        };
        self.chat_stream_target(&resolved, session_id, messages, &[], cancel, &mut |_| {})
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

        let outcome = acc.finish().unwrap();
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

        let outcome = acc.finish().unwrap();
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
                r#"{"choices":[{"delta":{"content":"ok"}}],"usage":{"prompt_tokens":500,"completion_tokens":20,"total_tokens":520,"prompt_cache_hit_tokens":384}}"#,
                &mut noop,
            )
            .unwrap()
        );
        assert!(acc.push_data("[DONE]", &mut noop).unwrap());
        assert_eq!(
            acc.finish().unwrap().usage,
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
                stream_options: StreamOptions { include_usage: true },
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

    #[tokio::test]
    async fn only_replies_that_arrived_whole_are_returned() {
        let ask = |body: &'static str| async move {
            let (base_url, server) = serve_once("200 OK", body);
            let outcome = client_for(base_url)
                .chat_once("s", &[Message::user("q")], &CancellationToken::new())
                .await;
            server.join().unwrap();
            outcome.map(|outcome| outcome.cut).map_err(|err| err.to_string())
        };
        const TEXT: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"半句\"},\"finish_reason\":\"\"}]}\n\n";
        const DONE: &str = "data: [DONE]\n\n";
        macro_rules! end {
            ($reason:literal) => {
                concat!("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"", $reason, "\"}]}\n\n")
            };
        }
        let body = |parts: &[&str]| -> &'static str { parts.concat().leak() };

        // 结束标记与结束原因有其一就算收完；保活的注释行不影响结果
        assert_eq!(ask(body(&[": keep-alive\n\n", TEXT, DONE])).await, Ok(None));
        assert_eq!(ask(body(&[TEXT, end!("stop")])).await, Ok(None));
        assert_eq!(ask(body(&[TEXT, end!("length"), DONE])).await, Ok(Some(Cut::Length)));
        for (parts, reason) in [
            (vec![TEXT], "连接就断开了"),
            (vec![end!("stop"), DONE], "空回复"),
            (vec![end!("length"), DONE], "达到输出长度上限"),
            (vec![TEXT, end!("insufficient_system_resource"), DONE], "中途停止"),
        ] {
            let err = ask(body(&parts)).await.unwrap_err();
            assert!(err.contains(reason), "{err}");
        }
    }

    fn client_for(base_url: String) -> OpenAiClient {
        OpenAiClient::new(LlmTarget {
            endpoint: format!("{}/chat/completions", base_url.trim_end_matches('/')),
            api_key: "sk-test".into(),
            model: "m1".into(),
            reasoning_effort: None,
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
}
