use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::Duration;

use crate::config::Config;

/// 对话消息（OpenAI Chat Completions 兼容协议，适用于 DeepSeek 等主流接口）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// 兼容 DeepSeek 思考模型（deepseek-reasoner）在多轮工具调用中需回传的推理字段
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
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
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// 【能力层抽象】将模型调用抽成 trait，便于后续替换模型或做离线单元测试
#[allow(async_fn_in_trait)]
pub trait LlmClient {
    async fn chat(
        &self,
        session_id: &str,
        messages: &[Message],
        tools: &[ToolDefinition],
    ) -> Result<Message>;
}

/// OpenAI 兼容协议的极薄 HTTP 客户端（M1 先用普通 JSON，M3 升级 SSE 流式）
pub struct OpenAiClient {
    http: reqwest::Client,
    api_key: String,
    endpoint: String,
    model: String,
}

impl OpenAiClient {
    pub fn new(config: &Config) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("happycode/", env!("CARGO_PKG_VERSION")))
            .timeout(Duration::from_secs(120))
            .build()
            .context("初始化 HTTP 客户端失败")?;

        Ok(Self {
            http,
            api_key: config.api_key.clone(),
            endpoint: config.chat_completions_url(),
            model: config.model.clone(),
        })
    }
}

fn slice_is_empty<T>(slice: &[T]) -> bool {
    slice.is_empty()
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    #[serde(skip_serializing_if = "slice_is_empty")]
    tools: &'a [ToolDefinition],
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

impl LlmClient for OpenAiClient {
    async fn chat(
        &self,
        session_id: &str,
        messages: &[Message],
        tools: &[ToolDefinition],
    ) -> Result<Message> {
        let payload = ChatRequest {
            model: &self.model,
            messages,
            tools,
        };

        let mut request = self
            .http
            .post(&self.endpoint)
            .bearer_auth(&self.api_key)
            .json(&payload);

        // OpenCode Go 规范要求：每个会话携带稳定的 x-opencode-session 以便路由与缓存
        if self.endpoint.contains("opencode.ai") {
            request = request.header("x-opencode-session", session_id);
        }

        let response = request
            .send()
            .await
            .with_context(|| format!("请求 LLM 接口失败: {}", self.endpoint))?;

        let status = response.status();
        let body = response.text().await.context("读取 LLM 响应体失败")?;

        if !status.is_success() {
            bail!("LLM 接口返回错误 ({status}): {body}");
        }

        let parsed: ChatResponse = serde_json::from_str(&body)
            .with_context(|| format!("解析 LLM 响应 JSON 失败，原始返回：{body}"))?;

        let mut message = parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message)
            .context("LLM 响应中没有 choices")?;

        // 归一化：某些兼容接口在无工具调用时会返回空数组 []，统一收口为 None
        if message.tool_calls.as_ref().is_some_and(Vec::is_empty) {
            message.tool_calls = None;
        }

        Ok(message)
    }
}
