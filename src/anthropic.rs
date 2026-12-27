//! 能力层：原生 Anthropic Messages API（`/v1/messages`）请求转换与 SSE 流式解析器。
//!
//! 职责边界：纯协议适配（零网络 I/O、零 `unsafe`），将内部统一 `Message` / `ToolDefinition`
//! 转换为 Anthropic Messages 请求体（含自动 Prompt Cache 断点、扩展思考与原生图片块），
//! 并把 Anthropic SSE 事件流还原为统一的 `ChatOutcome`。

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use serde_json::{Value, json};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::protocol::{
    ChatOutcome, FunctionCall, ImageAttachment, LlmTarget, MAX_IMAGE_ATTACHMENT_BYTES, Message,
    StreamDelta, ThinkingBlock, ToolCall, ToolDefinition, Usage, conclude, encode_base64,
    error_from_stream_payload,
};

/// Anthropic API 版本头
pub(crate) const ANTHROPIC_API_VERSION: &str = "2023-06-01";
/// 默认单次输出上限（未开启思考模式时）
const DEFAULT_MAX_TOKENS: u64 = 16_384;
/// 现代 Claude 4.5+/5+ 默认输出上限
const DEFAULT_MODERN_CEILING: u64 = 64_000;
/// Anthropic 扩展思考最小预算
const MIN_THINKING_BUDGET: u64 = 1_024;
/// 输出上限不高于该阈值时优雅降级，不发送 `thinking`
const MIN_THINKING_CEILING: u64 = 4_096;

/// 根据 `LlmTarget::reasoning_effort` 计算 Anthropic 扩展思考预算
fn thinking_budget(effort: Option<&str>) -> Option<u64> {
    let raw = effort?.trim().to_ascii_lowercase();
    match raw.as_str() {
        "" | "none" | "default" => None,
        "minimal" => Some(1_024),
        "low" => Some(4_096),
        "medium" => Some(10_000),
        "high" => Some(16_384),
        "xhigh" => Some(24_576),
        "max" | "ultra" => Some(32_768),
        _ => Some(10_000),
    }
}

/// 判断是否为 `claude-opus-4` / `claude-opus-4-1` / `claude-opus-4.1` 系列（32K 输出上限）
fn is_claude_opus_4_or_4_1(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("claude-opus-4") else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    if let Some(after_minor) = rest
        .strip_prefix("-0")
        .or_else(|| rest.strip_prefix(".0"))
        .or_else(|| rest.strip_prefix("-1"))
        .or_else(|| rest.strip_prefix(".1"))
    {
        return after_minor.is_empty() || after_minor.starts_with('-');
    }
    if let Some(after_dash) = rest.strip_prefix('-') {
        let seg = after_dash.split('-').next().unwrap_or("");
        return seg == "latest"
            || (seg.len() >= 4 && seg.bytes().all(|b| b.is_ascii_digit()));
    }
    false
}

/// 按模型名推导 Anthropic 单次响应输出上限的安全默认值
fn model_default_max_output(model: &str) -> u64 {
    let name = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .trim()
        .to_ascii_lowercase();
    if name.starts_with("claude-3-5-") || name.starts_with("claude-3.5-") {
        8_192
    } else if name.starts_with("claude-3-7-") || name.starts_with("claude-3.7-") {
        DEFAULT_MODERN_CEILING
    } else if name.starts_with("claude-3-opus")
        || name.starts_with("claude-3-haiku")
        || name.starts_with("claude-3-sonnet")
    {
        4_096
    } else if is_claude_opus_4_or_4_1(&name) {
        32_000
    } else {
        DEFAULT_MODERN_CEILING
    }
}

/// 结合 `target.max_output` 与模型安全上限钳制 `max_tokens` 与扩展思考 `budget_tokens`。
/// 保证：`max_tokens <= ceiling`；若启用思考则 `1024 <= budget_tokens < max_tokens`；
/// 当模型输出上限不足（≤ 4096）时优雅降级不发送 `thinking`。
fn resolve_token_budget(target: &LlmTarget) -> (u64, Option<u64>) {
    let ceiling = target
        .max_output
        .filter(|&n| n > 0)
        .unwrap_or_else(|| model_default_max_output(&target.model));
    let Some(requested_budget) = thinking_budget(target.reasoning_effort.as_deref()) else {
        return (DEFAULT_MAX_TOKENS.min(ceiling), None);
    };
    if ceiling <= MIN_THINKING_CEILING {
        return (DEFAULT_MAX_TOKENS.min(ceiling), None);
    }
    let max_tokens = requested_budget
        .saturating_add(DEFAULT_MAX_TOKENS)
        .min(ceiling);
    let headroom = (max_tokens / 4).clamp(MIN_THINKING_BUDGET, 4_096);
    let max_budget = max_tokens.saturating_sub(headroom);
    if max_budget < MIN_THINKING_BUDGET {
        return (DEFAULT_MAX_TOKENS.min(ceiling), None);
    }
    let budget = requested_budget.clamp(MIN_THINKING_BUDGET, max_budget);
    (max_tokens, Some(budget))
}

fn is_valid_anthropic_tool_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// 在单次请求范围内稳定清洗非法 `tool_use.id` / `tool_result.tool_use_id`，
/// 确保跨协议切换后 `tool_use` 与对应 `tool_result` 配对严格一致且不与既有合法 ID 冲突。
struct ToolIdSanitizer {
    map: HashMap<String, String>,
    used: HashSet<String>,
    counter: usize,
}

impl ToolIdSanitizer {
    fn new(messages: &[Message]) -> Self {
        let mut used = HashSet::new();
        for msg in messages {
            if let Some(calls) = &msg.tool_calls {
                for call in calls {
                    if is_valid_anthropic_tool_id(&call.id) {
                        used.insert(call.id.clone());
                    }
                }
            }
            if let Some(id) = msg.tool_call_id.as_deref()
                && is_valid_anthropic_tool_id(id)
            {
                used.insert(id.to_string());
            }
        }
        Self {
            map: HashMap::new(),
            used,
            counter: 0,
        }
    }

    fn sanitize(&mut self, raw: &str) -> String {
        if is_valid_anthropic_tool_id(raw) {
            return raw.to_string();
        }
        if let Some(existing) = self.map.get(raw) {
            return existing.clone();
        }
        loop {
            self.counter += 1;
            let candidate = format!("toolu_san_{}", self.counter);
            if self.used.insert(candidate.clone()) {
                self.map.insert(raw.to_string(), candidate.clone());
                return candidate;
            }
        }
    }
}

/// 返回图片附件用于降级/错误提示的可读名称
pub(crate) fn image_display_label(img: &ImageAttachment) -> String {
    img.source_path
        .clone()
        .or_else(|| img.stored_path.as_ref().map(|p| p.display().to_string()))
        .unwrap_or_else(|| "image".to_string())
}

/// 解析图片附件的 Base64 载荷：
/// - 优先复用内存中的 `data_base64`；
/// - 若 `data_base64` 为空但存在外置归档 `stored_path`，按需读取并编码；
/// - 若文件缺失、不可读、为空或超限，返回可读的文本降级提示而非 panic。
pub(crate) fn resolve_image_base64(
    img: &ImageAttachment,
) -> std::result::Result<Cow<'_, str>, String> {
    if !img.data_base64.is_empty() {
        return Ok(Cow::Borrowed(img.data_base64.as_str()));
    }
    let label = image_display_label(img);
    let Some(path) = &img.stored_path else {
        return Err(format!("[图片附件不可用: {label}]"));
    };
    if let Ok(meta) = std::fs::metadata(path)
        && meta.len() > MAX_IMAGE_ATTACHMENT_BYTES as u64
    {
        tracing::warn!(
            path = %path.display(),
            size = meta.len(),
            "归档图片附件超过体积上限，回退为文本占位"
        );
        return Err(format!("[图片附件不可用: {label}（体积超限）]"));
    }
    match std::fs::read(path) {
        Ok(bytes) if bytes.is_empty() => Err(format!("[图片附件不可用: {label}（文件为空）]")),
        Ok(bytes) if bytes.len() > MAX_IMAGE_ATTACHMENT_BYTES => {
            Err(format!("[图片附件不可用: {label}（体积超限）]"))
        }
        Ok(bytes) => Ok(Cow::Owned(encode_base64(&bytes))),
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "读取归档图片附件失败，回退为文本占位"
            );
            Err(format!("[图片附件不可用: {label}]"))
        }
    }
}

fn has_valid_thinking_blocks(msg: &Message) -> bool {
    msg.thinking_blocks.iter().any(|tb| match tb {
        ThinkingBlock::Thinking { signature, .. } => !signature.is_empty(),
        ThinkingBlock::RedactedThinking { data } => !data.is_empty(),
    })
}

/// 判断前缀消息序列在 Anthropic 协议下是否满足扩展思考回传约束：
/// - 末尾不能为 `assistant`（Anthropic 禁止 thinking 与 assistant prefill 同用）；
/// - 最近一条 `assistant` 及尾部未完结工具调用链中的所有 `assistant` 必须携带有效的 `thinking_blocks`。
pub(crate) fn prefix_supports_thinking(messages: &[Message]) -> bool {
    let non_system: Vec<&Message> = messages.iter().filter(|m| m.role != "system").collect();
    let Some(last) = non_system.last() else {
        return true;
    };
    if last.role == "assistant" {
        return false;
    }
    let Some(last_assistant_idx) = non_system.iter().rposition(|m| m.role == "assistant") else {
        return true;
    };
    if !has_valid_thinking_blocks(non_system[last_assistant_idx]) {
        return false;
    }
    for msg in non_system[..last_assistant_idx].iter().rev() {
        match msg.role.as_str() {
            "user" => break,
            "assistant" if !has_valid_thinking_blocks(msg) => return false,
            _ => {}
        }
    }
    true
}

/// 将统一消息序列与工具定义转换为 Anthropic `/v1/messages` 请求 JSON
pub(crate) fn build_request_body(
    messages: &[Message],
    tools: &[ToolDefinition],
    target: &LlmTarget,
    stream: bool,
) -> Value {
    let mut system_blocks: Vec<Value> = Vec::new();
    let mut wire_messages: Vec<(String, Vec<Value>)> = Vec::new();
    let mut id_sanitizer = ToolIdSanitizer::new(messages);

    for msg in messages {
        match msg.role.as_str() {
            "system" => {
                if let Some(text) = msg.content.as_deref().filter(|s| !s.is_empty()) {
                    system_blocks.push(json!({
                        "type": "text",
                        "text": text,
                    }));
                }
            }
            "user" => {
                let mut blocks = Vec::new();
                if let Some(text) = msg.content.as_deref().filter(|s| !s.is_empty()) {
                    blocks.push(json!({
                        "type": "text",
                        "text": text,
                    }));
                }
                for img in &msg.images {
                    match resolve_image_base64(img) {
                        Ok(data) => blocks.push(json!({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": img.media_type,
                                "data": data,
                            }
                        })),
                        Err(fallback_text) => blocks.push(json!({
                            "type": "text",
                            "text": fallback_text,
                        })),
                    }
                }
                // Anthropic 禁止空 text 块（""），无文本无图时用单空格兜底保持轮次交替
                if blocks.is_empty() {
                    blocks.push(json!({ "type": "text", "text": " " }));
                }
                push_merged_message(&mut wire_messages, "user", blocks);
            }
            "tool" => {
                let raw_id = msg.tool_call_id.as_deref().unwrap_or("tool_call");
                let tool_use_id = id_sanitizer.sanitize(raw_id);
                let content = msg.content.as_deref().unwrap_or("");
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": content,
                });
                push_merged_message(&mut wire_messages, "user", vec![block]);
            }
            "assistant" => {
                let mut blocks = Vec::new();
                // 扩展思考块必须原样置于 assistant content 数组最前面
                for tb in &msg.thinking_blocks {
                    match tb {
                        ThinkingBlock::Thinking {
                            thinking,
                            signature,
                        } if !signature.is_empty() => {
                            blocks.push(json!({
                                "type": "thinking",
                                "thinking": thinking,
                                "signature": signature,
                            }));
                        }
                        ThinkingBlock::RedactedThinking { data } if !data.is_empty() => {
                            blocks.push(json!({
                                "type": "redacted_thinking",
                                "data": data,
                            }));
                        }
                        _ => {}
                    }
                }
                if let Some(text) = msg.content.as_deref().filter(|s| !s.is_empty()) {
                    blocks.push(json!({
                        "type": "text",
                        "text": text,
                    }));
                }
                if let Some(calls) = &msg.tool_calls {
                    for call in calls {
                        let input = parse_tool_input_object(&call.function.arguments);
                        let id = id_sanitizer.sanitize(&call.id);
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": id,
                            "name": call.function.name,
                            "input": input,
                        }));
                    }
                }
                if !blocks.is_empty() {
                    push_merged_message(&mut wire_messages, "assistant", blocks);
                }
            }
            other => {
                let role = if other == "assistant" {
                    "assistant"
                } else {
                    "user"
                };
                if let Some(text) = msg.content.as_deref().filter(|s| !s.is_empty()) {
                    push_merged_message(
                        &mut wire_messages,
                        role,
                        vec![json!({
                            "type": "text",
                            "text": text,
                        })],
                    );
                }
            }
        }
    }

    // Anthropic 强制要求 messages[0].role == "user"；若开头存在残留 assistant 消息，前置占位 user 块保留后续工具配对
    if wire_messages
        .first()
        .is_some_and(|(role, _)| role != "user")
    {
        wire_messages.insert(
            0,
            (
                "user".to_string(),
                vec![json!({ "type": "text", "text": " " })],
            ),
        );
    }

    // 在冻结的 System Prompt 尾部打 Prompt Cache 断点
    if let Some(last_sys) = system_blocks.last_mut() {
        last_sys["cache_control"] = json!({ "type": "ephemeral" });
    }

    // 在最后一条 user 消息的最后一个块打 Prompt Cache 断点，确保下一轮复用完整历史前缀
    if let Some((_, blocks)) = wire_messages
        .iter_mut()
        .rev()
        .find(|(role, _)| role == "user")
        && let Some(last_block) = blocks.last_mut()
    {
        last_block["cache_control"] = json!({ "type": "ephemeral" });
    }

    let mut anthropic_tools: Vec<Value> = tools
        .iter()
        .map(|def| {
            json!({
                "name": def.function.name,
                "description": def.function.description,
                "input_schema": def.function.parameters,
            })
        })
        .collect();
    if let Some(last_tool) = anthropic_tools.last_mut() {
        last_tool["cache_control"] = json!({ "type": "ephemeral" });
    }

    let messages_json: Vec<Value> = wire_messages
        .into_iter()
        .map(|(role, content)| json!({ "role": role, "content": content }))
        .collect();

    let (max_tokens, budget) = resolve_token_budget(target);

    let mut body = json!({
        "model": target.model,
        "max_tokens": max_tokens,
        "messages": messages_json,
        "stream": stream,
    });
    if !system_blocks.is_empty() {
        body["system"] = Value::Array(system_blocks);
    }
    if !anthropic_tools.is_empty() {
        body["tools"] = Value::Array(anthropic_tools);
    }
    if let Some(budget_tokens) = budget {
        body["thinking"] = json!({
            "type": "enabled",
            "budget_tokens": budget_tokens,
        });
    }
    body
}

/// Anthropic 严格要求 user/assistant 交替出现，合并相邻同角色块
fn push_merged_message(out: &mut Vec<(String, Vec<Value>)>, role: &str, mut blocks: Vec<Value>) {
    if let Some((last_role, last_blocks)) = out.last_mut()
        && last_role == role
    {
        last_blocks.append(&mut blocks);
        return;
    }
    out.push((role.to_string(), blocks));
}

fn parse_tool_input_object(raw_arguments: &str) -> Value {
    match serde_json::from_str::<Value>(raw_arguments) {
        Ok(Value::Object(map)) => Value::Object(map),
        _ => json!({}),
    }
}

#[derive(Debug, Default)]
struct PartialBlock {
    kind: BlockKind,
    id: String,
    name: String,
    arguments: String,
    thinking: String,
    signature: String,
    redacted_data: String,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    #[default]
    Other,
    Text,
    Thinking,
    RedactedThinking,
    ToolUse,
}

#[derive(Debug, Default, Deserialize)]
struct AnthropicRawUsage {
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    output_tokens: Option<u64>,
    #[serde(default)]
    cache_read_input_tokens: Option<u64>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u64>,
}

/// Anthropic Messages SSE 流式聚合器
#[derive(Debug, Default)]
pub(crate) struct AnthropicSseAccumulator {
    content: String,
    reasoning_content: String,
    blocks: BTreeMap<usize, PartialBlock>,
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: u64,
    cache_creation_tokens: u64,
    has_usage: bool,
    pub(crate) finish_reason: Option<String>,
}

impl AnthropicSseAccumulator {
    pub(crate) fn received(&self) -> usize {
        let block_bytes: usize = self
            .blocks
            .values()
            .map(|b| match b.kind {
                BlockKind::ToolUse => b.name.len() + b.arguments.len(),
                BlockKind::Thinking => b.signature.len(),
                BlockKind::RedactedThinking => b.redacted_data.len(),
                BlockKind::Text | BlockKind::Other => 0,
            })
            .sum();
        self.content.len() + self.reasoning_content.len() + block_bytes
    }

    /// 处理单条 Anthropic SSE 事件；收到 `message_stop` 时返回 `Ok(true)`
    pub(crate) fn push_event(
        &mut self,
        event_name: &str,
        data: &str,
        on_delta: &mut impl FnMut(StreamDelta<'_>),
    ) -> Result<bool> {
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        if event_name == "ping" {
            return Ok(false);
        }

        let payload: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("解析 Anthropic SSE JSON 失败，原始分片：{trimmed}"))?;
        let kind = payload
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or(event_name);

        match kind {
            "ping" => Ok(false),
            "error" => {
                let detail = payload
                    .get("error")
                    .map(ToString::to_string)
                    .unwrap_or_else(|| trimmed.to_string());
                Err(error_from_stream_payload(&detail))
            }
            "message_start" => {
                if let Some(usage_val) = payload.pointer("/message/usage")
                    && let Ok(u) = serde_json::from_value::<AnthropicRawUsage>(usage_val.clone())
                {
                    self.merge_usage(&u);
                }
                Ok(false)
            }
            "content_block_start" => {
                let index = payload
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let block = payload.get("content_block").unwrap_or(&Value::Null);
                let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
                let entry = self.blocks.entry(index).or_default();
                match block_type {
                    "text" => {
                        entry.kind = BlockKind::Text;
                        if let Some(t) = block
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            self.content.push_str(t);
                            on_delta(StreamDelta::Text(t));
                        }
                    }
                    "thinking" => {
                        entry.kind = BlockKind::Thinking;
                        if let Some(t) = block
                            .get("thinking")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            entry.thinking.push_str(t);
                            self.reasoning_content.push_str(t);
                            on_delta(StreamDelta::Reasoning(t));
                        }
                        if let Some(sig) = block
                            .get("signature")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            entry.signature.push_str(sig);
                        }
                    }
                    "redacted_thinking" => {
                        entry.kind = BlockKind::RedactedThinking;
                        if let Some(data) = block
                            .get("data")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            entry.redacted_data = data.to_string();
                        }
                    }
                    "tool_use" => {
                        entry.kind = BlockKind::ToolUse;
                        if let Some(id) = block.get("id").and_then(Value::as_str) {
                            entry.id = id.to_string();
                        }
                        if let Some(name) = block.get("name").and_then(Value::as_str) {
                            entry.name = name.to_string();
                        }
                        if let Some(input) = block.get("input").and_then(Value::as_object)
                            && !input.is_empty()
                        {
                            entry.arguments = Value::Object(input.clone()).to_string();
                        }
                    }
                    _ => entry.kind = BlockKind::Other,
                }
                Ok(false)
            }
            "content_block_delta" => {
                let index = payload
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let delta = payload.get("delta").unwrap_or(&Value::Null);
                let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or("");
                match delta_type {
                    "text_delta" => {
                        if let Some(t) = delta
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            self.content.push_str(t);
                            on_delta(StreamDelta::Text(t));
                        }
                    }
                    "thinking_delta" => {
                        if let Some(t) = delta
                            .get("thinking")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            let entry = self.blocks.entry(index).or_default();
                            if entry.kind == BlockKind::Other {
                                entry.kind = BlockKind::Thinking;
                            }
                            entry.thinking.push_str(t);
                            self.reasoning_content.push_str(t);
                            on_delta(StreamDelta::Reasoning(t));
                        }
                    }
                    "signature_delta" => {
                        if let Some(sig) = delta
                            .get("signature")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            let entry = self.blocks.entry(index).or_default();
                            if entry.kind == BlockKind::Other {
                                entry.kind = BlockKind::Thinking;
                            }
                            entry.signature.push_str(sig);
                        }
                    }
                    "input_json_delta" => {
                        if let Some(part) = delta
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            let entry = self.blocks.entry(index).or_default();
                            if entry.kind == BlockKind::Other {
                                entry.kind = BlockKind::ToolUse;
                            }
                            entry.arguments.push_str(part);
                        }
                    }
                    _ => {}
                }
                Ok(false)
            }
            "message_delta" => {
                if let Some(reason) = payload
                    .pointer("/delta/stop_reason")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    self.finish_reason = Some(map_stop_reason(reason).to_string());
                }
                if let Some(usage_val) = payload.get("usage")
                    && let Ok(u) = serde_json::from_value::<AnthropicRawUsage>(usage_val.clone())
                {
                    self.merge_usage(&u);
                }
                Ok(false)
            }
            "message_stop" => Ok(true),
            _ => Ok(false),
        }
    }

    fn merge_usage(&mut self, u: &AnthropicRawUsage) {
        if let Some(v) = u.input_tokens {
            self.input_tokens = self.input_tokens.max(v);
            self.has_usage = true;
        }
        if let Some(v) = u.output_tokens {
            self.output_tokens = self.output_tokens.max(v);
            self.has_usage = true;
        }
        if let Some(v) = u.cache_read_input_tokens {
            self.cache_read_tokens = self.cache_read_tokens.max(v);
            self.has_usage = true;
        }
        if let Some(v) = u.cache_creation_input_tokens {
            self.cache_creation_tokens = self.cache_creation_tokens.max(v);
            self.has_usage = true;
        }
    }

    pub(crate) fn finish(self) -> Result<ChatOutcome> {
        let mut calls = Vec::new();
        let mut thinking_blocks = Vec::new();

        for b in self.blocks.into_values() {
            match b.kind {
                BlockKind::ToolUse => {
                    let arguments = if b.arguments.trim().is_empty() {
                        "{}".to_string()
                    } else {
                        b.arguments
                    };
                    calls.push(ToolCall {
                        id: b.id,
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: b.name,
                            arguments,
                        },
                    });
                }
                BlockKind::Thinking => {
                    if !b.signature.is_empty() {
                        thinking_blocks.push(ThinkingBlock::Thinking {
                            thinking: b.thinking,
                            signature: b.signature,
                        });
                    }
                }
                BlockKind::RedactedThinking => {
                    if !b.redacted_data.is_empty() {
                        thinking_blocks.push(ThinkingBlock::RedactedThinking {
                            data: b.redacted_data,
                        });
                    }
                }
                BlockKind::Text | BlockKind::Other => {}
            }
        }

        let message = Message {
            role: "assistant".to_string(),
            content: (!self.content.is_empty()).then_some(self.content),
            reasoning_content: (!self.reasoning_content.is_empty())
                .then_some(self.reasoning_content),
            thinking_blocks,
            tool_calls: (!calls.is_empty()).then_some(calls),
            tool_call_id: None,
            images: Vec::new(),
        };

        let usage = self.has_usage.then(|| {
            let prompt_tokens = self
                .input_tokens
                .saturating_add(self.cache_read_tokens)
                .saturating_add(self.cache_creation_tokens);
            let completion_tokens = self.output_tokens;
            Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens.saturating_add(completion_tokens),
                cached_tokens: self.cache_read_tokens,
                cache_write_tokens: self.cache_creation_tokens,
            }
        });

        conclude(message, usage, self.finish_reason.as_deref())
    }
}

/// 解析非流式 Anthropic `application/json` 响应体
pub(crate) fn parse_response(body: &str) -> Result<ChatOutcome> {
    let parsed: Value = serde_json::from_str(body)
        .with_context(|| format!("解析 Anthropic 响应 JSON 失败，原始返回：{body}"))?;

    if parsed.get("type").and_then(Value::as_str) == Some("error")
        || parsed.get("error").is_some()
    {
        let detail = parsed
            .get("error")
            .map(ToString::to_string)
            .unwrap_or_else(|| body.to_string());
        return Err(error_from_stream_payload(&detail));
    }

    let blocks = parsed
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("Anthropic 响应中缺少 content 数组"))?;

    let mut text_parts = Vec::new();
    let mut thinking_parts = Vec::new();
    let mut thinking_blocks = Vec::new();
    let mut calls = Vec::new();

    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = block.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    text_parts.push(t);
                }
            }
            Some("thinking") => {
                let thinking = block
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if !thinking.is_empty() {
                    thinking_parts.push(thinking);
                }
                let signature = block
                    .get("signature")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if !signature.is_empty() {
                    thinking_blocks.push(ThinkingBlock::Thinking {
                        thinking: thinking.to_string(),
                        signature: signature.to_string(),
                    });
                }
            }
            Some("redacted_thinking") => {
                if let Some(data) = block
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    thinking_blocks.push(ThinkingBlock::RedactedThinking {
                        data: data.to_string(),
                    });
                }
            }
            Some("tool_use") => {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let arguments = block
                    .get("input")
                    .map(ToString::to_string)
                    .unwrap_or_else(|| "{}".to_string());
                if !name.is_empty() {
                    calls.push(ToolCall {
                        id,
                        kind: "function".to_string(),
                        function: FunctionCall { name, arguments },
                    });
                }
            }
            _ => {}
        }
    }

    let content = text_parts.join("");
    let reasoning = thinking_parts.join("");
    let message = Message {
        role: "assistant".to_string(),
        content: (!content.is_empty()).then_some(content),
        reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
        thinking_blocks,
        tool_calls: (!calls.is_empty()).then_some(calls),
        tool_call_id: None,
        images: Vec::new(),
    };

    let usage = parsed
        .get("usage")
        .and_then(|u| serde_json::from_value::<AnthropicRawUsage>(u.clone()).ok())
        .map(|u| {
            let input = u.input_tokens.unwrap_or(0);
            let cache_read = u.cache_read_input_tokens.unwrap_or(0);
            let cache_create = u.cache_creation_input_tokens.unwrap_or(0);
            let prompt_tokens = input.saturating_add(cache_read).saturating_add(cache_create);
            let completion_tokens = u.output_tokens.unwrap_or(0);
            Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens.saturating_add(completion_tokens),
                cached_tokens: cache_read,
                cache_write_tokens: cache_create,
            }
        });

    let finish_reason = parsed
        .get("stop_reason")
        .and_then(Value::as_str)
        .map(map_stop_reason);

    conclude(message, usage, finish_reason)
}

fn map_stop_reason(reason: &str) -> &'static str {
    match reason.trim() {
        "max_tokens" => "max_tokens",
        "refusal" => "content_filter",
        _ => "stop",
    }
}

/// 由 Anthropic `/messages` 端点推导出对应的 `/models` 端点
pub(crate) fn derive_models_url(endpoint: &str) -> String {
    let trimmed = endpoint.trim_end_matches('/');
    if let Some(base) = trimmed.strip_suffix("/messages") {
        format!("{base}/models")
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/models")
    } else {
        format!("{trimmed}/v1/models")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::ApiProtocol;

    fn sample_target(effort: Option<&str>) -> LlmTarget {
        LlmTarget {
            endpoint: "https://api.anthropic.com/v1/messages".to_string(),
            api_key: "sk-ant-test".to_string(),
            model: "claude-sonnet-4-6".to_string(),
            reasoning_effort: effort.map(str::to_string),
            protocol: ApiProtocol::Anthropic,
            max_output: None,
        }
    }

    #[test]
    fn builds_anthropic_request_with_cache_breakpoints_tools_thinking_and_images() {
        let messages = vec![
            Message::system("系统提示词"),
            Message::user_with_images(
                "看看这张截图",
                vec![ImageAttachment {
                    media_type: "image/png".to_string(),
                    data_base64: "iVBORw0KGgo=".to_string(),
                    source_path: Some("shot.png".to_string()),
                    stored_path: None,
                }],
            ),
            Message {
                role: "assistant".to_string(),
                content: Some("我来读取文件".to_string()),
                reasoning_content: Some("先看入口".to_string()),
                thinking_blocks: vec![
                    ThinkingBlock::Thinking {
                        thinking: "先看入口".to_string(),
                        signature: "sig_001".to_string(),
                    },
                    ThinkingBlock::RedactedThinking {
                        data: "CIPHER_XYZ".to_string(),
                    },
                ],
                tool_calls: Some(vec![ToolCall {
                    id: "toolu_1".to_string(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: "read_file".to_string(),
                        arguments: r#"{"path":"src/main.rs"}"#.to_string(),
                    },
                }]),
                tool_call_id: None,
                images: Vec::new(),
            },
            Message::tool_result("toolu_1", "fn main() {}"),
            Message::tool_result("toolu_2", "extra result"),
        ];
        let tools = vec![ToolDefinition::function(
            "read_file",
            "读取文件",
            json!({"type":"object","properties":{"path":{"type":"string"}}}),
        )];

        let body = build_request_body(&messages, &tools, &sample_target(Some("high")), true);
        assert_eq!(body["model"], "claude-sonnet-4-6");
        assert_eq!(body["stream"], true);
        assert_eq!(body["thinking"]["type"], "enabled");
        assert_eq!(body["thinking"]["budget_tokens"], 16_384);
        assert_eq!(body["max_tokens"], 32_768);
        assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(body["tools"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(body["tools"][0]["input_schema"]["type"], "object");

        // 连续两条 tool_result 必须合并为同一条 user 消息，且断点打在最后一条 user 消息的最后一块
        let wire = body["messages"].as_array().unwrap();
        assert_eq!(wire.len(), 3);
        assert_eq!(wire[0]["role"], "user");
        assert_eq!(wire[0]["content"][1]["type"], "image");
        assert_eq!(wire[0]["content"][1]["source"]["media_type"], "image/png");
        assert!(wire[0]["content"][1].get("cache_control").is_none());

        // assistant 块顺序：thinking -> redacted_thinking -> text -> tool_use
        assert_eq!(wire[1]["role"], "assistant");
        assert_eq!(wire[1]["content"][0]["type"], "thinking");
        assert_eq!(wire[1]["content"][0]["thinking"], "先看入口");
        assert_eq!(wire[1]["content"][0]["signature"], "sig_001");
        assert_eq!(wire[1]["content"][1]["type"], "redacted_thinking");
        assert_eq!(wire[1]["content"][1]["data"], "CIPHER_XYZ");
        assert_eq!(wire[1]["content"][2]["type"], "text");
        assert_eq!(wire[1]["content"][2]["text"], "我来读取文件");
        assert_eq!(wire[1]["content"][3]["type"], "tool_use");
        assert_eq!(wire[1]["content"][3]["input"]["path"], "src/main.rs");

        assert_eq!(wire[2]["role"], "user");
        assert_eq!(wire[2]["content"].as_array().unwrap().len(), 2);
        assert_eq!(wire[2]["content"][0]["type"], "tool_result");
        assert!(wire[2]["content"][0].get("cache_control").is_none());
        assert_eq!(wire[2]["content"][1]["tool_use_id"], "toolu_2");
        assert_eq!(wire[2]["content"][1]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn sse_accumulator_parses_thinking_signatures_redacted_tool_use_and_prevents_zero_usage_overwrite() {
        let mut acc = AnthropicSseAccumulator::default();
        let mut deltas = Vec::new();
        let mut on_delta = |d: StreamDelta<'_>| match d {
            StreamDelta::Reasoning(s) => deltas.push(("thinking", s.to_string())),
            StreamDelta::Text(s) => deltas.push(("text", s.to_string())),
        };

        let events = [
            (
                "message_start",
                r#"{"type":"message_start","message":{"usage":{"input_tokens":120,"cache_read_input_tokens":800,"cache_creation_input_tokens":80}}}"#,
            ),
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":"sig_"}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"先看配置"}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"part2"}}"#,
            ),
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"ENC_BLOB_1"}}"#,
            ),
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"好的，"}}"#,
            ),
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_9","name":"read_file","input":{}}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"\"a.rs\"}"}}"#,
            ),
            (
                "message_delta",
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"input_tokens":0,"output_tokens":45,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}"#,
            ),
            ("message_stop", r#"{"type":"message_stop"}"#),
        ];

        for (ev, data) in events {
            let done = acc.push_event(ev, data, &mut on_delta).unwrap();
            assert_eq!(done, ev == "message_stop");
        }

        assert_eq!(
            deltas,
            vec![
                ("thinking", "先看配置".to_string()),
                ("text", "好的，".to_string()),
            ]
        );
        let outcome = acc.finish().unwrap();
        assert_eq!(outcome.cut, None);
        assert_eq!(outcome.message.content.as_deref(), Some("好的，"));
        assert_eq!(
            outcome.message.reasoning_content.as_deref(),
            Some("先看配置")
        );
        assert_eq!(
            outcome.message.thinking_blocks,
            vec![
                ThinkingBlock::Thinking {
                    thinking: "先看配置".to_string(),
                    signature: "sig_part2".to_string(),
                },
                ThinkingBlock::RedactedThinking {
                    data: "ENC_BLOB_1".to_string(),
                },
            ]
        );
        let calls = outcome.message.tool_calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "toolu_9");
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments, r#"{"path":"a.rs"}"#);

        // message_delta 中的 0 不得覆盖 message_start 的有效统计值
        let usage = outcome.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 1000);
        assert_eq!(usage.completion_tokens, 45);
        assert_eq!(usage.cached_tokens, 800);
        assert_eq!(usage.cache_write_tokens, 80);
    }

    #[test]
    fn parse_response_preserves_thinking_signature_and_redacted_blocks() {
        let body = r#"{
            "content": [
                {"type": "thinking", "thinking": "分析依赖", "signature": "sig_abc"},
                {"type": "redacted_thinking", "data": "CIPHER_999"},
                {"type": "text", "text": "已完成"},
                {"type": "tool_use", "id": "toolu_7", "name": "grep", "input": {"pattern": "foo"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 50, "output_tokens": 12, "cache_read_input_tokens": 200}
        }"#;
        let outcome = parse_response(body).unwrap();
        assert_eq!(outcome.message.content.as_deref(), Some("已完成"));
        assert_eq!(
            outcome.message.reasoning_content.as_deref(),
            Some("分析依赖")
        );
        assert_eq!(
            outcome.message.thinking_blocks,
            vec![
                ThinkingBlock::Thinking {
                    thinking: "分析依赖".to_string(),
                    signature: "sig_abc".to_string(),
                },
                ThinkingBlock::RedactedThinking {
                    data: "CIPHER_999".to_string(),
                },
            ]
        );
        assert_eq!(outcome.message.tool_calls.as_ref().map(Vec::len), Some(1));
        assert_eq!(outcome.usage.unwrap().prompt_tokens, 250);
    }

    #[test]
    fn clamps_max_tokens_and_thinking_budget_per_model_and_target_limit() {
        let msgs = [Message::user("hello")];

        // 1. claude-3-haiku (4096) -> 关闭思考并钳制为 4096
        let mut t = sample_target(Some("high"));
        t.model = "claude-3-haiku-20240307".into();
        let body = build_request_body(&msgs, &[], &t, true);
        assert_eq!(body["max_tokens"], 4_096);
        assert!(body.get("thinking").is_none());

        // 2. claude-3-5-sonnet (8192) 无思考 -> 钳制为 8192；开启 high 思考 -> budget 缩减且 < max_tokens
        t.model = "claude-3-5-sonnet-20241022".into();
        t.reasoning_effort = None;
        let body = build_request_body(&msgs, &[], &t, true);
        assert_eq!(body["max_tokens"], 8_192);
        assert!(body.get("thinking").is_none());

        t.reasoning_effort = Some("high".into());
        let body = build_request_body(&msgs, &[], &t, true);
        assert_eq!(body["max_tokens"], 8_192);
        let budget = body["thinking"]["budget_tokens"].as_u64().unwrap();
        assert!((1_024..8_192).contains(&budget), "budget={budget}");

        // 3. claude-opus-4-1 (32000) + max (32768) -> max_tokens=32000 且 budget < 32000
        t.model = "claude-opus-4-1-20250805".into();
        t.reasoning_effort = Some("max".into());
        let body = build_request_body(&msgs, &[], &t, true);
        assert_eq!(body["max_tokens"], 32_000);
        let budget = body["thinking"]["budget_tokens"].as_u64().unwrap();
        assert!((1_024..32_000).contains(&budget), "budget={budget}");

        // 4. claude-opus-4-6 (64000) + max (32768) -> 49152 与 32768
        t.model = "claude-opus-4-6".into();
        let body = build_request_body(&msgs, &[], &t, true);
        assert_eq!(body["max_tokens"], 49_152);
        assert_eq!(body["thinking"]["budget_tokens"], 32_768);

        // 5. 显式 target.max_output 优先覆盖默认上限
        t.max_output = Some(4_096);
        let body = build_request_body(&msgs, &[], &t, true);
        assert_eq!(body["max_tokens"], 4_096);
        assert!(body.get("thinking").is_none());

        t.max_output = Some(6_000);
        let body = build_request_body(&msgs, &[], &t, true);
        assert_eq!(body["max_tokens"], 6_000);
        let budget = body["thinking"]["budget_tokens"].as_u64().unwrap();
        assert!((1_024..6_000).contains(&budget), "budget={budget}");
    }

    #[test]
    fn sanitizes_tool_ids_avoids_empty_text_blocks_and_ensures_leading_user_message() {
        let messages = vec![
            Message {
                role: "assistant".to_string(),
                content: None,
                reasoning_content: None,
                thinking_blocks: Vec::new(),
                tool_calls: Some(vec![
                    ToolCall {
                        id: "call:bad/id.1".to_string(),
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: "read_file".to_string(),
                            arguments: r#"{"path":"a.rs"}"#.to_string(),
                        },
                    },
                    ToolCall {
                        id: "toolu_san_1".to_string(),
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: "read_file".to_string(),
                            arguments: r#"{"path":"b.rs"}"#.to_string(),
                        },
                    },
                ]),
                tool_call_id: None,
                images: Vec::new(),
            },
            Message::tool_result("call:bad/id.1", "ok-a"),
            Message::tool_result("toolu_san_1", "ok-b"),
            Message::user(""),
        ];

        let body = build_request_body(&messages, &[], &sample_target(None), true);
        let wire = body["messages"].as_array().unwrap();
        // 开头残留 assistant 时必须前置占位 user 消息（非空文本）
        assert_eq!(wire[0]["role"], "user");
        assert_eq!(wire[0]["content"][0]["text"], " ");
        assert_eq!(wire[1]["role"], "assistant");
        // 非法 ID 清洗且不得与既有合法 toolu_san_1 碰撞
        let san_id = wire[1]["content"][0]["id"].as_str().unwrap();
        assert!(is_valid_anthropic_tool_id(san_id));
        assert_ne!(san_id, "toolu_san_1");
        assert_eq!(wire[1]["content"][1]["id"], "toolu_san_1");

        // tool_result 与 tool_use 严格配对，空用户消息使用单空格而非 ""
        assert_eq!(wire[2]["role"], "user");
        assert_eq!(wire[2]["content"][0]["tool_use_id"], san_id);
        assert_eq!(wire[2]["content"][1]["tool_use_id"], "toolu_san_1");
        assert_eq!(wire[2]["content"][2]["type"], "text");
        assert_eq!(wire[2]["content"][2]["text"], " ");
        assert_eq!(wire[2]["content"][2]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn lazy_encodes_stored_path_images_and_falls_back_gracefully_when_missing() {
        let dir = std::env::temp_dir().join(format!(
            "happycode_anthropic_img_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let img_path = dir.join("sample.png");
        let raw_bytes = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3];
        std::fs::write(&img_path, raw_bytes).unwrap();
        let missing_path = dir.join("does_not_exist.png");

        let messages = vec![Message::user_with_images(
            "",
            vec![
                ImageAttachment {
                    media_type: "image/png".to_string(),
                    data_base64: String::new(),
                    source_path: Some("shot.png".to_string()),
                    stored_path: Some(img_path.clone()),
                },
                ImageAttachment {
                    media_type: "image/png".to_string(),
                    data_base64: String::new(),
                    source_path: Some("gone.png".to_string()),
                    stored_path: Some(missing_path),
                },
            ],
        )];

        let body = build_request_body(&messages, &[], &sample_target(None), true);
        let content = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "image");
        assert_eq!(content[0]["source"]["data"], encode_base64(&raw_bytes));
        assert_eq!(content[1]["type"], "text");
        assert!(
            content[1]["text"]
                .as_str()
                .unwrap()
                .contains("[图片附件不可用: gone.png]")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefix_supports_thinking_enforces_anthropic_replay_constraints() {
        let with_thinking = Message {
            role: "assistant".to_string(),
            content: None,
            reasoning_content: Some("thought".to_string()),
            thinking_blocks: vec![ThinkingBlock::Thinking {
                thinking: "thought".to_string(),
                signature: "sig_1".to_string(),
            }],
            tool_calls: None,
            tool_call_id: None,
            images: Vec::new(),
        };
        let without_thinking = Message::assistant("plain");

        // 仅系统/用户消息 -> 允许
        assert!(prefix_supports_thinking(&[
            Message::system("sys"),
            Message::user("hi"),
        ]));
        // 末尾为 assistant（prefill）-> 不允许
        assert!(!prefix_supports_thinking(&[
            Message::user("hi"),
            with_thinking.clone(),
        ]));
        // 最近一条 assistant 无 thinking_blocks -> 不允许
        assert!(!prefix_supports_thinking(&[
            Message::user("hi"),
            without_thinking.clone(),
            Message::user("summarize"),
        ]));
        // 最近一条 assistant 携带有效 thinking_blocks -> 允许
        assert!(prefix_supports_thinking(&[
            Message::user("hi"),
            with_thinking.clone(),
            Message::user("summarize"),
        ]));
        // 同一尾部工具链中存在缺少 thinking_blocks 的 assistant -> 不允许
        assert!(!prefix_supports_thinking(&[
            Message::user("hi"),
            without_thinking,
            Message::tool_result("toolu_1", "r1"),
            with_thinking,
            Message::tool_result("toolu_2", "r2"),
            Message::user("summarize"),
        ]));
    }

    #[test]
    fn derives_anthropic_models_url() {
        assert_eq!(
            derive_models_url("https://api.anthropic.com/v1/messages"),
            "https://api.anthropic.com/v1/models"
        );
        assert_eq!(
            derive_models_url("https://api.anthropic.com/v1"),
            "https://api.anthropic.com/v1/models"
        );
        assert_eq!(
            derive_models_url("https://api.anthropic.com"),
            "https://api.anthropic.com/v1/models"
        );
    }
}
