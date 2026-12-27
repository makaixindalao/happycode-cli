//! 双层上下文压缩引擎（M3.5）：
//! - 第一层（零 LLM 成本）：批量折叠早期大型工具输出（`prune_old_tool_outputs`）
//! - 第二层（结构化交接压缩）：安全边界切分 + 代码级文件追踪 + 用户原始意图保留（短消息全文、大粘贴 Head/Tail 折叠并附归档路径）+ 6 段式增量 LLM 摘要

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::ops::Range;
use std::path::PathBuf;

use serde_json::Value;

use crate::llm::{Message, ModelLimits, ToolCall};

/// 第一层（工具输出折叠）的参考上下文占比水位（常规阶段为保护前缀缓存不主动触发，仅保留水位计算与测试校验）
#[cfg_attr(not(test), allow(dead_code))]
pub const PRUNE_TRIGGER_RATIO: f64 = 0.60;
/// 触发第二层（自动结构化压缩）的上下文占比阈值
pub const AUTO_COMPACT_TRIGGER_RATIO: f64 = 0.80;
/// 为模型输出预留的空间占窗口的上限。
/// 部分模型声明的最大输出等于整个窗口，若全额预留，水位会降到 0 而每步都触发压缩
pub const MAX_OUTPUT_RESERVE_RATIO: f64 = 0.50;
/// 第一层折叠时，从末尾往前保护的最近上下文 token 预算
pub const PROTECT_RECENT_TOOL_TOKENS: u64 = 20_000;
/// 第二层压缩时，原样保留的最近对话 token 预算
const KEEP_RECENT_TOKENS: u64 = 16_000;
/// 手动 `/compact` 时原样保留的最近内容占当前新增对话体积的上限比例（1/4）
const MANUAL_KEEP_RECENT_DIVISOR: u64 = 4;
/// 6 段式结构化摘要的固定二级标题（同时供系统提示词与最小摘要开销下界估算共用单一真值源）
const SUMMARY_SECTION_HEADINGS: &str = "\
## 1. 用户核心目标与硬约束\n\
## 2. 关键技术决策\n\
## 3. 文件与代码改动摘要\n\
## 4. 遇到的报错、根因与已避开的坑\n\
## 5. 当前进度与验证状态\n\
## 6. 下一步待办";
/// 扣除 6 段固定标题外，合法有效摘要正文至少应预留的实质内容空间（token）
const MIN_SUMMARY_CONTENT_HEADROOM: u64 = 32;
/// 单条用户消息全文原样保留的最大字符数
pub const USER_INTENT_SINGLE_MAX_CHARS: usize = 800;
/// 超长用户粘贴保留的头部字符数
pub const USER_INTENT_HEAD_CHARS: usize = 400;
/// 超长用户粘贴保留的尾部字符数
pub const USER_INTENT_TAIL_CHARS: usize = 400;
/// 历史用户意图区块总字节预算上限
pub const USER_INTENT_TOTAL_MAX_BYTES: usize = 16 * 1024;
/// 压缩摘要消息的固定首行标识
pub const COMPACTION_SUMMARY_HEADER: &str = "[历史对话压缩摘要]";
/// 压缩摘要后配对插入的助手确认文本
pub const COMPACTION_ACK_TEXT: &str = "已同步历史上下文，准备继续。";

const PRUNED_TOOL_PREFIX: &str = "[早期工具输出已折叠";
const PRUNE_MIN_TOOL_BYTES: usize = 500;
const MESSAGE_OVERHEAD_TOKENS: u64 = 8;
const SUMMARY_PROMPT_TOOL_MAX_BYTES: usize = 1500;
const SUMMARY_PROMPT_TEXT_MAX_BYTES: usize = 6000;

/// 第一层工具输出批量折叠统计
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PruneStats {
    pub pruned_count: usize,
    pub saved_chars: usize,
}

/// 代码级文件操作追踪结果（跨多轮压缩累积）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileTracker {
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
}

/// 第二层压缩的预处理计划（准备发送给 LLM 生成摘要）
#[derive(Debug, Clone)]
pub struct CompactionPlan {
    pub cut_index: usize,
    /// 切分点之前仍要原样保留的用户提问
    pub carried: Vec<usize>,
    /// 独立兜底摘要请求（用于 Emergency 超限场景或前缀复用回退）
    pub summary_request_messages: Vec<Message>,
    /// 复用主会话热前缀（`messages[..cut_index]` + 冻结 `tools`）时追加的尾部摘要指令，最大化 KV 缓存命中
    pub prefix_summary_prompt: String,
    pub user_intents_block: String,
    pub files: FileTracker,
    pub old_message_count: usize,
    /// 即将被摘要替换掉的旧消息总估算 token 数
    pub old_tokens: u64,
}

impl CompactionPlan {
    /// 不含 LLM 摘要正文时，新摘要消息（固定头 + 元数据 XML）与确认消息的最小固定 token 开销
    pub fn min_compacted_tokens(&self) -> u64 {
        min_compacted_tokens_from_parts(&self.user_intents_block, &self.files)
    }

    /// 扣除固定元数据开销后，留给 LLM 摘要正文的最大不膨胀预算（token）
    pub fn body_budget_tokens(&self) -> u64 {
        self.old_tokens.saturating_sub(self.min_compacted_tokens())
    }

    /// 结合固定元数据与 6 段强制标题模板下界，判断本次压缩是否存在净减小上下文的可能；
    /// 若待压缩旧消息连固定元数据加上最小合法 6 段摘要骨架都不及，则无需浪费一次摘要请求。
    pub fn can_possibly_shrink(&self) -> bool {
        self.body_budget_tokens() > min_summary_body_tokens()
    }
}

/// 统一计算不含摘要正文时的固定元数据与确认消息开销（供计划构建与 `CompactionPlan` 共用单一真值源）
fn min_compacted_tokens_from_parts(user_intents_block: &str, files: &FileTracker) -> u64 {
    let (summary_skeleton, ack) = build_summary_messages_from_parts("", user_intents_block, files);
    estimate_message_tokens(&summary_skeleton).saturating_add(estimate_message_tokens(&ack))
}

/// 按强制 6 段式模板计算最小合法摘要正文开销（固定标题骨架 + 最低实质内容余量）
fn min_summary_body_tokens() -> u64 {
    estimate_text_tokens(SUMMARY_SECTION_HEADINGS).saturating_add(MIN_SUMMARY_CONTENT_HEADROOM)
}

/// 第二层压缩的最终落盘/回填结果
#[derive(Debug, Clone)]
pub struct CompactionResult {
    pub summary_message: Message,
    pub ack_message: Message,
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
    pub before_tokens: u64,
    pub after_tokens: u64,
    pub summarized_count: usize,
    pub kept_count: usize,
}

/// 上下文压缩执行结果
#[derive(Debug, Clone)]
pub enum CompactionOutcome {
    /// 已成功压缩并替换历史
    Compacted(Box<CompactionResult>),
    /// 没有可压缩的新消息，或待压缩内容过短（未发起摘要请求）
    NothingToCompact,
    /// 已生成摘要，但压缩后体积未减小，已保留原历史不变
    SkippedNoGain {
        before_tokens: u64,
        after_tokens: u64,
    },
}

impl CompactionOutcome {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn into_compacted(self) -> Option<CompactionResult> {
        match self {
            Self::Compacted(result) => Some(*result),
            Self::NothingToCompact | Self::SkippedNoGain { .. } => None,
        }
    }
}

/// 第二层自动压缩的触发水位：取「窗口 × 80%」与「窗口 − 输出预留」中较小者
pub fn auto_compact_threshold(limits: ModelLimits) -> u64 {
    let window = limits.context_window as f64;
    let reserve = (limits.max_output.unwrap_or(0) as f64).min(window * MAX_OUTPUT_RESERVE_RATIO);
    (window * AUTO_COMPACT_TRIGGER_RATIO)
        .min(window - reserve)
        .round() as u64
}

/// 压缩后原样保留多少最近内容；窗口小时相应减少，否则压缩完仍在触发水位附近
pub fn keep_recent_tokens(limits: ModelLimits) -> u64 {
    KEEP_RECENT_TOKENS.min(auto_compact_threshold(limits) / 2)
}

/// 手动 `/compact` 的最近保留预算：
/// 仅对前序摘要对之后的**新增对话**体积自适应缩放到最多 1/4（且不超过自动压缩保留上限），
/// 避免中短对话沿用 16k 固定预算，也避免二次增量压缩被旧摘要体量撑大保留预算。
pub fn manual_keep_recent_tokens(messages: &[Message], limits: ModelLimits) -> u64 {
    let fresh = fresh_start_index(messages);
    let new_tokens: u64 = messages
        .get(fresh..)
        .map_or(0, |rest| rest.iter().map(estimate_message_tokens).sum());
    keep_recent_tokens(limits).min(new_tokens / MANUAL_KEEP_RECENT_DIVISOR)
}

/// 第一层工具输出折叠的参考水位（随压缩水位等比下调；常规阶段为保护前缀缓存不在此水位原地篡改历史）
#[cfg_attr(not(test), allow(dead_code))]
pub fn prune_threshold(limits: ModelLimits) -> u64 {
    let compact_at = auto_compact_threshold(limits) as f64;
    (compact_at * PRUNE_TRIGGER_RATIO / AUTO_COMPACT_TRIGGER_RATIO).round() as u64
}

/// 判断一条消息是否为历史压缩摘要消息
pub fn is_compaction_summary(msg: &Message) -> bool {
    msg.role == "user"
        && msg
            .content
            .as_deref()
            .is_some_and(|c| c.trim_start().starts_with(COMPACTION_SUMMARY_HEADER))
}

/// 判断一条消息是否为压缩摘要后配对插入的系统确认消息
pub fn is_compaction_ack(msg: &Message) -> bool {
    msg.role == "assistant"
        && msg.content.as_deref() == Some(COMPACTION_ACK_TEXT)
        && msg.tool_calls.is_none()
        && msg.reasoning_content.is_none()
}

/// 判断含 system prompt 的完整消息列表开头是否存在系统生成的 `[summary, ack]` 压缩对。
/// 必须同时校验索引 1 的摘要头与索引 2 的精确助手确认消息，避免用户自行粘贴以
/// `[历史对话压缩摘要]` 开头的提问后将真实助手回复误判为系统 ACK。
pub fn has_leading_compaction_pair(messages: &[Message]) -> bool {
    matches!(
        (messages.get(1), messages.get(2)),
        (Some(summary), Some(ack)) if is_compaction_summary(summary) && is_compaction_ack(ack)
    )
}

/// 返回前序压缩摘要对之后第一条新增消息的下标（存在有效摘要对时为 3，否则为 1）
fn fresh_start_index(messages: &[Message]) -> usize {
    if has_leading_compaction_pair(messages) {
        3
    } else {
        1
    }
}

/// CJK 感知的轻量级 token 估算：
/// - 非 ASCII 字符按约 0.67 token/字（略偏保守，`non_ascii * 2 / 3 + 1`）
/// - ASCII 字符按约 4 字节/token（向上取整）
pub fn estimate_text_tokens(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }

    let mut ascii_count: u64 = 0;
    let mut non_ascii_count: u64 = 0;
    for ch in text.chars() {
        if ch.is_ascii() {
            ascii_count += 1;
        } else {
            non_ascii_count += 1;
        }
    }

    let ascii_tokens = ascii_count.div_ceil(4);
    let non_ascii_tokens = if non_ascii_count > 0 {
        non_ascii_count.saturating_mul(2) / 3 + 1
    } else {
        0
    };
    ascii_tokens.saturating_add(non_ascii_tokens)
}

/// 估算单条消息的 token 数（含正文、推理内容、工具调用参数、图片附件及固定协议开销）
pub fn estimate_message_tokens(msg: &Message) -> u64 {
    /// 单张图片附件按保守视觉分片开销折算约 1600 tokens
    const IMAGE_ATTACHMENT_EST_TOKENS: u64 = 1_600;
    let mut tokens = MESSAGE_OVERHEAD_TOKENS;
    if let Some(content) = &msg.content {
        tokens = tokens.saturating_add(estimate_text_tokens(content));
    }
    if let Some(reasoning) = &msg.reasoning_content {
        tokens = tokens.saturating_add(estimate_text_tokens(reasoning));
    }
    if let Some(tool_calls) = &msg.tool_calls {
        for call in tool_calls {
            tokens = tokens.saturating_add(estimate_text_tokens(&call.function.name));
            tokens = tokens.saturating_add(estimate_text_tokens(&call.function.arguments));
        }
    }
    tokens = tokens.saturating_add(
        (msg.images.len() as u64).saturating_mul(IMAGE_ATTACHMENT_EST_TOKENS),
    );
    tokens
}

/// 估算整组对话消息的总 token 数
pub fn estimate_messages_tokens(messages: &[Message]) -> u64 {
    messages.iter().map(estimate_message_tokens).sum()
}

/// 第一层压缩：从后向前保护最近 `protect_recent_tokens` 上下文，
/// 超出保护窗口的早期大型 `role == "tool"` 输出（> 500 字节）替换为紧凑占位符。
/// 绝不修改索引 0 的 system prompt。
pub fn prune_old_tool_outputs(messages: &mut [Message], protect_recent_tokens: u64) -> PruneStats {
    if messages.len() <= 1 {
        return PruneStats::default();
    }

    let mut stats = PruneStats::default();
    let mut accumulated_tokens: u64 = 0;

    for msg in messages.iter_mut().skip(1).rev() {
        let msg_tokens = estimate_message_tokens(msg);
        let outside_protected = accumulated_tokens > protect_recent_tokens;
        accumulated_tokens = accumulated_tokens.saturating_add(msg_tokens);

        if !outside_protected || msg.role != "tool" {
            continue;
        }

        let Some(content) = msg.content.as_deref() else {
            continue;
        };
        let orig_len = content.len();
        if orig_len <= PRUNE_MIN_TOOL_BYTES || content.starts_with(PRUNED_TOOL_PREFIX) {
            continue;
        }

        let orig_chars = content.chars().count();
        let placeholder = format!(
            "{PRUNED_TOOL_PREFIX}，原长 {orig_len} 字节；如需核对请重新调用对应工具]"
        );
        let new_chars = placeholder.chars().count();

        msg.content = Some(placeholder);
        stats.pruned_count += 1;
        stats.saved_chars += orig_chars.saturating_sub(new_chars);
    }

    stats
}

/// 选择切分点：之前的消息压缩成摘要，从它开始原样保留。
/// 历史以「一步」为单位（模型的回复连同全部工具结果），因此工具结果以外的位置都可以切分。
/// 留下的内容（连同要带回的提问）在预算内时，保留尽可能多的最近内容；都放不下时，取留下最少的位置。
/// 若前序摘要之后存在可压缩的新内容但无内部轮次切点，手动模式压缩全部历史，自动模式返回 `None`；
/// 若没有任何可压缩的新内容，两者均返回 `None`。
#[cfg_attr(not(test), allow(dead_code))]
pub fn find_cut_point(messages: &[Message], keep_recent_tokens: u64, manual: bool) -> Option<usize> {
    find_cut_point_up_to(messages, keep_recent_tokens, manual, None)
}

/// 同 [`find_cut_point`]，额外允许指定 `max_cut_index` 以保护未完成首步的消息边界不被摘要吸收。
pub fn find_cut_point_up_to(
    messages: &[Message],
    keep_recent_tokens: u64,
    manual: bool,
    max_cut_index: Option<usize>,
) -> Option<usize> {
    // 开头是系统提示词，以及上一次压缩留下的摘要与配对确认
    let has_prior_pair = has_leading_compaction_pair(messages);
    let fresh = if has_prior_pair { 3 } else { 1 };
    let upper = max_cut_index.map_or(messages.len(), |m| m.min(messages.len()));
    let mut tail_tokens: u64 = messages
        .get(upper..)
        .map_or(0, |tail| tail.iter().map(estimate_message_tokens).sum());
    let mut cut = None;
    let mut turn_cut = None;
    // 切分后不能多于这个数：预算；都放不下时为目前最少的
    let mut limit = u64::MAX;
    let mut turn_limit = u64::MAX;
    let top = if max_cut_index.is_some() && upper < messages.len() {
        upper + 1
    } else {
        upper
    };
    for at in (fresh..top).rev() {
        if at < upper {
            tail_tokens = tail_tokens.saturating_add(estimate_message_tokens(&messages[at]));
        }
        // 自动与超限急救（`!manual`）严格遵守 `limit` 预算即停，避免为追逐更早的 `turn_cut`
        // 越过未完结的超大工具步骤；仅手动模式允许继续回扫到最后一个干净轮次边界。
        if tail_tokens > limit && (!manual || tail_tokens > turn_limit) {
            break;
        }
        let carried = questions_before(messages, at);
        // 除了要带回的提问之外没有别的内容，切在这里就什么也压缩不了
        if messages[at].role == "tool" || at - fresh <= carried.len() {
            continue;
        }
        let is_clean_turn_boundary = at < messages.len()
            && messages[at].role == "user"
            && !(at == 1 && has_prior_pair)
            && carried.is_empty();
        let carried = carried.iter().map(|&at| estimate_message_tokens(&messages[at]));
        let kept = carried.fold(tail_tokens, u64::saturating_add);
        if is_clean_turn_boundary && kept <= turn_limit {
            turn_cut = Some(at);
            turn_limit = kept.max(keep_recent_tokens);
        }
        if kept <= limit {
            cut = Some(at);
            limit = kept.max(keep_recent_tokens);
        }
    }
    // 手动压缩始终优先切在干净的用户轮次边界；若仅剩一轮新对话则压缩整轮，
    // 若自上次压缩后没有任何可压缩的新消息（扣除 carried 提问后为 0）则不再重复压缩。
    if manual && max_cut_index.is_none() {
        if let Some(at) = turn_cut {
            return Some(at);
        }
        return has_compressible_full_history(messages).then_some(messages.len());
    }
    // 超限兜底压缩在预算内优先选择干净的用户轮次边界，避免切在工具轮中间重放旧提问或吞掉最近轮次快照；
    // 常规预算驱动的自动压缩保留步边界策略，全部内容都在预算之内时不必切分
    if max_cut_index.is_some()
        && let Some(at) = turn_cut
    {
        return Some(at);
    }
    cut.filter(|_| max_cut_index.is_some() || tail_tokens > keep_recent_tokens)
}

/// 判断整段历史在扣除前序摘要对与末尾未完结轮次待带回提问后，是否还存在可压缩的新消息
fn has_compressible_full_history(messages: &[Message]) -> bool {
    let fresh = fresh_start_index(messages);
    if messages.len() <= fresh {
        return false;
    }
    let carried = questions_before(messages, messages.len());
    messages.len() - fresh > carried.len()
}

/// 切分点所在这一轮里、切分点之前的用户内容。它们说明后面的步骤在做什么，要原样保留
fn questions_before(messages: &[Message], cut: usize) -> Vec<usize> {
    let has_prior_pair = has_leading_compaction_pair(messages);
    let ends_turn = |message: &Message| message.role == "assistant" && message.tool_calls.is_none();
    let start = messages[..cut].iter().rposition(ends_turn).map_or(1, |at| at + 1);
    (start..cut)
        .filter(|&at| messages[at].role == "user" && !(at == 1 && has_prior_pair))
        .collect()
}

/// 每个工具调用与它的结果。有的接口会重复使用调用 ID：不同步骤的分开配对，同一步里的按先后对应
pub fn tool_results(messages: &[Message]) -> impl Iterator<Item = (&ToolCall, &str)> {
    messages.iter().enumerate().flat_map(move |(at, message)| {
        let results = &messages[at + 1..];
        let end = results.iter().position(|result| result.role != "tool");
        let results = &results[..end.unwrap_or(results.len())];
        let calls = message.tool_calls.as_deref().unwrap_or_default();
        calls.iter().enumerate().filter_map(move |(nth, call)| {
            let earlier = calls[..nth].iter().filter(|other| other.id == call.id).count();
            let is_result = |result: &&Message| result.tool_call_id.as_deref() == Some(&call.id);
            let result = results.iter().filter(is_result).nth(earlier)?;
            Some((call, result.content.as_deref().unwrap_or("")))
        })
    })
}

/// 从历史消息中代码级提取读/写文件清单（扫描工具调用参数，并合并先前压缩摘要中的文件记录）
#[cfg_attr(not(test), allow(dead_code))]
pub fn extract_file_operations(messages: &[Message]) -> FileTracker {
    extract_file_operations_inner(messages, true)
}

fn extract_file_operations_inner(messages: &[Message], inherit_prior_summary: bool) -> FileTracker {
    let mut read_set: BTreeSet<String> = BTreeSet::new();
    let mut modified_set: BTreeSet<String> = BTreeSet::new();

    // 仅允许从已验证的前导系统摘要（位于切片首条）继承文件清单，
    // 绝不扫描后续普通消息，避免用户粘贴含摘要头与文件标签的文本污染文件追踪。
    if inherit_prior_summary
        && let Some(content) = messages
            .first()
            .filter(|msg| is_compaction_summary(msg))
            .and_then(|msg| msg.content.as_deref())
    {
        let parsed = parse_compaction_summary(content);
        if let Some(section) = parsed.read_files {
            collect_file_lines(section, &mut read_set);
        }
        if let Some(section) = parsed.modified_files {
            collect_file_lines(section, &mut modified_set);
        }
    }

    for (call, output) in tool_results(messages) {
        // 没有执行或执行失败的调用没有留下影响
        if output.starts_with("Error:") {
            continue;
        }
            let target_set = match call.function.name.as_str() {
                "read_file" => &mut read_set,
                "write_file" | "edit_file" => &mut modified_set,
                _ => continue,
            };

            let Ok(args) = serde_json::from_str::<Value>(&call.function.arguments) else {
                continue;
            };
            if let Some(path) = args
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|p| !p.is_empty() && !is_memory_path(p))
            {
                target_set.insert(path.to_string());
            }
    }

    FileTracker {
        read_files: read_set.into_iter().collect(),
        modified_files: modified_set.into_iter().collect(),
    }
}

struct IntentEntry {
    text: String,
    from_prior_summary: bool,
}

struct BudgetedUserIntents {
    /// 保留并写入 `<user-intent-history>` 的最终文本
    retained_block: String,
    /// 本次因 16 KiB 预算淘汰、且**来自前序摘要**（因旧元数据剥离而不在 `<conversation-history>` 中）
    /// 的早期条目；总长天然受旧摘要 16 KiB 上限约束，绝不重复追加当前对话中已有的新增用户消息。
    dropped_prior_items: Vec<String>,
    /// 本次对话的新增用户消息中是否存在超出 16 KiB 预算未原样进入 `<user-intent-history>` 的条目
    has_dropped_current_items: bool,
}

/// 收集 `messages[1..]` 中的全部历史用户意图：
/// - 先承接早期压缩摘要中的 `<user-intent-history>` 条目
/// - 普通短消息（<= 800 字符）全文原样保留；大段粘贴保留头 400 + 尾 400 字符并附归档路径（若有）
/// - 超出 `USER_INTENT_TOTAL_MAX_BYTES` 时永久锁定第 1 条（原始目标），再从最新条目倒序贪心填充
/// - `carried` 会原样保留在对话里，不重复收集
#[cfg_attr(not(test), allow(dead_code))]
pub fn collect_user_intents(
    messages: &[Message],
    carried: &[usize],
    paste_refs: &HashMap<usize, PathBuf>,
) -> String {
    collect_user_intents_with_budget(
        messages,
        carried,
        paste_refs,
        has_leading_compaction_pair(messages),
    )
    .retained_block
}

fn collect_user_intents_with_budget(
    messages: &[Message],
    carried: &[usize],
    paste_refs: &HashMap<usize, PathBuf>,
    has_prior_pair: bool,
) -> BudgetedUserIntents {
    let mut items: Vec<IntentEntry> = Vec::new();

    for (idx, msg) in messages.iter().enumerate().skip(1) {
        if idx == 1 && has_prior_pair {
            if let Some(section) = msg
                .content
                .as_deref()
                .and_then(|c| parse_compaction_summary(c).user_intent_history)
            {
                items.extend(
                    parse_prior_user_intents(section)
                        .into_iter()
                        .map(|text| IntentEntry {
                            text,
                            from_prior_summary: true,
                        }),
                );
            }
            continue;
        }

        if msg.role != "user" || carried.contains(&idx) {
            continue;
        }
        let Some(content) = msg.content.as_deref() else {
            continue;
        };
        let trimmed = strip_system_reminders(content).trim();
        if trimmed.is_empty() {
            continue;
        }

        items.push(IntentEntry {
            text: format_single_user_intent(trimmed, paste_refs.get(&idx)),
            from_prior_summary: false,
        });
    }

    format_user_intents_with_budget(&items)
}

/// 第二层压缩预处理：定位安全切分点、提取文件清单与用户意图，并组装 6 段式摘要请求
#[cfg_attr(not(test), allow(dead_code))]
pub fn prepare_compaction(
    messages: &[Message],
    keep_recent_tokens: u64,
    manual: bool,
    focus: Option<&str>,
    paste_refs: &HashMap<usize, PathBuf>,
) -> Option<CompactionPlan> {
    prepare_compaction_up_to(messages, keep_recent_tokens, manual, focus, paste_refs, None)
}

/// 第二层压缩的预处理：围绕已确定的 `cut_index` 组装摘要计划
fn build_compaction_plan(
    messages: &[Message],
    cut_index: usize,
    focus: Option<&str>,
    paste_refs: &HashMap<usize, PathBuf>,
) -> CompactionPlan {
    let carried = questions_before(messages, cut_index);
    let old_slice = &messages[1..cut_index];
    let has_prior_summary = cut_index >= 3 && has_leading_compaction_pair(messages);

    let files = extract_file_operations_inner(old_slice, has_prior_summary);
    let budgeted_intents = collect_user_intents_with_budget(
        &messages[..cut_index],
        &carried,
        paste_refs,
        has_prior_summary,
    );
    let old_tokens: u64 = (1..cut_index)
        .filter(|idx| !carried.contains(idx))
        .map(|idx| estimate_message_tokens(&messages[idx]))
        .sum();
    let min_compacted_tokens =
        min_compacted_tokens_from_parts(&budgeted_intents.retained_block, &files);
    let body_budget_tokens = old_tokens.saturating_sub(min_compacted_tokens);

    let system_prompt = build_summary_system_prompt(has_prior_summary, focus);
    let transcript =
        serialize_messages_for_summary(messages, 1..cut_index, paste_refs, has_prior_summary);
    let mut user_prompt = format!(
        "请基于以下待压缩的历史对话记录，提炼高密度的 6 段式结构化交接摘要。\n\
         篇幅预算：待压缩记录约 {old_tokens} tokens；扣除系统自动附加的原话与文件清单后，你的摘要正文必须严格短于 {body_budget_tokens} tokens（越精炼越好）。\n\n\
         <conversation-history>\n{transcript}\n</conversation-history>"
    );
    append_dropped_intents_notes(
        &mut user_prompt,
        &budgeted_intents.dropped_prior_items,
        budgeted_intents.has_dropped_current_items,
    );
    let prefix_summary_prompt = build_prefix_summary_prompt(
        has_prior_summary,
        focus,
        old_tokens,
        body_budget_tokens,
        &budgeted_intents.dropped_prior_items,
        budgeted_intents.has_dropped_current_items,
    );

    CompactionPlan {
        cut_index,
        summary_request_messages: vec![Message::system(system_prompt), Message::user(user_prompt)],
        prefix_summary_prompt,
        user_intents_block: budgeted_intents.retained_block,
        files,
        old_message_count: old_slice.len() - carried.len(),
        old_tokens,
        carried,
    }
}

/// 同 [`prepare_compaction`]，额外允许指定 `max_cut_index` 以保护未完成首步的消息边界不被压缩吸收。
pub fn prepare_compaction_up_to(
    messages: &[Message],
    keep_recent_tokens: u64,
    manual: bool,
    focus: Option<&str>,
    paste_refs: &HashMap<usize, PathBuf>,
    max_cut_index: Option<usize>,
) -> Option<CompactionPlan> {
    let cut_index = find_cut_point_up_to(messages, keep_recent_tokens, manual, max_cut_index)?;
    Some(build_compaction_plan(messages, cut_index, focus, paste_refs))
}

/// 手动 `/compact` 的统一候选计划选择器：
/// 1. 优先按自适应预算 `manual_keep_recent_tokens` 切在干净轮次边界，保留近期上下文；
/// 2. 仅当该部分切分可缩小且未因最近单轮独占绝大部分上下文而只切走微不足道的边角料
///    （`kept <= keep_budget || old_tokens * 3 >= total_tokens`）时直接采用；
/// 3. 否则优先尝试全量压缩计划（`prepare_full_compaction`）；若全量因固定元数据开销反而不满足
///    `can_possibly_shrink()`，则回退保留可行的部分切分候选，绝不丢弃唯一能缩小上下文的计划；
/// 4. 两者均不可缩小或无新消息时返回 `None`（零 LLM 调用）。
pub fn prepare_manual_compaction(
    messages: &[Message],
    limits: ModelLimits,
    focus: Option<&str>,
    paste_refs: &HashMap<usize, PathBuf>,
) -> Option<CompactionPlan> {
    let keep_budget = manual_keep_recent_tokens(messages, limits);
    let partial = prepare_compaction_up_to(messages, keep_budget, true, focus, paste_refs, None)?;
    if partial.cut_index >= messages.len() {
        return partial.can_possibly_shrink().then_some(partial);
    }

    let total_tokens: u64 = messages
        .get(1..)
        .map_or(0, |rest| rest.iter().map(estimate_message_tokens).sum());
    let kept_tokens = total_tokens.saturating_sub(partial.old_tokens);
    let partial_can_shrink = partial.can_possibly_shrink();
    let partial_is_preferred = partial_can_shrink
        && (kept_tokens <= keep_budget
            || partial.old_tokens.saturating_mul(3) >= total_tokens);

    if partial_is_preferred {
        return Some(partial);
    }

    prepare_full_compaction(messages, focus, paste_refs)
        .filter(CompactionPlan::can_possibly_shrink)
        .or_else(|| partial_can_shrink.then_some(partial))
}

/// 生成覆盖全部历史消息（`messages[1..]`）的手动压缩计划；若无新增可压缩消息则返回 `None`
pub fn prepare_full_compaction(
    messages: &[Message],
    focus: Option<&str>,
    paste_refs: &HashMap<usize, PathBuf>,
) -> Option<CompactionPlan> {
    if !has_compressible_full_history(messages) {
        return None;
    }
    Some(build_compaction_plan(
        messages,
        messages.len(),
        focus,
        paste_refs,
    ))
}

/// 组装压缩摘要消息与配对助手确认消息（供前置固定开销估算与最终落盘共用单一真值源）
fn build_summary_messages_from_parts(
    llm_summary: &str,
    user_intents_block: &str,
    files: &FileTracker,
) -> (Message, Message) {
    let mut body = String::from(COMPACTION_SUMMARY_HEADER);
    let trimmed_summary = llm_summary.trim();
    if !trimmed_summary.is_empty() {
        body.push_str("\n\n");
        body.push_str(trimmed_summary);
    }

    if !user_intents_block.trim().is_empty() {
        let escaped = escape_intent_history_tags(user_intents_block.trim());
        body.push_str("\n\n<user-intent-history>\n");
        body.push_str(&escaped);
        body.push_str("\n</user-intent-history>");
    }

    if !files.read_files.is_empty() {
        body.push_str("\n\n<read-files>\n");
        body.push_str(&files.read_files.join("\n"));
        body.push_str("\n</read-files>");
    }

    if !files.modified_files.is_empty() {
        body.push_str("\n\n<modified-files>\n");
        body.push_str(&files.modified_files.join("\n"));
        body.push_str("\n</modified-files>");
    }

    let summary_message = Message::user(body);
    let ack_message = Message::assistant(COMPACTION_ACK_TEXT);

    (summary_message, ack_message)
}

/// 第二层压缩收尾：拼装带结构化 XML 元数据的摘要消息、助手确认消息及截断后的保留消息，并统计前后 token 变化
pub fn finalize_compaction(
    messages: &[Message],
    plan: &CompactionPlan,
    llm_summary: &str,
) -> CompactionResult {
    let (summary_message, ack_message) =
        build_summary_messages_from_parts(llm_summary, &plan.user_intents_block, &plan.files);

    let cut = plan.cut_index.min(messages.len());
    let carried = plan.carried.iter().map(|&at| &messages[at]);
    let kept_tokens = carried.chain(&messages[cut..]).map(estimate_message_tokens).sum();

    let before_tokens = estimate_messages_tokens(messages);
    let system_tokens = messages.first().map_or(0, estimate_message_tokens);
    let after_tokens = system_tokens
        .saturating_add(estimate_message_tokens(&summary_message))
        .saturating_add(estimate_message_tokens(&ack_message))
        .saturating_add(kept_tokens);

    CompactionResult {
        summary_message,
        ack_message,
        kept_count: plan.carried.len() + messages.len() - cut,
        read_files: plan.files.read_files.clone(),
        modified_files: plan.files.modified_files.clone(),
        before_tokens,
        after_tokens,
        summarized_count: plan.old_message_count,
    }
}

/// 构造 6 段式结构化摘要系统提示词（保持静态前缀稳定，不含每次变化的 token 预算数字）
fn build_summary_system_prompt(has_prior_summary: bool, focus: Option<&str>) -> String {
    let mut prompt = format!(
        "你是编程助手上下文压缩专家。你的唯一任务是将过往对话压缩为高密度、极简的中文结构化交接文档，使后续模型在无缝衔接后能立即继续工作。\n\
         要求：\n\
         - 严格按照以下 6 个固定二级标题组织输出，不要输出标题之外的寒暄、解释或工具调用：\n\
         {SUMMARY_SECTION_HEADINGS}\n\
         - 严格控制篇幅，用高密度短句或要点表达，删去寒暄、试错过程与已过时的中间细节；某小节无实质内容时仅写“无”。\n\
         - 系统会自动在摘要末尾附加保留范围内的历史用户原话与读写文件清单，正文不要逐字复述仍保留的用户原话或重复罗列完整文件清单。\n\
         - 保留精确的文件路径、符号/函数名、命令、测试结果、报错关键信息与用户明确提出的限制条件。\n\
         - 严禁编造对话中未出现的事实。"
    );

    if has_prior_summary {
        prompt.push_str(
            "\n\n【增量合并要求】历史记录中包含此前的压缩摘要。请以先前摘要为基底进行**增量合并与更新**：\
             保留仍然有效的早期目标、硬约束、技术决策和避坑记录，融合新增的改动、验证状态与最新待办，同时主动合并同类项并删除已解决或已过时的冗余细节，严禁随多轮压缩不断拉长。",
        );
    }

    if let Some(focus_text) = focus.map(str::trim).filter(|s| !s.is_empty()) {
        let _ = write!(
            prompt,
            "\n\n【重点保留指令】本次压缩请特别优先保留与「{focus_text}」相关的上下文、约束、文件改动、报错结论与后续事项，其余无关内容尽量简略。"
        );
    }

    prompt
}

/// 构造追加在主会话热前缀末尾的摘要指令（复用 `messages[..cut_index]` + 冻结 `tools`，吃满 KV 缓存读）
fn build_prefix_summary_prompt(
    has_prior_summary: bool,
    focus: Option<&str>,
    old_tokens: u64,
    body_budget_tokens: u64,
    dropped_prior_items: &[String],
    has_dropped_current_items: bool,
) -> String {
    let mut prompt = format!(
        "<system-reminder>\n\
         【上下文压缩指令】现在暂停执行任务，严禁调用任何工具。请直接基于以上全部对话历史，输出极简、高密度的中文 6 段式结构化交接摘要，使后续步骤在无缝衔接后能立即继续工作。\n\
         要求：\n\
         - 严格按照以下 6 个固定二级标题组织输出，不要输出标题之外的寒暄、解释或工具调用：\n\
         {SUMMARY_SECTION_HEADINGS}\n\
         - 严格控制篇幅：待压缩记录约 {old_tokens} tokens；扣除系统自动附加的原话与文件清单后，你的摘要正文必须严格短于 {body_budget_tokens} tokens（越精炼越好）。用高密度短句或要点表达，删去寒暄、试错过程与已过时的中间细节；某小节无实质内容时仅写“无”。\n\
         - 系统会自动在摘要末尾附加保留范围内的历史用户原话与读写文件清单，正文不要逐字复述仍保留的用户原话或重复罗列完整文件清单。\n\
         - 保留精确的文件路径、符号/函数名、命令、测试结果、报错关键信息与用户明确提出的限制条件。\n\
         - 严禁编造对话中未出现的事实。"
    );

    if has_prior_summary {
        prompt.push_str(
            "\n\n【增量合并要求】对话开头包含此前的压缩摘要。请以先前摘要为基底进行**增量合并与更新**：\
             保留仍然有效的早期目标、硬约束、技术决策和避坑记录，融合新增的改动、验证状态与最新待办，同时主动合并同类项并删除已解决或已过时的冗余细节，严禁随多轮压缩不断拉长。",
        );
    }

    if let Some(focus_text) = focus.map(str::trim).filter(|s| !s.is_empty()) {
        let _ = write!(
            prompt,
            "\n\n【重点保留指令】本次压缩请特别优先保留与「{focus_text}」相关的上下文、约束、文件改动、报错结论与后续事项，其余无关内容尽量简略。"
        );
    }

    append_dropped_intents_notes(&mut prompt, dropped_prior_items, has_dropped_current_items);
    prompt.push_str("\n</system-reminder>");
    prompt
}

fn append_dropped_intents_notes(
    out: &mut String,
    dropped_prior_items: &[String],
    has_dropped_current_items: bool,
) {
    if !dropped_prior_items.is_empty() {
        out.push_str(
            "\n\n以下来自先前摘要的早期用户要求即将超出原话清单保留预算，不会再原样附在摘要末尾；请务必将其中的关键约束与验收条件提炼并入正文：\n<dropped-user-intents>\n",
        );
        for (i, item) in dropped_prior_items.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            let _ = write!(out, "- {item}");
        }
        out.push_str("\n</dropped-user-intents>");
    }
    if has_dropped_current_items {
        out.push_str(
            "\n\n注：上述对话记录中部分中间轮次的用户原话已超出原话清单保留上限，不会原样附在摘要末尾，请务必在正文中提炼其关键约束与要求。",
        );
    }
}

/// 将待压缩区间的历史消息序列化为摘要输入稿（截断大工具输出与超大粘贴以保障摘要调用安全）
fn serialize_messages_for_summary(
    messages: &[Message],
    range: Range<usize>,
    paste_refs: &HashMap<usize, PathBuf>,
    has_prior_summary: bool,
) -> String {
    let end = range.end.min(messages.len());
    let start = range.start.min(end);
    let mut out = String::new();

    for (idx, msg) in messages[..end].iter().enumerate().skip(start) {
        if !out.is_empty() {
            out.push('\n');
        }

        if idx == 1 && has_prior_summary {
            let content =
                parse_compaction_summary(msg.content.as_deref().unwrap_or_default()).body;
            let _ = writeln!(out, "[先前压缩摘要]\n{content}");
            continue;
        }

        match msg.role.as_str() {
            "user" => {
                let content = msg.content.as_deref().unwrap_or_default();
                let user_body = strip_system_reminders(content);
                if user_body.len() > SUMMARY_PROMPT_TEXT_MAX_BYTES {
                    let tail_raw = take_tail_chars(user_body, USER_INTENT_TAIL_CHARS);
                    let tail = if tail_raw.len() > SUMMARY_PROMPT_TEXT_MAX_BYTES / 3 {
                        truncate_tail_utf8_bytes(user_body, SUMMARY_PROMPT_TEXT_MAX_BYTES / 3)
                    } else {
                        tail_raw
                    };
                    let head_budget = SUMMARY_PROMPT_TEXT_MAX_BYTES.saturating_sub(tail.len());
                    let head = truncate_utf8_bytes(user_body, head_budget);
                    let orig_len = user_body.len();
                    let omitted = orig_len.saturating_sub(head.len() + tail.len());
                    if omitted == 0 {
                        let _ = writeln!(out, "[用户] {user_body}");
                    } else if let Some(path) = paste_refs.get(&idx) {
                        let _ = writeln!(
                            out,
                            "[用户] {head}\n... [大段输入中间 {omitted} 字节已截断，原长 {orig_len} 字节，已归档至 {}] ...\n{tail}",
                            path.display()
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "[用户] {head}\n... [大段输入中间 {omitted} 字节已截断，原长 {orig_len} 字节] ...\n{tail}"
                        );
                    }
                } else {
                    let _ = writeln!(out, "[用户] {content}");
                }
                if !msg.images.is_empty() {
                    let _ = writeln!(out, "  {}", format_image_annotations(&msg.images));
                }
            }
            "assistant" => {
                let mut wrote_header = false;
                if let Some(content) = msg.content.as_deref().filter(|s| !s.trim().is_empty()) {
                    wrote_header = true;
                    if content.len() > SUMMARY_PROMPT_TEXT_MAX_BYTES {
                        let clipped = truncate_utf8_bytes(content, SUMMARY_PROMPT_TEXT_MAX_BYTES);
                        let orig_len = content.len();
                        let _ = writeln!(
                            out,
                            "[助手] {clipped}\n... [回复已截断，原长 {orig_len} 字节]"
                        );
                    } else {
                        let _ = writeln!(out, "[助手] {content}");
                    }
                }
                if let Some(tool_calls) = &msg.tool_calls {
                    if !wrote_header {
                        let _ = writeln!(out, "[助手]");
                    }
                    for call in tool_calls {
                        let args = &call.function.arguments;
                        if args.len() > SUMMARY_PROMPT_TOOL_MAX_BYTES {
                            let clipped = truncate_utf8_bytes(args, SUMMARY_PROMPT_TOOL_MAX_BYTES);
                            let orig_len = args.len();
                            let _ = writeln!(
                                out,
                                "  [调用工具] {}({clipped}... [参数已截断，原长 {orig_len} 字节])",
                                call.function.name
                            );
                        } else {
                            let _ = writeln!(out, "  [调用工具] {}({args})", call.function.name);
                        }
                    }
                }
            }
            "tool" => {
                let content = msg.content.as_deref().unwrap_or_default();
                let id_tag = msg.tool_call_id.as_deref().unwrap_or("-");
                if content.len() > SUMMARY_PROMPT_TOOL_MAX_BYTES {
                    let clipped = truncate_utf8_bytes(content, SUMMARY_PROMPT_TOOL_MAX_BYTES);
                    let orig_len = content.len();
                    let _ = writeln!(
                        out,
                        "[工具输出 id={id_tag}] {clipped}\n... [工具输出已截断，原长 {orig_len} 字节]"
                    );
                } else {
                    let _ = writeln!(out, "[工具输出 id={id_tag}] {content}");
                }
            }
            other => {
                let content = msg.content.as_deref().unwrap_or_default();
                let clipped = truncate_utf8_bytes(content, SUMMARY_PROMPT_TEXT_MAX_BYTES);
                let _ = writeln!(out, "[{other}] {clipped}");
            }
        }
    }

    out.trim_end().to_string()
}

/// 为带图片附件的消息生成可读摘要标注，避免压缩摘要丢失多模态上下文
fn format_image_annotations(images: &[crate::protocol::ImageAttachment]) -> String {
    images
        .iter()
        .map(|img| {
            let label = img
                .source_path
                .as_deref()
                .or_else(|| {
                    img.stored_path
                        .as_deref()
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                })
                .unwrap_or("image");
            format!("[附带图片: {label} ({})]", img.media_type)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// 格式化单条用户意图：短消息全文保留，大段粘贴保留 Head 400 + Tail 400 字符并附归档路径
fn format_single_user_intent(text: &str, paste_path: Option<&PathBuf>) -> String {
    let total_chars = text.chars().count();
    if total_chars <= USER_INTENT_SINGLE_MAX_CHARS {
        return text.to_string();
    }

    let head = take_head_chars(text, USER_INTENT_HEAD_CHARS);
    let tail = take_tail_chars(text, USER_INTENT_TAIL_CHARS);
    let omitted = total_chars.saturating_sub(USER_INTENT_HEAD_CHARS + USER_INTENT_TAIL_CHARS);

    match paste_path {
        Some(path) => format!(
            "{head}\n... [中间 {omitted} 字符大段粘贴已折叠，原文已归档至 {}，如需复查可 read_file] ...\n{tail}",
            path.display()
        ),
        None => format!("{head}\n... [中间 {omitted} 字符大段粘贴已折叠] ...\n{tail}"),
    }
}

/// 按 `USER_INTENT_TOTAL_MAX_BYTES` 预算编排编号列表：
/// 全量放得下则全部保留；超出预算时永久锁定第 1 条，并从末尾贪心填充最新条目，
/// 同时仅将“来自前序摘要且被淘汰”的条目收集到 `dropped_prior_items` 交付给增量摘要模型。
fn format_user_intents_with_budget(items: &[IntentEntry]) -> BudgetedUserIntents {
    if items.is_empty() {
        return BudgetedUserIntents {
            retained_block: String::new(),
            dropped_prior_items: Vec::new(),
            has_dropped_current_items: false,
        };
    }

    let formatted: Vec<String> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| format!("{}. {}", idx + 1, item.text))
        .collect();

    let full = formatted.join("\n");
    if full.len() <= USER_INTENT_TOTAL_MAX_BYTES || formatted.len() == 1 {
        return BudgetedUserIntents {
            retained_block: full,
            dropped_prior_items: Vec::new(),
            has_dropped_current_items: false,
        };
    }

    let first = &formatted[0];
    let mut selected_tail_rev: Vec<&str> = Vec::new();
    let mut tail_bytes: usize = 0;

    for (idx, entry) in formatted.iter().enumerate().skip(1).rev() {
        let omitted = idx - 1;
        let notice_bytes = if omitted > 0 {
            1 + format_omission_notice(omitted).len()
        } else {
            0
        };
        let candidate_bytes = first.len() + notice_bytes + tail_bytes + 1 + entry.len();
        if candidate_bytes <= USER_INTENT_TOTAL_MAX_BYTES {
            selected_tail_rev.push(entry.as_str());
            tail_bytes += 1 + entry.len();
        } else {
            break;
        }
    }

    let omitted = formatted.len().saturating_sub(1 + selected_tail_rev.len());
    let mut result = String::with_capacity(USER_INTENT_TOTAL_MAX_BYTES.min(full.len()));
    result.push_str(first);

    if omitted > 0 {
        let notice = format_omission_notice(omitted);
        if result.len() + 1 + notice.len() <= USER_INTENT_TOTAL_MAX_BYTES
            || !selected_tail_rev.is_empty()
        {
            result.push('\n');
            result.push_str(&notice);
        }
    }

    for entry in selected_tail_rev.into_iter().rev() {
        result.push('\n');
        result.push_str(entry);
    }

    let dropped_slice = &items[1..1 + omitted];
    let dropped_prior_items = dropped_slice
        .iter()
        .filter(|entry| entry.from_prior_summary)
        .map(|entry| entry.text.clone())
        .collect();
    let has_dropped_current_items = dropped_slice.iter().any(|entry| !entry.from_prior_summary);

    BudgetedUserIntents {
        retained_block: result,
        dropped_prior_items,
        has_dropped_current_items,
    }
}

fn format_omission_notice(omitted: usize) -> String {
    format!("[... 中间 {omitted} 条早期消息已合并入摘要 ...]")
}

fn is_omission_notice(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("[... 中间 ") && trimmed.ends_with(" 条早期消息已合并入摘要 ...]")
}

/// 从先前摘要的 `<user-intent-history>` 区块解析出已保留的历史条目
fn parse_prior_user_intents(section: &str) -> Vec<String> {
    let mut items: Vec<String> = Vec::new();
    let mut current: Option<String> = None;
    let mut last_num: usize = 0;

    for line in section.lines() {
        if is_omission_notice(line) {
            flush_intent(&mut current, &mut items);
            continue;
        }

        if let Some((num, rest)) = parse_numbered_prefix(line).filter(|(n, _)| *n > last_num) {
            flush_intent(&mut current, &mut items);
            last_num = num;
            current = Some(rest.to_string());
            continue;
        }

        if let Some(buf) = current.as_mut() {
            buf.push('\n');
            buf.push_str(line);
        } else {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                current = Some(trimmed.to_string());
            }
        }
    }

    flush_intent(&mut current, &mut items);
    items
}

fn flush_intent(current: &mut Option<String>, items: &mut Vec<String>) {
    if let Some(trimmed) = current
        .take()
        .map(|s| unescape_intent_history_tags(s.trim()))
        .filter(|s| !s.is_empty())
    {
        items.push(trimmed);
    }
}

fn parse_numbered_prefix(line: &str) -> Option<(usize, &str)> {
    let dot_pos = line.find(". ")?;
    let digits = &line[..dot_pos];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num = digits.parse::<usize>().ok()?;
    Some((num, &line[dot_pos + 2..]))
}

struct ParsedCompactionSummary<'a> {
    body: &'a str,
    user_intent_history: Option<&'a str>,
    read_files: Option<&'a str>,
    modified_files: Option<&'a str>,
}

/// 压缩摘要消息的单一结构化解析器：
/// 与 `build_summary_messages_from_parts` 的追加顺序（`<user-intent-history>` → `<read-files>` → `<modified-files>`）
/// 和块级分隔符（`\n\n<tag>\n...\n</tag>`）严格对称，统一供摘要正文剥离、意图继承与文件清单继承共用。
fn parse_compaction_summary(text: &str) -> ParsedCompactionSummary<'_> {
    let mut current = text.trim();
    let mut modified_files = None;
    let mut read_files = None;
    let mut user_intent_history = None;

    if let Some((rest, inner)) = strip_trailing_xml_block(
        current,
        "\n\n<modified-files>\n",
        "<modified-files>\n",
        "\n</modified-files>",
    ) {
        current = rest;
        modified_files = Some(inner);
    }
    if let Some((rest, inner)) = strip_trailing_xml_block(
        current,
        "\n\n<read-files>\n",
        "<read-files>\n",
        "\n</read-files>",
    ) {
        current = rest;
        read_files = Some(inner);
    }
    if let Some((rest, inner)) = strip_trailing_xml_block(
        current,
        "\n\n<user-intent-history>\n",
        "<user-intent-history>\n",
        "\n</user-intent-history>",
    ) {
        current = rest;
        user_intent_history = Some(inner);
    }

    let body = current
        .strip_prefix(COMPACTION_SUMMARY_HEADER)
        .map_or(current, str::trim_start)
        .trim();

    ParsedCompactionSummary {
        body,
        user_intent_history,
        read_files,
        modified_files,
    }
}

fn strip_trailing_xml_block<'a>(
    current: &'a str,
    block_open: &str,
    head_open: &str,
    close: &str,
) -> Option<(&'a str, &'a str)> {
    let before_close = current.strip_suffix(close)?;
    if let Some(open_idx) = before_close.rfind(block_open) {
        let rest = before_close[..open_idx].trim_end();
        let inner = before_close[open_idx + block_open.len()..].trim();
        return Some((rest, inner));
    }
    if let Some(inner) = before_close.strip_prefix(head_open) {
        return Some(("", inner.trim()));
    }
    None
}

const INTENT_TAG_TAILS: [&str; 2] = ["user-intent-history", "/user-intent-history"];

/// 匹配形如 `&` + `amp;` 重复 n 次（n >= 0）+ `lt;{tail}&gt;` 的前缀，返回 `(amp_count, tail, total_bytes)`
fn match_escaped_intent_tag(s: &str) -> Option<(usize, &'static str, usize)> {
    let mut rest = s.strip_prefix('&')?;
    let mut amp_count = 0usize;
    while let Some(after_amp) = rest.strip_prefix("amp;") {
        amp_count += 1;
        rest = after_amp;
    }
    let after_lt = rest.strip_prefix("lt;")?;
    for tail in INTENT_TAG_TAILS {
        if let Some(after_tail) = after_lt.strip_prefix(tail)
            && after_tail.starts_with("&gt;")
        {
            let total_bytes = 1 + amp_count * 4 + 3 + tail.len() + 4;
            return Some((amp_count, tail, total_bytes));
        }
    }
    None
}

/// 写入 `<user-intent-history>` 区块时对内部同名边界标签做无碰撞、严格可逆的层级转义：
/// - `<user-intent-history>` / `</user-intent-history>` → `&lt;...&gt;`
/// - `&lt;user-intent-history&gt;` → `&amp;lt;user-intent-history&gt;`（任意 k 层实体递增为 k+1 层）
///
/// 普通文本与其它 `&` 字符原封不动。
fn escape_intent_history_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let rem = &text[i..];
        if let Some((tail, len)) = INTENT_TAG_TAILS.iter().find_map(|tail| {
            rem.strip_prefix('<')?
                .strip_prefix(tail)?
                .strip_prefix('>')
                .map(|_| (*tail, tail.len() + 2))
        }) {
            out.push_str("&lt;");
            out.push_str(tail);
            out.push_str("&gt;");
            i += len;
            continue;
        }
        if let Some((amp_count, tail, len)) = match_escaped_intent_tag(rem) {
            out.push('&');
            for _ in 0..=amp_count {
                out.push_str("amp;");
            }
            out.push_str("lt;");
            out.push_str(tail);
            out.push_str("&gt;");
            i += len;
            continue;
        }
        let Some(ch) = rem.chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// 与 `escape_intent_history_tags` 严格互逆：将 k >= 1 层实体递减为 k-1 层，保证任意原文逐字无损往返。
fn unescape_intent_history_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let rem = &text[i..];
        if let Some((amp_count, tail, len)) = match_escaped_intent_tag(rem) {
            if amp_count == 0 {
                out.push('<');
                out.push_str(tail);
                out.push('>');
            } else {
                out.push('&');
                for _ in 0..(amp_count - 1) {
                    out.push_str("amp;");
                }
                out.push_str("lt;");
                out.push_str(tail);
                out.push_str("&gt;");
            }
            i += len;
            continue;
        }
        let Some(ch) = rem.chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// 剥离附加在用户消息末尾的 `<system-reminder>...</system-reminder>` 系统切换提醒，保持用户意图纯净
fn strip_system_reminders(text: &str) -> &str {
    let mut current = text.trim_end();
    while let Some(before_close) = current.strip_suffix("</system-reminder>") {
        let Some(open_idx) = before_close.rfind("<system-reminder>") else {
            break;
        };
        current = before_close[..open_idx].trim_end();
    }
    current
}

fn collect_file_lines(section: &str, out: &mut BTreeSet<String>) {
    for line in section.lines() {
        let trimmed = line.trim();
        let cleaned = trimmed.strip_prefix("- ").unwrap_or(trimmed).trim();
        if !cleaned.is_empty() {
            out.insert(cleaned.to_string());
        }
    }
}

/// 记忆目录（自有与外部兼容）不计入代码读写追踪，避免混淆项目源码改动清单
fn is_memory_path(raw: &str) -> bool {
    let norm = raw.trim().replace('\\', "/");
    norm.starts_with("@memory")
        || (norm.contains("/.happycode/projects/") && norm.contains("/memory/"))
        || (norm.contains("/.claude/projects/") && norm.contains("/memory/"))
        || norm.contains("/.codex/memories/")
        || norm.contains("/.codex/memories_v2/")
        || norm.ends_with("/.gemini/GEMINI.md")
        || norm.contains("/.gemini/memory/")
        || (norm.contains("/.gemini/") && norm.contains("/projects/") && norm.contains("/memory/"))
}

/// UTF-8 字符安全地截取前 `n` 个字符
fn take_head_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

/// UTF-8 字符安全地截取后 `n` 个字符
fn take_tail_chars(s: &str, n: usize) -> &str {
    if n == 0 {
        return "";
    }
    match s.char_indices().rev().nth(n - 1) {
        Some((byte_idx, _)) => &s[byte_idx..],
        None => s,
    }
}

/// UTF-8 字符边界安全地按字节上限截断前缀
fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// UTF-8 字符边界安全地按字节上限截断后缀
fn truncate_tail_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut start = text.len() - max_bytes;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{FunctionCall, ToolCall};

    fn assistant_msg(text: &str) -> Message {
        Message::assistant(text)
    }

    fn assistant_tool_calls(calls: Vec<(&str, &str, &str)>) -> Message {
        let tool_calls = calls
            .into_iter()
            .map(|(id, name, args)| ToolCall {
                id: id.to_string(),
                kind: "function".to_string(),
                function: FunctionCall {
                    name: name.to_string(),
                    arguments: args.to_string(),
                },
            })
            .collect();
        Message {
            role: "assistant".to_string(),
            content: None,
            reasoning_content: None,
            thinking_blocks: Vec::new(),
            tool_calls: Some(tool_calls),
            tool_call_id: None,
            images: Vec::new(),
        }
    }

    #[test]
    fn thresholds_leave_room_for_output_and_keep_prune_before_compact() {
        let thresholds = |context_window, max_output| {
            let limits = ModelLimits {
                context_window,
                max_output,
            };
            (prune_threshold(limits), auto_compact_threshold(limits))
        };

        // 最大输出未知或较小：维持 60% / 80%
        assert_eq!(thresholds(128_000, None), (76_800, 102_400));
        assert_eq!(thresholds(1_000_000, Some(65_536)), (600_000, 800_000));
        // 最大输出较大：为输出让出空间，折叠水位等比下调
        assert_eq!(thresholds(1_000_000, Some(384_000)), (462_000, 616_000));
        // 最大输出等于甚至超过窗口：预留封顶 50%，不会降到 0
        assert_eq!(thresholds(500_000, Some(500_000)), (187_500, 250_000));
        assert_eq!(thresholds(500_000, Some(u64::MAX)), (187_500, 250_000));
    }

    #[test]
    fn estimate_tokens_handles_ascii_cjk_and_message_fields() {
        assert_eq!(estimate_text_tokens(""), 0);
        assert_eq!(estimate_text_tokens("abcd"), 1);
        assert_eq!(estimate_text_tokens("abcdefgh"), 2);
        // 3 个中文字符：3 * 2 / 3 + 1 = 3
        assert_eq!(estimate_text_tokens("你好呀"), 3);

        let mut msg = assistant_tool_calls(vec![(
            "call_1",
            "read_file",
            r#"{"path":"src/compact.rs"}"#,
        )]);
        msg.content = Some("准备读取文件".to_string());
        msg.reasoning_content = Some("先确认模块结构".to_string());
        let total = estimate_message_tokens(&msg);
        assert!(total > MESSAGE_OVERHEAD_TOKENS);
        assert_eq!(estimate_messages_tokens(&[msg.clone(), msg]), total * 2);
    }

    #[test]
    fn prune_old_tool_outputs_respects_recent_budget_and_skips_short_or_pruned() {
        let large_old = "A".repeat(1200);
        let short_old = "short output".to_string();
        let already_pruned = format!(
            "{PRUNED_TOOL_PREFIX}，原长 9999 字节；如需核对请重新调用对应工具]{}",
            "x".repeat(600)
        );
        let large_recent = "B".repeat(1200);

        let mut messages = vec![
            Message::system("system prompt should never be touched"),
            Message::user("第一轮请求"),
            assistant_tool_calls(vec![("c1", "read_file", r#"{"path":"old.rs"}"#)]),
            Message::tool_result("c1", large_old.clone()),
            Message::tool_result("c2", short_old.clone()),
            Message::tool_result("c3", already_pruned.clone()),
            assistant_msg("第一轮完成"),
            Message::user("第二轮请求"),
            assistant_tool_calls(vec![("c4", "read_file", r#"{"path":"new.rs"}"#)]),
            Message::tool_result("c4", large_recent.clone()),
            assistant_msg("第二轮完成"),
        ];

        // 保护预算刚好覆盖最近一轮（约 350 tokens）
        let stats = prune_old_tool_outputs(&mut messages, 300);

        assert_eq!(stats.pruned_count, 1);
        assert!(stats.saved_chars > 1000);
        // system prompt 未动
        assert_eq!(
            messages[0].content.as_deref(),
            Some("system prompt should never be touched")
        );
        // 早期大工具输出已被折叠
        assert_eq!(
            messages[3].content.as_deref(),
            Some("[早期工具输出已折叠，原长 1200 字节；如需核对请重新调用对应工具]")
        );
        // 早期短工具输出未折叠
        assert_eq!(messages[4].content.as_deref(), Some(short_old.as_str()));
        // 已折叠消息不重复折叠
        assert_eq!(
            messages[5].content.as_deref(),
            Some(already_pruned.as_str())
        );
        // 最近保护区的大工具输出保持原样
        assert_eq!(messages[9].content.as_deref(), Some(large_recent.as_str()));
    }

    #[test]
    fn only_calls_that_took_effect_count_as_file_operations() {
        let write = |id: &'static str, path: &str| {
            assistant_tool_calls(vec![(id, "write_file", &format!(r#"{{"path":"{path}"}}"#))])
        };
        let messages = [
            write("a", "done.rs"),
            Message::tool_result("a", "已写入"),
            write("b", "failed.rs"),
            Message::tool_result("b", "Error: 用户已中断，这个操作没有执行。"),
            // 有的接口在不同步骤里重复使用同一个 ID
            write("a", "reused.rs"),
            Message::tool_result("a", "Error: 写入失败"),
            write("c", "pending.rs"),
        ];
        assert_eq!(extract_file_operations(&messages).modified_files, ["done.rs"]);
        // 同一步里重复使用 ID 时按先后对应
        let twice = assistant_tool_calls(vec![
            ("d", "write_file", r#"{"path":"first.rs"}"#),
            ("d", "write_file", r#"{"path":"second.rs"}"#),
        ]);
        let failed = Message::tool_result("d", "Error: 写入失败");
        let messages = [twice, failed, Message::tool_result("d", "已写入")];
        assert_eq!(extract_file_operations(&messages).modified_files, ["second.rs"]);
    }

    #[test]
    fn a_large_first_question_does_not_block_compaction() {
        // 上一轮只有大段提问与简短答复：切在答复之前什么也压缩不了，应切在这一轮开头
        let messages = [
            Message::system("sys"),
            Message::user("a".repeat(23_000)),
            assistant_msg("short"),
            Message::user("b".repeat(10_100)),
        ];
        assert_eq!(find_cut_point(&messages, 3_200, false), Some(3));
        // 前面还有别的内容可压缩时也一样：切在答复之前，还要带回那段提问
        let mut later = messages.to_vec();
        later.splice(1..1, [Message::user("hi"), assistant_msg("ok")]);
        assert_eq!(find_cut_point(&later, 3_200, false), Some(5));
        // 大段提问放得下时照常保留
        let last_turns: u64 = later[3..].iter().map(estimate_message_tokens).sum();
        assert_eq!(find_cut_point(&later, last_turns, false), Some(3));
    }

    #[test]
    fn cut_points_fall_between_steps_and_carry_the_question() {
        let step = |id: &str, size: usize| {
            [
                assistant_tool_calls(vec![(id, "read_file", r#"{"path":"a.rs"}"#)]),
                Message::tool_result(id, "x".repeat(size)),
            ]
        };
        let mut messages = vec![Message::system("sys"), Message::user("turn 1")];
        messages.extend(step("c1", 400));
        messages.extend([assistant_msg("turn 1 done"), Message::user("turn 2")]);
        messages.extend(step("c2", 2000));
        messages.push(Message::user("补充"));
        messages.extend(step("c3", 40));
        let check = |messages: &[Message], budget| {
            let cut = find_cut_point(messages, budget, false)?;
            Some((cut, questions_before(messages, cut)))
        };
        // 工具结果总跟着它的调用；同一轮里的提问都带上，已结束的轮次不带
        assert_eq!(check(&messages, 100), Some((8, vec![5])));
        assert_eq!(check(&messages, 700), Some((4, vec![1])));
        // 最近一步自己就超过预算时，只保留这一步与这一轮的提问
        assert_eq!(check(&messages[..8], 100), Some((5, vec![])));
        messages.extend(step("c4", 40));
        assert_eq!(check(&messages, 10), Some((11, vec![5, 8])));
        messages.truncate(11);

        // 只有提问可压缩、或只剩上一次的摘要时，没有必要再压缩
        let short = &messages[..4];
        assert_eq!(find_cut_point(short, 10, false), None);
        assert_eq!(find_cut_point(short, 10, true), Some(4));
        let summary = Message::user(format!("{COMPACTION_SUMMARY_HEADER} x"));
        let mut again = vec![Message::system("sys"), summary, assistant_msg(COMPACTION_ACK_TEXT), Message::user("turn 2")];
        again.extend(step("c2", 2000));
        assert_eq!(find_cut_point(&again, 10, false), None);
        again.extend(step("c3", 40));
        assert_eq!(check(&again, 10), Some((6, vec![3])));
    }

    #[test]
    fn extract_file_operations_accumulates_across_prior_summary() {
        let prior_summary = Message::user(format!(
            "{COMPACTION_SUMMARY_HEADER}\n\n## 1. 用户核心目标与硬约束\n测试\n\n\
             <read-files>\nsrc/config.rs\nsrc/llm.rs\n</read-files>\n\n\
             <modified-files>\nsrc/main.rs\n</modified-files>"
        ));

        let mut messages = vec![
            prior_summary,
            assistant_msg(COMPACTION_ACK_TEXT),
            Message::user("继续修改"),
            assistant_tool_calls(vec![
                ("c1", "read_file", r#"{"path": "src/agent.rs"}"#),
                ("c2", "read_file", r#"{"path": "src/llm.rs"}"#),
                ("c3", "edit_file", r#"{"path": "src/compact.rs"}"#),
                ("c4", "write_file", r#"{"path": "src/main.rs"}"#),
                ("c5", "read_file", "not valid json"),
                ("c6", "run_shell", r#"{"command": "ls"}"#),
            ]),
        ];
        messages.extend(["c1", "c2", "c3", "c4", "c5", "c6"].map(|id| Message::tool_result(id, "ok")));

        let tracker = extract_file_operations(&messages);
        assert_eq!(
            tracker,
            FileTracker {
                read_files: vec![
                    "src/agent.rs".to_string(),
                    "src/config.rs".to_string(),
                    "src/llm.rs".to_string(),
                ],
                modified_files: vec!["src/compact.rs".to_string(), "src/main.rs".to_string()],
            }
        );
    }

    #[test]
    fn collect_user_intents_verbatim_head_tail_paste_ref_and_budget_lock() {
        let short_goal = "实现双层上下文压缩引擎，保持零 unsafe".to_string();
        let head_part = "头".repeat(USER_INTENT_HEAD_CHARS);
        let mid_part = "中".repeat(250);
        let tail_part = "尾".repeat(USER_INTENT_TAIL_CHARS);
        let long_paste = format!("{head_part}{mid_part}{tail_part}");

        let messages = vec![
            Message::system("sys"),
            Message::user(short_goal.clone()),
            assistant_msg("收到"),
            Message::user(long_paste),
            assistant_msg("已查看"),
        ];

        let mut paste_refs = HashMap::new();
        paste_refs.insert(3, PathBuf::from("/tmp/happycode/paste-003.txt"));

        let intents = collect_user_intents(&messages, &[], &paste_refs);
        assert!(intents.contains(&format!("1. {short_goal}")));
        assert!(intents.contains(&head_part));
        assert!(intents.contains(&tail_part));
        assert!(!intents.contains(&mid_part));
        assert!(intents.contains(
            "... [中间 250 字符大段粘贴已折叠，原文已归档至 /tmp/happycode/paste-003.txt，如需复查可 read_file] ..."
        ));

        // 无归档路径时回退为不含路径的折叠文案
        let intents_no_ref = collect_user_intents(&messages, &[], &HashMap::new());
        assert!(intents_no_ref.contains("... [中间 250 字符大段粘贴已折叠] ..."));

        // 超出总预算（16KB）时：永久锁定第 1 条 + 尽量保留最新条目 + 中间省略计数
        let mut many = vec![
            Message::system("sys"),
            Message::user("【原始核心目标】绝不可丢失"),
        ];
        for i in 2..=35 {
            many.push(Message::user(format!(
                "第 {i:02} 条用户指令：{}",
                "约束细节".repeat(60)
            )));
        }

        let budgeted = collect_user_intents(&many, &[], &HashMap::new());
        assert!(budgeted.len() <= USER_INTENT_TOTAL_MAX_BYTES);
        assert!(budgeted.starts_with("1. 【原始核心目标】绝不可丢失"));
        assert!(budgeted.contains("[... 中间 "));
        assert!(budgeted.contains(" 条早期消息已合并入摘要 ...]"));
        assert!(budgeted.contains("35. 第 35 条用户指令："));
        assert!(!budgeted.contains("2. 第 02 条用户指令："));
    }

    #[test]
    fn prepare_and_finalize_compaction_roundtrip_and_incremental_second_pass() {
        let long_paste = format!(
            "{}{}{}",
            "H".repeat(USER_INTENT_HEAD_CHARS),
            "M".repeat(120),
            "T".repeat(USER_INTENT_TAIL_CHARS)
        );

        let messages = vec![
            Message::system("You are happycode."),
            Message::user("第一目标：搭建压缩模块"),
            assistant_tool_calls(vec![("c1", "read_file", r#"{"path":"src/llm.rs"}"#)]),
            Message::tool_result("c1", "L".repeat(2500)),
            assistant_msg("已读完 llm.rs"),
            Message::user(long_paste),
            assistant_tool_calls(vec![("c2", "write_file", r#"{"path":"src/compact.rs"}"#)]),
            Message::tool_result("c2", "ok"),
            assistant_msg("已写入 compact.rs"),
            Message::user("最新一轮：补充单元测试"),
            assistant_msg("准备补全测试"),
        ];

        let mut paste_refs = HashMap::new();
        paste_refs.insert(5, PathBuf::from(".happycode/pastes/msg5.txt"));

        // 第一轮压缩：只保留最新一轮（索引 9..）
        let plan1 = prepare_compaction(&messages, 30, false, Some("安全边界对齐"), &paste_refs)
            .expect("should produce compaction plan");
        assert_eq!(plan1.cut_index, 9);
        assert_eq!(plan1.old_message_count, 8);
        assert_eq!(plan1.summary_request_messages.len(), 2);

        let sys_prompt = plan1.summary_request_messages[0]
            .content
            .as_deref()
            .unwrap();
        assert!(sys_prompt.contains("## 1. 用户核心目标与硬约束"));
        assert!(sys_prompt.contains("## 2. 关键技术决策"));
        assert!(sys_prompt.contains("## 3. 文件与代码改动摘要"));
        assert!(sys_prompt.contains("## 4. 遇到的报错、根因与已避开的坑"));
        assert!(sys_prompt.contains("## 5. 当前进度与验证状态"));
        assert!(sys_prompt.contains("## 6. 下一步待办"));
        assert!(sys_prompt.contains("安全边界对齐"));
        assert!(!sys_prompt.contains("增量合并要求"));

        let req_user = plan1.summary_request_messages[1]
            .content
            .as_deref()
            .unwrap();
        assert!(req_user.contains("[工具输出已截断，原长 2500 字节]"));

        let llm_summary_1 = "## 1. 用户核心目标与硬约束\n搭建压缩模块\n\
                             ## 2. 关键技术决策\n按 user 边界切分\n\
                             ## 3. 文件与代码改动摘要\n新增 src/compact.rs\n\
                             ## 4. 遇到的报错、根因与已避开的坑\n无\n\
                             ## 5. 当前进度与验证状态\n核心函数完成\n\
                             ## 6. 下一步待办\n补充单元测试";

        let res1 = finalize_compaction(&messages, &plan1, llm_summary_1);
        assert!(is_compaction_summary(&res1.summary_message));
        assert_eq!(res1.ack_message.role, "assistant");
        assert_eq!(res1.ack_message.content.as_deref(), Some(COMPACTION_ACK_TEXT));
        assert_eq!(res1.kept_count, 2);
        assert_eq!(res1.summarized_count, 8);
        assert_eq!(res1.read_files, vec!["src/llm.rs"]);
        assert_eq!(res1.modified_files, vec!["src/compact.rs"]);
        assert!(res1.after_tokens < res1.before_tokens);

        let summary_text_1 = res1.summary_message.content.as_deref().unwrap();
        assert!(summary_text_1.contains("<user-intent-history>"));
        assert!(summary_text_1.contains(".happycode/pastes/msg5.txt"));
        assert!(summary_text_1.contains("<read-files>\nsrc/llm.rs\n</read-files>"));
        assert!(summary_text_1.contains("<modified-files>\nsrc/compact.rs\n</modified-files>"));

        // 构造压缩后的新对话，继续多轮交互，执行第二轮增量压缩
        let mut next_messages = vec![messages[0].clone(), res1.summary_message, res1.ack_message];
        next_messages.extend_from_slice(&messages[plan1.cut_index..]);
        next_messages.push(assistant_tool_calls(vec![
            ("c3", "read_file", r#"{"path":"src/agent.rs"}"#),
            ("c4", "edit_file", r#"{"path":"src/main.rs"}"#),
        ]));
        next_messages.push(Message::tool_result("c3", "agent code"));
        next_messages.push(Message::tool_result("c4", "patched"));
        next_messages.push(assistant_msg("已接入 main.rs"));
        next_messages.push(Message::user("第三轮：准备上线发布"));
        next_messages.push(assistant_msg("开始检查发布项"));

        let plan2 = prepare_compaction(&next_messages, 30, false, None, &HashMap::new())
            .expect("second compaction should succeed");
        assert_eq!(plan2.cut_index, next_messages.len() - 2);

        // 第二轮必须激活增量合并提示词
        let sys_prompt_2 = plan2.summary_request_messages[0]
            .content
            .as_deref()
            .unwrap();
        assert!(sys_prompt_2.contains("增量合并要求"));

        // 文件清单与历史用户意图均应跨两轮累积
        assert_eq!(
            plan2.files.read_files,
            vec!["src/agent.rs".to_string(), "src/llm.rs".to_string()]
        );
        assert_eq!(
            plan2.files.modified_files,
            vec!["src/compact.rs".to_string(), "src/main.rs".to_string()]
        );
        assert!(plan2.user_intents_block.contains("1. 第一目标：搭建压缩模块"));
        assert!(plan2.user_intents_block.contains(".happycode/pastes/msg5.txt"));
        assert!(plan2.user_intents_block.contains("3. 最新一轮：补充单元测试"));

        let res2 = finalize_compaction(&next_messages, &plan2, "增量更新后的 6 段摘要");
        assert_eq!(res2.read_files, vec!["src/agent.rs", "src/llm.rs"]);
        assert_eq!(res2.modified_files, vec!["src/compact.rs", "src/main.rs"]);
        assert_eq!(res2.kept_count, 2);
        assert_eq!(
            next_messages[plan2.cut_index].content.as_deref(),
            Some("第三轮：准备上线发布")
        );
    }

    #[test]
    fn collect_user_intents_strips_mode_transition_system_reminders() {
        let messages = vec![
            Message::system("sys"),
            Message::user(
                "按计划开始实现\n\n<system-reminder>\n模式已从 plan 切换为 build。\n</system-reminder>\n\n<system-reminder>\n以下是根据当前问题按需召回的相关历史记忆\n</system-reminder>",
            ),
        ];
        let intents = collect_user_intents(&messages, &[], &HashMap::new());
        assert_eq!(intents, "1. 按计划开始实现");
    }

    #[test]
    fn extract_file_operations_excludes_memory_files() {
        let messages = vec![
            Message::system("sys"),
            Message::user("记录一下偏好并改代码"),
            assistant_tool_calls(vec![
                ("c1", "read_file", r#"{"path":"src/main.rs"}"#),
                ("c2", "read_file", r#"{"path":"/Users/u/.claude/projects/-proj/memory/note.md"}"#),
                ("c3", "write_file", r#"{"path":"/Users/u/.happycode/projects/-proj/memory/pref.md","content":"x"}"#),
                ("c4", "edit_file", r#"{"path":"src/agent.rs"}"#),
            ]),
            Message::tool_result("c1", "ok"),
            Message::tool_result("c2", "ok"),
            Message::tool_result("c3", "ok"),
            Message::tool_result("c4", "ok"),
        ];
        let files = extract_file_operations(&messages);
        assert_eq!(files.read_files, vec!["src/main.rs"]);
        assert_eq!(files.modified_files, vec!["src/agent.rs"]);
    }

    #[test]
    fn manual_keep_recent_scales_with_conversation_and_cuts_most_old_turns() {
        let limits = ModelLimits {
            context_window: 128_000,
            max_output: Some(8_192),
        };
        // 构造 8 轮总计远小于 16k 的中短对话
        let mut messages = vec![Message::system("system prompt")];
        for i in 1..=8 {
            messages.push(Message::user(format!("第 {i} 轮问题：{}", "细节".repeat(25))));
            messages.push(assistant_msg(&format!(
                "第 {i} 轮答复：{}",
                "说明内容".repeat(40)
            )));
        }

        let auto_budget = keep_recent_tokens(limits);
        let manual_budget = manual_keep_recent_tokens(&messages, limits);
        assert!(manual_budget < auto_budget);

        // 使用自适应预算后，手动压缩应切在靠近末尾的轮次边界（压缩前 6~7 轮，而不是只压最早 1 轮）
        let cut = find_cut_point(&messages, manual_budget, true).expect("should find manual cut");
        assert!(
            cut >= messages.len() - 4,
            "manual compact should summarize most turns instead of only the first turn, got cut={cut}, len={}",
            messages.len()
        );
    }

    #[test]
    fn manual_compact_skips_when_no_new_messages_after_prior_summary() {
        let prior = Message::user(format!("{COMPACTION_SUMMARY_HEADER}\n\n## 1. 目标\n测试"));
        let messages = vec![
            Message::system("sys"),
            prior,
            assistant_msg(COMPACTION_ACK_TEXT),
        ];
        assert_eq!(find_cut_point(&messages, 0, true), None);
        assert_eq!(find_cut_point(&messages, 16_000, true), None);
    }

    #[test]
    fn manual_compact_finds_clean_turn_boundary_even_when_last_turn_exceeds_budget() {
        let mut messages = vec![Message::system("sys")];
        for i in 1..=2 {
            messages.push(Message::user(format!("turn {i}")));
            messages.push(assistant_msg(&"a".repeat(2000)));
        }
        let last_turn_start = messages.len();
        messages.push(Message::user("turn 3"));
        messages.push(assistant_tool_calls(vec![(
            "c3",
            "read_file",
            r#"{"path":"big.rs"}"#,
        )]));
        messages.push(Message::tool_result("c3", "x".repeat(4000)));
        messages.push(assistant_msg("turn 3 done"));

        // manual_budget 远小于第 3 轮的大工具输出，仍应命中第 3 轮开头的干净轮次边界，而非退化为全压
        let cut = find_cut_point(&messages, 300, true);
        assert_eq!(cut, Some(last_turn_start));
    }

    #[test]
    fn incremental_summary_strips_prior_xml_metadata_and_checks_shrinkability() {
        let tiny = vec![
            Message::system("sys"),
            Message::user("hi"),
            assistant_msg("ok"),
        ];
        let tiny_plan = prepare_compaction(&tiny, 0, true, None, &HashMap::new())
            .expect("single turn produces plan");
        assert!(
            !tiny_plan.can_possibly_shrink(),
            "极短对话扣除固定摘要开销后不可能缩小，应提前拦截"
        );

        let prior_summary = Message::user(format!(
            "{COMPACTION_SUMMARY_HEADER}\n\n## 1. 用户核心目标与硬约束\n旧目标\n\n\
             <user-intent-history>\n1. 原始长意图\n</user-intent-history>\n\n\
             <read-files>\nsrc/a.rs\n</read-files>\n\n\
             <modified-files>\nsrc/b.rs\n</modified-files>"
        ));
        let messages = vec![
            Message::system("sys"),
            prior_summary,
            assistant_msg(COMPACTION_ACK_TEXT),
            Message::user("继续第二轮"),
            assistant_msg(&"详细输出内容".repeat(300)),
        ];
        let plan = prepare_compaction(&messages, 0, true, None, &HashMap::new())
            .expect("incremental plan");
        assert!(plan.can_possibly_shrink());

        let req_user = plan.summary_request_messages[1]
            .content
            .as_deref()
            .unwrap();
        assert!(req_user.contains("## 1. 用户核心目标与硬约束\n旧目标"));
        assert!(!req_user.contains("<user-intent-history>"));
        assert!(!req_user.contains("<read-files>"));
        assert!(!req_user.contains("<modified-files>"));
        // 代码级追踪仍然保留了历史意图与读写文件
        assert!(plan.user_intents_block.contains("1. 原始长意图"));
        assert_eq!(plan.files.read_files, vec!["src/a.rs"]);
        assert_eq!(plan.files.modified_files, vec!["src/b.rs"]);
    }

    #[test]
    fn manual_plan_upgrades_skewed_short_prefix_plus_long_last_turn_to_full() {
        let limits = ModelLimits {
            context_window: 128_000,
            max_output: Some(8_192),
        };
        // 复现 Codex P1-01（Turn 1=89t, Turn 2=1019t）与 AGY P1-1（Turn 1=229t, Turn 2=15k）
        for (turn1_chars, turn2_chars) in [(104usize, 1500usize), (300usize, 22_000usize)] {
            let messages = vec![
                Message::system("system prompt"),
                Message::user("帮我分析一下模块结构"),
                assistant_msg(&"模".repeat(turn1_chars)),
                Message::user("继续深入实现"),
                assistant_msg(&"详".repeat(turn2_chars)),
            ];
            let plan = prepare_manual_compaction(&messages, limits, None, &HashMap::new())
                .expect("偏斜两轮对话应直接升级为全量压缩计划");
            assert_eq!(
                plan.cut_index,
                messages.len(),
                "Turn 1={turn1_chars} / Turn 2={turn2_chars} 不应停在仅压 Turn 1 的浅切分上"
            );
            assert!(plan.can_possibly_shrink());
        }
    }

    #[test]
    fn manual_keep_recent_ignores_prior_summary_pair_size() {
        let limits = ModelLimits {
            context_window: 128_000,
            max_output: Some(8_192),
        };
        let huge_prior_summary = Message::user(format!(
            "{COMPACTION_SUMMARY_HEADER}\n\n{}\n\n<user-intent-history>\n1. {}\n</user-intent-history>",
            "旧摘要正文。".repeat(300),
            "早期约束。".repeat(300),
        ));
        let mut messages = vec![
            Message::system("sys"),
            huge_prior_summary,
            assistant_msg(COMPACTION_ACK_TEXT),
        ];
        // 新增 5 轮，每轮约 200 tokens（合计约 1000 tokens）
        for i in 1..=5 {
            messages.push(Message::user(format!("新第 {i} 轮问题")));
            messages.push(assistant_msg(&"新回复内容。".repeat(45)));
        }

        let new_tokens: u64 = messages[3..].iter().map(estimate_message_tokens).sum();
        let manual_budget = manual_keep_recent_tokens(&messages, limits);
        assert_eq!(manual_budget, new_tokens / MANUAL_KEEP_RECENT_DIVISOR);

        // 预算不受旧摘要体量虚高影响，应压缩 5 轮中的前 4 轮，仅保留最后 1 轮
        let plan = prepare_manual_compaction(&messages, limits, None, &HashMap::new())
            .expect("二次手动压缩应生成有效计划");
        assert_eq!(plan.cut_index, messages.len() - 2);
    }

    #[test]
    fn max_cut_index_respects_budget_and_never_skips_oversized_unfinished_turn() {
        let messages = vec![
            Message::system("sys"),
            Message::user("turn 1"),
            assistant_msg(&"旧答复".repeat(250)),
            Message::user("turn 2"),
            assistant_tool_calls(vec![(
                "c2",
                "write_file",
                &format!(r#"{{"path":"huge.rs","content":"{}"}}"#, "x".repeat(100_000)),
            )]),
            Message::tool_result("c2", "注意：会话在此处意外中断，没有留下结果"),
            Message::user("turn 3 pending"),
        ];

        // Auto/Emergency 首步保护 pending user（max_cut_index = 6），预算 16_000：
        // 必须切在 6 把 25k 的未完结 Turn 2 工具步骤压入摘要，绝不可越过预算退到 3 把 25k 留在尾部
        let cut = find_cut_point_up_to(&messages, 16_000, false, Some(6));
        assert_eq!(cut, Some(6));
    }

    #[test]
    fn user_pasted_summary_header_without_ack_is_not_treated_as_prior_compaction() {
        let messages = vec![
            Message::system("sys"),
            Message::user(format!(
                "{COMPACTION_SUMMARY_HEADER}\n\n这是我从其他会话复制来的背景，请继续分析。"
            )),
            assistant_msg(&"这是非常详尽的架构分析回复。".repeat(120)),
        ];

        assert!(!has_leading_compaction_pair(&messages));
        assert_eq!(find_cut_point(&messages, 0, true), Some(3));
        let limits = ModelLimits {
            context_window: 128_000,
            max_output: Some(8_192),
        };
        let plan = prepare_manual_compaction(&messages, limits, None, &HashMap::new())
            .expect("用户粘贴含摘要头的真实对话必须可正常压缩");
        assert_eq!(plan.cut_index, 3);
        assert!(plan.user_intents_block.contains("这是我从其他会话复制来的背景"));
    }

    #[test]
    fn incremental_summary_delivers_budget_dropped_user_intents_to_llm() {
        // 构造 7 条约 750 中文字的历史意图（接近 16 KiB 上限），第 2 条含唯一验收条件
        let mut prior_items = Vec::new();
        for i in 1..=7 {
            let unique = if i == 2 {
                "【关键验收条件-ACCEPT-42】必须保留幂等键校验"
            } else {
                ""
            };
            prior_items.push(format!("{i}. {unique}{}", "约".repeat(740)));
        }
        let prior_summary = Message::user(format!(
            "{COMPACTION_SUMMARY_HEADER}\n\n## 1. 用户核心目标与硬约束\n旧目标概要\n\n\
             <user-intent-history>\n{}\n</user-intent-history>",
            prior_items.join("\n")
        ));
        let messages = vec![
            Message::system("sys"),
            prior_summary,
            assistant_msg(COMPACTION_ACK_TEXT),
            Message::user("新需求：".to_string() + &"补".repeat(740)),
            assistant_msg(&"详细实现过程与日志。".repeat(300)),
        ];

        let plan = prepare_compaction(&messages, 0, true, None, &HashMap::new())
            .expect("should build incremental plan");
        // 第 2 条已被 16 KiB 预算从新的 <user-intent-history> 中淘汰
        assert!(!plan.user_intents_block.contains("【关键验收条件-ACCEPT-42】"));
        // 但必须通过 <dropped-user-intents> 交付给增量摘要 LLM，绝不可两头落空
        let req_user = plan.summary_request_messages[1]
            .content
            .as_deref()
            .unwrap();
        assert!(req_user.contains("<dropped-user-intents>"));
        assert!(req_user.contains("【关键验收条件-ACCEPT-42】"));
        // 仍然保留的条目不通过旧摘要元数据重复喂给 LLM
        assert!(!req_user.contains("<user-intent-history>"));
    }

    #[test]
    fn manual_plan_keeps_viable_partial_when_full_cannot_shrink() {
        let limits = ModelLimits {
            context_window: 128_000,
            max_output: Some(8_192),
        };
        // 复现 Codex R2 P1-01：Turn 1 可缩小，Turn 2 为长用户大粘贴加极短回复导致全量固定元数据过高不可缩小
        let pasted_turn2 = format!("{}请只回复收到", format!("{}\n", "细".repeat(15)).repeat(50));
        let messages = vec![
            Message::system("sys"),
            Message::user("概述项目结构"),
            assistant_msg(&"构".repeat(180)),
            Message::user(pasted_turn2),
            assistant_msg("收到"),
        ];
        let mut paste_refs = HashMap::new();
        paste_refs.insert(
            3,
            PathBuf::from(
                "/Users/kaixin/.happycode/sessions/sess-1234567890abcdef/pastes/paste-0003-archive.txt",
            ),
        );

        let full = prepare_full_compaction(&messages, None, &paste_refs).unwrap();
        assert!(!full.can_possibly_shrink(), "全量候选因大粘贴归档文案开销过高不可缩小");

        let chosen = prepare_manual_compaction(&messages, limits, None, &paste_refs)
            .expect("全量不可缩小时必须回退保留可行的部分切分候选");
        assert_eq!(chosen.cut_index, 3);
        assert!(chosen.can_possibly_shrink());
    }

    #[test]
    fn later_user_paste_with_summary_header_never_pollutes_file_tracker() {
        let prior_summary = Message::user(format!(
            "{COMPACTION_SUMMARY_HEADER}\n\n## 1. 用户核心目标与硬约束\n整理结构\n\n\
             <user-intent-history>\n1. 整理项目结构\n</user-intent-history>\n\n\
             <read-files>\nsrc/real.rs\n</read-files>"
        ));
        let fake_files: Vec<String> = (0..30).map(|i| format!("src/mod{i:02}/service.rs")).collect();
        let pasted_fake_summary = format!(
            "{COMPACTION_SUMMARY_HEADER}\n\n请参考这份外部摘要：\n\n<modified-files>\n{}\n</modified-files>",
            fake_files.join("\n")
        );
        let messages = vec![
            Message::system("sys"),
            prior_summary,
            assistant_msg(COMPACTION_ACK_TEXT),
            Message::user(pasted_fake_summary),
            assistant_msg(&"已阅读并分析。".repeat(45)),
        ];

        let plan = prepare_compaction(&messages, 0, true, None, &HashMap::new())
            .expect("should produce plan");
        assert_eq!(plan.files.read_files, vec!["src/real.rs"]);
        assert!(
            plan.files.modified_files.is_empty(),
            "后续用户粘贴的 <modified-files> 不得污染文件清单: {:?}",
            plan.files.modified_files
        );
    }

    #[test]
    fn user_intent_containing_xml_tag_literals_survives_incremental_compaction() {
        let prior_summary = Message::user(format!(
            "{COMPACTION_SUMMARY_HEADER}\n\n## 1. 用户核心目标与硬约束\n旧概要\n\n\
             <user-intent-history>\n1. 必须保留幂等键校验 ACCEPT-42\n2. 请解释 <user-intent-history> 的格式\n</user-intent-history>"
        ));
        let messages = vec![
            Message::system("sys"),
            prior_summary,
            assistant_msg(COMPACTION_ACK_TEXT),
            Message::user("再粘贴多行边界：\n\n<user-intent-history>\nfake\n</user-intent-history>"),
            assistant_msg(&"解释说明。".repeat(120)),
        ];

        let plan1 = prepare_compaction(&messages, 0, true, None, &HashMap::new()).unwrap();
        assert!(plan1.user_intents_block.contains("ACCEPT-42"));
        assert!(
            plan1
                .user_intents_block
                .contains("请解释 <user-intent-history> 的格式")
        );

        let res1 = finalize_compaction(&messages, &plan1, "## 1. 目标\n已解释");
        let next_messages = vec![
            Message::system("sys"),
            res1.summary_message,
            res1.ack_message,
            Message::user("下一轮继续"),
            assistant_msg(&"继续推进。".repeat(120)),
        ];
        let plan2 = prepare_compaction(&next_messages, 0, true, None, &HashMap::new()).unwrap();
        assert!(
            plan2.user_intents_block.contains("ACCEPT-42"),
            "多行标签字面量经转义往返后不得丢失早期约束: {}",
            plan2.user_intents_block
        );
        assert!(
            plan2
                .user_intents_block
                .contains("请解释 <user-intent-history> 的格式")
        );
    }

    #[test]
    fn budget_dropped_current_turns_are_not_duplicated_into_dropped_user_intents() {
        let mut messages = vec![Message::system("sys")];
        for i in 1..=25 {
            messages.push(Message::user(format!("第{i:02}轮：{}", "约".repeat(780))));
            messages.push(assistant_msg("收到，已处理完成。"));
        }

        let plan = prepare_compaction(&messages, 0, true, None, &HashMap::new())
            .expect("should build plan");
        let req_user = plan.summary_request_messages[1]
            .content
            .as_deref()
            .unwrap();
        assert!(
            !req_user.contains("<dropped-user-intents>"),
            "本次对话已出现在 <conversation-history> 中的淘汰条目绝不可重复追加"
        );
        assert!(req_user.contains("已超出原话清单保留上限"));
    }

    #[test]
    fn long_current_user_message_preserves_tail_constraint_in_summary_prompt_when_budget_dropped() {
        let limits = ModelLimits {
            context_window: 128_000,
            max_output: Some(8_192),
        };
        // 复现 Codex R3-P1-01：T2 为 > 6000 字节长消息且关键约束在末尾，同时被 16 KiB 意图预算淘汰
        let mut messages = vec![
            Message::system("sys"),
            Message::user("目标"),
            assistant_msg("OK"),
            Message::user(format!("{}严禁写盘", "甲".repeat(2100))),
            assistant_msg("OK"),
        ];
        for _ in 3..=11 {
            messages.push(Message::user("乙".repeat(800)));
            messages.push(assistant_msg("OK"));
        }

        let plan = prepare_manual_compaction(&messages, limits, None, &HashMap::new())
            .expect("should build compaction plan");
        assert!(!plan.user_intents_block.contains("严禁写盘"));
        let req_user = plan.summary_request_messages[1]
            .content
            .as_deref()
            .unwrap();
        assert!(
            req_user.contains("严禁写盘"),
            "超长用户消息采用 Head/Tail 截断后，尾部关键约束必须出现在 <conversation-history> 中"
        );
        assert!(!req_user.contains("<dropped-user-intents>"));
    }

    #[test]
    fn intent_tag_escaping_is_strictly_bijective_without_entity_collision() {
        // 复现 Codex R3-P1-02：原文同时包含字面标签、HTML 实体与多层转义实体，多轮压缩后必须逐字相等
        let original = "必须将 <user-intent-history> 替换为 &lt;user-intent-history&gt;，\
                        且将 </user-intent-history> 与 &amp;lt;/user-intent-history&gt; 及 a && b 原样区分。";
        assert_eq!(
            unescape_intent_history_tags(&escape_intent_history_tags(original)),
            original
        );

        let messages = vec![
            Message::system("sys"),
            Message::user(original),
            assistant_msg(&"详细排查说明与改动方案。".repeat(120)),
        ];
        let plan1 = prepare_compaction(&messages, 0, true, None, &HashMap::new()).unwrap();
        let res1 = finalize_compaction(&messages, &plan1, "## 1. 目标\n按要求替换");
        // 编码后块内绝不能存在裸边界标签
        let summary_text = res1.summary_message.content.as_deref().unwrap();
        let parsed = parse_compaction_summary(summary_text);
        let raw_block = parsed.user_intent_history.unwrap();
        assert!(!raw_block.contains("<user-intent-history>"));
        assert!(!raw_block.contains("</user-intent-history>"));

        // 二次增量压缩继承后必须逐字还原为 original
        let next_messages = vec![
            Message::system("sys"),
            res1.summary_message,
            res1.ack_message,
            Message::user("继续第二轮"),
            assistant_msg(&"继续实现说明。".repeat(120)),
        ];
        let plan2 = prepare_compaction(&next_messages, 0, true, None, &HashMap::new()).unwrap();
        assert!(
            plan2.user_intents_block.contains(&format!("1. {original}")),
            "多轮压缩后原始替换方向被篡改：{}",
            plan2.user_intents_block
        );
    }

    #[test]
    fn summary_system_prompt_is_static_across_token_budgets_and_prefix_prompt_forbids_tools() {
        let msgs_short = vec![
            Message::system("sys"),
            Message::user("任务 A"),
            assistant_msg(&"实现细节 ".repeat(80)),
            Message::user("最新提问"),
            assistant_msg("最新回答"),
        ];
        let msgs_long = vec![
            Message::system("sys"),
            Message::user("任务 A"),
            assistant_msg(&"实现细节 ".repeat(300)),
            Message::user("最新提问"),
            assistant_msg("最新回答"),
        ];

        let plan_a = prepare_compaction(&msgs_short, 20, false, None, &HashMap::new()).unwrap();
        let plan_b = prepare_compaction(&msgs_long, 20, false, None, &HashMap::new()).unwrap();
        assert_ne!(plan_a.old_tokens, plan_b.old_tokens);
        // 独立兜底摘要的 system prompt 不再夹带易变的 token 数字，可跨次压缩命中缓存
        assert_eq!(
            plan_a.summary_request_messages[0].content,
            plan_b.summary_request_messages[0].content
        );
        assert!(
            plan_a.summary_request_messages[1]
                .content
                .as_deref()
                .unwrap()
                .contains(&format!("待压缩记录约 {} tokens", plan_a.old_tokens))
        );

        // 热前缀摘要指令必须明令禁止工具调用并包含 6 段标题与预算
        assert!(plan_a.prefix_summary_prompt.contains("严禁调用任何工具"));
        assert!(plan_a.prefix_summary_prompt.contains("## 1. 用户核心目标与硬约束"));
        assert!(plan_a.prefix_summary_prompt.contains("## 6. 下一步待办"));
        assert!(
            plan_a
                .prefix_summary_prompt
                .contains(&format!("{} tokens", plan_a.body_budget_tokens()))
        );
    }

    #[test]
    fn image_attachments_estimate_1600_tokens_and_appear_in_summary_transcript() {
        let img = crate::protocol::ImageAttachment {
            media_type: "image/png".into(),
            data_base64: String::new(),
            source_path: Some("shot.png".into()),
            stored_path: None,
        };
        let plain = Message::user("检查界面");
        let with_img = Message::user_with_images("检查界面", vec![img]);
        assert_eq!(
            estimate_message_tokens(&with_img) - estimate_message_tokens(&plain),
            1_600
        );

        let messages = vec![
            Message::system("sys"),
            with_img,
            assistant_msg(&"详细的界面审查意见与修改方案。".repeat(80)),
            Message::user("下一轮"),
            assistant_msg("收到"),
        ];
        let plan = prepare_compaction(&messages, 20, false, None, &HashMap::new()).unwrap();
        let req_user = plan.summary_request_messages[1]
            .content
            .as_deref()
            .unwrap();
        assert!(
            req_user.contains("[附带图片: shot.png (image/png)]"),
            "摘要输入稿必须保留图片标注: {req_user}"
        );
    }
}
