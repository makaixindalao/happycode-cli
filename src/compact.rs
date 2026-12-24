//! 双层上下文压缩引擎（M3.5）：
//! - 第一层（零 LLM 成本）：批量折叠早期大型工具输出（`prune_old_tool_outputs`）
//! - 第二层（结构化交接压缩）：安全边界切分 + 代码级文件追踪 + 用户原始意图保留（短消息全文、大粘贴 Head/Tail 折叠并附归档路径）+ 6 段式增量 LLM 摘要

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::ops::Range;
use std::path::PathBuf;

use serde_json::Value;

use crate::llm::{Message, ModelLimits};

/// 触发第一层（工具输出折叠）的上下文占比阈值
pub const PRUNE_TRIGGER_RATIO: f64 = 0.60;
/// 触发第二层（自动结构化压缩）的上下文占比阈值
pub const AUTO_COMPACT_TRIGGER_RATIO: f64 = 0.80;
/// 为模型输出预留的空间占窗口的上限。
/// 部分模型声明的最大输出等于整个窗口，若全额预留，水位会降到 0 而每步都触发压缩
pub const MAX_OUTPUT_RESERVE_RATIO: f64 = 0.50;
/// 第一层折叠时，从末尾往前保护的最近上下文 token 预算
pub const PROTECT_RECENT_TOOL_TOKENS: u64 = 20_000;
/// 第二层压缩时，原样保留的最近对话 token 预算
pub const KEEP_RECENT_TOKENS: u64 = 16_000;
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
    pub summary_request_messages: Vec<Message>,
    pub user_intents_block: String,
    pub files: FileTracker,
    pub old_message_count: usize,
}

/// 第二层压缩的最终落盘/回填结果
#[derive(Debug, Clone)]
pub struct CompactionResult {
    pub summary_message: Message,
    pub ack_message: Message,
    pub kept_messages: Vec<Message>,
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
    pub before_tokens: u64,
    pub after_tokens: u64,
    pub summarized_count: usize,
    pub kept_count: usize,
}

/// 第二层自动压缩的触发水位：取「窗口 × 80%」与「窗口 − 输出预留」中较小者
pub fn auto_compact_threshold(limits: ModelLimits) -> u64 {
    let window = limits.context_window as f64;
    let reserve = (limits.max_output.unwrap_or(0) as f64).min(window * MAX_OUTPUT_RESERVE_RATIO);
    (window * AUTO_COMPACT_TRIGGER_RATIO)
        .min(window - reserve)
        .round() as u64
}

/// 第一层工具输出折叠的触发水位：随压缩水位等比下调，确保零成本的折叠始终先于压缩触发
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

/// 估算单条消息的 token 数（含正文、推理内容、工具调用参数及固定协议开销）
pub fn estimate_message_tokens(msg: &Message) -> u64 {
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

/// 查找安全的历史切分点 `cut_index`（保留 `messages[cut_index..]`，压缩 `messages[1..cut_index]`）：
/// - 内部切分点 `1 < i < messages.len()` 只允许落在普通 `role == "user"` 消息边界上，
///   严禁切分 `assistant(tool_calls)` 与其对应的 `role == "tool"` 结果。
/// - 从末尾回扫，在 `keep_recent_tokens` 预算内保留尽可能多的最近完整轮次；
///   若最新一轮自身已超过预算，则退回至最近一个合法用户边界。
/// - 若不存在内部合法切分点：手动模式且 `messages.len() > 1` 返回 `Some(messages.len())` 压缩全部历史；自动模式返回 `None`。
#[cfg_attr(not(test), allow(dead_code))]
pub fn find_safe_cut_point(
    messages: &[Message],
    keep_recent_tokens: u64,
    manual: bool,
) -> Option<usize> {
    find_safe_cut_point_up_to(messages, keep_recent_tokens, manual, None)
}

/// 在不超过 `max_cut_index` 的前提下寻找安全切分点（保留本轮首步未完成消息不被摘要吸收）。
/// 若默认预算内找不到合法切点但 `<= max_cut_index` 存在合法 `user` 边界，则回退至最近的合法边界以压缩旧历史。
pub fn find_safe_cut_point_up_to(
    messages: &[Message],
    keep_recent_tokens: u64,
    manual: bool,
    max_cut_index: Option<usize>,
) -> Option<usize> {
    if messages.len() <= 1 || (!manual && messages.len() <= 2) {
        return None;
    }

    let limit = max_cut_index
        .map_or(messages.len() - 1, |m| m.min(messages.len() - 1));
    if limit < 2 {
        return if manual && max_cut_index.is_none() {
            Some(messages.len())
        } else {
            None
        };
    }

    let mut tail_tokens: u64 = messages
        .get(limit + 1..)
        .map_or(0, |tail| tail.iter().map(estimate_message_tokens).sum());
    let mut best_cut: Option<usize> = None;

    for idx in (2..=limit).rev() {
        let msg = &messages[idx];
        tail_tokens = tail_tokens.saturating_add(estimate_message_tokens(msg));
        let is_valid_cut = msg.role == "user" && !is_compaction_summary(msg);

        if tail_tokens <= keep_recent_tokens {
            if is_valid_cut {
                best_cut = Some(idx);
            }
        } else if best_cut.is_some() {
            break;
        } else if is_valid_cut {
            // 最新一轮单轮体积（或本轮首步大粘贴）已超过预算，但仍存在更早历史可压缩：退回该安全边界
            best_cut = Some(idx);
            break;
        }
    }

    if best_cut.is_some() {
        return best_cut;
    }

    if manual && max_cut_index.is_none() {
        Some(messages.len())
    } else {
        None
    }
}

/// 从历史消息中代码级提取读/写文件清单（扫描工具调用参数，并合并先前压缩摘要中的文件记录）
pub fn extract_file_operations(messages: &[Message]) -> FileTracker {
    let mut read_set: BTreeSet<String> = BTreeSet::new();
    let mut modified_set: BTreeSet<String> = BTreeSet::new();

    for msg in messages {
        if let Some(content) = msg
            .content
            .as_deref()
            .filter(|_| is_compaction_summary(msg))
        {
            if let Some(section) = extract_xml_section(content, "read-files") {
                collect_file_lines(section, &mut read_set);
            }
            if let Some(section) = extract_xml_section(content, "modified-files") {
                collect_file_lines(section, &mut modified_set);
            }
        }

        if msg.role != "assistant" {
            continue;
        }
        let Some(tool_calls) = &msg.tool_calls else {
            continue;
        };

        for call in tool_calls {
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
                .filter(|p| !p.is_empty())
            {
                target_set.insert(path.to_string());
            }
        }
    }

    FileTracker {
        read_files: read_set.into_iter().collect(),
        modified_files: modified_set.into_iter().collect(),
    }
}

/// 收集 `messages[1..]` 中的全部历史用户意图：
/// - 先承接早期压缩摘要中的 `<user-intent-history>` 条目
/// - 普通短消息（<= 800 字符）全文原样保留；大段粘贴保留头 400 + 尾 400 字符并附归档路径（若有）
/// - 超出 `USER_INTENT_TOTAL_MAX_BYTES` 时永久锁定第 1 条（原始目标），再从最新条目倒序贪心填充
pub fn collect_user_intents(messages: &[Message], paste_refs: &HashMap<usize, PathBuf>) -> String {
    if messages.len() <= 1 {
        return String::new();
    }
    collect_user_intents_with_offset(messages, 1..messages.len(), paste_refs)
}

/// 按原消息切片的绝对区间收集用户意图，保证 `paste_refs` 索引与原始 `messages` 严格对齐
fn collect_user_intents_with_offset(
    messages: &[Message],
    range: Range<usize>,
    paste_refs: &HashMap<usize, PathBuf>,
) -> String {
    let end = range.end.min(messages.len());
    let start = range.start.min(end);
    let mut items: Vec<String> = Vec::new();

    for (idx, msg) in messages[..end].iter().enumerate().skip(start) {
        if is_compaction_summary(msg) {
            if let Some(section) = msg
                .content
                .as_deref()
                .and_then(|c| extract_xml_section(c, "user-intent-history"))
            {
                items.extend(parse_prior_user_intents(section));
            }
            continue;
        }

        if msg.role != "user" {
            continue;
        }
        let Some(content) = msg.content.as_deref() else {
            continue;
        };
        let trimmed = strip_system_reminders(content).trim();
        if trimmed.is_empty() {
            continue;
        }

        items.push(format_single_user_intent(trimmed, paste_refs.get(&idx)));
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

/// 同 [`prepare_compaction`]，额外允许指定 `max_cut_index` 以保护未完成首步的消息边界不被压缩吸收。
pub fn prepare_compaction_up_to(
    messages: &[Message],
    keep_recent_tokens: u64,
    manual: bool,
    focus: Option<&str>,
    paste_refs: &HashMap<usize, PathBuf>,
    max_cut_index: Option<usize>,
) -> Option<CompactionPlan> {
    let cut_index =
        find_safe_cut_point_up_to(messages, keep_recent_tokens, manual, max_cut_index)?;
    let old_slice = &messages[1..cut_index];

    let files = extract_file_operations(old_slice);
    let user_intents_block = collect_user_intents(&messages[..cut_index], paste_refs);
    let has_prior_summary = old_slice.iter().any(is_compaction_summary);

    let system_prompt = build_summary_system_prompt(has_prior_summary, focus);
    let transcript = serialize_messages_for_summary(messages, 1..cut_index, paste_refs);
    let user_prompt = format!(
        "请基于以下待压缩的历史对话记录，提炼高密度的 6 段式结构化交接摘要：\n\n<conversation-history>\n{transcript}\n</conversation-history>"
    );

    Some(CompactionPlan {
        cut_index,
        summary_request_messages: vec![Message::system(system_prompt), Message::user(user_prompt)],
        user_intents_block,
        files,
        old_message_count: old_slice.len(),
    })
}

/// 第二层压缩收尾：拼装带结构化 XML 元数据的摘要消息、助手确认消息及截断后的保留消息，并统计前后 token 变化
pub fn finalize_compaction(
    messages: &[Message],
    plan: &CompactionPlan,
    llm_summary: &str,
) -> CompactionResult {
    let mut body = String::from(COMPACTION_SUMMARY_HEADER);
    let trimmed_summary = llm_summary.trim();
    if !trimmed_summary.is_empty() {
        body.push_str("\n\n");
        body.push_str(trimmed_summary);
    }

    if !plan.user_intents_block.trim().is_empty() {
        body.push_str("\n\n<user-intent-history>\n");
        body.push_str(plan.user_intents_block.trim());
        body.push_str("\n</user-intent-history>");
    }

    if !plan.files.read_files.is_empty() {
        body.push_str("\n\n<read-files>\n");
        body.push_str(&plan.files.read_files.join("\n"));
        body.push_str("\n</read-files>");
    }

    if !plan.files.modified_files.is_empty() {
        body.push_str("\n\n<modified-files>\n");
        body.push_str(&plan.files.modified_files.join("\n"));
        body.push_str("\n</modified-files>");
    }

    let summary_message = Message::user(body);
    let ack_message = Message {
        role: "assistant".to_string(),
        content: Some(COMPACTION_ACK_TEXT.to_string()),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
    };

    let cut = plan.cut_index.min(messages.len());
    let kept_messages = messages[cut..].to_vec();

    let before_tokens = estimate_messages_tokens(messages);
    let system_tokens = messages.first().map_or(0, estimate_message_tokens);
    let after_tokens = system_tokens
        .saturating_add(estimate_message_tokens(&summary_message))
        .saturating_add(estimate_message_tokens(&ack_message))
        .saturating_add(estimate_messages_tokens(&kept_messages));

    CompactionResult {
        summary_message,
        ack_message,
        kept_count: kept_messages.len(),
        kept_messages,
        read_files: plan.files.read_files.clone(),
        modified_files: plan.files.modified_files.clone(),
        before_tokens,
        after_tokens,
        summarized_count: plan.old_message_count,
    }
}

/// 构造 6 段式结构化摘要系统提示词
fn build_summary_system_prompt(has_prior_summary: bool, focus: Option<&str>) -> String {
    let mut prompt = String::from(
        "你是编程助手上下文压缩专家。你的唯一任务是将过往对话压缩为高密度、高保真的中文结构化交接文档，使后续模型在无缝衔接后能立即继续工作。\n\
         要求：\n\
         - 严格按照以下 6 个固定二级标题组织输出，不要输出标题之外的寒暄、解释或工具调用：\n\
         ## 1. 用户核心目标与硬约束\n\
         ## 2. 关键技术决策\n\
         ## 3. 文件与代码改动摘要\n\
         ## 4. 遇到的报错、根因与已避开的坑\n\
         ## 5. 当前进度与验证状态\n\
         ## 6. 下一步待办\n\
         - 保留精确的文件路径、符号/函数名、命令、测试结果、报错关键信息与用户明确提出的限制条件；若某小节暂无内容请简明写“无”。\n\
         - 严禁编造对话中未出现的事实。",
    );

    if has_prior_summary {
        prompt.push_str(
            "\n\n【增量合并要求】历史记录中包含此前的压缩摘要。请以先前摘要为基底进行**增量合并与更新**：\
             完整保留仍然有效的早期目标、硬约束、技术决策和避坑记录，并融合新增的改动、验证状态与最新待办，切勿覆盖丢失早期关键信息。",
        );
    }

    if let Some(focus_text) = focus.map(str::trim).filter(|s| !s.is_empty()) {
        let _ = write!(
            prompt,
            "\n\n【重点保留指令】本次压缩请特别优先且详尽地保留与「{focus_text}」相关的所有上下文、约束、文件改动、报错结论与后续事项。"
        );
    }

    prompt
}

/// 将待压缩区间的历史消息序列化为摘要输入稿（截断大工具输出与超大粘贴以保障摘要调用安全）
fn serialize_messages_for_summary(
    messages: &[Message],
    range: Range<usize>,
    paste_refs: &HashMap<usize, PathBuf>,
) -> String {
    let end = range.end.min(messages.len());
    let start = range.start.min(end);
    let mut out = String::new();

    for (idx, msg) in messages[..end].iter().enumerate().skip(start) {
        if !out.is_empty() {
            out.push('\n');
        }

        if is_compaction_summary(msg) {
            let content = msg.content.as_deref().unwrap_or_default().trim();
            let _ = writeln!(out, "[先前压缩摘要]\n{content}");
            continue;
        }

        match msg.role.as_str() {
            "user" => {
                let content = msg.content.as_deref().unwrap_or_default();
                if content.len() > SUMMARY_PROMPT_TEXT_MAX_BYTES {
                    let clipped = truncate_utf8_bytes(content, SUMMARY_PROMPT_TEXT_MAX_BYTES);
                    let orig_len = content.len();
                    if let Some(path) = paste_refs.get(&idx) {
                        let _ = writeln!(
                            out,
                            "[用户] {clipped}\n... [大段输入已截断，原长 {orig_len} 字节，已归档至 {}]",
                            path.display()
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "[用户] {clipped}\n... [大段输入已截断，原长 {orig_len} 字节]"
                        );
                    }
                } else {
                    let _ = writeln!(out, "[用户] {content}");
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
/// 全量放得下则全部保留；超出预算时永久锁定第 1 条，并从末尾贪心填充最新条目。
fn format_user_intents_with_budget(items: &[String]) -> String {
    if items.is_empty() {
        return String::new();
    }

    let formatted: Vec<String> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| format!("{}. {item}", idx + 1))
        .collect();

    let full = formatted.join("\n");
    if full.len() <= USER_INTENT_TOTAL_MAX_BYTES || formatted.len() == 1 {
        return full;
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

    result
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
        .map(|s| s.trim().to_string())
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

/// 从文本末尾提取指定 XML 标签区块（优先取最后一对匹配，避免与正文引用冲突）
fn extract_xml_section<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let close_idx = text.rfind(&close)?;
    let before_close = &text[..close_idx];
    let open_idx = before_close.rfind(&open)?;
    let start = open_idx + open.len();
    Some(before_close[start..].trim())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{FunctionCall, ToolCall};

    fn assistant_msg(text: &str) -> Message {
        Message {
            role: "assistant".to_string(),
            content: Some(text.to_string()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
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
            tool_calls: Some(tool_calls),
            tool_call_id: None,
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
    fn find_safe_cut_point_never_splits_tool_call_and_tool_result() {
        let messages = vec![
            Message::system("sys"),
            Message::user("turn 1"),
            assistant_tool_calls(vec![("c1", "read_file", r#"{"path":"a.rs"}"#)]),
            Message::tool_result("c1", "x".repeat(400)),
            assistant_msg("turn 1 done"),
            Message::user("turn 2"),
            assistant_tool_calls(vec![("c2", "read_file", r#"{"path":"b.rs"}"#)]),
            Message::tool_result("c2", "y".repeat(2000)),
            assistant_msg("turn 2 done"),
        ];

        // 即便 keep_recent_tokens 远小于 turn 2 内的工具输出，切分点也必须回退到 turn 2 的 user（索引 5），绝不切在索引 6/7/8
        let cut = find_safe_cut_point(&messages, 100, false);
        assert_eq!(cut, Some(5));
        assert_eq!(messages[cut.unwrap()].role, "user");

        // 只有单一轮次（无内部 user 切分点）时：自动模式返回 None，手动模式返回 Some(len)
        let single_turn = vec![
            Message::system("sys"),
            Message::user("only turn"),
            assistant_tool_calls(vec![("c1", "read_file", r#"{"path":"a.rs"}"#)]),
            Message::tool_result("c1", "output"),
            assistant_msg("done"),
        ];
        assert_eq!(find_safe_cut_point(&single_turn, 10, false), None);
        assert_eq!(
            find_safe_cut_point(&single_turn, 10, true),
            Some(single_turn.len())
        );
    }

    #[test]
    fn extract_file_operations_accumulates_across_prior_summary() {
        let prior_summary = Message::user(format!(
            "{COMPACTION_SUMMARY_HEADER}\n\n## 1. 用户核心目标与硬约束\n测试\n\n\
             <read-files>\nsrc/config.rs\nsrc/llm.rs\n</read-files>\n\n\
             <modified-files>\nsrc/main.rs\n</modified-files>"
        ));

        let messages = vec![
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

        let intents = collect_user_intents(&messages, &paste_refs);
        assert!(intents.contains(&format!("1. {short_goal}")));
        assert!(intents.contains(&head_part));
        assert!(intents.contains(&tail_part));
        assert!(!intents.contains(&mid_part));
        assert!(intents.contains(
            "... [中间 250 字符大段粘贴已折叠，原文已归档至 /tmp/happycode/paste-003.txt，如需复查可 read_file] ..."
        ));

        // 无归档路径时回退为不含路径的折叠文案
        let intents_no_ref = collect_user_intents(&messages, &HashMap::new());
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

        let budgeted = collect_user_intents(&many, &HashMap::new());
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
        let plan1 = prepare_compaction(&messages, 60, false, Some("安全边界对齐"), &paste_refs)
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
        next_messages.extend(res1.kept_messages);
        next_messages.push(assistant_tool_calls(vec![
            ("c3", "read_file", r#"{"path":"src/agent.rs"}"#),
            ("c4", "edit_file", r#"{"path":"src/main.rs"}"#),
        ]));
        next_messages.push(Message::tool_result("c3", "agent code"));
        next_messages.push(Message::tool_result("c4", "patched"));
        next_messages.push(assistant_msg("已接入 main.rs"));
        next_messages.push(Message::user("第三轮：准备上线发布"));
        next_messages.push(assistant_msg("开始检查发布项"));

        let plan2 = prepare_compaction(&next_messages, 60, false, None, &HashMap::new())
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
            res2.kept_messages[0].content.as_deref(),
            Some("第三轮：准备上线发布")
        );
    }

    #[test]
    fn collect_user_intents_strips_mode_transition_system_reminders() {
        let messages = vec![
            Message::system("sys"),
            Message::user(
                "按计划开始实现\n\n<system-reminder>\n模式已从 plan 切换为 build。\n</system-reminder>",
            ),
        ];
        let intents = collect_user_intents(&messages, &HashMap::new());
        assert_eq!(intents, "1. 按计划开始实现");
    }
}
