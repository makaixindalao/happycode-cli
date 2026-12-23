use anyhow::Result;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

use crate::compact::{self, CompactionResult};
use crate::llm::{
    Cancelled, LlmClient, Message, ModelLimits, StreamDelta, Usage, is_cancelled_error,
};
use crate::session::{CompactionRecord, SessionStore, generate_session_id};
use crate::tools::ToolBox;

/// 【编排层 -> 交互层】向上汇报的状态事件（Agent 本身不直接 println!，解耦 UI）
pub enum AgentEvent<'a> {
    Thinking {
        step: usize,
    },
    ReasoningDelta(&'a str),
    TextDelta(&'a str),
    ToolCall {
        name: &'a str,
        arguments: &'a str,
    },
    ToolResult {
        name: &'a str,
        output: &'a str,
    },
    TurnUsage {
        usage: &'a Usage,
        context_window: u64,
    },
    AutoPruned {
        pruned_count: usize,
        saved_chars: usize,
    },
    AutoCompacted {
        before_tokens: u64,
        after_tokens: u64,
        summarized_count: usize,
        kept_count: usize,
    },
    PasteArchived {
        path: &'a Path,
        line_count: usize,
        char_count: usize,
    },
    AssistantDone,
}

/// 创建 Agent 的可选配置项
#[derive(Debug, Clone)]
pub struct AgentOptions {
    pub limits: ModelLimits,
    pub project_guide: Option<(PathBuf, String)>,
    pub session_id: Option<String>,
}

impl Default for AgentOptions {
    fn default() -> Self {
        Self {
            limits: ModelLimits {
                context_window: crate::config::DEFAULT_CONTEXT_WINDOW,
                max_output: None,
            },
            project_guide: None,
            session_id: None,
        }
    }
}

/// 【大脑编排层】核心 Agent 状态机：
/// 驱动流式「思考 → 调工具 → 回传结果」闭环、支持随时取消、两级上下文压缩与 `.jsonl` 持久化
pub struct Agent<C: LlmClient> {
    client: C,
    tools: ToolBox,
    session_id: String,
    session_store: Option<SessionStore>,
    messages: Vec<Message>,
    paste_refs: HashMap<usize, PathBuf>,
    limits: ModelLimits,
    last_usage: Option<Usage>,
}

impl<C: LlmClient> Agent<C> {
    pub fn new(
        client: C,
        mut tools: ToolBox,
        options: AgentOptions,
        session_store: Option<SessionStore>,
        restored_messages: Vec<Message>,
    ) -> Self {
        let session_id = session_store
            .as_ref()
            .map(|s| s.session_id().to_string())
            .or(options.session_id)
            .unwrap_or_else(generate_session_id);

        if let Some(store) = &session_store {
            tools.set_extra_read_dir(Some(store.pastes_dir()));
        }

        let system_prompt = build_system_prompt(tools.root(), options.project_guide.as_ref());
        let mut messages = Vec::with_capacity(1 + restored_messages.len());
        messages.push(Message::system(system_prompt));
        messages.extend(restored_messages);

        Self {
            client,
            tools,
            session_id,
            session_store,
            messages,
            paste_refs: HashMap::new(),
            limits: options.limits,
            last_usage: None,
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn estimated_context_tokens(&self) -> u64 {
        let estimated = compact::estimate_messages_tokens(&self.messages);
        self.last_usage
            .as_ref()
            .map_or(estimated, |u| u.prompt_tokens.max(estimated))
    }

    /// 清空对话历史并切换到新会话（如果启用了持久化则创建新的 `.jsonl` 文件）
    pub fn clear_history(&mut self, new_store: Option<SessionStore>) {
        self.messages.truncate(1);
        self.paste_refs.clear();
        self.last_usage = None;

        if let Some(store) = new_store {
            self.session_id = store.session_id().to_string();
            self.tools.set_extra_read_dir(Some(store.pastes_dir()));
            self.session_store = Some(store);
        } else {
            self.session_id = generate_session_id();
            self.tools.set_extra_read_dir(None);
            self.session_store = None;
        }
    }

    /// 手动执行 `/compact [focus]`
    pub async fn compact(
        &mut self,
        focus: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<Option<CompactionResult>> {
        self.compact_internal(true, focus, cancel).await
    }

    /// 执行一轮用户对话：
    /// - 大段粘贴自动归档到 `pastes/`
    /// - 超过软/硬水位自动触发两级上下文压缩
    /// - 任意时刻响应 `cancel` 优雅中断，同时保证内存与 `.jsonl` 协议合法一致
    pub async fn run_turn(
        &mut self,
        user_input: &str,
        cancel: &CancellationToken,
        mut on_event: impl FnMut(AgentEvent<'_>) + Send,
    ) -> Result<()> {
        let turn_checkpoint = self.messages.len();
        let user_msg_index = self.messages.len();

        // 若单次粘贴过大，先无损归档至会话 pastes 目录，后续压缩时可直接引用该路径
        if let Some(store) = &self.session_store
            && let Ok(Some(archived)) = store.maybe_archive_large_paste(user_input)
        {
            on_event(AgentEvent::PasteArchived {
                path: &archived.path,
                line_count: archived.line_count,
                char_count: archived.char_count,
            });
            self.paste_refs.insert(user_msg_index, archived.path);
        }

        self.messages.push(Message::user(user_input));

        match self.run_loop(turn_checkpoint, cancel, &mut on_event).await {
            Ok(()) => Ok(()),
            Err(err) => {
                // 若尚未完成任何一步工具闭环，完整回滚本轮脏数据
                if self.messages.len() <= turn_checkpoint + 1 {
                    self.rollback_to(turn_checkpoint);
                }
                Err(err)
            }
        }
    }

    async fn run_loop(
        &mut self,
        mut turn_checkpoint: usize,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
    ) -> Result<()> {
        let tool_defs = self.tools.definitions();
        let mut step = 0usize;
        let mut persisted_up_to = turn_checkpoint;

        loop {
            if cancel.is_cancelled() {
                self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                return Err(Cancelled.into());
            }

            // 每步调用 LLM 前检查是否触发自动两级压缩
            match self.maybe_auto_manage_context(cancel, on_event).await {
                Ok(true) => {
                    // 自动压缩已把当前活跃消息全部落进 CompactionRecord，同步推进游标防重复落盘
                    persisted_up_to = self.messages.len();
                    turn_checkpoint = self.messages.len();
                }
                Ok(false) => {}
                Err(_) if cancel.is_cancelled() => {
                    self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                    return Err(Cancelled.into());
                }
                Err(_) => {
                    // 自动压缩偶发失败不阻断正常对话继续执行
                }
            }

            step += 1;
            on_event(AgentEvent::Thinking { step });

            let step_checkpoint = self.messages.len();
            let mut stream_cb = |delta: StreamDelta<'_>| match delta {
                StreamDelta::Reasoning(s) => on_event(AgentEvent::ReasoningDelta(s)),
                StreamDelta::Text(s) => on_event(AgentEvent::TextDelta(s)),
            };

            let outcome = match self
                .client
                .chat_stream(
                    &self.session_id,
                    &self.messages,
                    &tool_defs,
                    cancel,
                    &mut stream_cb,
                )
                .await
            {
                Ok(out) => out,
                Err(err) => {
                    if is_cancelled_error(&err) || cancel.is_cancelled() {
                        self.rollback_to(step_checkpoint);
                        self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                        return Err(Cancelled.into());
                    }
                    // 第 1 步出错直接交给外层回滚整轮；后续步骤出错回滚当前未完成步骤并保留已完成工作
                    if step == 1 {
                        self.rollback_to(turn_checkpoint);
                    } else {
                        self.rollback_to(step_checkpoint);
                        self.persist_range(persisted_up_to..self.messages.len());
                    }
                    return Err(err);
                }
            };

            if let Some(usage) = &outcome.usage {
                self.last_usage = Some(usage.clone());
                on_event(AgentEvent::TurnUsage {
                    usage,
                    context_window: self.limits.context_window,
                });
            }

            let reply = outcome.message;
            let tool_calls = reply.tool_calls.clone().unwrap_or_default();

            // 无论有没有 tool_calls，模型的回复都必须先写入历史
            self.messages.push(reply);

            // 如果模型不再请求调用工具，说明已经给出了最终回答，落盘并结束本轮循环
            if tool_calls.is_empty() {
                self.persist_range(persisted_up_to..self.messages.len());
                on_event(AgentEvent::AssistantDone);
                return Ok(());
            }

            // 依次执行模型请求的每个工具，并把结果作为 role="tool" 追加回历史
            for call in &tool_calls {
                if cancel.is_cancelled() {
                    self.rollback_to(step_checkpoint);
                    self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                    return Err(Cancelled.into());
                }

                on_event(AgentEvent::ToolCall {
                    name: &call.function.name,
                    arguments: &call.function.arguments,
                });

                let output = self
                    .tools
                    .execute(&call.function.name, &call.function.arguments, cancel)
                    .await;

                if cancel.is_cancelled() {
                    self.rollback_to(step_checkpoint);
                    self.handle_mid_turn_cancel(turn_checkpoint, persisted_up_to);
                    return Err(Cancelled.into());
                }

                on_event(AgentEvent::ToolResult {
                    name: &call.function.name,
                    output: &output,
                });

                self.messages.push(Message::tool_result(&call.id, output));
            }

            // 本步所有 tool_calls 与 tool 结果全部配对完成，安全落盘
            self.persist_range(persisted_up_to..self.messages.len());
            persisted_up_to = self.messages.len();
        }
    }

    async fn maybe_auto_manage_context(
        &mut self,
        cancel: &CancellationToken,
        on_event: &mut (impl FnMut(AgentEvent<'_>) + Send),
    ) -> Result<bool> {
        let current = self.estimated_context_tokens();

        if current >= compact::prune_threshold(self.limits) {
            let stats =
                compact::prune_old_tool_outputs(&mut self.messages, compact::PROTECT_RECENT_TOOL_TOKENS);
            if stats.pruned_count > 0 {
                // 裁剪后重置 last_usage，避免仍按旧 prompt_tokens 误判
                self.last_usage = None;
                on_event(AgentEvent::AutoPruned {
                    pruned_count: stats.pruned_count,
                    saved_chars: stats.saved_chars,
                });
            }
        }

        let after_prune = self.estimated_context_tokens();

        if after_prune >= compact::auto_compact_threshold(self.limits)
            && let Some(res) = self.compact_internal(false, None, cancel).await?
        {
            on_event(AgentEvent::AutoCompacted {
                before_tokens: res.before_tokens,
                after_tokens: res.after_tokens,
                summarized_count: res.summarized_count,
                kept_count: res.kept_count,
            });
            return Ok(true);
        }

        Ok(false)
    }

    async fn compact_internal(
        &mut self,
        manual: bool,
        focus: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<Option<CompactionResult>> {
        let Some(plan) = compact::prepare_compaction(
            &self.messages,
            compact::KEEP_RECENT_TOKENS,
            manual,
            focus,
            &self.paste_refs,
        ) else {
            return Ok(None);
        };

        let outcome = self
            .client
            .chat_once(&self.session_id, &plan.summary_request_messages, cancel)
            .await?;

        let summary_text = outcome.message.content.as_deref().unwrap_or("").trim();
        let result = compact::finalize_compaction(&self.messages, &plan, summary_text);

        // 原子替换内存消息历史（保持索引 0 的 System Prompt）
        let system_prompt = self.messages[0].clone();
        let mut rebuilt = Vec::with_capacity(3 + result.kept_messages.len());
        rebuilt.push(system_prompt);
        rebuilt.push(result.summary_message.clone());
        rebuilt.push(result.ack_message.clone());
        rebuilt.extend(result.kept_messages.clone());

        // 同步重映射保留尾部里的大段粘贴索引，供下次压缩继续精准关联
        let mut remapped_pastes = HashMap::new();
        for (&old_idx, path) in &self.paste_refs {
            if old_idx >= plan.cut_index {
                let new_idx = 3 + (old_idx - plan.cut_index);
                remapped_pastes.insert(new_idx, path.clone());
            }
        }

        self.messages = rebuilt;
        self.paste_refs = remapped_pastes;
        self.last_usage = None;

        // 非破坏追加压缩边界记录到 `.jsonl`
        if let Some(store) = &self.session_store {
            let record = CompactionRecord {
                summary_message: result.summary_message.clone(),
                ack_message: result.ack_message.clone(),
                kept_messages: result.kept_messages.clone(),
                read_files: result.read_files.clone(),
                modified_files: result.modified_files.clone(),
                created_at_secs: now_unix_secs(),
            };
            let _ = store.append_compaction(&record);
        }

        Ok(Some(result))
    }

    fn rollback_to(&mut self, checkpoint: usize) {
        self.messages.truncate(checkpoint);
        self.paste_refs.retain(|&idx, _| idx < checkpoint);
    }

    /// 中途取消时的收尾：
    /// - 若尚在第一步（还没有落盘任何完整工具步），完全回滚本轮
    /// - 若前面步骤已经真实改过文件或跑过命令，保留已完成步骤并追加中断标记，保证协议合法
    fn handle_mid_turn_cancel(&mut self, turn_checkpoint: usize, persisted_up_to: usize) {
        if persisted_up_to <= turn_checkpoint {
            self.rollback_to(turn_checkpoint);
        } else {
            let notice = Message::assistant("[本轮任务在执行中途被用户取消]");
            self.messages.push(notice);
            self.persist_range(persisted_up_to..self.messages.len());
        }
    }

    fn persist_range(&self, range: std::ops::Range<usize>) {
        let Some(store) = &self.session_store else {
            return;
        };
        if range.start >= range.end || range.end > self.messages.len() {
            return;
        }
        for msg in &self.messages[range] {
            let _ = store.append_message(msg);
        }
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn build_system_prompt(work_dir: &Path, project_guide: Option<&(PathBuf, String)>) -> String {
    let shell = if cfg!(windows) {
        "PowerShell"
    } else {
        "/bin/bash"
    };

    let mut prompt = format!(
        "你是一个运行在命令行里的编程助手（HappyCode，Auto 模式）。\n\
         当前运行环境：OS={}，Shell={}，工作目录={}。\n\
         工作原则：\n\
         1. 定位文件或搜索符号时优先使用内置的 find_files / grep（自动忽略 .gitignore），阅读代码用 read_file，查看单层目录用 list_dir，不要凭空猜测。\n\
         2. 局部修改已有文件时优先用 edit_file（提供足够上下文确保唯一匹配）；新建文件或整体重写时用 write_file。\n\
         3. 修改代码后，主动用 bash 运行构建或测试命令（如 cargo check / cargo test）验证结果；若报错请自行排查并修复。\n\
         4. 回答简洁、准确，说明改了哪些文件以及验证结果。",
        std::env::consts::OS,
        shell,
        work_dir.display()
    );

    if let Some((guide_path, guide_content)) = project_guide {
        prompt.push_str(&format!(
            "\n\n以下是当前项目的规范说明（来自 {}），请严格遵守：\n{}",
            guide_path.display(),
            guide_content
        ));
    }

    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{ChatOutcome, FunctionCall, ToolCall, ToolDefinition};
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::Mutex;

    struct MockLlm {
        stream_replies: Mutex<VecDeque<Result<ChatOutcome>>>,
        once_replies: Mutex<VecDeque<Result<ChatOutcome>>>,
    }

    impl MockLlm {
        fn with_stream(replies: Vec<Result<ChatOutcome>>) -> Self {
            Self {
                stream_replies: Mutex::new(VecDeque::from(replies)),
                once_replies: Mutex::new(VecDeque::new()),
            }
        }

        fn with_both(
            stream: Vec<Result<ChatOutcome>>,
            once: Vec<Result<ChatOutcome>>,
        ) -> Self {
            Self {
                stream_replies: Mutex::new(VecDeque::from(stream)),
                once_replies: Mutex::new(VecDeque::from(once)),
            }
        }
    }

    impl LlmClient for MockLlm {
        async fn chat_stream(
            &self,
            _session_id: &str,
            _messages: &[Message],
            _tools: &[ToolDefinition],
            cancel: &CancellationToken,
            on_delta: &mut (impl FnMut(StreamDelta<'_>) + Send),
        ) -> Result<ChatOutcome> {
            if cancel.is_cancelled() {
                return Err(Cancelled.into());
            }
            let outcome = self
                .stream_replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("MockLlm 预设流式回复已用完")?;
            if let Some(text) = outcome.message.content.as_deref() {
                on_delta(StreamDelta::Text(text));
            }
            Ok(outcome)
        }

        async fn chat_once(
            &self,
            _session_id: &str,
            _messages: &[Message],
            cancel: &CancellationToken,
        ) -> Result<ChatOutcome> {
            if cancel.is_cancelled() {
                return Err(Cancelled.into());
            }
            self.once_replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("MockLlm 预设单次回复已用完")
        }
    }

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("happycode_agent_test_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn agent_loop_streams_tools_and_finishes() {
        let dir = make_temp_dir("stream");
        fs::write(dir.join("note.txt"), "hello agent\n").unwrap();

        let mock = MockLlm::with_stream(vec![
            Ok(ChatOutcome {
                message: Message {
                    role: "assistant".into(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_1".into(),
                        kind: "function".into(),
                        function: FunctionCall {
                            name: "list_dir".into(),
                            arguments: r#"{"path":"."}"#.into(),
                        },
                    }]),
                    tool_call_id: None,
                },
                usage: None,
            }),
            Ok(ChatOutcome {
                message: Message {
                    role: "assistant".into(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_2".into(),
                        kind: "function".into(),
                        function: FunctionCall {
                            name: "read_file".into(),
                            arguments: r#"{"path":"note.txt"}"#.into(),
                        },
                    }]),
                    tool_call_id: None,
                },
                usage: None,
            }),
            Ok(ChatOutcome {
                message: Message::assistant("note.txt 的内容是 hello agent。"),
                usage: Some(Usage {
                    prompt_tokens: 500,
                    completion_tokens: 30,
                    total_tokens: 530,
                    cached_tokens: 200,
                }),
            }),
        ]);

        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), None, Vec::new());
        let cancel = CancellationToken::new();

        let mut called_tools = Vec::new();
        let mut streamed_text = String::new();
        let mut saw_usage = false;

        agent
            .run_turn(
                "帮我看看目录里有什么并读一下 note.txt",
                &cancel,
                |event| match event {
                    AgentEvent::ToolCall { name, .. } => called_tools.push(name.to_string()),
                    AgentEvent::TextDelta(s) => streamed_text.push_str(s),
                    AgentEvent::TurnUsage { usage, .. } => {
                        saw_usage = usage.prompt_tokens == 500 && usage.cached_tokens == 200;
                    }
                    _ => {}
                },
            )
            .await
            .unwrap();

        assert_eq!(called_tools, vec!["list_dir", "read_file"]);
        assert_eq!(streamed_text, "note.txt 的内容是 hello agent。");
        assert!(saw_usage);
        assert_eq!(agent.messages.len(), 7);

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn agent_rolls_back_history_on_llm_error() {
        let dir = make_temp_dir("err");

        let mock = MockLlm::with_stream(vec![Err(anyhow::anyhow!("模拟网络超时"))]);
        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), None, Vec::new());
        let cancel = CancellationToken::new();

        let err = agent.run_turn("测试失败回滚", &cancel, |_| {}).await;
        assert!(err.is_err());
        assert_eq!(agent.messages.len(), 1);

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn auto_compact_triggers_earlier_when_max_output_is_large() {
        let dir = make_temp_dir("limits");
        // 约 60K token 的历史：低于 100K 窗口的 80%，但高于预留 50K 输出后的水位
        let history = vec![
            Message::user("a".repeat(120_000)),
            Message::assistant("b".repeat(120_000)),
            Message::user("继续"),
            Message::assistant("好的"),
        ];

        for (max_output, expect_compacted) in [(None, false), (Some(50_000), true)] {
            let reply = |text: &str| {
                Ok(ChatOutcome {
                    message: Message::assistant(text),
                    usage: None,
                })
            };
            let mock = MockLlm::with_both(vec![reply("完成")], vec![reply("摘要")]);
            let options = AgentOptions {
                limits: ModelLimits {
                    context_window: 100_000,
                    max_output,
                },
                ..AgentOptions::default()
            };
            let tools = ToolBox::new(dir.clone()).unwrap();
            let mut agent = Agent::new(mock, tools, options, None, history.clone());

            let mut compacted = false;
            agent
                .run_turn("下一步", &CancellationToken::new(), |event| {
                    compacted |= matches!(event, AgentEvent::AutoCompacted { .. });
                })
                .await
                .unwrap();
            assert_eq!(compacted, expect_compacted, "max_output={max_output:?}");
        }

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn manual_compact_preserves_user_intent_and_persists_boundary() {
        let dir = make_temp_dir("compact");
        let sessions_dir = dir.join("sessions");
        fs::write(dir.join("a.txt"), "alpha\n").unwrap();

        let store =
            SessionStore::create(sessions_dir.clone(), "sess_compact".into(), &dir, "mock")
                .unwrap();

        let mock = MockLlm::with_both(
            vec![
                Ok(ChatOutcome {
                    message: Message {
                        role: "assistant".into(),
                        content: None,
                        reasoning_content: None,
                        tool_calls: Some(vec![ToolCall {
                            id: "call_1".into(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: "read_file".into(),
                                arguments: r#"{"path":"a.txt"}"#.into(),
                            },
                        }]),
                        tool_call_id: None,
                    },
                    usage: None,
                }),
                Ok(ChatOutcome {
                    message: Message::assistant("已经读完 a.txt。"),
                    usage: None,
                }),
            ],
            vec![Ok(ChatOutcome {
                message: Message::assistant("## 1. 用户核心目标与硬约束\n保留 Auto 模式。"),
                usage: None,
            })],
        );

        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools, AgentOptions::default(), Some(store), Vec::new());
        let cancel = CancellationToken::new();

        agent
            .run_turn("请读一下 a.txt，注意保持 Auto 模式", &cancel, |_| {})
            .await
            .unwrap();

        let compacted = agent
            .compact(Some("保留 Auto 模式"), &cancel)
            .await
            .unwrap()
            .expect("手动 compact 应生成压缩结果");

        assert!(compacted.read_files.contains(&"a.txt".to_string()));
        assert!(
            compacted
                .summary_message
                .content
                .as_deref()
                .unwrap()
                .contains("请读一下 a.txt，注意保持 Auto 模式")
        );

        // 验证重新打开 .jsonl 会话能从压缩边界恢复
        let (_, _, restored) = SessionStore::open_existing(sessions_dir, "sess_compact").unwrap();
        assert_eq!(restored.len(), 2);
        assert!(compact::is_compaction_summary(&restored[0]));

        fs::remove_dir_all(dir).unwrap();
    }
}
