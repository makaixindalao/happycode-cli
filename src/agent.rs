use anyhow::Result;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::llm::{LlmClient, Message};
use crate::tools::ToolBox;

static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

/// 【编排层 -> 交互层】向上汇报的状态事件（Agent 本身不直接 println!，解耦 UI）
pub enum AgentEvent<'a> {
    Thinking { step: usize },
    ToolCall { name: &'a str, arguments: &'a str },
    ToolResult { name: &'a str, output: &'a str },
    AssistantMessage(&'a str),
}

/// 【大脑编排层】核心 Agent 状态机：维护历史消息 + 驱动「思考 → 调工具 → 拿结果」循环
pub struct Agent<C: LlmClient> {
    client: C,
    tools: ToolBox,
    session_id: String,
    messages: Vec<Message>,
}

impl<C: LlmClient> Agent<C> {
    pub fn new(client: C, tools: ToolBox) -> Self {
        let system_prompt = build_system_prompt(tools.root().display());
        Self {
            client,
            tools,
            session_id: generate_session_id(),
            messages: vec![Message::system(system_prompt)],
        }
    }

    /// 清空对话历史并开启新会话 ID，仅保留 System Prompt
    pub fn clear_history(&mut self) {
        self.messages.truncate(1);
        self.session_id = generate_session_id();
    }

    /// 执行一轮用户对话：如果中途出错，回滚本轮脏消息，防止历史中残留孤立的 tool_calls
    pub async fn run_turn(
        &mut self,
        user_input: &str,
        mut on_event: impl FnMut(AgentEvent<'_>),
    ) -> Result<()> {
        let checkpoint = self.messages.len();
        self.messages.push(Message::user(user_input));

        if let Err(err) = self.run_loop(&mut on_event).await {
            self.messages.truncate(checkpoint);
            return Err(err);
        }

        Ok(())
    }

    async fn run_loop(&mut self, on_event: &mut impl FnMut(AgentEvent<'_>)) -> Result<()> {
        let tool_defs = self.tools.definitions();
        let mut step = 0usize;

        loop {
            step += 1;
            on_event(AgentEvent::Thinking { step });

            let reply = self
                .client
                .chat(&self.session_id, &self.messages, &tool_defs)
                .await?;
            let tool_calls = reply.tool_calls.clone().unwrap_or_default();

            // 无论有没有 tool_calls，模型的回复都必须先写入历史
            self.messages.push(reply);

            // 如果模型不再请求调用工具，说明已经给出了最终回答，结束本轮循环
            if tool_calls.is_empty() {
                let text = self
                    .messages
                    .last()
                    .and_then(|m| m.content.as_deref())
                    .unwrap_or("");
                on_event(AgentEvent::AssistantMessage(text));
                return Ok(());
            }

            // 依次执行模型请求的每个工具，并把结果作为 role="tool" 追加回历史
            for call in &tool_calls {
                on_event(AgentEvent::ToolCall {
                    name: &call.function.name,
                    arguments: &call.function.arguments,
                });

                let output = self
                    .tools
                    .execute(&call.function.name, &call.function.arguments)
                    .await;

                on_event(AgentEvent::ToolResult {
                    name: &call.function.name,
                    output: &output,
                });

                self.messages.push(Message::tool_result(&call.id, output));
            }
        }
    }
}

fn generate_session_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("happycode-{}-{millis}-{seq}", std::process::id())
}

fn build_system_prompt(work_dir: impl std::fmt::Display) -> String {
    let shell = if cfg!(windows) {
        "PowerShell"
    } else {
        "/bin/bash"
    };
    format!(
        "你是一个运行在命令行里的编程助手（HappyCode，Auto 模式）。\n\
         当前运行环境：OS={}，Shell={}，工作目录={}。\n\
         工作原则：\n\
         1. 修改代码或回答项目问题前，先用 list_dir / read_file 查看真实文件，不要凭空猜测。\n\
         2. 局部修改已有文件时优先用 edit_file（提供足够上下文确保唯一匹配）；新建文件或整体重写时用 write_file。\n\
         3. 修改代码后，主动用 bash 运行构建或测试命令（如 cargo check / cargo test）验证结果；若报错请自行排查并修复。\n\
         4. 回答简洁、准确，说明改了哪些文件以及验证结果。",
        std::env::consts::OS,
        shell,
        work_dir
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{FunctionCall, ToolCall, ToolDefinition};
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::Mutex;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct MockLlm {
        replies: Mutex<VecDeque<Result<Message>>>,
    }

    impl LlmClient for MockLlm {
        async fn chat(
            &self,
            _session_id: &str,
            _messages: &[Message],
            _tools: &[ToolDefinition],
        ) -> Result<Message> {
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("MockLlm 预设回复已用完")
        }
    }

    #[tokio::test]
    async fn agent_loop_runs_tools_and_finishes() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("happycode_agent_test_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("note.txt"), "hello agent\n").unwrap();

        let mock = MockLlm {
            replies: Mutex::new(VecDeque::from([
                Ok(Message {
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
                }),
                Ok(Message {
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
                }),
                Ok(Message {
                    role: "assistant".into(),
                    content: Some("note.txt 的内容是 hello agent。".into()),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                }),
            ])),
        };

        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools);

        let mut called_tools = Vec::new();
        let mut final_reply = String::new();

        agent
            .run_turn("帮我看看目录里有什么并读一下 note.txt", |event| match event {
                AgentEvent::ToolCall { name, .. } => called_tools.push(name.to_string()),
                AgentEvent::AssistantMessage(text) => final_reply = text.to_string(),
                _ => {}
            })
            .await
            .unwrap();

        assert_eq!(called_tools, vec!["list_dir", "read_file"]);
        assert_eq!(final_reply, "note.txt 的内容是 hello agent。");

        // system + user + assistant(call_1) + tool(1) + assistant(call_2) + tool(2) + assistant(final)
        assert_eq!(agent.messages.len(), 7);
        assert!(
            agent.messages[5]
                .content
                .as_deref()
                .unwrap()
                .contains("hello agent")
        );

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn agent_rolls_back_history_on_llm_error() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("happycode_agent_err_{nanos}"));
        fs::create_dir_all(&dir).unwrap();

        let mock = MockLlm {
            replies: Mutex::new(VecDeque::from([Err(anyhow::anyhow!("模拟网络超时"))])),
        };

        let tools = ToolBox::new(dir.clone()).unwrap();
        let mut agent = Agent::new(mock, tools);

        let err = agent.run_turn("测试失败回滚", |_| {}).await;
        assert!(err.is_err());
        // 回滚后应只剩最初的 system 消息，不污染后续对话
        assert_eq!(agent.messages.len(), 1);

        fs::remove_dir_all(dir).unwrap();
    }
}
