//! 编排辅助：会话历史。发给模型的消息与会话文件都由这里维护，两者的先后与内容保持一致。
//!
//! 历史以「一步」为单位增长：模型的一次回复，连同它发起的全部工具结果。
//! - 一步提交后就是既成事实（文件可能已经改了），不再撤销；
//! - 用户的内容得到回复之前只是「待答复」，本轮中断或失败时撤回，既不留给下一轮，也不写入文件。
//! - 支持 Checkpoint 对齐（`settled_len` / `active_messages_slice` / `rewind_to` / `structural_version`）
//!   与上下文超限重试的内存级回滚（`truncate_to`）。

use anyhow::{Result, bail};
use std::collections::HashMap;
use std::path::PathBuf;

use crate::compact::{self, CompactionPlan, CompactionResult, PruneStats};
use crate::protocol::{ImageAttachment, Message};
use crate::session::{ArchivedPaste, CompactionRecord, SessionEntry, SessionStore, now_unix_secs};

/// 恢复会话时，补给没有结果的工具调用
const LOST_RESULT: &str =
    "注意：会话在此处意外中断，没有留下结果；该操作可能没有执行，也可能已部分生效，请先核实现状。";

pub struct History {
    /// 第一条总是系统提示词，末尾是待答复的用户内容
    messages: Vec<Message>,
    /// 已成定局的消息数（含 index 0 的系统提示词）；其后都是待答复的用户内容
    settled: usize,
    /// 大段粘贴的归档位置，按消息下标索引
    pastes: HashMap<usize, PathBuf>,
    store: Option<SessionStore>,
    /// 已成定局但还没写进文件的记录，下次一并补写
    unsaved: Vec<SessionEntry>,
    save_error: Option<anyhow::Error>,
    /// 估算长度超过它才再次自动压缩，避免压缩效果不好时每一步都重来
    pub compact_floor: u64,
}

impl History {
    pub fn new(system: Message, restored: Vec<Message>, store: Option<SessionStore>) -> Self {
        let mut messages = vec![system];
        messages.extend(close_open_calls(restored));
        Self {
            settled: messages.len(),
            messages,
            pastes: HashMap::new(),
            store,
            unsaved: Vec::new(),
            save_error: None,
            compact_floor: 0,
        }
    }

    /// 发给模型的全部消息
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// 消息总数（包含 index 0 的系统提示词）
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.messages.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    /// 不含 System Prompt 的已定局消息条数，供 Checkpoint 绑定与 `/rewind` 对齐使用
    pub fn settled_len(&self) -> usize {
        self.settled.saturating_sub(1)
    }

    /// 截取前 `keep_settled` 条已定局活跃消息（不含 System Prompt），供 `/fork` 克隆会话历史
    pub fn active_messages_slice(&self, keep_settled: usize) -> Vec<Message> {
        let keep = keep_settled.min(self.settled_len());
        self.messages[1..1 + keep].to_vec()
    }

    pub fn set_system(&mut self, system: Message) {
        self.messages[0] = system;
    }

    /// 大段粘贴归档为文件；内容不大或没有启用保存时返回 `None`
    pub fn archive(&self, input: &str) -> Option<ArchivedPaste> {
        let store = self.store.as_ref()?;
        store
            .maybe_archive_large_paste(input)
            .unwrap_or_else(|err| {
                tracing::warn!(error = %format!("{err:#}"), "归档大段粘贴失败");
                None
            })
    }

    /// 加入一条待答复的用户内容
    pub fn ask(&mut self, content: String, paste: Option<PathBuf>) {
        self.ask_with_images(content, Vec::new(), paste);
    }

    /// 加入一条可附带本地图片附件的待答复用户内容
    pub fn ask_with_images(
        &mut self,
        content: String,
        images: Vec<ImageAttachment>,
        paste: Option<PathBuf>,
    ) {
        if let Some(path) = paste {
            self.pastes.insert(self.messages.len(), path);
        }
        self.messages.push(Message::user_with_images(content, images));
    }

    /// 提交一步，待答复的内容随之成为定局；落盘前将新定局消息的图片附件外置归档并剥离内联 Base64
    pub fn commit(&mut self, step: Vec<Message>) {
        self.messages.extend(step);
        archive_message_images(self.store.as_ref(), &mut self.messages[self.settled..]);
        let settled = &self.messages[self.settled..];
        self.unsaved
            .extend(settled.iter().map(SessionEntry::message));
        self.settled = self.messages.len();
        self.save();
    }

    /// 撤回还没得到回复的用户内容
    pub fn withdraw(&mut self) {
        let settled = self.settled;
        if self.messages.len() > settled {
            // 上次压缩时的长度包括了这些内容
            self.compact_floor = 0;
        }
        self.messages.truncate(settled);
        self.pastes.retain(|&at, _| at < settled);
    }

    /// 将对话历史回退至 `keep_settled` 条活跃消息：
    /// 先补写未落盘记录并向 `SessionStore` 追加 `SessionEntry::Rewind`（失败时不改动内存），
    /// 再截断内存消息与粘贴引用。
    pub fn rewind_to(
        &mut self,
        keep_settled: usize,
        checkpoint_id: Option<String>,
    ) -> Result<usize> {
        self.save();
        if !self.unsaved.is_empty() {
            let reason = self
                .save_error
                .as_ref()
                .map_or_else(|| "存在未落盘记录".to_string(), |err| format!("{err:#}"));
            bail!("无法回退会话：此前有记录尚未写入磁盘（{reason}）");
        }
        let keep = keep_settled.min(self.settled_len());
        if let Some(store) = &mut self.store {
            store.append_rewind(keep, checkpoint_id)?;
        }
        let target_len = 1 + keep;
        self.messages.truncate(target_len);
        self.settled = target_len;
        self.pastes.retain(|&at, _| at < target_len);
        self.compact_floor = 0;
        Ok(keep)
    }

    /// 清空活跃历史并切换至新的会话存储（保留 System Prompt 槽位）
    pub fn clear(&mut self, new_store: Option<SessionStore>) {
        self.messages.truncate(1);
        self.settled = 1;
        self.pastes.clear();
        self.unsaved.clear();
        self.save_error = None;
        self.compact_floor = 0;
        self.store = new_store;
    }

    /// 定局的最后一条是工具结果，说明任务还没做完
    pub fn ends_with_tool_result(&self) -> bool {
        self.messages[..self.settled]
            .last()
            .is_some_and(|message| message.role == "tool")
    }

    pub fn prune_tool_outputs(&mut self) -> PruneStats {
        self.prune_tool_outputs_with_budget(compact::PROTECT_RECENT_TOOL_TOKENS)
    }

    pub fn prune_tool_outputs_with_budget(&mut self, protect_recent_tokens: u64) -> PruneStats {
        compact::prune_old_tool_outputs(&mut self.messages, protect_recent_tokens)
    }

    /// 可以参与压缩的消息：已成定局的，外加第一条待答复的内容作为切分边界
    pub fn compactable(&self) -> &[Message] {
        &self.messages[..self.messages.len().min(self.settled + 1)]
    }

    pub fn pastes(&self) -> &HashMap<usize, PathBuf> {
        &self.pastes
    }

    /// 用摘要替换切分点之前的消息。切分点来自 [`Self::compactable`]，因此不会越过待答复的内容
    pub fn replace_with_summary(&mut self, plan: &CompactionPlan, result: &CompactionResult) {
        const HEAD: usize = 3;
        let cut = plan.cut_index;
        let kept: Vec<usize> = plan
            .carried
            .iter()
            .copied()
            .chain(cut..self.messages.len())
            .collect();
        let mut kept_messages: Vec<Message> =
            kept.iter().map(|&at| self.messages[at].clone()).collect();
        let kept_settled = plan.carried.len() + self.settled.saturating_sub(cut);
        archive_message_images(self.store.as_ref(), &mut kept_messages[..kept_settled]);
        self.unsaved
            .push(SessionEntry::Compaction(Box::new(CompactionRecord {
                summary_message: result.summary_message.clone(),
                ack_message: result.ack_message.clone(),
                kept_messages: kept_messages[..kept_settled].to_vec(),
                read_files: result.read_files.clone(),
                modified_files: result.modified_files.clone(),
                created_at_secs: now_unix_secs(),
            })));

        let mut pastes = std::mem::take(&mut self.pastes);
        self.pastes = kept
            .iter()
            .enumerate()
            .filter_map(|(at, old)| Some((HEAD + at, pastes.remove(old)?)))
            .collect();
        self.messages.truncate(1);
        self.messages.push(result.summary_message.clone());
        self.messages.push(result.ack_message.clone());
        self.messages.extend(kept_messages);
        self.settled = HEAD + kept_settled;
        self.save();
    }

    /// 把还没写进文件的记录补写进去；失败时保留，等下次再试
    pub fn save(&mut self) {
        if self.unsaved.is_empty() {
            return;
        }
        let Some(store) = &mut self.store else {
            self.unsaved.clear();
            return;
        };
        match store.append(&self.unsaved) {
            Ok(()) => {
                self.unsaved.clear();
                self.save_error = None;
            }
            Err(err) => {
                tracing::error!(error = %format!("{err:#}"), unsaved = self.unsaved.len(), "保存会话失败");
                self.save_error = Some(err);
            }
        }
    }

    /// 会话没能存入文件时的原因
    pub fn save_error(&self) -> Option<&anyhow::Error> {
        self.save_error.as_ref()
    }

    /// 读取持久化会话 `.jsonl` 的当前结构变更版本（未启用持久化时返回 `Ok(None)`）
    pub fn structural_version(&self) -> Result<Option<u64>> {
        self.store
            .as_ref()
            .map(SessionStore::structural_version)
            .transpose()
    }

    /// 尚未落盘的结构变更记录条数（`Compaction` + `Rewind`），用于与磁盘 `structural_version` 对齐逻辑版本
    pub fn unsaved_structural_count(&self) -> u64 {
        self.unsaved
            .iter()
            .filter(|entry| {
                matches!(
                    entry,
                    SessionEntry::Compaction(_) | SessionEntry::Rewind { .. }
                )
            })
            .count() as u64
    }

    #[cfg(test)]
    pub fn fail_writes(&mut self, fail: bool) {
        if let Some(store) = &mut self.store {
            store.fail_writes(fail);
        }
    }
}

fn archive_message_images(store: Option<&SessionStore>, messages: &mut [Message]) {
    let Some(store) = store else {
        return;
    };
    for msg in messages {
        if !msg.images.is_empty() {
            store.archive_images(&mut msg.images);
        }
    }
}

/// 让每个工具调用都有且只有一个结果，否则接口会拒绝整段历史。
/// 会话文件可能在一步写到一半时中断，或有损坏的行被跳过
fn close_open_calls(messages: Vec<Message>) -> Vec<Message> {
    fn close(waiting: &mut Vec<String>, closed: &mut Vec<Message>) {
        let lost = |id: String| Message::tool_result(&id, LOST_RESULT.to_string());
        closed.extend(waiting.drain(..).map(lost));
    }
    let mut closed = Vec::with_capacity(messages.len());
    let mut waiting: Vec<String> = Vec::new();
    for message in messages {
        if message.role == "tool" {
            let id = message.tool_call_id.as_ref();
            if let Some(at) = waiting.iter().position(|open| Some(open) == id) {
                waiting.remove(at);
                closed.push(message);
            }
            continue;
        }
        close(&mut waiting, &mut closed);
        let calls = message.tool_calls.iter().flatten();
        waiting.extend(calls.map(|call| call.id.clone()));
        closed.push(message);
    }
    close(&mut waiting, &mut closed);
    closed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{FunctionCall, ToolCall, encode_base64};
    use std::fs;
    use std::path::Path;

    fn calls(ids: &[&str]) -> Message {
        let call = |id: &&str| ToolCall {
            id: id.to_string(),
            kind: "function".into(),
            function: FunctionCall {
                name: "bash".into(),
                arguments: "{}".into(),
            },
        };
        Message {
            tool_calls: Some(ids.iter().map(call).collect()),
            content: None,
            ..Message::assistant("")
        }
    }

    fn result(id: &str) -> Message {
        Message::tool_result(id, "ok".to_string())
    }

    /// 每条消息记作「角色:内容或调用」
    fn outline(messages: &[Message]) -> Vec<String> {
        let text = |message: &Message| match (&message.tool_call_id, &message.content) {
            (Some(id), Some(content)) if content == LOST_RESULT => format!("{id} lost"),
            (Some(id), _) => id.clone(),
            (None, content) => content.clone().unwrap_or_else(|| "calls".into()),
        };
        messages.iter().map(text).collect()
    }

    struct Saved(PathBuf);

    impl Saved {
        fn new(label: &str) -> Self {
            let name = format!("happycode_history_{label}_{}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            let _ = fs::remove_dir_all(&dir);
            Self(dir)
        }

        fn create(&self) -> History {
            let work = Path::new("/");
            let store = SessionStore::create(self.0.clone(), "s".into(), work, "m").unwrap();
            History::new(Message::system("sys"), Vec::new(), Some(store))
        }

        fn reload(&self) -> Vec<String> {
            let (_, _, messages) = SessionStore::open_existing(self.0.clone(), "s").unwrap();
            outline(&close_open_calls(messages))
        }
    }

    impl Drop for Saved {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn unanswered_questions_are_withdrawn_but_finished_steps_stay() {
        let saved = Saved::new("steps");
        let mut history = saved.create();
        history.ask("问题一".into(), None);
        history.withdraw();
        assert_eq!(outline(history.messages()), ["sys"]);

        history.ask("问题二".into(), None);
        history.commit(vec![calls(&["a"]), result("a")]);
        assert!(history.ends_with_tool_result());
        history.ask("补充".into(), Some("/p".into()));
        history.withdraw();
        assert!(history.pastes().is_empty());
        assert_eq!(outline(history.messages()), ["sys", "问题二", "calls", "a"]);
        drop(history);
        assert_eq!(saved.reload(), ["问题二", "calls", "a"]);
    }

    #[test]
    fn rewind_to_truncates_memory_and_appends_rewind_entry_for_replay() {
        let saved = Saved::new("rewind");
        let mut history = saved.create();
        history.ask("u1".into(), None);
        history.commit(vec![Message::assistant("a1")]);
        history.ask("u2".into(), Some("/p".into()));
        history.commit(vec![Message::assistant("a2")]);
        assert_eq!(history.settled_len(), 4);
        assert_eq!(history.active_messages_slice(2).len(), 2);

        let kept = history.rewind_to(2, Some("cp-0001".into())).unwrap();
        assert_eq!(kept, 2);
        assert_eq!(history.settled_len(), 2);
        assert!(history.pastes().is_empty());
        assert_eq!(history.structural_version().unwrap(), Some(1));
        drop(history);
        assert_eq!(saved.reload(), ["u1", "a1"]);
    }

    #[test]
    fn compaction_never_settles_an_unanswered_question() {
        let saved = Saved::new("compact");
        let mut history = saved.create();
        history.ask("旧".into(), None);
        history.commit(vec![Message::assistant("旧回复")]);
        history.ask("新一".into(), Some("/p1".into()));
        history.ask("新二".into(), None);
        assert_eq!(history.compactable().len(), 4);

        let mut plan =
            compact::prepare_compaction(history.compactable(), 0, false, None, history.pastes())
                .unwrap();
        plan.user_intents_block.clear();
        assert_eq!(plan.cut_index, 3);
        let result = compact::finalize_compaction(history.messages(), &plan, "摘要");
        history.replace_with_summary(&plan, &result);
        let head = [compact::COMPACTION_SUMMARY_HEADER, "\n\n摘要"].concat();
        let ack = compact::COMPACTION_ACK_TEXT;
        assert_eq!(
            outline(history.messages()),
            ["sys", &head, ack, "新一", "新二"]
        );
        assert_eq!(history.pastes().get(&3), Some(&PathBuf::from("/p1")));

        // 没得到回复就撤回：文件里也没有它；重新提问后只出现一次
        history.withdraw();
        history.ask("新三".into(), None);
        history.commit(vec![Message::assistant("回复")]);
        drop(history);
        assert_eq!(saved.reload(), [&head, ack, "新三", "回复"]);
    }

    #[test]
    fn failed_saves_are_reported_and_written_later() {
        let saved = Saved::new("retry");
        let mut history = saved.create();
        history.store.as_mut().unwrap().fail_writes(true);
        history.ask("一".into(), None);
        history.commit(vec![Message::assistant("1")]);
        assert!(history.save_error().is_some());
        history.store.as_mut().unwrap().fail_writes(false);
        // 退出前不再对话也能补写
        history.save();
        assert!(history.save_error().is_none());
        history.ask("二".into(), None);
        history.commit(vec![Message::assistant("2")]);
        assert!(history.save_error().is_none());
        drop(history);
        assert_eq!(saved.reload(), ["一", "1", "二", "2"]);
    }

    #[test]
    fn restored_calls_always_have_exactly_one_result() {
        let broken = vec![
            result("orphan"),
            Message::user("问"),
            calls(&["a", "b"]),
            result("b"),
            result("b"),
            Message::user("又问"),
            calls(&["c"]),
        ];
        let expected = ["问", "calls", "b", "a lost", "又问", "calls", "c lost"];
        assert_eq!(outline(&close_open_calls(broken)), expected);
    }

    #[test]
    fn commit_and_compaction_archive_images_without_inlining_base64_in_jsonl() {
        let saved = Saved::new("images_archive");
        let mut history = saved.create();
        let png = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 7, 8, 9];
        let b64 = encode_base64(&png);

        history.ask_with_images(
            "请看图".into(),
            vec![ImageAttachment {
                media_type: "image/png".into(),
                data_base64: b64.clone(),
                source_path: Some("ui.png".into()),
                stored_path: None,
            }],
            None,
        );
        history.commit(vec![Message::assistant("已查看图片")]);

        // 内存与磁盘均已外置归档并剥离内联 base64
        let committed_img = &history.messages()[1].images[0];
        assert!(committed_img.data_base64.is_empty());
        let stored = committed_img.stored_path.as_ref().expect("应存在 stored_path");
        assert_eq!(fs::read(stored).unwrap(), png);

        let jsonl_path = saved.0.join("s.jsonl");
        let raw_after_commit = fs::read_to_string(&jsonl_path).unwrap();
        assert!(!raw_after_commit.contains(&b64));

        // 模拟压缩保留带遗留内联 base64 的历史消息，CompactionRecord 同样剥离 base64
        history.messages[1].images[0].data_base64 = b64.clone();
        history.messages[1].images[0].stored_path = None;
        history.ask("第一轮".into(), None);
        history.commit(vec![Message::assistant("第一轮回复".repeat(80))]);
        history.ask("第二轮".into(), None);
        history.commit(vec![Message::assistant("第二轮回复")]);

        let plan = compact::prepare_compaction(
            history.compactable(),
            0,
            true,
            None,
            history.pastes(),
        )
        .unwrap();
        let mut kept_plan = plan;
        kept_plan.cut_index = 1;
        kept_plan.carried.clear();
        let res = compact::finalize_compaction(history.messages(), &kept_plan, "摘要");
        history.replace_with_summary(&kept_plan, &res);

        let raw_after_compact = fs::read_to_string(&jsonl_path).unwrap();
        assert!(
            !raw_after_compact.contains(&b64),
            "CompactionRecord 落盘前必须剥离 kept_messages 中的 base64"
        );
    }
}
