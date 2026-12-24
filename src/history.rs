//! 编排层：对话历史状态管理（系统提示词锚定、已定局切片、大段粘贴映射、回退截断与会话持久化）。

use anyhow::Result;
use std::collections::HashMap;
use std::ops::Range;
use std::path::PathBuf;

use crate::llm::Message;
use crate::session::{ArchivedPaste, CompactionRecord, SessionStore};

/// 对话历史管理器：
/// - `messages[0]` 永远保留当前 System Prompt（不计入 `settled_len`）
/// - `messages[1..]` 为活跃对话消息（与 `SessionStore` 回放口径严格一致）
pub struct ConversationHistory {
    messages: Vec<Message>,
    paste_refs: HashMap<usize, PathBuf>,
    session_store: Option<SessionStore>,
}

impl ConversationHistory {
    pub fn new(
        system_prompt: String,
        session_store: Option<SessionStore>,
        restored_messages: Vec<Message>,
    ) -> Self {
        let mut messages = Vec::with_capacity(1 + restored_messages.len());
        messages.push(Message::system(system_prompt));
        messages.extend(restored_messages);
        Self {
            messages,
            paste_refs: HashMap::new(),
            session_store,
        }
    }

    pub fn set_system_prompt(&mut self, system_prompt: String) {
        self.messages[0] = Message::system(system_prompt);
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn messages_mut(&mut self) -> &mut [Message] {
        &mut self.messages
    }

    /// 消息总数（包含 index 0 的 System Prompt）
    pub fn len(&self) -> usize {
        self.messages.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    /// 不含 System Prompt 的已定局消息条数，供 Checkpoint 绑定与 `/rewind` 对齐使用
    pub fn settled_len(&self) -> usize {
        self.messages.len().saturating_sub(1)
    }

    /// 截取前 `keep_settled` 条活跃消息（不含 System Prompt），供 `/fork` 克隆会话历史
    pub fn active_messages_slice(&self, keep_settled: usize) -> Vec<Message> {
        let keep = keep_settled.min(self.settled_len());
        self.messages[1..1 + keep].to_vec()
    }

    pub fn push(&mut self, message: Message) {
        self.messages.push(message);
    }

    pub fn paste_refs(&self) -> &HashMap<usize, PathBuf> {
        &self.paste_refs
    }

    /// 检测并归档超长粘贴内容；须在对应消息 push 之前调用
    pub fn archive_large_paste(&mut self, user_input: &str) -> Result<Option<ArchivedPaste>> {
        let Some(store) = &self.session_store else {
            return Ok(None);
        };
        let Some(archived) = store.maybe_archive_large_paste(user_input)? else {
            return Ok(None);
        };
        self.paste_refs
            .insert(self.messages.len(), archived.path.clone());
        Ok(Some(archived))
    }

    /// 用压缩结果原子重建活跃历史并重映射 `paste_refs`
    pub fn replace_after_compaction(
        &mut self,
        summary_message: Message,
        ack_message: Message,
        kept_messages: Vec<Message>,
        cut_index: usize,
    ) {
        let system_prompt = self.messages[0].clone();
        let mut rebuilt = Vec::with_capacity(3 + kept_messages.len());
        rebuilt.push(system_prompt);
        rebuilt.push(summary_message);
        rebuilt.push(ack_message);
        rebuilt.extend(kept_messages);

        let mut remapped_pastes = HashMap::new();
        for (&old_idx, path) in &self.paste_refs {
            if old_idx >= cut_index {
                let new_idx = 3 + (old_idx - cut_index);
                remapped_pastes.insert(new_idx, path.clone());
            }
        }

        self.messages = rebuilt;
        self.paste_refs = remapped_pastes;
    }

    /// 内存级回滚（保留 System Prompt，不追加 `SessionEntry::Rewind`）
    pub fn truncate_to(&mut self, checkpoint_len: usize) {
        let safe_len = checkpoint_len.max(1);
        self.messages.truncate(safe_len);
        self.paste_refs.retain(|&idx, _| idx < safe_len);
    }

    /// 将对话历史回退至 `keep_settled` 条活跃消息：
    /// 先向 `SessionStore` 追加 `SessionEntry::Rewind`（失败时不改动内存），再截断内存消息与粘贴引用。
    pub fn rewind_to(
        &mut self,
        keep_settled: usize,
        checkpoint_id: Option<String>,
    ) -> Result<usize> {
        let keep = keep_settled.min(self.settled_len());
        if let Some(store) = &self.session_store {
            store.append_rewind(keep, checkpoint_id)?;
        }
        let target_len = 1 + keep;
        self.messages.truncate(target_len);
        self.paste_refs.retain(|&idx, _| idx < target_len);
        Ok(keep)
    }

    /// 清空活跃历史并切换至新的会话存储（保留 System Prompt 槽位）
    pub fn clear(&mut self, new_store: Option<SessionStore>) {
        self.messages.truncate(1);
        self.paste_refs.clear();
        self.session_store = new_store;
    }

    /// 将指定索引区间的消息按序追加写入持久化存储
    pub fn persist_range(&self, range: Range<usize>) {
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

    /// 追加上下文压缩边界记录到持久化存储
    pub fn append_compaction(&self, record: &CompactionRecord) -> Result<()> {
        let Some(store) = &self.session_store else {
            return Ok(());
        };
        store.append_compaction(record)
    }

    /// 读取持久化会话 `.jsonl` 的当前结构变更版本（未启用持久化时返回 `Ok(None)`）
    pub fn structural_version(&self) -> Result<Option<u64>> {
        self.session_store
            .as_ref()
            .map(SessionStore::structural_version)
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("happycode_history_test_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn settled_len_and_active_messages_slice_exclude_system_prompt() {
        let mut history = ConversationHistory::new("sys".into(), None, Vec::new());
        assert_eq!(history.len(), 1);
        assert_eq!(history.settled_len(), 0);
        assert!(history.active_messages_slice(10).is_empty());

        history.push(Message::user("u1"));
        history.push(Message::assistant("a1"));
        history.push(Message::user("u2"));
        assert_eq!(history.settled_len(), 3);

        let slice = history.active_messages_slice(2);
        assert_eq!(slice.len(), 2);
        assert_eq!(slice[0].content.as_deref(), Some("u1"));
        assert_eq!(slice[1].content.as_deref(), Some("a1"));

        // 超出当前长度时安全钳制
        let full = history.active_messages_slice(99);
        assert_eq!(full.len(), 3);
        assert_eq!(full[2].content.as_deref(), Some("u2"));
    }

    #[test]
    fn rewind_to_truncates_memory_and_appends_rewind_entry_for_replay() {
        let dir = make_temp_dir("rewind");
        let sessions_dir = dir.join("sessions");
        let store =
            SessionStore::create(sessions_dir.clone(), "sess_hist".into(), &dir, "mock").unwrap();

        let mut history = ConversationHistory::new("sys".into(), Some(store), Vec::new());
        history.push(Message::user("u1"));
        history.push(Message::assistant("a1"));
        history.push(Message::user("u2"));
        history.push(Message::assistant("a2"));
        history.persist_range(1..history.len());
        history.paste_refs.insert(3, dir.join("paste_001.txt"));

        let kept = history.rewind_to(2, Some("cp-0001".into())).unwrap();
        assert_eq!(kept, 2);
        assert_eq!(history.settled_len(), 2);
        assert_eq!(history.messages()[0].content.as_deref(), Some("sys"));
        assert!(history.paste_refs().is_empty());

        // 原 `.jsonl` 严格只追加且包含 rewind 条目
        let raw = fs::read_to_string(sessions_dir.join("sess_hist.jsonl")).unwrap();
        assert!(raw.contains("\"type\":\"rewind\""));
        assert!(raw.contains("\"checkpoint_id\":\"cp-0001\""));

        // 重新打开后与内存保持严格一致
        let (_, _, restored) = SessionStore::open_existing(sessions_dir, "sess_hist").unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(restored[0].content.as_deref(), Some("u1"));
        assert_eq!(restored[1].content.as_deref(), Some("a1"));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rewind_to_clamps_and_never_drops_system_prompt() {
        let mut history = ConversationHistory::new("sys".into(), None, Vec::new());
        history.push(Message::user("u1"));
        assert_eq!(history.rewind_to(10, None).unwrap(), 1);
        assert_eq!(history.settled_len(), 1);

        assert_eq!(history.rewind_to(0, None).unwrap(), 0);
        assert_eq!(history.len(), 1);
        assert_eq!(history.messages()[0].role, "system");
        assert_eq!(history.messages()[0].content.as_deref(), Some("sys"));
    }
}
