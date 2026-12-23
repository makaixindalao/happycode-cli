use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::llm::Message;

/// 触发大段粘贴外置归档的字符数阈值（超过该值将写入 pastes 目录）
pub const LARGE_PASTE_CHAR_THRESHOLD: usize = 3_000;
/// 触发大段粘贴外置归档的行数阈值（超过该值将写入 pastes 目录）
pub const LARGE_PASTE_LINE_THRESHOLD: usize = 50;

/// 会话列表中首条用户消息预览的最大字节数（UTF-8 安全截断）
const PREVIEW_MAX_BYTES: usize = 60;

static SESSION_SEQ: AtomicU64 = AtomicU64::new(0);

/// 生成文件名安全的全局唯一会话 ID，格式：`happycode-<millis>-<pid>-<seq>`
pub fn generate_session_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let pid = std::process::id();
    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("happycode-{millis}-{pid}-{seq}")
}

/// 默认会话持久化目录：`~/.happycode/sessions`
pub fn default_sessions_dir() -> PathBuf {
    crate::config::default_home_dir().join("sessions")
}

/// 会话元信息（写入 `.jsonl` 文件首行）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMeta {
    pub session_id: String,
    pub work_dir: String,
    pub model: String,
    pub created_at_secs: u64,
}

/// 上下文压缩边界记录（追加到 `.jsonl`，恢复时作为新的回放起点，同时保留原始日志不删改）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionRecord {
    pub summary_message: Message,
    pub ack_message: Message,
    pub kept_messages: Vec<Message>,
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
    pub created_at_secs: u64,
}

/// 会话列表展示用的摘要信息
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub work_dir: String,
    pub model: String,
    pub created_at_secs: u64,
    pub updated_at_secs: u64,
    pub message_count: usize,
    pub preview: String,
}

/// 外置归档后的大段粘贴信息
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchivedPaste {
    pub path: PathBuf,
    pub line_count: usize,
    pub char_count: usize,
}

/// `.jsonl` 单行持久化条目（追加写，通过 `type` 字段区分记录类型）
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEntry {
    Meta(SessionMeta),
    Message { message: Message, ts: u64 },
    Compaction(Box<CompactionRecord>),
}

impl SessionEntry {
    pub fn message(message: &Message) -> Self {
        Self::Message {
            message: message.clone(),
            ts: now_unix_secs(),
        }
    }
}

/// 【持久化层】基于只追加 `.jsonl` 的会话存储与大段粘贴归档管理器。
/// 打开期间独占会话文件，避免两个进程交错写入
#[derive(Debug)]
pub struct SessionStore {
    base_dir: PathBuf,
    session_id: String,
    file_path: PathBuf,
    file: File,
    /// 完整记录的总字节数
    len: u64,
    /// 文件此时应有的长度；比 `len` 长时，多出来的是没写完的残留
    disk_len: u64,
    damaged_lines: usize,
}

impl SessionStore {
    /// 创建新会话文件并写入首行元数据记录
    pub fn create(
        base_dir: PathBuf,
        session_id: String,
        work_dir: &Path,
        model: &str,
    ) -> Result<Self> {
        validate_session_id(&session_id)?;
        fs::create_dir_all(&base_dir)
            .with_context(|| format!("创建会话目录失败: {}", base_dir.display()))?;

        let file_path = base_dir.join(format!("{session_id}.jsonl"));
        let meta = SessionMeta {
            session_id: session_id.clone(),
            work_dir: work_dir.to_string_lossy().into_owned(),
            model: model.to_string(),
            created_at_secs: now_unix_secs(),
        };

        let file = OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(&file_path)
            .with_context(|| format!("创建会话文件失败: {}", file_path.display()))?;
        lock(&file, &session_id)?;
        let mut store = Self {
            base_dir,
            session_id,
            file_path,
            file,
            len: 0,
            disk_len: 0,
            damaged_lines: 0,
        };
        store.append(&[SessionEntry::Meta(meta)])?;
        Ok(store)
    }

    /// 打开已有会话并按压缩边界回放有效对话消息（不含 System Prompt）。
    /// 末尾没写完的记录会被清除，中间损坏的行跳过，见 [`Self::damaged_lines`]
    pub fn open_existing(
        base_dir: PathBuf,
        session_id: &str,
    ) -> Result<(Self, SessionMeta, Vec<Message>)> {
        validate_session_id(session_id)?;
        let file_path = base_dir.join(format!("{session_id}.jsonl"));
        let mut file = OpenOptions::new()
            .read(true)
            .append(true)
            .open(&file_path)
            .with_context(|| format!("打开会话文件失败: {}", file_path.display()))?;
        // 先独占再读取：否则可能把另一个进程正在写的内容当成残留
        lock(&file, session_id)?;
        let mut raw = Vec::new();
        file.read_to_end(&mut raw)
            .with_context(|| format!("读取会话文件失败: {}", file_path.display()))?;
        let log = parse_log(&raw);

        let mut meta: Option<SessionMeta> = None;
        let mut active_messages: Vec<Message> = Vec::new();
        for entry in log.entries {
            match entry {
                SessionEntry::Meta(m) => {
                    meta.get_or_insert(m);
                }
                SessionEntry::Message { message, .. } => active_messages.push(message),
                SessionEntry::Compaction(rec) => {
                    active_messages = vec![rec.summary_message, rec.ack_message];
                    active_messages.extend(rec.kept_messages);
                }
            }
        }
        let Some(meta) = meta else {
            bail!("会话文件缺少元数据头: {}", file_path.display());
        };

        let mut store = Self {
            base_dir,
            session_id: session_id.to_string(),
            file_path,
            file,
            len: log.complete_len as u64,
            disk_len: raw.len() as u64,
            damaged_lines: log.damaged,
        };
        if log.needs_newline {
            store.write(b"\n")?;
        }
        Ok((store, meta, active_messages))
    }

    /// 打开时跳过的损坏行数
    pub fn damaged_lines(&self) -> usize {
        self.damaged_lines
    }

    /// 打开当前目录最近的会话，跳过正在别的 hac 里使用的；返回会话、消息与跳过的个数。
    /// 全都在使用时报错
    pub fn open_latest(base_dir: &Path, work_dir: &Path) -> Result<Option<(Self, Vec<Message>, usize)>> {
        let mut in_use = None;
        let sessions = Self::list_sessions(base_dir, Some(work_dir), usize::MAX)?;
        for (skipped, session) in sessions.iter().enumerate() {
            match Self::open_existing(base_dir.to_path_buf(), &session.session_id) {
                Ok((store, _, messages)) => return Ok(Some((store, messages, skipped))),
                Err(err) if err.is::<InUse>() => in_use = in_use.or(Some(err)),
                Err(err) => return Err(err),
            }
        }
        in_use.map_or(Ok(None), Err)
    }

    /// 扫描目录中的 `.jsonl` 会话并按最近更新时间倒序返回摘要列表
    pub fn list_sessions(
        base_dir: &Path,
        work_dir_filter: Option<&Path>,
        limit: usize,
    ) -> Result<Vec<SessionSummary>> {
        let entries = match fs::read_dir(base_dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("读取会话目录失败: {}", base_dir.display()));
            }
        };

        let mut indexed: Vec<IndexedSummary> = Vec::new();
        for entry_res in entries {
            let entry = entry_res
                .with_context(|| format!("遍历会话目录失败: {}", base_dir.display()))?;
            let path = entry.path();
            if !path.is_file() || path.extension().and_then(OsStr::to_str) != Some("jsonl") {
                continue;
            }

            let Some(item) = parse_session_summary(&path) else {
                continue;
            };

            if work_dir_filter
                .is_some_and(|filter| !work_dir_matches(&item.summary.work_dir, filter))
            {
                continue;
            }

            indexed.push(item);
        }

        indexed.sort_by(|a, b| {
            b.summary
                .updated_at_secs
                .cmp(&a.summary.updated_at_secs)
                .then_with(|| b.summary.created_at_secs.cmp(&a.summary.created_at_secs))
                .then_with(|| b.mtime.cmp(&a.mtime))
                .then_with(|| b.summary.session_id.cmp(&a.summary.session_id))
        });
        indexed.truncate(limit);

        Ok(indexed.into_iter().map(|item| item.summary).collect())
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    /// 大段粘贴外置归档目录：`<base_dir>/<session_id>_pastes`
    pub fn pastes_dir(&self) -> PathBuf {
        self.base_dir.join(format!("{}_pastes", self.session_id))
    }

    /// 追加一组记录。要么全部写入，要么报错且不留下残缺内容
    pub fn append(&mut self, entries: &[SessionEntry]) -> Result<()> {
        let mut data = Vec::new();
        for entry in entries {
            serde_json::to_writer(&mut data, entry).context("序列化会话记录失败")?;
            data.push(b'\n');
        }
        self.write(&data)
    }

    fn write(&mut self, data: &[u8]) -> Result<()> {
        let shown = self.file_path.display();
        // 不支持文件锁时可能有别的 hac 写过；编辑器、同步工具也可能把文件换成了另一个
        if !self.is_untouched() {
            return Err(Detached(shown.to_string()).into());
        }
        let written = (|| {
            if self.disk_len > self.len {
                self.file.set_len(self.len)?;
            }
            self.file.write_all(data)
        })();
        match written {
            // 比这更长说明别人也写了，下次写入前会发现
            Ok(()) => {
                self.len += data.len() as u64;
                self.disk_len = self.len;
            }
            Err(_) => {
                let _ = self.file.set_len(self.len);
                self.disk_len = self.file.metadata().map_or(self.len, |file| file.len());
            }
        }
        written.with_context(|| format!("写入会话文件失败: {shown}"))
    }

    fn is_untouched(&self) -> bool {
        let (Ok(on_disk), Ok(opened)) = (fs::metadata(&self.file_path), self.file.metadata()) else {
            return false;
        };
        #[cfg(unix)]
        let same = {
            use std::os::unix::fs::MetadataExt;
            (on_disk.dev(), on_disk.ino()) == (opened.dev(), opened.ino())
        };
        #[cfg(not(unix))]
        let same = on_disk.len() == opened.len();
        same && on_disk.len() == self.disk_len
    }

    /// 模拟磁盘不可写
    #[cfg(test)]
    pub fn fail_writes(&mut self, fail: bool) {
        self.file = match fail {
            true => File::open(&self.file_path),
            false => OpenOptions::new().append(true).open(&self.file_path),
        }
        .unwrap();
    }

    /// 检测超长用户输入并外置归档到 `<session_id>_pastes/paste_NNN.txt`
    pub fn maybe_archive_large_paste(&self, user_input: &str) -> Result<Option<ArchivedPaste>> {
        let char_count = user_input.chars().count();
        let line_count = user_input.lines().count();
        if char_count <= LARGE_PASTE_CHAR_THRESHOLD && line_count <= LARGE_PASTE_LINE_THRESHOLD {
            return Ok(None);
        }

        let pastes_dir = self.pastes_dir();
        fs::create_dir_all(&pastes_dir)
            .with_context(|| format!("创建粘贴归档目录失败: {}", pastes_dir.display()))?;

        let mut idx: u64 = 1;
        loop {
            let path = pastes_dir.join(format!("paste_{idx:03}.txt"));
            match OpenOptions::new().create_new(true).write(true).open(&path) {
                Ok(mut file) => {
                    file.write_all(user_input.as_bytes())
                        .with_context(|| format!("写入粘贴归档文件失败: {}", path.display()))?;
                    file.flush()
                        .with_context(|| format!("刷新粘贴归档文件失败: {}", path.display()))?;
                    return Ok(Some(ArchivedPaste {
                        path,
                        line_count,
                        char_count,
                    }));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    idx = idx.saturating_add(1);
                }
                Err(err) => {
                    return Err(err)
                        .with_context(|| format!("创建粘贴归档文件失败: {}", path.display()));
                }
            }
        }
    }
}

/// 独占会话文件，直到文件关闭。Windows 的文件锁会让 `/sessions` 也读不了它，因此不加
fn lock(file: &File, session_id: &str) -> Result<()> {
    if cfg!(windows) {
        return Ok(());
    }
    // 刚退出的 hac 可能还没来得及释放，稍等片刻
    for _ in 0..20 {
        match file.try_lock() {
            Ok(()) => return Ok(()),
            // 有些网络文件系统不支持文件锁
            Err(TryLockError::Error(err)) => {
                tracing::warn!(error = %err, "无法锁定会话文件");
                return Ok(());
            }
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(10)),
        }
    }
    Err(InUse(session_id.to_string()).into())
}

/// 会话文件被另一个进程占用
#[derive(Debug)]
struct InUse(String);

impl std::fmt::Display for InUse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "会话 {} 正在另一个 hac 里使用", self.0)
    }
}

impl std::error::Error for InUse {}

/// 会话文件已不是打开时的那个，或被别的程序写过；在它恢复原样之前不再写入
#[derive(Debug)]
pub struct Detached(String);

impl std::fmt::Display for Detached {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "会话文件被别的程序改动或替换过，为免覆盖已停止写入: {}", self.0)
    }
}

impl std::error::Error for Detached {}

/// 会话文件的内容
struct Log {
    entries: Vec<SessionEntry>,
    /// 到最后一条完整记录为止的字节数；其后是没写完的残留
    complete_len: usize,
    /// 最后一条记录完整，只差换行
    needs_newline: bool,
    damaged: usize,
}

/// 按字节逐行解析：残留可能断在一个汉字中间
fn parse_log(raw: &[u8]) -> Log {
    let mut log = Log {
        entries: Vec::new(),
        complete_len: raw.len(),
        needs_newline: false,
        damaged: 0,
    };
    let mut at = 0;
    for line in raw.split_inclusive(|&byte| byte == b'\n') {
        let terminated = line.ends_with(b"\n");
        match serde_json::from_slice(line) {
            Ok(entry) => {
                log.entries.push(entry);
                log.needs_newline = !terminated;
            }
            Err(_) if line.trim_ascii().is_empty() => {}
            Err(_) if terminated => log.damaged += 1,
            Err(_) => log.complete_len = at,
        }
        at += line.len();
    }
    log
}

struct IndexedSummary {
    summary: SessionSummary,
    mtime: Option<SystemTime>,
}

fn parse_session_summary(path: &Path) -> Option<IndexedSummary> {
    let mtime = fs::metadata(path).ok().and_then(|m| m.modified().ok());
    let mut meta: Option<SessionMeta> = None;
    let mut updated_at_secs: u64 = 0;
    let mut message_count: usize = 0;
    let mut preview = String::new();

    for entry in parse_log(&fs::read(path).ok()?).entries {
        match entry {
            SessionEntry::Meta(m) => {
                updated_at_secs = updated_at_secs.max(m.created_at_secs);
                meta.get_or_insert(m);
            }
            SessionEntry::Message { message, ts } => {
                message_count += 1;
                updated_at_secs = updated_at_secs.max(ts);
                if preview.is_empty() && message.role == "user" {
                    preview = make_preview(message.content.as_deref().unwrap_or(""));
                }
            }
            SessionEntry::Compaction(rec) => {
                updated_at_secs = updated_at_secs.max(rec.created_at_secs);
            }
        }
    }

    let meta = meta?;
    Some(IndexedSummary {
        summary: SessionSummary {
            session_id: meta.session_id,
            work_dir: meta.work_dir,
            model: meta.model,
            created_at_secs: meta.created_at_secs,
            updated_at_secs,
            message_count,
            preview,
        },
        mtime,
    })
}

fn validate_session_id(session_id: &str) -> Result<()> {
    if session_id.is_empty()
        || session_id == "."
        || session_id.contains("..")
        || session_id.contains('/')
        || session_id.contains('\\')
        || session_id.contains('\0')
        || Path::new(session_id).file_name() != Some(OsStr::new(session_id))
    {
        bail!("非法的 session_id: {session_id:?}");
    }
    Ok(())
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn work_dir_matches(stored: &str, filter: &Path) -> bool {
    let stored_path = Path::new(stored);
    if stored_path == filter {
        return true;
    }
    match (stored_path.canonicalize(), filter.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// 将首条用户消息规整为单行，并在 60 字节内按 UTF-8 字符边界安全截断
fn make_preview(text: &str) -> String {
    let single_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.len() <= PREVIEW_MAX_BYTES {
        return single_line;
    }
    let cut = single_line.floor_char_boundary(PREVIEW_MAX_BYTES.saturating_sub(3));
    let prefix = single_line[..cut].trim_end();
    format!("{prefix}...")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{FunctionCall, ToolCall};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let pid = std::process::id();
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("happycode_session_{label}_{nanos}_{pid}_{seq}"));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn assistant_msg(content: &str) -> Message {
        Message {
            role: "assistant".to_string(),
            content: Some(content.to_string()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    fn assert_message_eq(actual: &Message, expected: &Message) {
        assert_eq!(actual.role, expected.role);
        assert_eq!(actual.content, expected.content);
        assert_eq!(actual.reasoning_content, expected.reasoning_content);
        assert_eq!(actual.tool_call_id, expected.tool_call_id);
        let actual_calls = serde_json::to_value(&actual.tool_calls).unwrap();
        let expected_calls = serde_json::to_value(&expected.tool_calls).unwrap();
        assert_eq!(actual_calls, expected_calls);
    }

    #[test]
    fn round_trip_create_append_and_open_existing() {
        let dir = TestDir::new("round_trip");
        let work_dir = dir.path().join("project_a");
        fs::create_dir_all(&work_dir).unwrap();

        let sid = generate_session_id();
        assert!(sid.starts_with("happycode-"));
        assert_ne!(sid, generate_session_id());

        let mut store =
            SessionStore::create(dir.path().to_path_buf(), sid.clone(), &work_dir, "deepseek-chat")
                .unwrap();
        assert_eq!(store.session_id(), sid);
        assert_eq!(store.file_path(), dir.path().join(format!("{sid}.jsonl")));
        assert_eq!(store.pastes_dir(), dir.path().join(format!("{sid}_pastes")));

        let messages = [
            Message::user("请查看 Cargo.toml"),
            Message {
                role: "assistant".to_string(),
                content: None,
                reasoning_content: Some("需要先读取 Cargo.toml".to_string()),
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".to_string(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: "read_file".to_string(),
                        arguments: r#"{"path":"Cargo.toml"}"#.to_string(),
                    },
                }]),
                tool_call_id: None,
            },
            Message::tool_result("call_1", "[package]\nname = \"happycode\""),
            assistant_msg("已读取完成。"),
        ];

        store.append(&messages.each_ref().map(SessionEntry::message)).unwrap();

        // 使用期间别的进程不能打开；列出会话不受影响
        #[cfg(unix)]
        assert!(SessionStore::open_existing(dir.path().to_path_buf(), &sid).is_err());
        assert_eq!(SessionStore::list_sessions(dir.path(), None, 9).unwrap().len(), 1);
        drop(store);

        let (reopened, meta, loaded) =
            SessionStore::open_existing(dir.path().to_path_buf(), &sid).unwrap();
        assert_eq!(reopened.session_id(), sid);
        assert_eq!(meta.session_id, sid);
        assert_eq!(meta.work_dir, work_dir.to_string_lossy());
        assert_eq!(meta.model, "deepseek-chat");
        assert_eq!(loaded.len(), messages.len());
        for (actual, expected) in loaded.iter().zip(messages.iter()) {
            assert_message_eq(actual, expected);
        }
    }

    #[test]
    fn replays_from_compaction_boundary_while_preserving_raw_history() {
        let dir = TestDir::new("compaction");
        let work_dir = dir.path().join("repo");
        let sid = "sess_compact_01".to_string();

        let mut store =
            SessionStore::create(dir.path().to_path_buf(), sid.clone(), &work_dir, "deepseek-chat")
                .unwrap();
        let mut say = |message: &Message| store.append(&[SessionEntry::message(message)]).unwrap();
        say(&Message::user("早期消息 1"));
        say(&assistant_msg("早期回复 1"));
        say(&Message::user("早期消息 2"));

        let compaction = CompactionRecord {
            summary_message: Message::user("【压缩摘要】已完成基础排查"),
            ack_message: assistant_msg("明白，我将基于上述摘要继续。"),
            kept_messages: vec![Message::user("保留的最近上下文")],
            read_files: vec!["src/main.rs".to_string()],
            modified_files: vec!["src/session.rs".to_string()],
            created_at_secs: now_unix_secs(),
        };
        let post_user = Message::user("压缩后的新问题");
        let post_assistant = assistant_msg("压缩后的新回答");
        store
            .append(&[
                SessionEntry::Compaction(Box::new(compaction.clone())),
                SessionEntry::message(&post_user),
                SessionEntry::message(&post_assistant),
            ])
            .unwrap();
        let file_path = store.file_path().to_path_buf();
        drop(store);

        // 验证磁盘上的原始记录完整保留（1 meta + 3 pre + 1 compaction + 2 post = 7 行）
        let raw_content = fs::read_to_string(&file_path).unwrap();
        assert_eq!(raw_content.lines().count(), 7);
        assert!(raw_content.contains("早期消息 1"));
        assert!(raw_content.contains(r#""type":"compaction""#));

        let (_, _, active) = SessionStore::open_existing(dir.path().to_path_buf(), &sid).unwrap();
        let expected = [
            compaction.summary_message,
            compaction.ack_message,
            compaction.kept_messages[0].clone(),
            post_user,
            post_assistant,
        ];
        assert_eq!(active.len(), expected.len());
        for (actual, exp) in active.iter().zip(expected.iter()) {
            assert_message_eq(actual, exp);
        }
    }

    #[test]
    fn damaged_sessions_can_be_resumed_again_and_again() {
        let dir = TestDir::new("damaged");
        let path = dir.path().join("s.jsonl");
        let open = || {
            let (store, _, messages) =
                SessionStore::open_existing(dir.path().to_path_buf(), "s").unwrap();
            let texts: Vec<_> = messages.into_iter().filter_map(|m| m.content).collect();
            (store, texts)
        };
        let mut store =
            SessionStore::create(dir.path().to_path_buf(), "s".into(), dir.path(), "m").unwrap();
        store.append(&[SessionEntry::message(&Message::user("一"))]).unwrap();
        drop(store);
        let intact = fs::read(&path).unwrap();

        // 每一种断点：断在半行、断在汉字中间、只差换行；续写后都能再次打开
        let next = serde_json::to_vec(&SessionEntry::message(&Message::user("二"))).unwrap();
        for cut in 1..=next.len() {
            fs::write(&path, [&intact, &next[..cut]].concat()).unwrap();
            let (mut store, texts) = open();
            let kept: &[&str] = if cut == next.len() { &["一", "二"] } else { &["一"] };
            assert_eq!(texts, kept);
            store.append(&[SessionEntry::message(&Message::user("三"))]).unwrap();
            drop(store);
            let (store, texts) = open();
            assert_eq!(texts, [kept, &["三"]].concat());
            assert_eq!(store.damaged_lines(), 0);
        }

        // 旧版本在残行后续写过的文件：跳过坏行，其余照常恢复
        let good = [&next[..], b"\n"].concat();
        fs::write(&path, [&intact, &next[..9], &good, &good].concat()).unwrap();
        let (store, texts) = open();
        assert_eq!((texts, store.damaged_lines()), (vec!["一".into(), "二".into()], 1));
        assert_eq!(SessionStore::list_sessions(dir.path(), None, 9).unwrap()[0].message_count, 2);
    }

    #[test]
    fn rejects_path_traversal_session_ids() {
        let dir = TestDir::new("traversal");
        for bad in ["", ".", "..", "../escape", "a/b", "a\\b", "foo..bar"] {
            assert!(
                SessionStore::create(
                    dir.path().to_path_buf(),
                    bad.to_string(),
                    dir.path(),
                    "deepseek-chat"
                )
                .is_err(),
                "create 应拒绝非法 session_id: {bad:?}"
            );
            assert!(
                SessionStore::open_existing(dir.path().to_path_buf(), bad).is_err(),
                "open_existing 应拒绝非法 session_id: {bad:?}"
            );
        }
    }

    #[test]
    fn lists_and_finds_latest_sessions_with_work_dir_filter() {
        let dir = TestDir::new("list");
        let missing = dir.path().join("does_not_exist");
        assert!(
            SessionStore::list_sessions(&missing, None, 10)
                .unwrap()
                .is_empty()
        );
        assert!(SessionStore::open_latest(&missing, dir.path()).unwrap().is_none());

        let work_a = dir.path().join("work_a");
        let work_b = dir.path().join("work_b");
        let work_c = dir.path().join("work_c");
        fs::create_dir_all(&work_a).unwrap();
        fs::create_dir_all(&work_b).unwrap();

        // 构造三个不同更新时间的会话文件，确保排序确定性且不依赖文件系统秒级精度
        let write_raw_session = |sid: &str, entries: &[SessionEntry]| {
            let path = dir.path().join(format!("{sid}.jsonl"));
            let mut content = String::new();
            for entry in entries {
                content.push_str(&serde_json::to_string(entry).unwrap());
                content.push('\n');
            }
            fs::write(path, content).unwrap();
        };

        write_raw_session(
            "sess_a_old",
            &[
                SessionEntry::Meta(SessionMeta {
                    session_id: "sess_a_old".to_string(),
                    work_dir: work_a.to_string_lossy().into_owned(),
                    model: "deepseek-chat".to_string(),
                    created_at_secs: 1_000,
                }),
                SessionEntry::Message {
                    message: Message::user("  第一行\n  第二行测试预览  "),
                    ts: 1_010,
                },
            ],
        );

        let long_cn = "请帮我重构这个非常非常长且包含大量中文字符的多行需求说明以验证六十字节截断安全";
        write_raw_session(
            "sess_a_new",
            &[
                SessionEntry::Meta(SessionMeta {
                    session_id: "sess_a_new".to_string(),
                    work_dir: work_a.to_string_lossy().into_owned(),
                    model: "deepseek-reasoner".to_string(),
                    created_at_secs: 1_005,
                }),
                // 压缩摘要中的 user 消息不应污染首条非压缩用户预览
                SessionEntry::Compaction(Box::new(CompactionRecord {
                    summary_message: Message::user("【压缩摘要】不应作为预览"),
                    ack_message: assistant_msg("收到"),
                    kept_messages: Vec::new(),
                    read_files: Vec::new(),
                    modified_files: Vec::new(),
                    created_at_secs: 1_015,
                })),
                SessionEntry::Message {
                    message: Message::user(long_cn),
                    ts: 1_020,
                },
                SessionEntry::Message {
                    message: assistant_msg("好的"),
                    ts: 1_025,
                },
            ],
        );

        write_raw_session(
            "sess_b_latest",
            &[
                SessionEntry::Meta(SessionMeta {
                    session_id: "sess_b_latest".to_string(),
                    work_dir: work_b.to_string_lossy().into_owned(),
                    model: "deepseek-chat".to_string(),
                    created_at_secs: 1_030,
                }),
                SessionEntry::Message {
                    message: Message::user("B 项目的最新对话"),
                    ts: 1_050,
                },
            ],
        );

        let all = SessionStore::list_sessions(dir.path(), None, 10).unwrap();
        let all_ids: Vec<&str> = all.iter().map(|s| s.session_id.as_str()).collect();
        assert_eq!(all_ids, ["sess_b_latest", "sess_a_new", "sess_a_old"]);

        let limited = SessionStore::list_sessions(dir.path(), None, 2).unwrap();
        assert_eq!(limited.len(), 2);

        let only_a = SessionStore::list_sessions(dir.path(), Some(&work_a), 10).unwrap();
        assert_eq!(only_a.len(), 2);
        assert_eq!(only_a[0].session_id, "sess_a_new");
        assert_eq!(only_a[0].updated_at_secs, 1_025);
        assert_eq!(only_a[0].message_count, 2);
        assert!(only_a[0].preview.len() <= PREVIEW_MAX_BYTES);
        assert!(only_a[0].preview.starts_with("请帮我重构"));
        assert!(only_a[0].preview.ends_with("..."));
        assert!(!only_a[0].preview.contains("压缩摘要"));

        assert_eq!(only_a[1].session_id, "sess_a_old");
        assert_eq!(only_a[1].preview, "第一行 第二行测试预览");

        let latest = |work_dir: &Path| {
            let found = SessionStore::open_latest(dir.path(), work_dir).unwrap();
            found.map(|(store, _, skipped)| (store, skipped))
        };
        assert_eq!(latest(&work_b).unwrap().0.session_id(), "sess_b_latest");
        assert!(latest(&work_c).is_none());
        // 最近的正在使用时，打开更早的那个；全都在使用时报错
        let (newest, skipped) = latest(&work_a).unwrap();
        assert_eq!((newest.session_id(), skipped), ("sess_a_new", 0));
        let (older, skipped) = latest(&work_a).unwrap();
        assert_eq!((older.session_id(), skipped), ("sess_a_old", 1));
        let err = SessionStore::open_latest(dir.path(), &work_a).unwrap_err();
        assert!(err.to_string().contains("sess_a_new 正在另一个 hac 里使用"));
    }

    #[test]
    fn never_writes_over_a_file_someone_else_changed() {
        let dir = TestDir::new("foreign");
        let path = dir.path().join("s.jsonl");
        let ask = |store: &mut SessionStore, text: &str| {
            store.append(&[SessionEntry::message(&Message::user(text))])
        };
        let mut store =
            SessionStore::create(dir.path().to_path_buf(), "s".into(), dir.path(), "m").unwrap();
        ask(&mut store, "一").unwrap();

        // 不支持文件锁时，另一个 hac 写过的内容不能被截掉
        let mut raw = fs::read(&path).unwrap();
        raw.extend_from_slice("别人写的\n".as_bytes());
        fs::write(&path, &raw).unwrap();
        assert!(ask(&mut store, "二").is_err());
        assert_eq!(fs::read(&path).unwrap(), raw);

        // 文件被换成另一个时报错，而不是写到已经看不见的旧文件里
        raw.truncate(store.len as usize);
        fs::write(dir.path().join("new"), &raw).unwrap();
        fs::rename(dir.path().join("new"), &path).unwrap();
        assert!(ask(&mut store, "二").is_err());
        assert_eq!(fs::read(&path).unwrap(), raw);
    }

    #[test]
    fn archives_large_pastes_by_line_or_char_threshold() {
        let dir = TestDir::new("pastes");
        let store = SessionStore::create(
            dir.path().to_path_buf(),
            "sess_paste".to_string(),
            dir.path(),
            "deepseek-chat",
        )
        .unwrap();

        // 短文本和恰好等于阈值的输入不应触发外置归档
        assert!(store.maybe_archive_large_paste("短输入").unwrap().is_none());
        let exact_lines = (1..=LARGE_PASTE_LINE_THRESHOLD)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            store
                .maybe_archive_large_paste(&exact_lines)
                .unwrap()
                .is_none()
        );
        let exact_chars = "a".repeat(LARGE_PASTE_CHAR_THRESHOLD);
        assert!(
            store
                .maybe_archive_large_paste(&exact_chars)
                .unwrap()
                .is_none()
        );
        assert!(!store.pastes_dir().exists());

        // 超过 50 行 -> paste_001.txt
        let many_lines = (1..=LARGE_PASTE_LINE_THRESHOLD + 1)
            .map(|i| format!("日志第 {i} 行"))
            .collect::<Vec<_>>()
            .join("\n");
        let first = store
            .maybe_archive_large_paste(&many_lines)
            .unwrap()
            .expect("超过 50 行应触发归档");
        assert_eq!(first.path, store.pastes_dir().join("paste_001.txt"));
        assert_eq!(first.line_count, LARGE_PASTE_LINE_THRESHOLD + 1);
        assert_eq!(first.char_count, many_lines.chars().count());
        assert_eq!(fs::read_to_string(&first.path).unwrap(), many_lines);

        // 超过 3000 字符（单行中文） -> paste_002.txt
        let many_chars = "中".repeat(LARGE_PASTE_CHAR_THRESHOLD + 1);
        let second = store
            .maybe_archive_large_paste(&many_chars)
            .unwrap()
            .expect("超过 3000 字符应触发归档");
        assert_eq!(second.path, store.pastes_dir().join("paste_002.txt"));
        assert_eq!(second.line_count, 1);
        assert_eq!(second.char_count, LARGE_PASTE_CHAR_THRESHOLD + 1);
        assert_eq!(fs::read_to_string(&second.path).unwrap(), many_chars);
    }
}
