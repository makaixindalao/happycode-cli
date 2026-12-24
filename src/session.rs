use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::protocol::Message;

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
enum SessionEntry {
    Meta(SessionMeta),
    Message {
        message: Message,
        ts: u64,
    },
    Compaction(Box<CompactionRecord>),
    Rewind {
        keep_messages: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        checkpoint_id: Option<String>,
        ts: u64,
    },
}

/// 【持久化层】基于只追加 `.jsonl` 的会话存储与大段粘贴归档管理器
#[derive(Debug, Clone)]
pub struct SessionStore {
    base_dir: PathBuf,
    session_id: String,
    file_path: PathBuf,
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

        let mut line =
            serde_json::to_string(&SessionEntry::Meta(meta)).context("序列化会话元数据失败")?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&file_path)
            .with_context(|| format!("创建会话文件失败: {}", file_path.display()))?;
        file.lock()
            .with_context(|| format!("获取会话文件互斥锁失败: {}", file_path.display()))?;
        let res = (|| -> Result<()> {
            file.write_all(line.as_bytes())
                .with_context(|| format!("写入会话元数据失败: {}", file_path.display()))?;
            file.flush()
                .with_context(|| format!("刷新会话文件失败: {}", file_path.display()))?;
            Ok(())
        })();
        let _ = file.unlock();
        res?;

        Ok(Self {
            base_dir,
            session_id,
            file_path,
        })
    }

    /// 从给定活跃消息快照克隆创建一个独立新会话（原会话不受影响）
    pub fn fork(
        base_dir: PathBuf,
        new_session_id: String,
        work_dir: &Path,
        model: &str,
        messages: &[Message],
    ) -> Result<Self> {
        let store = Self::create(base_dir, new_session_id, work_dir, model)?;
        for msg in messages {
            if let Err(err) = store.append_message(msg) {
                let _ = fs::remove_file(&store.file_path);
                return Err(err);
            }
        }
        Ok(store)
    }

    /// 打开已有会话并按压缩与回退边界回放有效对话消息（不含 System Prompt）
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn open_existing(
        base_dir: PathBuf,
        session_id: &str,
    ) -> Result<(Self, SessionMeta, Vec<Message>)> {
        let (store, meta, msgs, _version) = Self::open_existing_with_version(base_dir, session_id)?;
        Ok((store, meta, msgs))
    }

    /// 同 [`Self::open_existing`]，额外返回回放时累计的结构变更版本（`Compaction` + `Rewind` 条数），
    /// 供上层校验快照绑定表是否与本次读取的历史快照严格匹配。
    pub fn open_existing_with_version(
        base_dir: PathBuf,
        session_id: &str,
    ) -> Result<(Self, SessionMeta, Vec<Message>, u64)> {
        Self::open_existing_with_version_impl(
            base_dir,
            session_id,
            #[cfg(test)]
            None,
        )
    }

    fn open_existing_with_version_impl(
        base_dir: PathBuf,
        session_id: &str,
        #[cfg(test)] after_read: Option<&dyn Fn()>,
    ) -> Result<(Self, SessionMeta, Vec<Message>, u64)> {
        validate_session_id(session_id)?;
        let file_path = base_dir.join(format!("{session_id}.jsonl"));
        let (mut file, can_write) = match OpenOptions::new().read(true).write(true).open(&file_path)
        {
            Ok(f) => (f, true),
            Err(err) if err.kind() == io::ErrorKind::PermissionDenied => {
                let f = File::open(&file_path)
                    .with_context(|| format!("打开会话文件失败: {}", file_path.display()))?;
                (f, false)
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("打开会话文件失败: {}", file_path.display()));
            }
        };
        // 直接锁住会话 .jsonl 本身：不产生额外 .lock 文件，并保证读取、截断/补换行刷盘与 append_entry 严格互斥
        let lock_res = if can_write {
            file.lock()
        } else {
            file.lock_shared()
        };
        lock_res.with_context(|| format!("获取会话文件互斥锁失败: {}", file_path.display()))?;

        let result = (|| -> Result<(SessionMeta, Vec<Message>, u64)> {
            let mut reader = BufReader::new(&file);
            let mut buf: Vec<u8> = Vec::new();
            let mut line_no = 0usize;
            let mut offset = 0u64;
            let mut last_valid_end = 0u64;
            let mut last_valid_had_newline = true;
            let mut meta: Option<SessionMeta> = None;
            let mut active_messages: Vec<Message> = Vec::new();
            let mut structural_version: u64 = 0;
            // 按字节读取并仅容忍最后一条非空行的损坏/截断（含 UTF-8 多字节字符中途截断）
            let mut pending_err: Option<(usize, serde_json::Error)> = None;

            loop {
                buf.clear();
                let bytes_read = reader
                    .read_until(b'\n', &mut buf)
                    .with_context(|| format!("读取会话文件失败: {}", file_path.display()))?;
                if bytes_read == 0 {
                    break;
                }
                line_no += 1;
                offset += bytes_read as u64;

                let trimmed = buf.trim_ascii();
                if trimmed.is_empty() {
                    continue;
                }

                if let Some((prev_line, err)) = pending_err.take() {
                    return Err(err).with_context(|| {
                        format!(
                            "解析会话文件第 {prev_line} 行失败: {}",
                            file_path.display()
                        )
                    });
                }

                match serde_json::from_slice::<SessionEntry>(trimmed) {
                    Ok(entry) => {
                        match entry {
                            SessionEntry::Meta(m) => {
                                meta.get_or_insert(m);
                            }
                            SessionEntry::Message { message, .. } => {
                                active_messages.push(message);
                            }
                            SessionEntry::Compaction(rec) => {
                                structural_version = structural_version.saturating_add(1);
                                let rec = *rec;
                                active_messages.clear();
                                active_messages.push(rec.summary_message);
                                active_messages.push(rec.ack_message);
                                active_messages.extend(rec.kept_messages);
                            }
                            SessionEntry::Rewind { keep_messages, .. } => {
                                structural_version = structural_version.saturating_add(1);
                                active_messages.truncate(keep_messages);
                            }
                        }
                        last_valid_end = offset;
                        last_valid_had_newline = buf.ends_with(b"\n");
                    }
                    Err(err) => {
                        pending_err = Some((line_no, err));
                    }
                }
            }

            drop(reader);

            let Some(meta) = meta else {
                if let Some((line_no, err)) = pending_err {
                    return Err(err).with_context(|| {
                        format!("解析会话文件第 {line_no} 行失败: {}", file_path.display())
                    });
                }
                bail!("会话文件缺少元数据头: {}", file_path.display());
            };

            #[cfg(test)]
            if let Some(hook) = after_read {
                hook();
            }

            let mut needs_sync = false;
            if let Some((bad_line, err)) = pending_err {
                if !can_write {
                    bail!(
                        "会话文件只读，无法截断损坏末行（第 {bad_line} 行）: {} ({err})",
                        file_path.display()
                    );
                }
                tracing::warn!(
                    "检测到会话文件损坏末行（第 {bad_line} 行），已忽略并截断修复: {} ({err})",
                    file_path.display()
                );
                file.set_len(last_valid_end).with_context(|| {
                    format!("截断会话文件损坏末行失败: {}", file_path.display())
                })?;
                needs_sync = true;
            }

            if last_valid_end > 0 && !last_valid_had_newline {
                if !can_write {
                    bail!("会话文件只读，无法补齐末尾换行: {}", file_path.display());
                }
                file.seek(SeekFrom::Start(last_valid_end))
                    .with_context(|| format!("定位会话文件末尾失败: {}", file_path.display()))?;
                file.write_all(b"\n")
                    .with_context(|| format!("写入会话文件换行失败: {}", file_path.display()))?;
                needs_sync = true;
            }

            if needs_sync {
                file.sync_all().with_context(|| {
                    format!("刷盘修复后的会话文件失败: {}", file_path.display())
                })?;
            }

            Ok((meta, active_messages, structural_version))
        })();

        let _ = file.unlock();
        let (meta, active_messages, structural_version) = result?;

        let store = Self {
            base_dir,
            session_id: session_id.to_string(),
            file_path,
        };
        Ok((store, meta, active_messages, structural_version))
    }

    /// 读取当前磁盘 `.jsonl` 的结构变更版本（`Compaction` + `Rewind` 条数）作为单一真值源
    pub fn structural_version(&self) -> Result<u64> {
        let file = File::open(&self.file_path)
            .with_context(|| format!("打开会话文件失败: {}", self.file_path.display()))?;
        // 获取共享锁，避免 Windows 下与独占恢复/追加发生锁定冲突，并防止 Unix 读到并发修复中的拼接脏行
        file.lock_shared()
            .with_context(|| format!("获取会话文件共享锁失败: {}", self.file_path.display()))?;
        let res = (|| -> Result<u64> {
            let mut reader = BufReader::new(&file);
            let mut buf: Vec<u8> = Vec::new();
            let mut line_no = 0usize;
            let mut version: u64 = 0;
            let mut pending_err: Option<(usize, serde_json::Error)> = None;
            loop {
                buf.clear();
                let bytes_read = reader
                    .read_until(b'\n', &mut buf)
                    .with_context(|| format!("读取会话文件失败: {}", self.file_path.display()))?;
                if bytes_read == 0 {
                    break;
                }
                line_no += 1;
                let trimmed = buf.trim_ascii();
                if trimmed.is_empty() {
                    continue;
                }
                if let Some((prev_line, err)) = pending_err.take() {
                    return Err(err).with_context(|| {
                        format!(
                            "解析会话文件第 {prev_line} 行失败: {}",
                            self.file_path.display()
                        )
                    });
                }
                match serde_json::from_slice::<SessionEntry>(trimmed) {
                    Ok(SessionEntry::Compaction(_) | SessionEntry::Rewind { .. }) => {
                        version = version.saturating_add(1);
                    }
                    Ok(SessionEntry::Meta(_) | SessionEntry::Message { .. }) => {}
                    Err(err) => pending_err = Some((line_no, err)),
                }
            }
            Ok(version)
        })();
        let _ = file.unlock();
        res
    }

    /// 查找最近更新的会话 ID（可选按工作目录过滤）
    pub fn find_latest_session_id(
        base_dir: &Path,
        work_dir: Option<&Path>,
    ) -> Result<Option<String>> {
        let sessions = Self::list_sessions(base_dir, work_dir, 1)?;
        Ok(sessions.into_iter().next().map(|s| s.session_id))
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

    /// 子代理完整轨迹目录：`<base_dir>/<session_id>_subagents`
    pub fn subagents_dir(&self) -> PathBuf {
        self.base_dir.join(format!("{}_subagents", self.session_id))
    }

    /// 自动文件快照目录：`<base_dir>/<session_id>_checkpoints`
    pub fn checkpoints_dir(&self) -> PathBuf {
        self.base_dir
            .join(format!("{}_checkpoints", self.session_id))
    }

    /// 工作流状态与产物目录：`<base_dir>/<session_id>_workflows`
    pub fn workflows_dir(&self) -> PathBuf {
        self.base_dir.join(format!("{}_workflows", self.session_id))
    }

    /// 超大工具输出落盘目录：`<base_dir>/<session_id>_outputs`
    pub fn outputs_dir(&self) -> PathBuf {
        self.base_dir.join(format!("{}_outputs", self.session_id))
    }

    /// 追加一条对话消息到 `.jsonl` 并立即刷盘
    pub fn append_message(&self, message: &Message) -> Result<()> {
        let entry = SessionEntry::Message {
            message: message.clone(),
            ts: now_unix_secs(),
        };
        self.append_entry(&entry)
    }

    /// 追加一条上下文压缩边界记录到 `.jsonl` 并立即刷盘
    pub fn append_compaction(&self, record: &CompactionRecord) -> Result<()> {
        let entry = SessionEntry::Compaction(Box::new(record.clone()));
        self.append_entry(&entry)
    }

    /// 追加一条回退边界记录到 `.jsonl`（保持严格只追加）
    pub fn append_rewind(
        &self,
        keep_messages: usize,
        checkpoint_id: Option<String>,
    ) -> Result<()> {
        let entry = SessionEntry::Rewind {
            keep_messages,
            checkpoint_id,
            ts: now_unix_secs(),
        };
        self.append_entry(&entry)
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

    fn append_entry(&self, entry: &SessionEntry) -> Result<()> {
        let mut line = serde_json::to_string(entry).context("序列化会话记录失败")?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&self.file_path)
            .with_context(|| format!("打开会话文件失败: {}", self.file_path.display()))?;
        file.lock()
            .with_context(|| format!("获取会话文件互斥锁失败: {}", self.file_path.display()))?;
        let res = (|| -> Result<()> {
            file.write_all(line.as_bytes())
                .with_context(|| format!("写入会话文件失败: {}", self.file_path.display()))?;
            file.flush()
                .with_context(|| format!("刷新会话文件失败: {}", self.file_path.display()))?;
            Ok(())
        })();
        let _ = file.unlock();
        res
    }
}

struct IndexedSummary {
    summary: SessionSummary,
    mtime: Option<SystemTime>,
}

fn parse_session_summary(path: &Path) -> Option<IndexedSummary> {
    let file = File::open(path).ok()?;
    // 与写/修复端共享同一把会话文件锁，防止并发恢复期间读取冲突或静默漏掉活跃会话
    file.lock_shared().ok()?;
    let res = (|| -> Option<IndexedSummary> {
        let mtime = file.metadata().ok().and_then(|m| m.modified().ok());

        let mut reader = BufReader::new(&file);
        let mut buf: Vec<u8> = Vec::new();
        let mut meta: Option<SessionMeta> = None;
        let mut updated_at_secs: u64 = 0;
        let mut message_count: usize = 0;
        // 与 active_messages 位置对齐的用户消息预览槽位；压缩摘要槽位为 None，避免污染预览
        let mut active_previews: Vec<Option<String>> = Vec::new();
        let mut fallback_preview: Option<String> = None;
        let mut compaction_len: Option<usize> = None;
        let mut pending_parse_failed = false;

        loop {
            buf.clear();
            let bytes_read = reader.read_until(b'\n', &mut buf).ok()?;
            if bytes_read == 0 {
                break;
            }
            let trimmed = buf.trim_ascii();
            if trimmed.is_empty() {
                continue;
            }
            // 仅容忍尾部半行截断（含 UTF-8 多字节中途截断）；中间行损坏则忽略该损坏文件以免阻断会话列表
            if pending_parse_failed {
                return None;
            }

            match serde_json::from_slice::<SessionEntry>(trimmed) {
                Ok(SessionEntry::Meta(m)) => {
                    updated_at_secs = updated_at_secs.max(m.created_at_secs);
                    meta.get_or_insert(m);
                }
                Ok(SessionEntry::Message { message, ts }) => {
                    message_count += 1;
                    updated_at_secs = updated_at_secs.max(ts);
                    active_previews.push(message_preview(&message));
                }
                Ok(SessionEntry::Compaction(rec)) => {
                    updated_at_secs = updated_at_secs.max(rec.created_at_secs);
                    if fallback_preview.is_none() {
                        fallback_preview = active_previews.iter().flatten().next().cloned();
                    }
                    // 仅为摘要和确认消息保留空槽位；kept_messages 按实际角色与内容保留预览
                    active_previews.clear();
                    active_previews.push(None);
                    active_previews.push(None);
                    for kept in &rec.kept_messages {
                        active_previews.push(message_preview(kept));
                    }
                    compaction_len = Some(active_previews.len());
                }
                Ok(SessionEntry::Rewind {
                    keep_messages, ts, ..
                }) => {
                    updated_at_secs = updated_at_secs.max(ts);
                    message_count = message_count.min(keep_messages);
                    active_previews.truncate(keep_messages);
                    if keep_messages == 0
                        || compaction_len.is_some_and(|len| keep_messages < len)
                    {
                        fallback_preview = None;
                        compaction_len = None;
                    }
                }
                Err(_) => {
                    pending_parse_failed = true;
                }
            }
        }

        let meta = meta?;
        let updated_at_secs = updated_at_secs.max(meta.created_at_secs);
        let preview = active_previews
            .into_iter()
            .flatten()
            .next()
            .or(fallback_preview)
            .unwrap_or_default();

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
    })();
    let _ = file.unlock();
    res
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

fn now_unix_secs() -> u64 {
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

fn message_preview(message: &Message) -> Option<String> {
    (message.role == "user")
        .then_some(message.content.as_deref())
        .flatten()
        .map(make_preview)
        .filter(|s| !s.is_empty())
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
    use crate::protocol::{FunctionCall, ToolCall};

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

        let store =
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

        for msg in &messages {
            store.append_message(msg).unwrap();
        }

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

        let store =
            SessionStore::create(dir.path().to_path_buf(), sid.clone(), &work_dir, "deepseek-chat")
                .unwrap();

        store.append_message(&Message::user("早期消息 1")).unwrap();
        store.append_message(&assistant_msg("早期回复 1")).unwrap();
        store.append_message(&Message::user("早期消息 2")).unwrap();

        let compaction = CompactionRecord {
            summary_message: Message::user("【压缩摘要】已完成基础排查"),
            ack_message: assistant_msg("明白，我将基于上述摘要继续。"),
            kept_messages: vec![Message::user("保留的最近上下文")],
            read_files: vec!["src/main.rs".to_string()],
            modified_files: vec!["src/session.rs".to_string()],
            created_at_secs: now_unix_secs(),
        };
        store.append_compaction(&compaction).unwrap();

        let post_user = Message::user("压缩后的新问题");
        let post_assistant = assistant_msg("压缩后的新回答");
        store.append_message(&post_user).unwrap();
        store.append_message(&post_assistant).unwrap();

        // 验证磁盘上的原始记录完整保留（1 meta + 3 pre + 1 compaction + 2 post = 7 行）
        let raw_content = fs::read_to_string(store.file_path()).unwrap();
        let raw_lines: Vec<&str> = raw_content.lines().collect();
        assert_eq!(raw_lines.len(), 7);
        assert!(raw_content.contains("早期消息 1"));
        assert!(raw_content.contains(r#""type":"compaction""#));

        // 模拟尾部崩溃写入半行 JSON，open_existing 应能优雅跳过并正常回放
        let mut raw_file = OpenOptions::new()
            .append(true)
            .open(store.file_path())
            .unwrap();
        raw_file
            .write_all(b"{\"type\":\"message\",\"message\":{\"role\":\"us")
            .unwrap();
        raw_file.flush().unwrap();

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
        assert_eq!(
            SessionStore::find_latest_session_id(&missing, None).unwrap(),
            None
        );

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

        assert_eq!(
            SessionStore::find_latest_session_id(dir.path(), Some(&work_a)).unwrap(),
            Some("sess_a_new".to_string())
        );
        assert_eq!(
            SessionStore::find_latest_session_id(dir.path(), Some(&work_b)).unwrap(),
            Some("sess_b_latest".to_string())
        );
        assert_eq!(
            SessionStore::find_latest_session_id(dir.path(), Some(&work_c)).unwrap(),
            None
        );
        assert_eq!(
            SessionStore::find_latest_session_id(dir.path(), None).unwrap(),
            Some("sess_b_latest".to_string())
        );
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

    #[test]
    fn replays_append_only_rewind_entries_and_updates_summary() {
        let dir = TestDir::new("rewind");
        let sid = "sess_rewind".to_string();
        let store = SessionStore::create(
            dir.path().to_path_buf(),
            sid.clone(),
            dir.path(),
            "deepseek-chat",
        )
        .unwrap();

        let m1 = Message::user("第一条");
        let m2 = assistant_msg("第一条回复");
        let m3 = Message::user("第二条");
        let m4 = assistant_msg("第二条回复");
        let m5 = Message::user("回退后的新消息");
        for msg in [&m1, &m2, &m3, &m4] {
            store.append_message(msg).unwrap();
        }
        store.append_rewind(2, Some("cp_1".to_string())).unwrap();
        store.append_message(&m5).unwrap();

        // 原始 .jsonl 保持只追加（1 meta + 4 msg + 1 rewind + 1 msg = 7 行）
        let raw = fs::read_to_string(store.file_path()).unwrap();
        assert_eq!(raw.lines().count(), 7);
        assert!(raw.contains(r#""type":"rewind""#));
        assert!(raw.contains(r#""checkpoint_id":"cp_1""#));

        let (_, _, loaded) = SessionStore::open_existing(dir.path().to_path_buf(), &sid).unwrap();
        assert_eq!(loaded.len(), 3);
        assert_message_eq(&loaded[0], &m1);
        assert_message_eq(&loaded[1], &m2);
        assert_message_eq(&loaded[2], &m5);

        // 回退数大于当前消息数时安全保留全部；回退到 0 清空活跃消息
        store.append_rewind(10, None).unwrap();
        let (_, _, unchanged) =
            SessionStore::open_existing(dir.path().to_path_buf(), &sid).unwrap();
        assert_eq!(unchanged.len(), 3);

        store.append_rewind(0, None).unwrap();
        let (_, _, empty) = SessionStore::open_existing(dir.path().to_path_buf(), &sid).unwrap();
        assert!(empty.is_empty());

        let summaries = SessionStore::list_sessions(dir.path(), None, 5).unwrap();
        assert_eq!(summaries[0].message_count, 0);
        assert_eq!(summaries[0].preview, "");

        // 回退到 0 后重新追加新用户消息，摘要预览必须更新为新消息
        let fresh = Message::user("全新的首条消息");
        store.append_message(&fresh).unwrap();
        let summaries = SessionStore::list_sessions(dir.path(), None, 5).unwrap();
        assert_eq!(summaries[0].message_count, 1);
        assert_eq!(summaries[0].preview, "全新的首条消息");

        // 非零回退仅撤回首条用户消息所在位置时，预览同步清空并在追加新消息后更新
        let dir2 = TestDir::new("rewind_partial_preview");
        let s2 = SessionStore::create(
            dir2.path().to_path_buf(),
            "sess_rewind_p".to_string(),
            dir2.path(),
            "deepseek-chat",
        )
        .unwrap();
        s2.append_message(&assistant_msg("开场白")).unwrap();
        s2.append_message(&Message::user("待撤回问题")).unwrap();
        s2.append_rewind(1, None).unwrap();
        let sum2 = SessionStore::list_sessions(dir2.path(), None, 5).unwrap();
        assert_eq!(sum2[0].message_count, 1);
        assert_eq!(sum2[0].preview, "");
        s2.append_message(&Message::user("替换问题")).unwrap();
        let sum2 = SessionStore::list_sessions(dir2.path(), None, 5).unwrap();
        assert_eq!(sum2[0].message_count, 2);
        assert_eq!(sum2[0].preview, "替换问题");

        // 压缩后再回退到压缩边界之内，旧的压缩前预览必须同步清空
        s2.append_compaction(&CompactionRecord {
            summary_message: Message::user("【压缩摘要】旧内容"),
            ack_message: assistant_msg("明白"),
            kept_messages: Vec::new(),
            read_files: Vec::new(),
            modified_files: Vec::new(),
            created_at_secs: now_unix_secs(),
        })
        .unwrap();
        let sum2 = SessionStore::list_sessions(dir2.path(), None, 5).unwrap();
        assert_eq!(sum2[0].preview, "替换问题");
        s2.append_rewind(1, None).unwrap();
        let sum2 = SessionStore::list_sessions(dir2.path(), None, 5).unwrap();
        assert_eq!(sum2[0].preview, "");

        // 压缩保留两轮对话（compaction_len = 6）后回退到 4 条，仍须展示第一轮保留的用户消息预览
        let dir3 = TestDir::new("rewind_compaction_kept_preview");
        let s3 = SessionStore::create(
            dir3.path().to_path_buf(),
            "sess_rewind_kept".to_string(),
            dir3.path(),
            "deepseek-chat",
        )
        .unwrap();
        s3.append_compaction(&CompactionRecord {
            summary_message: Message::user("【压缩摘要】不应作为预览"),
            ack_message: assistant_msg("明白"),
            kept_messages: vec![
                Message::user("第一轮保留问题"),
                assistant_msg("第一轮保留回答"),
                Message::user("第二轮保留问题"),
                assistant_msg("第二轮保留回答"),
            ],
            read_files: Vec::new(),
            modified_files: Vec::new(),
            created_at_secs: now_unix_secs(),
        })
        .unwrap();
        s3.append_rewind(4, None).unwrap();
        let sum3 = SessionStore::list_sessions(dir3.path(), None, 5).unwrap();
        assert_eq!(sum3[0].preview, "第一轮保留问题");

        // 再回退到仅剩摘要与确认（keep_messages = 2）时，预览清空且不回落为摘要正文
        s3.append_rewind(2, None).unwrap();
        let sum3 = SessionStore::list_sessions(dir3.path(), None, 5).unwrap();
        assert_eq!(sum3[0].preview, "");
    }

    #[test]
    fn forks_session_and_exposes_auxiliary_directories() {
        let dir = TestDir::new("fork");
        let work_dir = dir.path().join("repo");
        let messages = vec![Message::user("hello"), assistant_msg("world")];
        let forked = SessionStore::fork(
            dir.path().to_path_buf(),
            "sess_forked".to_string(),
            &work_dir,
            "deepseek-reasoner",
            &messages,
        )
        .unwrap();

        assert_eq!(
            forked.subagents_dir(),
            dir.path().join("sess_forked_subagents")
        );
        assert_eq!(
            forked.checkpoints_dir(),
            dir.path().join("sess_forked_checkpoints")
        );
        assert_eq!(
            forked.workflows_dir(),
            dir.path().join("sess_forked_workflows")
        );
        assert_eq!(forked.outputs_dir(), dir.path().join("sess_forked_outputs"));

        let (_, meta, loaded) =
            SessionStore::open_existing(dir.path().to_path_buf(), "sess_forked").unwrap();
        assert_eq!(meta.model, "deepseek-reasoner");
        assert_eq!(loaded.len(), 2);
        assert_message_eq(&loaded[0], &messages[0]);
        assert_message_eq(&loaded[1], &messages[1]);

        assert!(
            SessionStore::fork(
                dir.path().to_path_buf(),
                "../bad".to_string(),
                &work_dir,
                "deepseek-chat",
                &messages,
            )
            .is_err()
        );
    }

    #[test]
    fn heals_torn_json_tail_and_allows_subsequent_appends() {
        let dir = TestDir::new("torn_json_tail");
        let work_dir = dir.path().join("repo");
        let sid = "sess_torn_json".to_string();
        let store = SessionStore::create(
            dir.path().to_path_buf(),
            sid.clone(),
            &work_dir,
            "deepseek-chat",
        )
        .unwrap();
        let m1 = Message::user("原始消息");
        store.append_message(&m1).unwrap();

        let mut f = OpenOptions::new()
            .append(true)
            .open(store.file_path())
            .unwrap();
        f.write_all(br#"{"type":"message","message":{"role":"user","content":"half"#)
            .unwrap();
        f.flush().unwrap();
        drop(f);

        let (repaired, _, loaded, version) =
            SessionStore::open_existing_with_version(dir.path().to_path_buf(), &sid).unwrap();
        assert_eq!(version, 0);
        assert_eq!(loaded.len(), 1);
        assert_message_eq(&loaded[0], &m1);
        assert!(fs::read(repaired.file_path()).unwrap().ends_with(b"\n"));

        let m2 = assistant_msg("恢复后回复 1");
        let m3 = Message::user("恢复后追问 2");
        repaired.append_message(&m2).unwrap();
        repaired.append_message(&m3).unwrap();

        let (_, _, reloaded, _) =
            SessionStore::open_existing_with_version(dir.path().to_path_buf(), &sid).unwrap();
        assert_eq!(reloaded.len(), 3);
        assert_message_eq(&reloaded[0], &m1);
        assert_message_eq(&reloaded[1], &m2);
        assert_message_eq(&reloaded[2], &m3);

        let summaries = SessionStore::list_sessions(dir.path(), None, 10).unwrap();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].session_id, sid);
        assert_eq!(summaries[0].message_count, 3);
    }

    #[test]
    fn heals_torn_utf8_multibyte_tail_and_preserves_visibility_before_repair() {
        let dir = TestDir::new("torn_utf8_tail");
        let work_dir = dir.path().join("repo");
        let sid = "sess_torn_utf8".to_string();
        let store = SessionStore::create(
            dir.path().to_path_buf(),
            sid.clone(),
            &work_dir,
            "deepseek-chat",
        )
        .unwrap();
        let m1 = Message::user("修复前可见消息");
        store.append_message(&m1).unwrap();

        let mut torn = br#"{"type":"message","message":{"role":"user","content":""#.to_vec();
        torn.extend_from_slice(&"中文".as_bytes()[..2]);
        let mut f = OpenOptions::new()
            .append(true)
            .open(store.file_path())
            .unwrap();
        f.write_all(&torn).unwrap();
        f.flush().unwrap();
        drop(f);

        // 修复前 list_sessions 与 structural_version 均须兼容 UTF-8 多字节半行截断
        let before_repair = SessionStore::list_sessions(dir.path(), None, 10).unwrap();
        assert_eq!(before_repair.len(), 1);
        assert_eq!(before_repair[0].session_id, sid);
        assert_eq!(before_repair[0].message_count, 1);
        assert_eq!(before_repair[0].preview, "修复前可见消息");
        assert_eq!(store.structural_version().unwrap(), 0);

        // 经 open_existing_with_version 修复后连续追加两次
        let (repaired, _, loaded, _) =
            SessionStore::open_existing_with_version(dir.path().to_path_buf(), &sid).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_message_eq(&loaded[0], &m1);

        let m2 = assistant_msg("修复后回复");
        let m3 = Message::user("继续对话");
        repaired.append_message(&m2).unwrap();
        repaired.append_message(&m3).unwrap();

        let (_, _, reloaded, _) =
            SessionStore::open_existing_with_version(dir.path().to_path_buf(), &sid).unwrap();
        assert_eq!(reloaded.len(), 3);
        assert_message_eq(&reloaded[0], &m1);
        assert_message_eq(&reloaded[1], &m2);
        assert_message_eq(&reloaded[2], &m3);

        let after_repair = SessionStore::list_sessions(dir.path(), None, 10).unwrap();
        assert_eq!(after_repair.len(), 1);
        assert_eq!(after_repair[0].session_id, sid);
        assert_eq!(after_repair[0].message_count, 3);
    }

    #[test]
    fn appends_missing_trailing_newline_on_last_valid_entry() {
        let dir = TestDir::new("missing_newline");
        let work_dir = dir.path().join("repo");
        let sid = "sess_no_nl".to_string();
        let store = SessionStore::create(
            dir.path().to_path_buf(),
            sid.clone(),
            &work_dir,
            "deepseek-chat",
        )
        .unwrap();
        let m1 = Message::user("无换行末行");
        store.append_message(&m1).unwrap();

        let mut bytes = fs::read(store.file_path()).unwrap();
        assert_eq!(bytes.pop(), Some(b'\n'));
        fs::write(store.file_path(), &bytes).unwrap();

        let (repaired, _, loaded, _) =
            SessionStore::open_existing_with_version(dir.path().to_path_buf(), &sid).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_message_eq(&loaded[0], &m1);
        assert!(fs::read(repaired.file_path()).unwrap().ends_with(b"\n"));

        let m2 = assistant_msg("不粘连");
        repaired.append_message(&m2).unwrap();
        let (_, _, reloaded, _) =
            SessionStore::open_existing_with_version(dir.path().to_path_buf(), &sid).unwrap();
        assert_eq!(reloaded.len(), 2);
        assert_message_eq(&reloaded[0], &m1);
        assert_message_eq(&reloaded[1], &m2);
    }

    #[test]
    fn rejects_middle_corrupt_line_and_missing_meta_without_mutating_file() {
        let dir = TestDir::new("bad_mid_and_no_meta");
        let work_dir = dir.path().join("repo");

        let mid_sid = "sess_bad_mid".to_string();
        let mid_store = SessionStore::create(
            dir.path().to_path_buf(),
            mid_sid.clone(),
            &work_dir,
            "deepseek-chat",
        )
        .unwrap();
        let mut mid_file = OpenOptions::new()
            .append(true)
            .open(mid_store.file_path())
            .unwrap();
        mid_file.write_all(b"{corrupt_middle\n").unwrap();
        mid_file.flush().unwrap();
        drop(mid_file);
        mid_store.append_message(&Message::user("后续合法行")).unwrap();
        let mid_raw_before = fs::read(mid_store.file_path()).unwrap();

        assert!(
            SessionStore::open_existing_with_version(dir.path().to_path_buf(), &mid_sid).is_err()
        );
        assert!(mid_store.structural_version().is_err());
        assert_eq!(fs::read(mid_store.file_path()).unwrap(), mid_raw_before);
        assert!(
            SessionStore::list_sessions(dir.path(), None, 10)
                .unwrap()
                .is_empty()
        );

        let no_meta_sid = "sess_no_meta";
        let no_meta_path = dir.path().join(format!("{no_meta_sid}.jsonl"));
        let mut bad_bytes = br#"{"type":"message",""#.to_vec();
        bad_bytes.extend_from_slice(&"中".as_bytes()[..2]);
        fs::write(&no_meta_path, &bad_bytes).unwrap();

        assert!(
            SessionStore::open_existing_with_version(dir.path().to_path_buf(), no_meta_sid)
                .is_err()
        );
        assert_eq!(
            fs::read(&no_meta_path).unwrap(),
            bad_bytes,
            "无有效 Meta 头时不得改动磁盘文件"
        );
    }

    #[test]
    fn concurrent_recovery_and_append_are_serialized_without_losing_messages() {
        use std::sync::mpsc;
        use std::time::Duration;

        // 场景 A：实例 A 读到损坏末行并持有锁期间，实例 B 的恢复 + 追加必须阻塞至 A 截断完成，不得丢失 B 的消息
        let dir_a = TestDir::new("concurrent_recover_append");
        let work_dir_a = dir_a.path().join("repo");
        let sid_a = "sess_concurrent_ab".to_string();
        let seed_a = SessionStore::create(
            dir_a.path().to_path_buf(),
            sid_a.clone(),
            &work_dir_a,
            "deepseek-chat",
        )
        .unwrap();
        let m1 = Message::user("历史消息");
        let m2 = assistant_msg("实例 B 追加消息");
        seed_a.append_message(&m1).unwrap();
        let mut raw_a = OpenOptions::new()
            .append(true)
            .open(seed_a.file_path())
            .unwrap();
        raw_a
            .write_all(br#"{"type":"message","message":{"role":"user","content":"torn"#)
            .unwrap();
        raw_a.flush().unwrap();
        drop(raw_a);

        let (entered_tx, entered_rx) = mpsc::channel();
        let (b_done_tx, b_done_rx) = mpsc::channel();
        let base_a = dir_a.path().to_path_buf();
        let sid_a_clone = sid_a.clone();
        let m2_clone = m2.clone();
        let base_a_for_a = base_a.clone();
        let sid_a_for_a = sid_a.clone();
        std::thread::scope(|s| {
            let handle_a = s.spawn(move || {
                let hook = || {
                    entered_tx.send(()).unwrap();
                    let finished_while_locked = b_done_rx
                        .recv_timeout(Duration::from_millis(150))
                        .is_ok();
                    assert!(
                        !finished_while_locked,
                        "实例 B 的恢复与追加必须在实例 A 持有修复锁期间阻塞"
                    );
                };
                SessionStore::open_existing_with_version_impl(
                    base_a_for_a,
                    &sid_a_for_a,
                    Some(&hook),
                )
                .unwrap()
            });

            entered_rx.recv().unwrap();
            let handle_b = s.spawn(|| {
                let (store_b, _, loaded_b, _) =
                    SessionStore::open_existing_with_version(base_a.clone(), &sid_a_clone).unwrap();
                store_b.append_message(&m2_clone).unwrap();
                let _ = b_done_tx.send(());
                loaded_b
            });

            let (_, _, loaded_a, _) = handle_a.join().unwrap();
            let loaded_b = handle_b.join().unwrap();
            assert_eq!(loaded_a.len(), 1);
            assert_message_eq(&loaded_a[0], &m1);
            assert_eq!(loaded_b.len(), 1);
            assert_message_eq(&loaded_b[0], &m1);
        });

        let (_, _, final_a, _) =
            SessionStore::open_existing_with_version(dir_a.path().to_path_buf(), &sid_a).unwrap();
        assert_eq!(final_a.len(), 2);
        assert_message_eq(&final_a[0], &m1);
        assert_message_eq(&final_a[1], &m2);
        let sum_a = SessionStore::list_sessions(dir_a.path(), None, 10).unwrap();
        assert_eq!(sum_a.len(), 1);
        assert_eq!(sum_a[0].message_count, 2);

        // 场景 B：实例 A 读到损坏末行并持有锁期间，实例 C 直接 append_message 必须阻塞至 A 截断完成后再追加
        let dir_b = TestDir::new("concurrent_recover_direct_append");
        let work_dir_b = dir_b.path().join("repo");
        let sid_b = "sess_concurrent_ac".to_string();
        let store_c = SessionStore::create(
            dir_b.path().to_path_buf(),
            sid_b.clone(),
            &work_dir_b,
            "deepseek-chat",
        )
        .unwrap();
        let m3 = Message::user("实例 C 直写消息");
        store_c.append_message(&m1).unwrap();
        let mut raw_b = OpenOptions::new()
            .append(true)
            .open(store_c.file_path())
            .unwrap();
        raw_b
            .write_all(br#"{"type":"message","message":{"role":"user","content":"torn"#)
            .unwrap();
        raw_b.flush().unwrap();
        drop(raw_b);

        let (entered_c_tx, entered_c_rx) = mpsc::channel();
        let (c_done_tx, c_done_rx) = mpsc::channel();
        let base_b_for_a = dir_b.path().to_path_buf();
        let sid_b_for_a = sid_b.clone();
        std::thread::scope(|s| {
            let handle_a = s.spawn(move || {
                let hook = || {
                    entered_c_tx.send(()).unwrap();
                    let finished_while_locked = c_done_rx
                        .recv_timeout(Duration::from_millis(150))
                        .is_ok();
                    assert!(
                        !finished_while_locked,
                        "实例 C 的 append_message 必须在实例 A 持有修复锁期间阻塞，防止新消息被旧偏移截断"
                    );
                };
                SessionStore::open_existing_with_version_impl(
                    base_b_for_a,
                    &sid_b_for_a,
                    Some(&hook),
                )
                .unwrap()
            });

            entered_c_rx.recv().unwrap();
            let handle_c = s.spawn(|| {
                store_c.append_message(&m3).unwrap();
                let _ = c_done_tx.send(());
            });

            handle_a.join().unwrap();
            handle_c.join().unwrap();
        });

        let (_, _, final_b, _) =
            SessionStore::open_existing_with_version(dir_b.path().to_path_buf(), &sid_b).unwrap();
        assert_eq!(final_b.len(), 2);
        assert_message_eq(&final_b[0], &m1);
        assert_message_eq(&final_b[1], &m3);
        assert!(fs::read(store_c.file_path()).unwrap().ends_with(b"\n"));
        let sum_b = SessionStore::list_sessions(dir_b.path(), None, 10).unwrap();
        assert_eq!(sum_b.len(), 1);
        assert_eq!(sum_b[0].message_count, 2);
    }

    #[test]
    fn concurrent_summary_and_structural_version_wait_for_exclusive_repair_lock() {
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = TestDir::new("concurrent_readers_shared_lock");
        let work_dir = dir.path().join("repo");
        let sid = "sess_readers_lock".to_string();
        let store = SessionStore::create(
            dir.path().to_path_buf(),
            sid.clone(),
            &work_dir,
            "deepseek-chat",
        )
        .unwrap();
        store
            .append_compaction(&CompactionRecord {
                summary_message: Message::user("【压缩摘要】"),
                ack_message: assistant_msg("明白"),
                kept_messages: vec![Message::user("保留问题")],
                read_files: Vec::new(),
                modified_files: Vec::new(),
                created_at_secs: now_unix_secs(),
            })
            .unwrap();
        let mut raw = OpenOptions::new()
            .append(true)
            .open(store.file_path())
            .unwrap();
        raw.write_all(br#"{"type":"message","message":{"role":"user","content":"torn"#)
            .unwrap();
        raw.flush().unwrap();
        drop(raw);

        let (entered_tx, entered_rx) = mpsc::channel();
        let (ver_done_tx, ver_done_rx) = mpsc::channel();
        let (list_done_tx, list_done_rx) = mpsc::channel();
        let base_for_a = dir.path().to_path_buf();
        let sid_for_a = sid.clone();
        let base_for_list = dir.path().to_path_buf();
        let (observed_version, observed_summaries) = std::thread::scope(|s| {
            let handle_a = s.spawn(move || {
                let hook = || {
                    entered_tx.send(()).unwrap();
                    assert!(
                        ver_done_rx
                            .recv_timeout(Duration::from_millis(150))
                            .is_err(),
                        "structural_version 必须在独占修复锁释放前阻塞等待共享锁"
                    );
                    assert!(
                        list_done_rx
                            .recv_timeout(Duration::from_millis(50))
                            .is_err(),
                        "list_sessions 必须在独占修复锁释放前阻塞等待共享锁"
                    );
                };
                SessionStore::open_existing_with_version_impl(
                    base_for_a,
                    &sid_for_a,
                    Some(&hook),
                )
                .unwrap()
            });

            entered_rx.recv().unwrap();
            let handle_ver = s.spawn(|| {
                let ver = store.structural_version().unwrap();
                let _ = ver_done_tx.send(());
                ver
            });
            let handle_list = s.spawn(move || {
                let summaries = SessionStore::list_sessions(&base_for_list, None, 10).unwrap();
                let _ = list_done_tx.send(());
                summaries
            });

            let (_, _, _, repair_ver) = handle_a.join().unwrap();
            assert_eq!(repair_ver, 1);
            (handle_ver.join().unwrap(), handle_list.join().unwrap())
        });

        assert_eq!(observed_version, 1);
        assert_eq!(observed_summaries.len(), 1);
        assert_eq!(observed_summaries[0].session_id, sid);
        assert_eq!(observed_summaries[0].preview, "保留问题");
        assert!(fs::read(store.file_path()).unwrap().ends_with(b"\n"));
    }
}
