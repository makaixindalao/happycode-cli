use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::protocol::{
    ImageAttachment, MAX_IMAGE_ATTACHMENT_BYTES, Message, decode_base64, extension_for_media_type,
};

/// 触发大段粘贴外置归档的字符数阈值（超过该值将写入 pastes 目录）
pub const LARGE_PASTE_CHAR_THRESHOLD: usize = 3_000;
/// 触发大段粘贴外置归档的行数阈值（超过该值将写入 pastes 目录）
pub const LARGE_PASTE_LINE_THRESHOLD: usize = 50;

/// 会话列表中首条用户消息预览的最大字节数（UTF-8 安全截断）
const PREVIEW_MAX_BYTES: usize = 60;
/// 扫描历史会话摘要时允许完整解析的单行最大字节数（2 MiB，跳过历史遗留超大 Base64 行防内存暴涨）
const MAX_SUMMARY_LINE_BYTES: usize = 2 * 1024 * 1024;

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
    crate::config_file::default_home_dir().join("sessions")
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

impl SessionEntry {
    pub fn message(message: &Message) -> Self {
        Self::Message {
            message: message.clone(),
            ts: now_unix_secs(),
        }
    }

    fn is_structural(&self) -> bool {
        matches!(self, Self::Compaction(_) | Self::Rewind { .. })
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
    /// 已落盘的结构变更版本（`Compaction` + `Rewind` 条数），由独占持锁的写入端直接维护
    structural_version: u64,
    /// 会话创建时间戳（UTC Unix 秒），跨天恢复时用于保持 System Prompt 日期前缀稳定
    created_at_secs: u64,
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
        let created_at_secs = now_unix_secs();
        let meta = SessionMeta {
            session_id: session_id.clone(),
            work_dir: work_dir.to_string_lossy().into_owned(),
            model: model.to_string(),
            created_at_secs,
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
            structural_version: 0,
            created_at_secs,
        };
        store.append(&[SessionEntry::Meta(meta)])?;
        Ok(store)
    }

    /// 从给定活跃消息快照克隆创建一个独立新会话（原会话不受影响）
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn fork(
        base_dir: PathBuf,
        new_session_id: String,
        work_dir: &Path,
        model: &str,
        messages: &[Message],
    ) -> Result<Self> {
        Self::fork_with_messages(base_dir, new_session_id, work_dir, model, messages)
            .map(|(store, _)| store)
    }

    /// 从给定活跃消息快照克隆创建一个独立新会话，同时返回外置图片路径已更新至新会话目录的消息列表
    pub fn fork_with_messages(
        base_dir: PathBuf,
        new_session_id: String,
        work_dir: &Path,
        model: &str,
        messages: &[Message],
    ) -> Result<(Self, Vec<Message>)> {
        let mut store = Self::create(base_dir, new_session_id, work_dir, model)?;
        let mut archived_messages = Vec::with_capacity(messages.len());
        let mut entries = Vec::with_capacity(messages.len());
        for msg in messages {
            let mut cloned = msg.clone();
            if !cloned.images.is_empty() {
                store.archive_images(&mut cloned.images);
            }
            entries.push(SessionEntry::message(&cloned));
            archived_messages.push(cloned);
        }
        if !entries.is_empty()
            && let Err(err) = store.append(&entries)
        {
            let _ = fs::remove_file(&store.file_path);
            let _ = fs::remove_dir_all(store.images_dir());
            return Err(err);
        }
        Ok((store, archived_messages))
    }

    /// 打开已有会话并按压缩与回退边界回放有效对话消息（不含 System Prompt）。
    /// 末尾没写完的记录会被清除，中间损坏的行跳过，见 [`Self::damaged_lines`]
    pub fn open_existing(
        base_dir: PathBuf,
        session_id: &str,
    ) -> Result<(Self, SessionMeta, Vec<Message>)> {
        let (store, meta, messages, _) = Self::open_existing_with_version(base_dir, session_id)?;
        Ok((store, meta, messages))
    }

    /// 同 [`Self::open_existing`]，额外返回回放时累计的结构变更版本（`Compaction` + `Rewind` 条数）
    pub fn open_existing_with_version(
        base_dir: PathBuf,
        session_id: &str,
    ) -> Result<(Self, SessionMeta, Vec<Message>, u64)> {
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
        let mut structural_version: u64 = 0;
        for entry in log.entries {
            match entry {
                SessionEntry::Meta(m) => {
                    meta.get_or_insert(m);
                }
                SessionEntry::Message { message, .. } => active_messages.push(message),
                SessionEntry::Compaction(rec) => {
                    structural_version = structural_version.saturating_add(1);
                    active_messages = vec![rec.summary_message, rec.ack_message];
                    active_messages.extend(rec.kept_messages);
                }
                SessionEntry::Rewind { keep_messages, .. } => {
                    structural_version = structural_version.saturating_add(1);
                    active_messages.truncate(keep_messages);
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
            structural_version,
            created_at_secs: meta.created_at_secs,
        };
        if log.needs_newline {
            store.write(b"\n")?;
        }
        Ok((store, meta, active_messages, structural_version))
    }

    /// 打开时跳过的损坏行数
    pub fn damaged_lines(&self) -> usize {
        self.damaged_lines
    }

    /// 会话创建时间戳（UTC Unix 秒），供跨天恢复保持 System Prompt 稳定
    pub fn created_at_secs(&self) -> u64 {
        self.created_at_secs
    }

    /// 当前会话已落盘的结构变更版本（`Compaction` + `Rewind` 条数）。
    /// 本进程持有会话文件独占锁时直接返回内存值，避免再次打开加共享锁造成 Unix `flock` 自死锁
    pub fn structural_version(&self) -> Result<u64> {
        Ok(self.structural_version)
    }

    /// 打开当前目录最近的会话，跳过正在别的 hac 里使用的；返回会话、消息与跳过的个数。
    /// 全都在使用时报错
    pub fn open_latest(
        base_dir: &Path,
        work_dir: &Path,
    ) -> Result<Option<(Self, Vec<Message>, usize)>> {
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

    /// 用户消息图片附件外置归档目录：`<base_dir>/<session_id>_images`
    pub fn images_dir(&self) -> PathBuf {
        self.base_dir.join(format!("{}_images", self.session_id))
    }

    /// 将消息中的图片附件外置归档至 `<session_id>_images/img_NNN.<ext>`，
    /// 设置 `stored_path` 并清空 `data_base64`，防止数 MB Base64 写入 `.jsonl`。
    pub fn archive_images(&self, images: &mut [ImageAttachment]) {
        if images.is_empty() {
            return;
        }
        let images_dir = self.images_dir();
        let mut dir_ready = false;
        let mut next_idx: u64 = 1;

        for img in images.iter_mut() {
            if let Some(existing) = img.stored_path.as_ref()
                && existing.starts_with(&images_dir)
                && existing.is_file()
            {
                img.data_base64.clear();
                continue;
            }

            let raw_bytes = if !img.data_base64.is_empty() {
                match decode_base64(&img.data_base64) {
                    Some(bytes) if !bytes.is_empty() => bytes,
                    _ => {
                        tracing::warn!(
                            session_id = %self.session_id,
                            source = ?img.source_path,
                            "跳过无法解码的图片附件 base64，未外置归档"
                        );
                        continue;
                    }
                }
            } else if let Some(existing) = img.stored_path.as_ref() {
                match read_bounded_image_bytes(existing) {
                    Some(bytes) => bytes,
                    None => {
                        tracing::warn!(
                            session_id = %self.session_id,
                            path = %existing.display(),
                            "读取已有外置图片副本失败，保留原 stored_path"
                        );
                        continue;
                    }
                }
            } else {
                continue;
            };

            if !dir_ready {
                if let Err(err) = fs::create_dir_all(&images_dir) {
                    tracing::warn!(
                        session_id = %self.session_id,
                        dir = %images_dir.display(),
                        error = %err,
                        "创建图片归档目录失败"
                    );
                    return;
                }
                dir_ready = true;
            }

            let ext = extension_for_media_type(&img.media_type);
            let archived_path = loop {
                let candidate = images_dir.join(format!("img_{next_idx:03}.{ext}"));
                next_idx = next_idx.saturating_add(1);
                let mut opts = OpenOptions::new();
                opts.create_new(true).write(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    opts.mode(0o600);
                }
                match opts.open(&candidate) {
                    Ok(mut file) => {
                        if let Err(err) = file.write_all(&raw_bytes).and_then(|()| file.flush()) {
                            let _ = fs::remove_file(&candidate);
                            tracing::warn!(
                                session_id = %self.session_id,
                                path = %candidate.display(),
                                error = %err,
                                "写入图片归档文件失败"
                            );
                            break None;
                        }
                        break Some(candidate);
                    }
                    Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(err) => {
                        tracing::warn!(
                            session_id = %self.session_id,
                            path = %candidate.display(),
                            error = %err,
                            "创建图片归档文件失败"
                        );
                        break None;
                    }
                }
            };

            if let Some(path) = archived_path {
                img.stored_path = Some(path);
                img.data_base64.clear();
            }
        }
    }

    /// 追加一组记录。要么全部写入，要么报错且不留下残缺内容
    pub fn append(&mut self, entries: &[SessionEntry]) -> Result<()> {
        let mut data = Vec::new();
        let mut structural_delta: u64 = 0;
        for entry in entries {
            serde_json::to_writer(&mut data, entry).context("序列化会话记录失败")?;
            data.push(b'\n');
            if entry.is_structural() {
                structural_delta = structural_delta.saturating_add(1);
            }
        }
        self.write(&data)?;
        self.structural_version = self.structural_version.saturating_add(structural_delta);
        Ok(())
    }

    /// 追加一条回退边界记录到 `.jsonl`（保持严格只追加）
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn append_rewind(
        &mut self,
        keep_messages: usize,
        checkpoint_id: Option<String>,
    ) -> Result<()> {
        self.append(&[SessionEntry::Rewind {
            keep_messages,
            checkpoint_id,
            ts: now_unix_secs(),
        }])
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
        write!(
            f,
            "会话文件被别的程序改动或替换过，为免覆盖已停止写入: {}",
            self.0
        )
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

fn read_bounded_image_bytes(path: &Path) -> Option<Vec<u8>> {
    let file = File::open(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let limit = MAX_IMAGE_ATTACHMENT_BYTES as u64;
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes).ok()?;
    if bytes.is_empty() || bytes.len() as u64 > limit {
        return None;
    }
    Some(bytes)
}

struct IndexedSummary {
    summary: SessionSummary,
    mtime: Option<SystemTime>,
}

/// 轻量摘要反序列化结构（跳过 `images` / `tool_calls` / `thinking_blocks` 等大字段，降低 `/sessions` 扫描开销）
#[derive(Deserialize)]
struct SummaryMessage {
    role: String,
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize)]
struct SummaryCompaction {
    #[serde(default)]
    kept_messages: Vec<SummaryMessage>,
    created_at_secs: u64,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SummaryEntry {
    Meta(SessionMeta),
    Message {
        message: SummaryMessage,
        ts: u64,
    },
    Compaction(Box<SummaryCompaction>),
    Rewind {
        keep_messages: usize,
        ts: u64,
    },
}

enum LineRead {
    Eof,
    Complete,
    Oversized,
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<LineRead> {
    buf.clear();
    let mut oversized = false;
    let mut saw_any = false;

    loop {
        let chunk = match reader.fill_buf() {
            Ok(chunk) => chunk,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if chunk.is_empty() {
            if !saw_any {
                return Ok(LineRead::Eof);
            }
            return Ok(if oversized {
                LineRead::Oversized
            } else {
                LineRead::Complete
            });
        }
        saw_any = true;

        let newline_pos = chunk.iter().position(|&b| b == b'\n');
        let consume_len = newline_pos.map_or(chunk.len(), |pos| pos + 1);

        if !oversized {
            if buf.len().saturating_add(consume_len) > max_bytes {
                let head_cap = 4096usize.min(max_bytes);
                if buf.len() < head_cap {
                    let take = (head_cap - buf.len()).min(consume_len);
                    buf.extend_from_slice(&chunk[..take]);
                } else {
                    buf.truncate(head_cap);
                }
                buf.shrink_to(head_cap);
                oversized = true;
            } else {
                buf.extend_from_slice(&chunk[..consume_len]);
            }
        }

        reader.consume(consume_len);
        if newline_pos.is_some() {
            return Ok(if oversized {
                LineRead::Oversized
            } else {
                LineRead::Complete
            });
        }
    }
}

fn summary_message_preview(message: &SummaryMessage) -> Option<String> {
    (message.role == "user")
        .then(|| message.content.as_deref().unwrap_or(""))
        .map(make_preview)
        .filter(|text| !text.is_empty())
}

fn parse_session_summary(path: &Path) -> Option<IndexedSummary> {
    parse_session_summary_with_limit(path, MAX_SUMMARY_LINE_BYTES)
}

fn parse_session_summary_with_limit(path: &Path, max_line_bytes: usize) -> Option<IndexedSummary> {
    let file = File::open(path).ok()?;
    let mtime = file.metadata().ok().and_then(|m| m.modified().ok());
    let mtime_secs = mtime
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs());
    let mut reader = BufReader::new(file);
    let mut line_buf = Vec::with_capacity(4096);

    let mut meta: Option<SessionMeta> = None;
    let mut updated_at_secs: u64 = 0;
    let mut message_count: usize = 0;
    // 与 active_messages 位置对齐的用户消息预览槽位；压缩摘要槽位为 None，避免污染预览
    let mut active_previews: Vec<Option<String>> = Vec::new();
    let mut fallback_preview: Option<String> = None;
    let mut compaction_len: Option<usize> = None;

    loop {
        match read_bounded_line(&mut reader, &mut line_buf, max_line_bytes).ok()? {
            LineRead::Eof => break,
            LineRead::Oversized => {
                // 历史遗留超长行（如旧版内联数 MB Base64 图片）：流式跳过，避免整文件读入内存
                let head = line_buf.trim_ascii_start();
                if head.starts_with(br#"{"type":"message""#) {
                    message_count += 1;
                    active_previews.push(None);
                }
                if let Some(secs) = mtime_secs {
                    updated_at_secs = updated_at_secs.max(secs);
                }
                continue;
            }
            LineRead::Complete => {}
        }

        if line_buf.trim_ascii().is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_slice::<SummaryEntry>(&line_buf) else {
            continue;
        };

        match entry {
            SummaryEntry::Meta(m) => {
                updated_at_secs = updated_at_secs.max(m.created_at_secs);
                meta.get_or_insert(m);
            }
            SummaryEntry::Message { message, ts } => {
                message_count += 1;
                updated_at_secs = updated_at_secs.max(ts);
                active_previews.push(summary_message_preview(&message));
            }
            SummaryEntry::Compaction(rec) => {
                updated_at_secs = updated_at_secs.max(rec.created_at_secs);
                if fallback_preview.is_none() {
                    fallback_preview = active_previews.iter().flatten().next().cloned();
                }
                // 仅为摘要和确认消息保留空槽位；kept_messages 按实际角色与内容保留预览
                active_previews.clear();
                active_previews.push(None);
                active_previews.push(None);
                for kept in &rec.kept_messages {
                    active_previews.push(summary_message_preview(kept));
                }
                compaction_len = Some(active_previews.len());
            }
            SummaryEntry::Rewind {
                keep_messages, ts, ..
            } => {
                updated_at_secs = updated_at_secs.max(ts);
                message_count = message_count.min(keep_messages);
                active_previews.truncate(keep_messages);
                if keep_messages == 0 || compaction_len.is_some_and(|len| keep_messages < len) {
                    fallback_preview = None;
                    compaction_len = None;
                }
            }
        }
    }

    let meta = meta?;
    let updated_at_secs = updated_at_secs.max(meta.created_at_secs);
    let preview = fallback_preview
        .or_else(|| active_previews.into_iter().flatten().next())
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
        Message::assistant(content)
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
    fn create_append_compaction_rewind_and_fork_roundtrip() {
        let dir = TestDir::new("roundtrip");
        let work = dir.path().join("proj");
        fs::create_dir_all(&work).unwrap();

        let mut store =
            SessionStore::create(dir.path().to_path_buf(), "s1".into(), &work, "m1").unwrap();
        let u1 = Message::user("第一条问题");
        let a1 = assistant_msg("回答一");
        let tc = Message {
            role: "assistant".to_string(),
            content: None,
            reasoning_content: None,
            thinking_blocks: Vec::new(),
            tool_calls: Some(vec![ToolCall {
                id: "c1".to_string(),
                kind: "function".to_string(),
                function: FunctionCall {
                    name: "read_file".to_string(),
                    arguments: "{}".to_string(),
                },
            }]),
            tool_call_id: None,
            images: Vec::new(),
        };
        let tr = Message::tool_result("c1", "ok".to_string());
        store
            .append(&[
                SessionEntry::message(&u1),
                SessionEntry::message(&a1),
                SessionEntry::message(&tc),
                SessionEntry::message(&tr),
            ])
            .unwrap();
        assert_eq!(store.structural_version().unwrap(), 0);

        store.append_rewind(2, Some("cp-1".into())).unwrap();
        assert_eq!(store.structural_version().unwrap(), 1);
        drop(store);

        let (mut reopened, meta, msgs, ver) =
            SessionStore::open_existing_with_version(dir.path().to_path_buf(), "s1").unwrap();
        assert_eq!(meta.model, "m1");
        assert_eq!(ver, 1);
        assert_eq!(msgs.len(), 2);
        assert_message_eq(&msgs[0], &u1);
        assert_message_eq(&msgs[1], &a1);

        let rec = CompactionRecord {
            summary_message: Message::user("[历史对话压缩摘要]"),
            ack_message: assistant_msg("已同步"),
            kept_messages: vec![Message::user("继续")],
            read_files: vec!["src/main.rs".into()],
            modified_files: vec![],
            created_at_secs: now_unix_secs(),
        };
        reopened.append(&[SessionEntry::Compaction(Box::new(rec))]).unwrap();
        assert_eq!(reopened.structural_version().unwrap(), 2);

        let forked = SessionStore::fork(
            dir.path().to_path_buf(),
            "s1-fork".into(),
            &work,
            "m1",
            &msgs,
        )
        .unwrap();
        assert_eq!(forked.session_id(), "s1-fork");
        drop(forked);
        drop(reopened);

        let (_, _, forked_msgs) =
            SessionStore::open_existing(dir.path().to_path_buf(), "s1-fork").unwrap();
        assert_eq!(forked_msgs.len(), 2);
        let list = SessionStore::list_sessions(dir.path(), Some(&work), 10).unwrap();
        assert_eq!(list.len(), 2);
        let s1 = list.iter().find(|s| s.session_id == "s1").unwrap();
        assert_eq!(s1.preview, "第一条问题");
    }

    #[test]
    fn open_existing_repairs_torn_tail_and_skips_damaged_middle_line() {
        let dir = TestDir::new("recover");
        let work = dir.path().join("proj");
        fs::create_dir_all(&work).unwrap();
        let path = dir.path().join("bad.jsonl");
        let meta = serde_json::to_string(&SessionEntry::Meta(SessionMeta {
            session_id: "bad".into(),
            work_dir: work.to_string_lossy().into_owned(),
            model: "m".into(),
            created_at_secs: 1,
        }))
        .unwrap();
        let msg = serde_json::to_string(&SessionEntry::message(&Message::user("hello"))).unwrap();
        fs::write(&path, format!("{meta}\nnot-json\n{msg}\n{{\"type\":\"me")).unwrap();

        let (mut store, _, msgs) =
            SessionStore::open_existing(dir.path().to_path_buf(), "bad").unwrap();
        assert_eq!(store.damaged_lines(), 1);
        assert_eq!(msgs.len(), 1);
        store.append(&[SessionEntry::message(&assistant_msg("world"))]).unwrap();
        drop(store);

        let (_, _, reloaded) =
            SessionStore::open_existing(dir.path().to_path_buf(), "bad").unwrap();
        assert_eq!(reloaded.len(), 2);
    }

    #[test]
    fn open_latest_skips_session_currently_locked_by_another_handle() {
        let dir = TestDir::new("locked");
        let work = dir.path().join("proj");
        fs::create_dir_all(&work).unwrap();
        let s1 = SessionStore::create(dir.path().to_path_buf(), "s1".into(), &work, "m").unwrap();
        let s2 = SessionStore::create(dir.path().to_path_buf(), "s2".into(), &work, "m").unwrap();
        drop(s1);
        // s2 仍持锁时，open_latest 应跳过它打开 s1
        let found = SessionStore::open_latest(dir.path(), &work).unwrap();
        assert_eq!(found.map(|(s, _, skipped)| (s.session_id, skipped)), Some(("s1".into(), 1)));
        drop(s2);
    }

    #[test]
    fn archive_images_writes_external_files_strips_base64_and_fork_clones_independently() {
        let dir = TestDir::new("img_archive");
        let work = dir.path().join("proj");
        fs::create_dir_all(&work).unwrap();

        let png_bytes = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4];
        let b64 = crate::protocol::encode_base64(&png_bytes);
        let mut msg = Message::user_with_images(
            "看看 @shot.png",
            vec![ImageAttachment {
                media_type: "image/png".into(),
                data_base64: b64.clone(),
                source_path: Some("shot.png".into()),
                stored_path: None,
            }],
        );

        let mut store =
            SessionStore::create(dir.path().to_path_buf(), "s_img".into(), &work, "m1").unwrap();
        store.archive_images(&mut msg.images);
        assert!(msg.images[0].data_base64.is_empty());
        let stored = msg.images[0]
            .stored_path
            .clone()
            .expect("归档后应设置 stored_path");
        assert!(stored.starts_with(store.images_dir()));
        assert_eq!(stored.extension().and_then(OsStr::to_str), Some("png"));
        assert_eq!(fs::read(&stored).unwrap(), png_bytes);

        store.append(&[SessionEntry::message(&msg)]).unwrap();
        let raw_jsonl = fs::read_to_string(store.file_path()).unwrap();
        assert!(
            !raw_jsonl.contains(&b64),
            ".jsonl 不得包含原始 Base64 图片载荷"
        );
        assert!(raw_jsonl.contains("stored_path"));

        // fork 应为新会话复制独立图片副本，不内联 base64
        let forked = SessionStore::fork(
            dir.path().to_path_buf(),
            "s_img_fork".into(),
            &work,
            "m1",
            &[msg],
        )
        .unwrap();
        let fork_dir = forked.images_dir();
        drop(forked);
        drop(store);

        let (_, _, forked_msgs) =
            SessionStore::open_existing(dir.path().to_path_buf(), "s_img_fork").unwrap();
        assert_eq!(forked_msgs.len(), 1);
        assert!(forked_msgs[0].images[0].data_base64.is_empty());
        let forked_img = forked_msgs[0].images[0]
            .stored_path
            .as_ref()
            .expect("fork 后的图片应有独立 stored_path");
        assert!(forked_img.starts_with(&fork_dir));
        assert_ne!(forked_img, &stored);
        assert_eq!(fs::read(forked_img).unwrap(), png_bytes);
    }

    #[test]
    fn parse_session_summary_streams_and_skips_oversized_legacy_lines() {
        let dir = TestDir::new("stream_summary");
        let work = dir.path().join("proj");
        fs::create_dir_all(&work).unwrap();
        let path = dir.path().join("legacy.jsonl");

        let meta = serde_json::to_string(&SessionEntry::Meta(SessionMeta {
            session_id: "legacy".into(),
            work_dir: work.to_string_lossy().into_owned(),
            model: "m".into(),
            created_at_secs: 100,
        }))
        .unwrap();
        let huge_payload = "A".repeat(8192);
        let huge_msg = serde_json::to_string(&SessionEntry::Message {
            message: Message::user_with_images(
                "旧图片消息",
                vec![ImageAttachment {
                    media_type: "image/png".into(),
                    data_base64: huge_payload,
                    source_path: Some("big.png".into()),
                    stored_path: None,
                }],
            ),
            ts: 150,
        })
        .unwrap();
        let normal_msg = serde_json::to_string(&SessionEntry::Message {
            message: Message::user("后续正常问题"),
            ts: 200,
        })
        .unwrap();

        fs::write(&path, format!("{meta}\n{huge_msg}\n{normal_msg}\n")).unwrap();

        let indexed =
            parse_session_summary_with_limit(&path, 2048).expect("跳过超长行后仍应解析出摘要");
        assert_eq!(indexed.summary.session_id, "legacy");
        assert_eq!(indexed.summary.message_count, 2);
        assert_eq!(indexed.summary.preview, "后续正常问题");
        assert!(indexed.summary.updated_at_secs >= 200);
    }
}
