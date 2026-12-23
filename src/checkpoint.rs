//! 基础设施层：兼容 Git 与非 Git 目录的内容寻址自动快照与文件回滚引擎。

#![allow(dead_code)]

use anyhow::{Context, Result, bail};
use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// 单个文件允许纳入快照的体积上限（10 MiB）；超过该大小仅记录为 `SkippedLarge`
const MAX_SNAPSHOT_FILE_BYTES: u64 = 10 * 1024 * 1024;
/// 流式读取/哈希缓冲区大小
const IO_BUF_BYTES: usize = 64 * 1024;
/// 索引文件名与内容寻址 Blob 目录名
const INDEX_FILE_NAME: &str = "index.jsonl";
const BLOBS_DIR_NAME: &str = "blobs";

/// 进程内唯一临时文件序号，防止并发/连续写入碰撞
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// 触发自动快照的时机
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointTrigger {
    TurnPreEdit,
    PreWaveMerge,
    PreRewind,
    Manual,
}

/// 回退范围选项（供上层 `/rewind` 交互与编排层复用）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewindScope {
    ChatOnly,
    FilesOnly,
    Both,
}

/// 单个受管文件在快照中的状态
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum FileEntryState {
    Present {
        sha256: String,
        len: u64,
        executable: bool,
    },
    SkippedLarge {
        len: u64,
    },
}

/// 完整的快照元数据记录（持久化于 `index.jsonl` 单行 JSON）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointRecord {
    pub id: String,
    pub label: String,
    pub trigger: CheckpointTrigger,
    pub message_index: usize,
    pub created_at_secs: u64,
    pub files: BTreeMap<String, FileEntryState>,
}

/// 轻量快照摘要（用于列表展示与打点返回值）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSummary {
    pub id: String,
    pub label: String,
    pub trigger: CheckpointTrigger,
    pub message_index: usize,
    pub created_at_secs: u64,
    /// 实际已快照保存的 `Present` 文件数量（不含 `SkippedLarge`）
    pub file_count: usize,
}

/// 文件回滚执行结果报告
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewindReport {
    pub checkpoint_id: String,
    pub safety_checkpoint_id: Option<String>,
    pub restored_files: Vec<String>,
    pub deleted_files: Vec<String>,
    pub unchanged_count: usize,
}

/// 内存 stat 缓存条目：`(mtime_nanos, len, sha256)`
type StatCacheEntry = (i128, u64, String);

/// 兼容 Git 与非 Git 工作区的内容寻址快照存储
pub struct CheckpointStore {
    work_dir: PathBuf,
    store_dir: PathBuf,
    blobs_dir: PathBuf,
    index_path: PathBuf,
    records: Vec<CheckpointRecord>,
    index_by_id: HashMap<String, usize>,
    next_seq: u64,
    stat_cache: HashMap<PathBuf, StatCacheEntry>,
    #[cfg(test)]
    last_capture_cache_hits: usize,
    #[cfg(test)]
    last_capture_hashed_files: usize,
}

impl CheckpointStore {
    /// 打开或初始化快照存储；不读取、不修改工作区内的 `.git` 目录或索引
    pub fn open(work_dir: PathBuf, store_dir: PathBuf) -> Result<Self> {
        let work_dir = fs::canonicalize(&work_dir)
            .with_context(|| format!("规范化工作目录失败: {}", work_dir.display()))?;
        if !work_dir.is_dir() {
            bail!("工作目录不是有效目录: {}", work_dir.display());
        }

        fs::create_dir_all(&store_dir)
            .with_context(|| format!("创建快照存储目录失败: {}", store_dir.display()))?;
        let store_dir = fs::canonicalize(&store_dir).unwrap_or(store_dir);
        let blobs_dir = store_dir.join(BLOBS_DIR_NAME);
        fs::create_dir_all(&blobs_dir)
            .with_context(|| format!("创建快照 Blob 目录失败: {}", blobs_dir.display()))?;
        restrict_dir_permissions(&store_dir);
        restrict_dir_permissions(&blobs_dir);

        let index_path = store_dir.join(INDEX_FILE_NAME);
        let (records, index_by_id) = load_index_jsonl(&index_path)?;
        let next_seq = compute_next_seq(&records);

        Ok(Self {
            work_dir,
            store_dir,
            blobs_dir,
            index_path,
            records,
            index_by_id,
            next_seq,
            stat_cache: HashMap::new(),
            #[cfg(test)]
            last_capture_cache_hits: 0,
            #[cfg(test)]
            last_capture_hashed_files: 0,
        })
    }

    /// 扫描受管工作区并追加一条新快照记录
    pub fn capture(
        &mut self,
        trigger: CheckpointTrigger,
        label: impl Into<String>,
        message_index: usize,
    ) -> Result<CheckpointSummary> {
        let mut files = BTreeMap::new();
        let mut next_cache = HashMap::with_capacity(self.stat_cache.len());
        let mut cache_hits = 0usize;
        let mut hashed_files = 0usize;

        let skip_store_dir = self
            .store_dir
            .starts_with(&self.work_dir)
            .then(|| self.store_dir.clone());

        let mut walker = WalkBuilder::new(&self.work_dir);
        walker
            // 保留普通隐藏配置（如 .gitignore、.github/、.env.example），.git 与密钥另行拦截
            .hidden(false)
            .git_ignore(true)
            .git_exclude(false)
            .git_global(false)
            .parents(false)
            .require_git(false)
            .follow_links(false)
            .sort_by_file_path(Path::cmp)
            .filter_entry(move |entry| {
                if entry.depth() == 0 {
                    return true;
                }
                if entry.file_name() == ".git" {
                    return false;
                }
                if let Some(skip) = &skip_store_dir
                    && entry.path() == skip.as_path()
                {
                    return false;
                }
                true
            });

        for item in walker.build() {
            let entry = match item {
                Ok(entry) => entry,
                Err(err) => {
                    tracing::warn!("扫描工作区条目失败，已跳过: {err}");
                    continue;
                }
            };
            let Some(file_type) = entry.file_type() else {
                continue;
            };
            if !file_type.is_file() {
                continue;
            }

            let abs_path = entry.path();
            if is_inside_git_dir(abs_path, &self.work_dir) || is_secret_file(abs_path) {
                continue;
            }

            let Ok(rel_raw) = abs_path.strip_prefix(&self.work_dir) else {
                continue;
            };
            let rel_key = match normalize_rel_path(rel_raw) {
                Ok(key) => key,
                Err(err) => {
                    tracing::warn!("跳过无法规范化的文件路径 {}: {err}", abs_path.display());
                    continue;
                }
            };

            let metadata = match entry.metadata() {
                Ok(meta) => meta,
                Err(err) => {
                    tracing::warn!("读取文件元数据失败，已跳过 {}: {err}", abs_path.display());
                    continue;
                }
            };
            let len = metadata.len();
            if len > MAX_SNAPSHOT_FILE_BYTES {
                files.insert(rel_key, FileEntryState::SkippedLarge { len });
                continue;
            }

            let executable = is_executable(&metadata);
            let mtime_nanos = metadata_mtime_nanos(&metadata);

            let (sha256, actual_len) = if let Some(mtime) = mtime_nanos
                && let Some((cached_mtime, cached_len, cached_sha)) = self.stat_cache.get(abs_path)
                && *cached_mtime == mtime
                && *cached_len == len
                && self.blob_path(cached_sha).is_file()
            {
                cache_hits += 1;
                (cached_sha.clone(), len)
            } else {
                hashed_files += 1;
                match store_blob_from_file(abs_path, &self.blobs_dir, len) {
                    Ok(BlobOutcome::Stored { sha256, len }) => (sha256, len),
                    Ok(BlobOutcome::TooLarge { len }) => {
                        files.insert(rel_key, FileEntryState::SkippedLarge { len });
                        continue;
                    }
                    Err(err) => {
                        return Err(err)
                            .with_context(|| format!("快照写入 Blob 失败: {}", abs_path.display()));
                    }
                }
            };

            if let Some(mtime) = mtime_nanos {
                next_cache.insert(abs_path.to_path_buf(), (mtime, actual_len, sha256.clone()));
            }
            files.insert(
                rel_key,
                FileEntryState::Present {
                    sha256,
                    len: actual_len,
                    executable,
                },
            );
        }

        let id = self.allocate_id();
        let record = CheckpointRecord {
            id,
            label: label.into(),
            trigger,
            message_index,
            created_at_secs: now_unix_secs(),
            files,
        };
        append_index_record(&self.index_path, &record)?;

        let summary = summarize(&record);
        let slot = self.records.len();
        self.index_by_id.insert(record.id.clone(), slot);
        self.records.push(record);
        self.stat_cache = next_cache;

        #[cfg(test)]
        {
            self.last_capture_cache_hits = cache_hits;
            self.last_capture_hashed_files = hashed_files;
        }
        #[cfg(not(test))]
        let _ = (cache_hits, hashed_files);

        Ok(summary)
    }

    /// 按创建/索引顺序返回所有快照摘要
    pub fn list(&self) -> Vec<CheckpointSummary> {
        self.records.iter().map(summarize).collect()
    }

    /// 按 ID 查询完整快照记录
    pub fn get(&self, id: &str) -> Option<&CheckpointRecord> {
        self.index_by_id
            .get(id)
            .and_then(|&idx| self.records.get(idx))
    }

    /// 将受管工作区文件精确回滚至目标快照，并在执行前自动创建 `PreRewind` 安全快照
    pub fn rewind_files(&mut self, id: &str) -> Result<RewindReport> {
        let target = self
            .get(id)
            .cloned()
            .with_context(|| format!("未找到指定快照: {id}"))?;

        // 预先校验目标快照路径与 Blob 完整性，避免回滚半途失败
        for (rel_key, state) in &target.files {
            join_safe_rel_path(&self.work_dir, rel_key)?;
            if let FileEntryState::Present { sha256, len, .. } = state {
                validate_sha256_hex(sha256)?;
                let blob = self.blob_path(sha256);
                let meta = fs::metadata(&blob).with_context(|| {
                    format!("快照 {} 缺失 Blob 对象 {sha256}（文件: {rel_key}）", target.id)
                })?;
                if !meta.is_file() || meta.len() != *len {
                    bail!(
                        "快照 {} 的 Blob 对象损坏或大小不匹配: {sha256}（预期 {len} 字节，实际 {} 字节）",
                        target.id,
                        meta.len()
                    );
                }
            }
        }

        // 先打一次 PreRewind 安全快照，同时获得当前受管文件清单
        let safety_summary = self.capture(
            CheckpointTrigger::PreRewind,
            format!("回滚至 {} 前的自动保护快照", target.id),
            target.message_index,
        )?;
        let current_files = self
            .get(&safety_summary.id)
            .map(|r| r.files.clone())
            .context("内部错误：未能读取刚创建的 PreRewind 安全快照")?;

        let mut deleted_files = Vec::new();
        let mut restored_files = Vec::new();
        let mut unchanged_count = 0usize;
        let mut cleanup_dirs = BTreeSet::new();

        // 1. 删除目标快照之后在受管范围内新建的文件（不动忽略文件、.git、密钥与 SkippedLarge）
        for (rel_key, cur_state) in &current_files {
            if !matches!(cur_state, FileEntryState::Present { .. }) {
                continue;
            }
            if target.files.contains_key(rel_key) {
                continue;
            }
            let abs_path = join_safe_rel_path(&self.work_dir, rel_key)?;
            ensure_no_symlink_ancestors(&self.work_dir, rel_key)?;
            if fs::symlink_metadata(&abs_path).is_ok() {
                fs::remove_file(&abs_path)
                    .with_context(|| format!("删除快照后新增文件失败: {rel_key}"))?;
                self.stat_cache.remove(&abs_path);
                if let Some(parent) = abs_path.parent() {
                    cleanup_dirs.insert(parent.to_path_buf());
                }
                deleted_files.push(rel_key.clone());
            }
        }

        // 2. 自底向上清理被删除文件留下的空目录（不会触及非空目录或 work_dir 自身）
        cleanup_empty_dirs(&self.work_dir, cleanup_dirs);

        // 3. 恢复目标快照中被修改、被删除或权限变化的文件
        for (rel_key, target_state) in &target.files {
            let FileEntryState::Present {
                sha256,
                len,
                executable,
            } = target_state
            else {
                // 目标快照标记为 SkippedLarge 的文件不回滚
                continue;
            };

            match current_files.get(rel_key) {
                // 当前工作区该文件已超过 10MB 未被 PreRewind 备份，禁止不可逆覆盖
                Some(FileEntryState::SkippedLarge { .. }) => continue,
                Some(FileEntryState::Present {
                    sha256: cur_sha,
                    len: cur_len,
                    executable: cur_exec,
                }) if cur_sha == sha256 && cur_len == len && cur_exec == executable => {
                    unchanged_count += 1;
                    continue;
                }
                _ => {}
            }

            let abs_path = join_safe_rel_path(&self.work_dir, rel_key)?;
            ensure_no_symlink_ancestors(&self.work_dir, rel_key)?;
            if let Ok(meta) = fs::symlink_metadata(&abs_path)
                && meta.file_type().is_dir()
            {
                bail!("无法恢复文件 {rel_key}：目标路径当前是一个非空目录");
            }

            let blob = self.blob_path(sha256);
            atomic_replace_from_blob(&blob, &abs_path, sha256, *len, *executable)
                .with_context(|| format!("恢复快照文件失败: {rel_key}"))?;
            self.stat_cache.remove(&abs_path);
            restored_files.push(rel_key.clone());
        }

        Ok(RewindReport {
            checkpoint_id: target.id,
            safety_checkpoint_id: Some(safety_summary.id),
            restored_files,
            deleted_files,
            unchanged_count,
        })
    }

    fn allocate_id(&mut self) -> String {
        loop {
            let id = format!("cp_{:06}", self.next_seq);
            self.next_seq = self.next_seq.saturating_add(1);
            if !self.index_by_id.contains_key(&id) {
                return id;
            }
        }
    }

    fn blob_path(&self, sha256: &str) -> PathBuf {
        self.blobs_dir.join(sha256)
    }
}

enum BlobOutcome {
    Stored { sha256: String, len: u64 },
    TooLarge { len: u64 },
}

fn summarize(record: &CheckpointRecord) -> CheckpointSummary {
    let file_count = record
        .files
        .values()
        .filter(|state| matches!(state, FileEntryState::Present { .. }))
        .count();
    CheckpointSummary {
        id: record.id.clone(),
        label: record.label.clone(),
        trigger: record.trigger,
        message_index: record.message_index,
        created_at_secs: record.created_at_secs,
        file_count,
    }
}

fn load_index_jsonl(index_path: &Path) -> Result<(Vec<CheckpointRecord>, HashMap<String, usize>)> {
    let file = match File::open(index_path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Ok((Vec::new(), HashMap::new()));
        }
        Err(err) => {
            return Err(err)
                .with_context(|| format!("打开快照索引失败: {}", index_path.display()));
        }
    };

    let mut reader = BufReader::new(file);
    let mut records: Vec<CheckpointRecord> = Vec::new();
    let mut index_by_id: HashMap<String, usize> = HashMap::new();
    let mut buf = String::new();
    let mut line_no = 0usize;
    let mut offset = 0u64;
    let mut last_valid_end = 0u64;
    let mut last_valid_had_newline = true;
    // 仅容忍文件末尾最后一条非空行的损坏/截断（例如进程崩溃时的半行写入）
    let mut pending_err: Option<(usize, serde_json::Error)> = None;

    loop {
        buf.clear();
        let bytes_read = reader
            .read_line(&mut buf)
            .with_context(|| format!("读取快照索引失败: {}", index_path.display()))?;
        if bytes_read == 0 {
            break;
        }
        line_no += 1;
        offset += bytes_read as u64;

        let trimmed = buf.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some((prev_line, err)) = pending_err.take() {
            return Err(err).with_context(|| {
                format!(
                    "解析快照索引第 {prev_line} 行失败: {}",
                    index_path.display()
                )
            });
        }

        match serde_json::from_str::<CheckpointRecord>(trimmed) {
            Ok(record) => {
                if let Some(&slot) = index_by_id.get(&record.id) {
                    records[slot] = record;
                } else {
                    let slot = records.len();
                    index_by_id.insert(record.id.clone(), slot);
                    records.push(record);
                }
                last_valid_end = offset;
                last_valid_had_newline = buf.ends_with('\n');
            }
            Err(err) => {
                pending_err = Some((line_no, err));
            }
        }
    }

    drop(reader);

    if let Some((bad_line, err)) = pending_err {
        tracing::warn!(
            "检测到快照索引损坏末行（第 {bad_line} 行），已忽略并截断修复: {} ({err})",
            index_path.display()
        );
        let file = OpenOptions::new()
            .write(true)
            .open(index_path)
            .with_context(|| format!("修复快照索引失败: {}", index_path.display()))?;
        file.set_len(last_valid_end)
            .with_context(|| format!("截断损坏末行失败: {}", index_path.display()))?;
        file.sync_all()
            .with_context(|| format!("刷盘修复后的快照索引失败: {}", index_path.display()))?;
    }

    if last_valid_end > 0 && !last_valid_had_newline {
        let mut file = OpenOptions::new()
            .append(true)
            .open(index_path)
            .with_context(|| format!("补齐快照索引换行失败: {}", index_path.display()))?;
        file.write_all(b"\n")
            .with_context(|| format!("写入快照索引换行失败: {}", index_path.display()))?;
        file.sync_all()
            .with_context(|| format!("刷盘快照索引失败: {}", index_path.display()))?;
    }

    Ok((records, index_by_id))
}

fn append_index_record(index_path: &Path, record: &CheckpointRecord) -> Result<()> {
    let mut line = serde_json::to_string(record).context("序列化快照记录失败")?;
    line.push('\n');

    let mut file = open_private_append(index_path)
        .with_context(|| format!("打开快照索引失败: {}", index_path.display()))?;
    file.write_all(line.as_bytes())
        .with_context(|| format!("写入快照索引失败: {}", index_path.display()))?;
    file.flush()
        .with_context(|| format!("刷新快照索引失败: {}", index_path.display()))?;
    file.sync_all()
        .with_context(|| format!("同步快照索引失败: {}", index_path.display()))?;
    Ok(())
}

fn compute_next_seq(records: &[CheckpointRecord]) -> u64 {
    let max_parsed = records
        .iter()
        .filter_map(|r| r.id.strip_prefix("cp_")?.parse::<u64>().ok())
        .max()
        .unwrap_or(0);
    max_parsed.max(records.len() as u64).saturating_add(1)
}

/// 将源文件流式写入临时 Blob 并计算 SHA-256；若内容已存在则直接去重丢弃临时文件
fn store_blob_from_file(src_path: &Path, blobs_dir: &Path, initial_len: u64) -> Result<BlobOutcome> {
    let mut src = File::open(src_path)
        .with_context(|| format!("打开源文件失败: {}", src_path.display()))?;
    let (temp_path, mut temp_file) = create_temp_file(blobs_dir, ".tmp-blob")?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; IO_BUF_BYTES];
    let mut total_len = 0u64;

    let write_res = (|| -> Result<Option<String>> {
        loop {
            let n = src
                .read(&mut buf)
                .with_context(|| format!("读取源文件失败: {}", src_path.display()))?;
            if n == 0 {
                break;
            }
            total_len = total_len.saturating_add(n as u64);
            if total_len > MAX_SNAPSHOT_FILE_BYTES {
                return Ok(None);
            }
            hasher.update(&buf[..n]);
            temp_file
                .write_all(&buf[..n])
                .with_context(|| format!("写入临时 Blob 失败: {}", temp_path.display()))?;
        }
        temp_file
            .flush()
            .with_context(|| format!("刷新临时 Blob 失败: {}", temp_path.display()))?;
        temp_file
            .sync_all()
            .with_context(|| format!("同步临时 Blob 失败: {}", temp_path.display()))?;
        Ok(Some(hasher.finalize_hex()))
    })();

    drop(temp_file);

    let sha256 = match write_res {
        Ok(Some(sha)) => sha,
        Ok(None) => {
            let _ = fs::remove_file(&temp_path);
            return Ok(BlobOutcome::TooLarge {
                len: initial_len.max(total_len),
            });
        }
        Err(err) => {
            let _ = fs::remove_file(&temp_path);
            return Err(err);
        }
    };

    let dest_path = blobs_dir.join(&sha256);
    if dest_path.is_file() {
        let _ = fs::remove_file(&temp_path);
        return Ok(BlobOutcome::Stored {
            sha256,
            len: total_len,
        });
    }

    if let Err(err) = fs::rename(&temp_path, &dest_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(err).with_context(|| format!("原子提交 Blob 失败: {}", dest_path.display()));
    }

    Ok(BlobOutcome::Stored {
        sha256,
        len: total_len,
    })
}

/// 从内容寻址 Blob 校验哈希并原子替换目标文件，同时在 Unix 下恢复可执行权限位
fn atomic_replace_from_blob(
    blob_path: &Path,
    target_path: &Path,
    expected_sha256: &str,
    expected_len: u64,
    executable: bool,
) -> Result<()> {
    let parent = target_path
        .parent()
        .context("恢复目标文件缺少父目录")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("创建目标父目录失败: {}", parent.display()))?;

    let target_mode = existing_file_mode(target_path);
    let mut blob = File::open(blob_path)
        .with_context(|| format!("打开 Blob 失败: {}", blob_path.display()))?;
    let (temp_path, mut temp_file) = create_temp_file(parent, ".happycode-rewind")?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; IO_BUF_BYTES];
    let mut total_len = 0u64;

    let write_res = (|| -> Result<()> {
        loop {
            let n = blob
                .read(&mut buf)
                .with_context(|| format!("读取 Blob 失败: {}", blob_path.display()))?;
            if n == 0 {
                break;
            }
            total_len = total_len.saturating_add(n as u64);
            hasher.update(&buf[..n]);
            temp_file
                .write_all(&buf[..n])
                .with_context(|| format!("写入临时恢复文件失败: {}", temp_path.display()))?;
        }

        let actual_sha = hasher.finalize_hex();
        if total_len != expected_len || actual_sha != expected_sha256 {
            bail!(
                "Blob 完整性校验失败: 预期 {expected_sha256} ({expected_len} B)，实际 {actual_sha} ({total_len} B)"
            );
        }

        apply_executable_bit(&temp_file, target_mode, executable)
            .with_context(|| format!("恢复文件权限失败: {}", target_path.display()))?;
        temp_file
            .flush()
            .with_context(|| format!("刷新临时恢复文件失败: {}", temp_path.display()))?;
        temp_file
            .sync_all()
            .with_context(|| format!("同步临时恢复文件失败: {}", temp_path.display()))?;
        Ok(())
    })();

    drop(temp_file);

    if let Err(err) = write_res {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&temp_path, target_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(err)
            .with_context(|| format!("原子替换目标文件失败: {}", target_path.display()));
    }
    Ok(())
}

fn create_temp_file(dir: &Path, prefix: &str) -> Result<(PathBuf, File)> {
    let pid = std::process::id();
    loop {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("{prefix}.{pid}.{seq}.tmp"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("创建临时文件失败: {}", path.display()));
            }
        }
    }
}

fn open_private_append(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn restrict_dir_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    let _ = path;
}

#[cfg(unix)]
fn is_executable(metadata: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    metadata.permissions().mode() & 0o111 != 0
}

#[cfg(not(unix))]
fn is_executable(_metadata: &fs::Metadata) -> bool {
    false
}

#[cfg(unix)]
fn existing_file_mode(path: &Path) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;
    let meta = fs::symlink_metadata(path).ok()?;
    meta.file_type().is_file().then(|| meta.permissions().mode() & 0o7777)
}

#[cfg(not(unix))]
fn existing_file_mode(_path: &Path) -> Option<u32> {
    None
}

#[cfg(unix)]
fn apply_executable_bit(file: &File, existing_mode: Option<u32>, executable: bool) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mode = match existing_mode {
        Some(cur) if (cur & 0o111 != 0) == executable => cur,
        Some(cur) if executable => cur | ((cur & 0o444) >> 2) | 0o100,
        Some(cur) => cur & !0o111,
        None if executable => 0o755,
        None => 0o644,
    };
    file.set_permissions(fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn apply_executable_bit(_file: &File, _existing_mode: Option<u32>, _executable: bool) -> io::Result<()> {
    Ok(())
}

fn cleanup_empty_dirs(work_dir: &Path, mut dirs: BTreeSet<PathBuf>) {
    while let Some(dir) = dirs.pop_last() {
        if dir == work_dir || !dir.starts_with(work_dir) {
            continue;
        }
        // `remove_dir` 仅在目录完全为空时成功，自动保留含忽略文件或受保护文件的目录
        if fs::remove_dir(&dir).is_ok()
            && let Some(parent) = dir.parent()
            && parent != work_dir
            && parent.starts_with(work_dir)
        {
            dirs.insert(parent.to_path_buf());
        }
    }
}

fn is_inside_git_dir(path: &Path, base: &Path) -> bool {
    path.strip_prefix(base)
        .unwrap_or(path)
        .components()
        .any(|c| c.as_os_str() == ".git")
}

/// 跳过包含凭据或私钥的敏感文件，防止快照向 `~/.happycode` 外泄密钥
fn is_secret_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "config.toml"
            | ".env"
            | ".netrc"
            | ".npmrc"
            | ".pypirc"
            | ".htpasswd"
            | "credentials.json"
            | "service-account.json"
            | "id_rsa"
            | "id_dsa"
            | "id_ecdsa"
            | "id_ed25519"
    ) {
        return true;
    }
    if lower.starts_with(".env.") && !lower.ends_with(".example") {
        return true;
    }
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some("pem" | "key" | "p12" | "pfx" | "keystore" | "jks")
    )
}

fn normalize_rel_path(rel: &Path) -> Result<String> {
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                let part = seg
                    .to_str()
                    .with_context(|| format!("路径包含非 UTF-8 字符: {}", rel.display()))?;
                if part.is_empty() || part == ".git" {
                    bail!("拒绝非法受管路径: {}", rel.display());
                }
                parts.push(part);
            }
            _ => bail!("拒绝非规范相对路径: {}", rel.display()),
        }
    }
    if parts.is_empty() {
        bail!("受管文件路径不能为空");
    }
    Ok(parts.join("/"))
}

fn join_safe_rel_path(work_dir: &Path, rel: &str) -> Result<PathBuf> {
    let mut out = work_dir.to_path_buf();
    let mut count = 0usize;
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(seg) if seg != ".git" => {
                out.push(seg);
                count += 1;
            }
            _ => bail!("拒绝不安全的快照相对路径: {rel}"),
        }
    }
    if count == 0 {
        bail!("快照相对路径为空");
    }
    if is_secret_file(&out) {
        bail!("拒绝操作敏感密钥文件路径: {rel}");
    }
    Ok(out)
}

fn ensure_no_symlink_ancestors(work_dir: &Path, rel: &str) -> Result<()> {
    let mut cur = work_dir.to_path_buf();
    let parts: Vec<_> = Path::new(rel).components().collect();
    if parts.len() <= 1 {
        return Ok(());
    }
    for comp in &parts[..parts.len() - 1] {
        cur.push(comp.as_os_str());
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                bail!("拒绝穿透符号链接目录操作文件: {rel}");
            }
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => break,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("检查父目录安全性失败: {}", cur.display()));
            }
        }
    }
    Ok(())
}

fn validate_sha256_hex(sha256: &str) -> Result<()> {
    if sha256.len() != 64
        || !sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        bail!("无效的 SHA-256 摘要: {sha256}");
    }
    Ok(())
}

fn metadata_mtime_nanos(metadata: &fs::Metadata) -> Option<i128> {
    let modified = metadata.modified().ok()?;
    Some(match modified.duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(e) => -(e.duration().as_nanos() as i128),
    })
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// 纯 Rust 流式 FIPS 180-4 SHA-256 实现（避免引入额外依赖且支持恒定内存流式哈希）
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().expect("slice len is 64");
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (&k_i, &w_i) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let pid = std::process::id();
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("happycode_checkpoint_{label}_{nanos}_{pid}_{seq}"));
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

    fn run_git(dir: &Path, args: &[&str]) -> String {
        let output = Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .expect("git 命令应可运行");
        assert!(
            output.status.success(),
            "git {:?} 失败: stdout={}, stderr={}",
            args,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    }

    fn collect_store_contents(dir: &Path) -> Vec<u8> {
        let mut all = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(cur) = stack.pop() {
            for entry in fs::read_dir(&cur).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    all.extend_from_slice(&fs::read(&path).unwrap());
                }
            }
        }
        all
    }

    fn count_blobs(store_dir: &Path) -> usize {
        fs::read_dir(store_dir.join(BLOBS_DIR_NAME))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().is_file())
            .count()
    }

    #[test]
    fn sha256_streaming_matches_standard_vectors() {
        let empty = Sha256::new().finalize_hex();
        assert_eq!(
            empty,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut abc = Sha256::new();
        abc.update(b"a");
        abc.update(b"bc");
        assert_eq!(
            abc.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut two_block = Sha256::new();
        two_block.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            two_block.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn git_repo_capture_and_rewind_leave_git_state_untouched() {
        let root = TestDir::new("git");
        let work = root.path().join("repo");
        let store_dir = root.path().join("store");
        fs::create_dir_all(work.join("src")).unwrap();

        run_git(&work, &["init", "-b", "main"]);
        run_git(&work, &["config", "user.email", "test@example.com"]);
        run_git(&work, &["config", "user.name", "Tester"]);
        fs::write(work.join("src/main.rs"), "fn main() { println!(\"v1\"); }\n").unwrap();
        fs::write(work.join("README.md"), "# demo\n").unwrap();
        run_git(&work, &["add", "."]);
        run_git(&work, &["commit", "-m", "initial"]);

        // 制造一个已暂存但未提交的修改，验证 .git/index 零污染
        fs::write(work.join("README.md"), "# staged\n").unwrap();
        run_git(&work, &["add", "README.md"]);

        let head_before = fs::read(work.join(".git/HEAD")).unwrap();
        let rev_before = run_git(&work, &["rev-parse", "HEAD"]);
        let index_before = fs::read(work.join(".git/index")).unwrap();
        let cached_diff_before = run_git(&work, &["diff", "--cached"]);
        let log_before = run_git(&work, &["log", "--oneline"]);

        let mut store = CheckpointStore::open(work.clone(), store_dir).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::TurnPreEdit, "before edit", 2)
            .unwrap();
        assert_eq!(cp1.file_count, 2);

        // 修改、删除、新增文件
        fs::write(work.join("src/main.rs"), "fn main() { println!(\"v2\"); }\n").unwrap();
        fs::remove_file(work.join("README.md")).unwrap();
        fs::create_dir_all(work.join("src/nested/deep")).unwrap();
        fs::write(work.join("src/nested/deep/new.rs"), "pub fn x() {}\n").unwrap();

        let report = store.rewind_files(&cp1.id).unwrap();
        assert_eq!(report.checkpoint_id, cp1.id);
        let safety_id = report.safety_checkpoint_id.expect("应生成 PreRewind 安全快照");
        assert_eq!(
            store.get(&safety_id).unwrap().trigger,
            CheckpointTrigger::PreRewind
        );
        assert_eq!(
            report.restored_files,
            vec!["README.md".to_string(), "src/main.rs".to_string()]
        );
        assert_eq!(report.deleted_files, vec!["src/nested/deep/new.rs".to_string()]);
        assert_eq!(report.unchanged_count, 0);

        assert_eq!(
            fs::read_to_string(work.join("src/main.rs")).unwrap(),
            "fn main() { println!(\"v1\"); }\n"
        );
        assert_eq!(
            fs::read_to_string(work.join("README.md")).unwrap(),
            "# staged\n"
        );
        assert!(!work.join("src/nested").exists(), "空嵌套目录应被清理");

        // .git 历史、分支与暂存区索引完全未被修改
        assert_eq!(fs::read(work.join(".git/HEAD")).unwrap(), head_before);
        assert_eq!(run_git(&work, &["rev-parse", "HEAD"]), rev_before);
        assert_eq!(fs::read(work.join(".git/index")).unwrap(), index_before);
        assert_eq!(run_git(&work, &["diff", "--cached"]), cached_diff_before);
        assert_eq!(run_git(&work, &["log", "--oneline"]), log_before);
        assert_eq!(run_git(&work, &["status", "--porcelain"]), "M  README.md\n");
    }

    #[test]
    fn non_git_directory_supports_exact_rewind_and_undo_via_pre_rewind() {
        let root = TestDir::new("non_git");
        let work = root.path().join("project");
        let store_dir = root.path().join("store");
        fs::create_dir_all(work.join("lib")).unwrap();
        fs::write(work.join(".gitignore"), "*.log\nbuild/\n").unwrap();
        fs::write(work.join("keep.txt"), "unchanged\n").unwrap();
        fs::write(work.join("lib/app.txt"), "original\n").unwrap();
        fs::write(work.join("lib/del.txt"), "to delete\n").unwrap();
        fs::write(work.join("ignored.log"), "log-v1\n").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "baseline", 0)
            .unwrap();
        assert_eq!(cp1.file_count, 4); // .gitignore, keep.txt, lib/app.txt, lib/del.txt

        // 模拟一轮改动
        fs::write(work.join("lib/app.txt"), "modified-v2\n").unwrap();
        fs::remove_file(work.join("lib/del.txt")).unwrap();
        fs::create_dir_all(work.join("added/sub")).unwrap();
        fs::write(work.join("added/sub/file.txt"), "fresh\n").unwrap();
        fs::write(work.join("ignored.log"), "log-v2\n").unwrap();
        fs::create_dir_all(work.join("build")).unwrap();
        fs::write(work.join("build/out.bin"), "artifact").unwrap();
        // 在将要被删除的目录里放一个被忽略文件，确保目录不会被误删
        fs::write(work.join("added/keep.log"), "stay").unwrap();

        let report = store.rewind_files(&cp1.id).unwrap();
        assert_eq!(report.unchanged_count, 2); // .gitignore, keep.txt
        assert_eq!(
            report.restored_files,
            vec!["lib/app.txt".to_string(), "lib/del.txt".to_string()]
        );
        assert_eq!(report.deleted_files, vec!["added/sub/file.txt".to_string()]);
        assert!(!work.join("added/sub").exists());
        assert!(work.join("added/keep.log").exists());
        assert_eq!(fs::read_to_string(work.join("ignored.log")).unwrap(), "log-v2\n");
        assert!(work.join("build/out.bin").exists());

        // 通过 PreRewind 快照撤销本次误操作回滚
        let safety_id = report.safety_checkpoint_id.unwrap();
        let undo_report = store.rewind_files(&safety_id).unwrap();
        assert!(undo_report.safety_checkpoint_id.is_some());
        assert_eq!(
            fs::read_to_string(work.join("lib/app.txt")).unwrap(),
            "modified-v2\n"
        );
        assert!(!work.join("lib/del.txt").exists());
        assert_eq!(
            fs::read_to_string(work.join("added/sub/file.txt")).unwrap(),
            "fresh\n"
        );
        assert_eq!(fs::read_to_string(work.join("keep.txt")).unwrap(), "unchanged\n");
        assert_eq!(fs::read_to_string(work.join("ignored.log")).unwrap(), "log-v2\n");
        assert!(work.join("build/out.bin").exists());
    }

    #[test]
    fn skips_gitignore_secrets_large_files_and_store_dir() {
        let root = TestDir::new("filter");
        let work = root.path().join("ws");
        let store_dir = work.join(".checkpoints");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join(".gitignore"), "secret_dir/\n*.tmp\n").unwrap();
        fs::write(work.join("normal.txt"), "hello world").unwrap();
        fs::write(work.join(".env.example"), "API_KEY=placeholder").unwrap();
        fs::write(work.join("config.example.toml"), "model = \"demo\"").unwrap();
        fs::write(work.join("id_rsa.pub"), "ssh-rsa PUBLIC_KEY").unwrap();

        let secrets = [
            (".env", "SUPER_SECRET_ENV=111111"),
            (".env.local", "LOCAL_SECRET=222222"),
            (".env.production", "PROD_SECRET=333333"),
            ("config.toml", "api_key = \"sk-333333\""),
            ("server.key", "PRIVATE_KEY_444444"),
            ("cert.pem", "PEM_SECRET_555555"),
            ("id_rsa", "SSH_PRIVATE_666666"),
            ("credentials.json", "{\"token\":\"777777\"}"),
            (".netrc", "password 888888"),
        ];
        for (name, content) in secrets {
            fs::write(work.join(name), content).unwrap();
        }
        fs::create_dir_all(work.join("secret_dir")).unwrap();
        fs::write(work.join("secret_dir/data.txt"), "IGNORED_SECRET_999999").unwrap();
        fs::write(work.join("cache.tmp"), "TMP_IGNORED_000000").unwrap();

        // 创建一个超过 10MB 的稀疏/零填充文件，再创建一个小文件后续变成 >10MB
        let big = File::create(work.join("big.bin")).unwrap();
        big.set_len(MAX_SNAPSHOT_FILE_BYTES + 1).unwrap();
        drop(big);
        fs::write(work.join("grows.bin"), "small").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "filter test", 1)
            .unwrap();
        let rec = store.get(&cp1.id).unwrap();

        for expected in [".gitignore", "normal.txt", ".env.example", "config.example.toml", "id_rsa.pub", "grows.bin"] {
            assert!(
                matches!(rec.files.get(expected), Some(FileEntryState::Present { .. })),
                "应包含普通文件: {expected}"
            );
        }
        assert_eq!(
            rec.files.get("big.bin"),
            Some(&FileEntryState::SkippedLarge {
                len: MAX_SNAPSHOT_FILE_BYTES + 1
            })
        );
        for (name, _) in secrets {
            assert!(!rec.files.contains_key(name), "不应快照密钥文件: {name}");
        }
        assert!(!rec.files.contains_key("secret_dir/data.txt"));
        assert!(!rec.files.contains_key("cache.tmp"));
        assert!(
            !rec.files.keys().any(|k| k.starts_with(".checkpoints")),
            "不应递归快照自身存储目录"
        );

        let dumped = collect_store_contents(&store_dir);
        for (_, secret_val) in secrets {
            assert!(
                !dumped
                    .windows(secret_val.len())
                    .any(|w| w == secret_val.as_bytes()),
                "存储目录泄露了敏感内容: {secret_val}"
            );
        }
        assert!(
            !dumped
                .windows(b"IGNORED_SECRET_999999".len())
                .any(|w| w == b"IGNORED_SECRET_999999")
        );

        // 将 grows.bin 扩成 >10MB，并新增一个 >10MB 文件，验证 rewind 不会误删或不可逆覆盖
        let grows = File::create(work.join("grows.bin")).unwrap();
        grows.set_len(MAX_SNAPSHOT_FILE_BYTES + 64).unwrap();
        drop(grows);
        let new_big = File::create(work.join("new_big.bin")).unwrap();
        new_big.set_len(MAX_SNAPSHOT_FILE_BYTES + 128).unwrap();
        drop(new_big);
        fs::write(work.join(".env"), "MODIFIED_ENV").unwrap();

        store.rewind_files(&cp1.id).unwrap();
        assert_eq!(
            fs::metadata(work.join("grows.bin")).unwrap().len(),
            MAX_SNAPSHOT_FILE_BYTES + 64
        );
        assert_eq!(
            fs::metadata(work.join("new_big.bin")).unwrap().len(),
            MAX_SNAPSHOT_FILE_BYTES + 128
        );
        assert_eq!(
            fs::read_to_string(work.join(".env")).unwrap(),
            "MODIFIED_ENV"
        );
    }

    #[test]
    fn deduplicates_blobs_uses_stat_cache_and_recovers_corrupted_index_tail() {
        let root = TestDir::new("cache");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("a.txt"), "same-content").unwrap();
        fs::write(work.join("b.txt"), "same-content").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "first", 1)
            .unwrap();
        assert_eq!(count_blobs(&store_dir), 1, "相同内容应去重为单个 Blob");
        assert_eq!(store.last_capture_hashed_files, 2);
        assert_eq!(store.last_capture_cache_hits, 0);

        let cp2 = store
            .capture(CheckpointTrigger::TurnPreEdit, "second", 2)
            .unwrap();
        assert_eq!(count_blobs(&store_dir), 1);
        assert_eq!(store.last_capture_hashed_files, 0, "未变更文件应命中 stat 缓存");
        assert_eq!(store.last_capture_cache_hits, 2);

        // 模拟进程崩溃导致 index.jsonl 末尾半行损坏（无换行）
        let mut idx_file = OpenOptions::new()
            .append(true)
            .open(store_dir.join(INDEX_FILE_NAME))
            .unwrap();
        idx_file.write_all(br#"{"id":"cp_999999","label":"torn"#).unwrap();
        drop(idx_file);

        let mut reopened = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let list = reopened.list();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].id, cp1.id);
        assert_eq!(list[1].id, cp2.id);

        // 截断修复后继续追加新快照，再次 reopen 依然完整可读
        let cp3 = reopened
            .capture(CheckpointTrigger::PreWaveMerge, "third", 3)
            .unwrap();
        assert_ne!(cp3.id, cp2.id);
        let reopened_again = CheckpointStore::open(work, store_dir).unwrap();
        assert_eq!(reopened_again.list().len(), 3);
        assert!(reopened_again.get(&cp3.id).is_some());
    }

    #[cfg(unix)]
    #[test]
    fn restores_unix_executable_bits_on_rewind() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new("exec_bit");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();

        let script = work.join("run.sh");
        fs::write(&script, "#!/bin/sh\necho ok\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let data = work.join("data.txt");
        fs::write(&data, "plain").unwrap();
        fs::set_permissions(&data, fs::Permissions::from_mode(0o644)).unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "perms", 0)
            .unwrap();

        // 反转权限并验证删除后重恢复
        fs::set_permissions(&script, fs::Permissions::from_mode(0o644)).unwrap();
        fs::set_permissions(&data, fs::Permissions::from_mode(0o755)).unwrap();
        let report = store.rewind_files(&cp1.id).unwrap();
        assert_eq!(
            report.restored_files,
            vec!["data.txt".to_string(), "run.sh".to_string()]
        );
        assert_ne!(
            fs::metadata(&script).unwrap().permissions().mode() & 0o111,
            0
        );
        assert_eq!(
            fs::metadata(&data).unwrap().permissions().mode() & 0o111,
            0
        );

        fs::remove_file(&script).unwrap();
        store.rewind_files(&cp1.id).unwrap();
        assert_ne!(
            fs::metadata(&script).unwrap().permissions().mode() & 0o111,
            0
        );
    }

    #[test]
    fn rejects_unsafe_paths_and_replaces_file_turning_into_managed_dir() {
        let root = TestDir::new("safe_path");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();

        assert!(join_safe_rel_path(&work, "../escape").is_err());
        assert!(join_safe_rel_path(&work, "/etc/passwd").is_err());
        assert!(join_safe_rel_path(&work, ".git/HEAD").is_err());
        assert!(join_safe_rel_path(&work, ".env").is_err());
        assert!(validate_sha256_hex("../bad").is_err());

        fs::write(work.join("entry"), "was-file").unwrap();
        let mut store = CheckpointStore::open(work.clone(), store_dir).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "file", 0)
            .unwrap();

        // 删除文件并创建同名目录与新受管文件，回滚应先删文件清理空目录再恢复文件
        fs::remove_file(work.join("entry")).unwrap();
        fs::create_dir_all(work.join("entry")).unwrap();
        fs::write(work.join("entry/child.txt"), "child").unwrap();

        store.rewind_files(&cp1.id).unwrap();
        assert!(work.join("entry").is_file());
        assert_eq!(fs::read_to_string(work.join("entry")).unwrap(), "was-file");
    }
}
