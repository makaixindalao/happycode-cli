//! 基础设施层：兼容 Git 与非 Git 目录的内容寻址自动快照与文件回滚引擎。

use anyhow::{Context, Result, bail};
use ignore::WalkBuilder;
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// 单个文件允许纳入快照的体积上限（10 MiB）；超过该大小仅记录为 `SkippedLarge`
const MAX_SNAPSHOT_FILE_BYTES: u64 = 10 * 1024 * 1024;
/// 流式读取/哈希缓冲区大小
const IO_BUF_BYTES: usize = 64 * 1024;
/// 索引文件名、互斥锁文件名、受保护路径元数据目录名与内容寻址 Blob 目录名
const INDEX_FILE_NAME: &str = "index.jsonl";
const INDEX_LOCK_FILE_NAME: &str = "index.lock";
const PROTECTED_DIR_NAME: &str = "protected";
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

/// 内存 stat 缓存条目：常规捕获用于跳过未变更文件的重复流式哈希
#[derive(Debug, Clone, PartialEq, Eq)]
struct StatCacheEntry {
    mtime_nanos: i128,
    len: u64,
    #[cfg(unix)]
    dev_ino: (u64, u64),
    #[cfg(unix)]
    ctime_nanos: i128,
    sha256: String,
}

impl StatCacheEntry {
    fn matches_metadata(&self, mtime_nanos: i128, len: u64, metadata: &fs::Metadata) -> bool {
        if self.mtime_nanos != mtime_nanos || self.len != len {
            return false;
        }
        #[cfg(unix)]
        if self.dev_ino != metadata_dev_ino(metadata)
            || self.ctime_nanos != metadata_ctime_nanos(metadata)
        {
            return false;
        }
        #[cfg(not(unix))]
        let _ = metadata;
        true
    }
}

#[cfg(test)]
type PostPreRewindHook = Box<dyn FnOnce(&Path)>;
#[cfg(test)]
type BeforeRestoreHook = Box<dyn FnMut(&Path, &str) + Send>;

/// 用于在 `PreRewind` 与实际写入/删除之间核对文件未被外部并发修改
#[derive(Debug, Clone, PartialEq, Eq)]
struct FileVersion {
    len: u64,
    mtime_nanos: Option<i128>,
    sha256: String,
    executable: bool,
    #[cfg(unix)]
    dev_ino: (u64, u64),
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct ProtectedPaths {
    /// 整个工作目录在打点时被祖先 `.gitignore` 排除，回滚到此快照时禁止推断为空目录
    #[serde(default)]
    work_dir_excluded: bool,
    /// 受保护的精确相对路径（绝不读取写入 Blob，回滚到此快照时不删除）
    #[serde(default)]
    files: BTreeSet<String>,
    /// 受保护的相对目录前缀（其下整棵子树均不受管，绝不读取写入 Blob，回滚到此快照时不删除）
    #[serde(default)]
    dirs: BTreeSet<String>,
    /// 首次回滚在受保护目录内实际创建的原缺失文件；撤销回滚时单独纳入校验与删除，不影响同目录既有忽略内容
    #[serde(default)]
    recreated_files: BTreeSet<String>,
}

impl ProtectedPaths {
    fn is_empty(&self) -> bool {
        !self.work_dir_excluded
            && self.files.is_empty()
            && self.dirs.is_empty()
            && self.recreated_files.is_empty()
    }

    fn inherited_scope(&self) -> Self {
        Self {
            work_dir_excluded: self.work_dir_excluded,
            files: self.files.clone(),
            dirs: self.dirs.clone(),
            recreated_files: BTreeSet::new(),
        }
    }

    fn contains_rel(&self, rel_key: &str) -> bool {
        if self.work_dir_excluded || self.files.contains(rel_key) {
            return true;
        }
        self.dirs
            .iter()
            .any(|dir| matches_dir_prefix(rel_key, dir))
    }

    fn is_deletion_protected(&self, rel_key: &str) -> bool {
        if self.work_dir_excluded {
            return true;
        }
        if self.recreated_files.contains(rel_key) {
            return false;
        }
        self.contains_rel(rel_key)
    }

    fn contains_dir_prefix(&self, dir_rel: &str) -> bool {
        if self.work_dir_excluded {
            return true;
        }
        self.dirs
            .iter()
            .any(|dir| matches_dir_prefix(dir_rel, dir))
    }
}

fn matches_dir_prefix(rel_key: &str, dir_prefix: &str) -> bool {
    rel_key == dir_prefix
        || rel_key
            .strip_prefix(dir_prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

struct RewindScanContext<'a> {
    target: &'a CheckpointRecord,
    target_ignore_rules: &'a IgnoreRules,
    target_protected: &'a ProtectedPaths,
}

struct ScanOutput {
    files: BTreeMap<String, FileEntryState>,
    versions: HashMap<String, FileVersion>,
    /// 打点时被 `.gitignore` 排除或继承的受保护路径/目录（仅元数据，绝不含文件内容）
    protected_paths: ProtectedPaths,
    next_cache: HashMap<PathBuf, StatCacheEntry>,
    ignore_rules: IgnoreRules,
    #[cfg_attr(not(test), allow(dead_code))]
    cache_hits: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    hashed_files: usize,
}

/// 固定在回滚预检阶段的 `.gitignore` 规则集合（按目录层级保存，子目录优先于父目录）
struct IgnoreRules {
    base_root: PathBuf,
    work_dir_ignored: bool,
    matchers: BTreeMap<PathBuf, Gitignore>,
}

impl IgnoreRules {
    fn load_ancestors(
        work_dir: &Path,
        repo_root: Option<&Path>,
        include_work_dir: bool,
    ) -> Result<Self> {
        let base_root = repo_root.unwrap_or(work_dir).to_path_buf();
        let mut matchers = BTreeMap::new();
        let mut ancestors = Vec::new();
        let mut cur = if include_work_dir {
            Some(work_dir)
        } else if work_dir == base_root {
            None
        } else {
            work_dir.parent()
        };
        while let Some(dir) = cur {
            ancestors.push(dir);
            if dir == base_root {
                break;
            }
            cur = dir.parent();
        }
        for dir in ancestors.into_iter().rev() {
            if let Some(gi) = load_dir_gitignore(dir)? {
                matchers.insert(dir.to_path_buf(), gi);
            }
        }
        let mut rules = Self {
            base_root,
            work_dir_ignored: false,
            matchers,
        };
        rules.work_dir_ignored = rules.is_dir_ignored_by_ancestors(work_dir);
        Ok(rules)
    }

    fn is_dir_ignored_by_ancestors(&self, work_dir: &Path) -> bool {
        if work_dir == self.base_root {
            return false;
        }
        let Ok(rel) = work_dir.strip_prefix(&self.base_root) else {
            return false;
        };
        let mut cur = self.base_root.clone();
        for comp in rel.components() {
            cur.push(comp.as_os_str());
            if self.is_ignored_raw(&cur, true) {
                return true;
            }
        }
        false
    }

    fn record_dir(&mut self, dir: &Path) -> Result<()> {
        if self.matchers.contains_key(dir) {
            return Ok(());
        }
        if let Some(gi) = load_dir_gitignore(dir)? {
            self.matchers.insert(dir.to_path_buf(), gi);
        }
        Ok(())
    }

    /// 为被保护目录剪枝跳过的精确路径补加载祖先目录中的 `.gitignore`；
    /// 若任意祖先目录已被忽略则返回 `true`（禁止后代通过 `!file` 反向规则重新纳管）
    fn record_ancestors_within(&mut self, work_dir: &Path, abs_path: &Path) -> Result<bool> {
        let Ok(rel) = abs_path.strip_prefix(work_dir) else {
            return Ok(false);
        };
        let mut cur = work_dir.to_path_buf();
        let mut comps = rel.components().peekable();
        while let Some(comp) = comps.next() {
            if comps.peek().is_none() {
                break;
            }
            cur.push(comp.as_os_str());
            if self.is_ignored(&cur, true) {
                return Ok(true);
            }
            self.record_dir(&cur)?;
        }
        Ok(false)
    }

    fn insert_matcher(&mut self, dir: PathBuf, gi: Gitignore) {
        self.matchers.insert(dir, gi);
    }

    fn is_ignored(&self, abs_path: &Path, is_dir: bool) -> bool {
        if self.work_dir_ignored {
            return true;
        }
        self.is_ignored_raw(abs_path, is_dir)
    }

    /// 按 Git 自顶向下目录剪枝语义匹配路径：祖先目录一旦被忽略，后代不得通过反向规则重新纳管
    fn is_ignored_raw(&self, abs_path: &Path, is_dir: bool) -> bool {
        if abs_path == self.base_root {
            return false;
        }
        if let Ok(rel) = abs_path.strip_prefix(&self.base_root) {
            let mut cur = self.base_root.clone();
            let mut comps = rel.components().peekable();
            while let Some(comp) = comps.next() {
                if comps.peek().is_none() {
                    break;
                }
                cur.push(comp.as_os_str());
                if self.match_entry_only(&cur, true) {
                    return true;
                }
            }
        }
        self.match_entry_only(abs_path, is_dir)
    }

    fn match_entry_only(&self, abs_path: &Path, is_dir: bool) -> bool {
        if abs_path == self.base_root {
            return false;
        }
        let mut cur = abs_path.parent();
        while let Some(dir) = cur {
            if let Some(gi) = self.matchers.get(dir) {
                match gi.matched(abs_path, is_dir) {
                    ignore::Match::Ignore(_) => return true,
                    ignore::Match::Whitelist(_) => return false,
                    ignore::Match::None => {}
                }
            }
            if dir == self.base_root {
                break;
            }
            cur = dir.parent();
        }
        false
    }
}

enum ParentState {
    Ready,
    Missing,
    PlannedDeleteFile,
}

enum RestoreSpec {
    OverwriteExisting {
        sha256: String,
        len: u64,
        executable: bool,
        expected_current: FileVersion,
    },
    CreateMissing {
        sha256: String,
        len: u64,
        executable: bool,
    },
}

/// 兼容 Git 与非 Git 工作区的内容寻址快照存储
pub struct CheckpointStore {
    work_dir: PathBuf,
    store_dir: PathBuf,
    blobs_dir: PathBuf,
    index_path: PathBuf,
    lock_path: PathBuf,
    records: Vec<CheckpointRecord>,
    index_by_id: HashMap<String, usize>,
    next_seq: u64,
    stat_cache: HashMap<PathBuf, StatCacheEntry>,
    #[cfg(test)]
    last_capture_cache_hits: usize,
    #[cfg(test)]
    last_capture_hashed_files: usize,
    #[cfg(test)]
    after_pre_rewind_hook: Option<PostPreRewindHook>,
    #[cfg(test)]
    before_restore_hook: Option<BeforeRestoreHook>,
    #[cfg(test)]
    before_atomic_commit_hook: Option<BeforeRestoreHook>,
}

impl CheckpointStore {
    /// 打开或初始化快照存储；不读取、不修改工作区内的 `.git` 目录或索引
    pub fn open(work_dir: PathBuf, store_dir: PathBuf) -> Result<Self> {
        let work_dir = fs::canonicalize(&work_dir)
            .with_context(|| format!("规范化工作目录失败: {}", work_dir.display()))?;
        if !work_dir.is_dir() {
            bail!("工作目录不是有效目录: {}", work_dir.display());
        }
        if has_git_component(&work_dir) {
            bail!("工作目录不能位于 .git 目录内: {}", work_dir.display());
        }

        // 在创建任何目录或修改权限前先校验 store_dir 边界
        let resolved_store = resolve_path_without_creating(&store_dir)?;
        validate_store_dir_boundary(&work_dir, &resolved_store)?;

        fs::create_dir_all(&resolved_store)
            .with_context(|| format!("创建快照存储目录失败: {}", resolved_store.display()))?;
        let store_dir = fs::canonicalize(&resolved_store).unwrap_or(resolved_store);
        validate_store_dir_boundary(&work_dir, &store_dir)?;

        let blobs_dir = store_dir.join(BLOBS_DIR_NAME);
        fs::create_dir_all(&blobs_dir)
            .with_context(|| format!("创建快照 Blob 目录失败: {}", blobs_dir.display()))?;
        restrict_dir_permissions(&store_dir);
        restrict_dir_permissions(&blobs_dir);

        let index_path = store_dir.join(INDEX_FILE_NAME);
        let lock_path = store_dir.join(INDEX_LOCK_FILE_NAME);
        let (records, index_by_id) =
            with_index_lock(&lock_path, || load_index_jsonl_unlocked(&index_path))?;
        let next_seq = compute_next_seq(&records);

        Ok(Self {
            work_dir,
            store_dir,
            blobs_dir,
            index_path,
            lock_path,
            records,
            index_by_id,
            next_seq,
            stat_cache: HashMap::new(),
            #[cfg(test)]
            last_capture_cache_hits: 0,
            #[cfg(test)]
            last_capture_hashed_files: 0,
            #[cfg(test)]
            after_pre_rewind_hook: None,
            #[cfg(test)]
            before_restore_hook: None,
            #[cfg(test)]
            before_atomic_commit_hook: None,
        })
    }

    /// 扫描受管工作区并追加一条新快照记录
    pub fn capture(
        &mut self,
        trigger: CheckpointTrigger,
        label: impl Into<String>,
        message_index: usize,
    ) -> Result<CheckpointSummary> {
        let (summary, _scan) = self.capture_inner(trigger, label.into(), message_index, None)?;
        Ok(summary)
    }

    /// 返回快照存储目录路径（供上层持久化关联会话绑定元数据）
    pub fn store_dir(&self) -> &Path {
        &self.store_dir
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

    /// 查询快照 ID 是否存在；内存索引未命中时加索引锁刷新磁盘索引，避免遗漏其他实例新建的快照
    pub fn contains_refreshing(&mut self, id: &str) -> Result<bool> {
        if self.get(id).is_some() {
            return Ok(true);
        }
        self.reload_from_disk_locked()?;
        Ok(self.get(id).is_some())
    }

    /// 在不持有内存 `CheckpointStore` 互斥锁的情况下，通过索引文件锁直接查询磁盘 `index.jsonl` 是否包含目标 ID
    pub fn contains_id_in_store(store_dir: &Path, id: &str) -> Result<bool> {
        let lock_path = store_dir.join(INDEX_LOCK_FILE_NAME);
        let index_path = store_dir.join(INDEX_FILE_NAME);
        with_index_lock(&lock_path, || {
            let (_records, index_by_id) = load_index_jsonl_unlocked(&index_path)?;
            Ok(index_by_id.contains_key(id))
        })
    }

    #[cfg(test)]
    pub(crate) fn set_before_restore_hook(
        &mut self,
        hook: impl FnMut(&Path, &str) + Send + 'static,
    ) {
        self.before_restore_hook = Some(Box::new(hook));
    }

    #[cfg(test)]
    pub(crate) fn set_before_atomic_commit_hook(
        &mut self,
        hook: impl FnMut(&Path, &str) + Send + 'static,
    ) {
        self.before_atomic_commit_hook = Some(Box::new(hook));
    }

    /// 将受管工作区文件精确回滚至目标快照，并在执行前自动创建 `PreRewind` 安全快照
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn rewind_files(&mut self, id: &str) -> Result<RewindReport> {
        let mut mutated = false;
        self.rewind_files_inner(id, &mut mutated)
    }

    /// 与 [`Self::rewind_files`] 语义相同，但额外返回本次失败前是否已开始修改工作区文件
    /// （供编排层在部分回滚失败时清理失效的读取摘要，同时在纯预检失败时保留读取保护）。
    pub fn rewind_files_tracking_mutation(
        &mut self,
        id: &str,
    ) -> std::result::Result<RewindReport, (anyhow::Error, bool)> {
        let mut mutated = false;
        self.rewind_files_inner(id, &mut mutated)
            .map_err(|err| (err, mutated))
    }

    fn rewind_files_inner(&mut self, id: &str, mutated: &mut bool) -> Result<RewindReport> {
        let target = match self.get(id) {
            Some(record) => record.clone(),
            None => {
                self.reload_from_disk_locked()?;
                self.get(id)
                    .cloned()
                    .with_context(|| format!("未找到指定快照: {id}"))?
            }
        };

        // 1. 先加载目标快照的受保护路径与忽略规则，避免撤销回滚时 PreRewind 读取或持久化受保护忽略文件
        let target_protected = load_protected_paths(&self.store_dir, &target.id)?;
        let repo_root = find_git_repo_root(&self.work_dir);
        let base_root = repo_root.as_deref().unwrap_or(&self.work_dir);
        let target_ignore_rules =
            build_target_ignore_rules(&self.work_dir, &self.blobs_dir, &target, base_root)?;

        // 2. 执行 PreRewind 安全快照（对受保护及新增忽略路径仅记元数据，绝不读取内容写入 Blob）
        let rewind_ctx = RewindScanContext {
            target: &target,
            target_ignore_rules: &target_ignore_rules,
            target_protected: &target_protected,
        };
        let (safety_summary, scan) = self.capture_inner(
            CheckpointTrigger::PreRewind,
            format!("回滚至 {} 前的自动保护快照", target.id),
            target.message_index,
            Some(&rewind_ctx),
        )?;

        #[cfg(test)]
        if let Some(hook) = self.after_pre_rewind_hook.take() {
            hook(&self.work_dir);
        }

        // 3. 构建完整回滚计划，在删除或修改任何文件前校验全部 Blob 哈希、路径冲突与当前版本
        let (to_delete, to_restore, removable_dirs, unchanged_count) = self.build_rewind_plan(
            &target,
            &scan,
            &target_protected,
            &target_ignore_rules,
        )?;

        // 3. 删除目标快照之后在受管范围内新建的文件（执行前逐个核对版本防外部并发覆盖）
        let mut deleted_files = Vec::new();
        let mut cleanup_dirs = removable_dirs;
        for (rel_key, abs_path, expected_version) in &to_delete {
            ensure_no_symlink_ancestors(&self.work_dir, rel_key)?;
            verify_file_matches_version(abs_path, expected_version)
                .with_context(|| format!("回滚删除前检测到外部变更，已中止: {rel_key}"))?;
            fs::remove_file(abs_path)
                .with_context(|| format!("删除快照后新增文件失败: {rel_key}"))?;
            *mutated = true;
            self.stat_cache.remove(abs_path);
            if let Some(parent) = abs_path.parent() {
                cleanup_dirs.insert(parent.to_path_buf());
            }
            deleted_files.push(rel_key.clone());
        }

        // 4. 自底向上清理空目录（含原先占据待恢复文件路径且已被清空的目录）
        cleanup_empty_dirs(&self.work_dir, cleanup_dirs);

        // 若本次将在受保护忽略目录内恢复原先缺失的文件，先持久化其精确路径供撤销回滚单独删除（防中途崩溃残留）
        let recreated_in_protected: BTreeSet<String> = to_restore
            .iter()
            .filter(|(rel_key, _, spec)| {
                matches!(spec, RestoreSpec::CreateMissing { .. })
                    && !scan.protected_paths.work_dir_excluded
                    && scan.protected_paths.contains_rel(rel_key)
            })
            .map(|(rel_key, _, _)| rel_key.clone())
            .collect();
        if !recreated_in_protected.is_empty() {
            let mut updated_protected = scan.protected_paths.clone();
            updated_protected
                .recreated_files
                .extend(recreated_in_protected);
            with_index_lock(&self.lock_path, || {
                save_protected_paths(&self.store_dir, &safety_summary.id, &updated_protected)?;
                Ok(())
            })?;
        }

        // 5. 恢复目标快照中被修改、被删除或权限变化的文件（执行前再次核对版本/缺失状态）
        let mut restored_files = Vec::new();
        for (rel_key, abs_path, spec) in &to_restore {
            #[cfg(test)]
            if let Some(hook) = self.before_restore_hook.as_mut() {
                hook(&self.work_dir, rel_key);
            }
            ensure_no_symlink_ancestors(&self.work_dir, rel_key)?;
            match spec {
                RestoreSpec::OverwriteExisting {
                    sha256,
                    len,
                    executable,
                    expected_current,
                } => {
                    verify_file_matches_version(abs_path, expected_current)
                        .with_context(|| format!("回滚覆盖前检测到外部变更，已中止: {rel_key}"))?;
                    let blob = self.blob_path(sha256);
                    atomic_replace_from_blob(
                        &blob,
                        abs_path,
                        sha256,
                        *len,
                        *executable,
                        Some(expected_current),
                        #[cfg(test)]
                        self.before_atomic_commit_hook
                            .as_mut()
                            .map(|h| (h, self.work_dir.as_path(), rel_key.as_str())),
                    )
                    .with_context(|| format!("恢复快照文件失败: {rel_key}"))?;
                }
                RestoreSpec::CreateMissing {
                    sha256,
                    len,
                    executable,
                } => {
                    match fs::symlink_metadata(abs_path) {
                        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                        Ok(_) => bail!("回滚恢复前目标路径被外部创建，已中止: {rel_key}"),
                        Err(err) => {
                            return Err(err)
                                .with_context(|| format!("检查待恢复路径失败: {rel_key}"));
                        }
                    }
                    let blob = self.blob_path(sha256);
                    atomic_create_from_blob(&blob, abs_path, sha256, *len, *executable)
                        .with_context(|| format!("恢复已删除快照文件失败: {rel_key}"))?;
                }
            }
            *mutated = true;
            self.stat_cache.remove(abs_path);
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

    fn capture_inner(
        &mut self,
        trigger: CheckpointTrigger,
        label: String,
        message_index: usize,
        rewind_ctx: Option<&RewindScanContext<'_>>,
    ) -> Result<(CheckpointSummary, ScanOutput)> {
        let empty_cache = HashMap::new();
        // PreRewind 强制绕过 stat 缓存执行实盘 SHA-256，防止同刻度等长修改或保时间戳替换导致回滚误判 unchanged
        let active_cache = if trigger == CheckpointTrigger::PreRewind || rewind_ctx.is_some() {
            &empty_cache
        } else {
            &self.stat_cache
        };
        let scan = scan_workspace(
            &self.work_dir,
            &self.store_dir,
            &self.blobs_dir,
            active_cache,
            rewind_ctx,
        )?;

        let created_at_secs = now_unix_secs();
        let (record, synced_records, synced_index) = with_index_lock(&self.lock_path, || {
            let (mut disk_records, mut disk_index) = load_index_jsonl_unlocked(&self.index_path)?;
            let mut seq = compute_next_seq(&disk_records);
            let id = allocate_unique_id(&disk_index, &mut seq);
            let record = CheckpointRecord {
                id: id.clone(),
                label,
                trigger,
                message_index,
                created_at_secs,
                files: scan.files.clone(),
            };
            let wrote_protected = save_protected_paths(&self.store_dir, &id, &scan.protected_paths)?;
            if let Err(err) = append_index_record(&self.index_path, &record) {
                if wrote_protected {
                    let _ = fs::remove_file(protected_paths_file(&self.store_dir, &id)?);
                }
                return Err(err);
            }
            let slot = disk_records.len();
            disk_index.insert(record.id.clone(), slot);
            disk_records.push(record.clone());
            Ok((record, disk_records, disk_index))
        })?;

        let summary = summarize(&record);
        self.records = synced_records;
        self.index_by_id = synced_index;
        self.next_seq = compute_next_seq(&self.records);
        self.stat_cache = scan.next_cache.clone();

        #[cfg(test)]
        {
            self.last_capture_cache_hits = scan.cache_hits;
            self.last_capture_hashed_files = scan.hashed_files;
        }

        Ok((summary, scan))
    }

    fn reload_from_disk_locked(&mut self) -> Result<()> {
        let (records, index_by_id) =
            with_index_lock(&self.lock_path, || load_index_jsonl_unlocked(&self.index_path))?;
        self.next_seq = compute_next_seq(&records);
        self.records = records;
        self.index_by_id = index_by_id;
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn build_rewind_plan(
        &self,
        target: &CheckpointRecord,
        scan: &ScanOutput,
        target_protected: &ProtectedPaths,
        target_ignore_rules: &IgnoreRules,
    ) -> Result<(
        Vec<(String, PathBuf, FileVersion)>,
        Vec<(String, PathBuf, RestoreSpec)>,
        BTreeSet<PathBuf>,
        usize,
    )> {
        let mut to_delete = Vec::new();
        let mut planned_deletes = BTreeSet::new();

        for (rel_key, cur_state) in &scan.files {
            if !matches!(cur_state, FileEntryState::Present { .. }) {
                continue;
            }
            if target.files.contains_key(rel_key) || target_protected.is_deletion_protected(rel_key)
            {
                continue;
            }
            let abs_path = join_safe_rel_path(&self.work_dir, rel_key)?;
            ensure_no_symlink_ancestors(&self.work_dir, rel_key)?;
            let expected = scan
                .versions
                .get(rel_key)
                .cloned()
                .with_context(|| format!("内部错误：缺失待删除文件版本信息: {rel_key}"))?;
            planned_deletes.insert(abs_path.clone());
            to_delete.push((rel_key.clone(), abs_path, expected));
        }

        let mut to_restore = Vec::new();
        let mut removable_dirs = BTreeSet::new();
        let mut unchanged_count = 0usize;

        for (rel_key, target_state) in &target.files {
            let abs_path = join_safe_rel_path(&self.work_dir, rel_key)?;
            let FileEntryState::Present {
                sha256,
                len,
                executable,
            } = target_state
            else {
                // 目标快照标记为 SkippedLarge 的文件不回滚
                continue;
            };
            validate_sha256_hex(sha256)?;

            if matches!(
                scan.files.get(rel_key),
                Some(FileEntryState::SkippedLarge { .. })
            ) {
                // 当前文件已超过 10 MiB 未被备份，禁止不可逆覆盖
                continue;
            }

            let parent_state =
                inspect_target_parent_state(&self.work_dir, rel_key, Some(&planned_deletes))?;
            let meta_opt = match parent_state {
                ParentState::PlannedDeleteFile | ParentState::Missing => None,
                ParentState::Ready => match fs::symlink_metadata(&abs_path) {
                    Ok(meta) => Some(meta),
                    Err(err) if err.kind() == io::ErrorKind::NotFound => None,
                    Err(err) => {
                        return Err(err)
                            .with_context(|| format!("检查待恢复目标路径失败: {rel_key}"));
                    }
                },
            };

            let spec = match meta_opt {
                None => {
                    // 若 PreRewind 时该路径存在而现在已消失，视为外部并发删除冲突，严禁重新创建
                    if matches!(
                        scan.files.get(rel_key),
                        Some(FileEntryState::Present { .. })
                    ) {
                        bail!("无法恢复文件 {rel_key}：PreRewind 后文件被外部删除，已中止");
                    }
                    // 对当前缺失的文件，按目标快照自身规则判断是否应恢复（保证规则变更后双向撤销无损）
                    if target_ignore_rules.is_ignored(&abs_path, false) {
                        continue;
                    }
                    RestoreSpec::CreateMissing {
                        sha256: sha256.clone(),
                        len: *len,
                        executable: *executable,
                    }
                }
                Some(meta) if meta.file_type().is_symlink() => {
                    if scan.ignore_rules.is_ignored(&abs_path, false) {
                        continue;
                    }
                    bail!("无法恢复文件 {rel_key}：目标路径当前是一个符号链接");
                }
                Some(meta) if meta.file_type().is_dir() => {
                    if scan.ignore_rules.is_ignored(&abs_path, true) {
                        continue;
                    }
                    let dirs = collect_removable_dirs(&abs_path, &planned_deletes).with_context(
                        || format!("无法恢复文件 {rel_key}：目标路径当前是一个非空目录"),
                    )?;
                    removable_dirs.extend(dirs);
                    RestoreSpec::CreateMissing {
                        sha256: sha256.clone(),
                        len: *len,
                        executable: *executable,
                    }
                }
                Some(meta) if !meta.file_type().is_file() => {
                    if scan.ignore_rules.is_ignored(&abs_path, false) {
                        continue;
                    }
                    bail!("无法恢复文件 {rel_key}：目标路径当前是特殊文件");
                }
                Some(_file_meta) => {
                    if scan.ignore_rules.is_ignored(&abs_path, false) {
                        // 禁止覆盖当前工作区已被 .gitignore 忽略的现有文件
                        continue;
                    }
                    if let Some(FileEntryState::Present {
                        sha256: cur_sha,
                        len: cur_len,
                        executable: cur_exec,
                    }) = scan.files.get(rel_key)
                    {
                        if cur_sha == sha256 && cur_len == len && cur_exec == executable {
                            unchanged_count += 1;
                            continue;
                        }
                        let expected_current =
                            scan.versions.get(rel_key).cloned().with_context(|| {
                                format!("内部错误：缺失待覆盖文件版本信息: {rel_key}")
                            })?;
                        // 预检阶段即核对待覆盖文件版本，避免先删除其他新增文件后再报错导致半回滚
                        verify_file_matches_version(&abs_path, &expected_current).with_context(
                            || format!("回滚预检检测到待覆盖文件外部变更: {rel_key}"),
                        )?;
                        RestoreSpec::OverwriteExisting {
                            sha256: sha256.clone(),
                            len: *len,
                            executable: *executable,
                            expected_current,
                        }
                    } else {
                        bail!("无法恢复文件 {rel_key}：PreRewind 后检测到未备份的现有文件");
                    }
                }
            };

            // 预检阶段即校验待恢复 Blob 的完整 SHA-256 与长度，避免半回滚失败
            let blob = self.blob_path(sha256);
            verify_blob_integrity(&blob, sha256, *len).with_context(|| {
                format!(
                    "快照 {} 的 Blob 校验失败（{sha256}，文件: {rel_key}）",
                    target.id
                )
            })?;

            to_restore.push((rel_key.clone(), abs_path, spec));
        }

        // 确保每个待删除文件此时仍与 PreRewind 版本一致，降低预检到删除间的竞态窗口
        for (rel_key, abs_path, expected_version) in &to_delete {
            verify_file_matches_version(abs_path, expected_version)
                .with_context(|| format!("回滚预检检测到待删除文件外部变更: {rel_key}"))?;
        }

        Ok((to_delete, to_restore, removable_dirs, unchanged_count))
    }

    fn blob_path(&self, sha256: &str) -> PathBuf {
        self.blobs_dir.join(sha256)
    }
}

fn scan_workspace(
    work_dir: &Path,
    store_dir: &Path,
    blobs_dir: &Path,
    stat_cache: &HashMap<PathBuf, StatCacheEntry>,
    rewind_ctx: Option<&RewindScanContext<'_>>,
) -> Result<ScanOutput> {
    let repo_root = find_git_repo_root(work_dir);
    let in_git_repo = repo_root.is_some();
    let mut ignore_rules = IgnoreRules::load_ancestors(work_dir, repo_root.as_deref(), true)?;

    let mut files = BTreeMap::new();
    let mut versions = HashMap::new();
    let mut protected_paths = rewind_ctx
        .map(|ctx| ctx.target_protected.inherited_scope())
        .unwrap_or_default();
    if ignore_rules.work_dir_ignored {
        protected_paths.work_dir_excluded = true;
    }
    let mut next_cache = HashMap::with_capacity(stat_cache.len());
    let mut cache_hits = 0usize;
    let mut hashed_files = 0usize;

    let skip_store_dir = store_dir
        .starts_with(work_dir)
        .then(|| store_dir.to_path_buf());
    let filter_skip_store = skip_store_dir.clone();
    let filter_work_dir = work_dir.to_path_buf();
    let filter_protected = protected_paths.clone();

    // 若 work_dir 自身或上级目录已被祖先 .gitignore 排除（或继承了目标快照的排除标记），直接跳过受管遍历
    if !ignore_rules.work_dir_ignored && !protected_paths.work_dir_excluded {
        let mut walker = WalkBuilder::new(work_dir);
        walker
            // 保留普通隐藏配置（如 .gitignore、.github/、.env.example），.git 与密钥另行拦截
            .hidden(false)
            .git_ignore(true)
            .git_exclude(false)
            .git_global(false)
            .ignore(false)
            // 仅在 Git 仓库内加载直至仓库根的祖先 .gitignore；不读取 .git 内容或仓库外规则
            .parents(in_git_repo)
            .require_git(in_git_repo)
            .follow_links(false)
            .sort_by_file_path(Path::cmp)
            .filter_entry(move |entry| {
                if entry.depth() == 0 {
                    return true;
                }
                if entry.file_name() == ".git" {
                    return false;
                }
                if let Some(skip) = &filter_skip_store
                    && entry.path() == skip.as_path()
                {
                    return false;
                }
                if let Ok(rel_raw) = entry.path().strip_prefix(&filter_work_dir)
                    && let Ok(rel_key) = normalize_rel_path(rel_raw)
                {
                    if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                        if filter_protected.contains_dir_prefix(&rel_key) {
                            return false;
                        }
                    } else if filter_protected.contains_rel(&rel_key) {
                        return false;
                    }
                }
                true
            });

        for item in walker.build() {
            let entry = item.context("扫描工作区失败，已中止快照以避免产生不完整清单")?;
            let Some(file_type) = entry.file_type() else {
                continue;
            };
            let abs_path = entry.path();
            if file_type.is_dir() {
                ignore_rules.record_dir(abs_path)?;
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            if is_inside_git_dir(abs_path, work_dir) || is_secret_file(abs_path) {
                continue;
            }
            if ignore_rules.is_ignored(abs_path, false) {
                continue;
            }

            let rel_raw = abs_path
                .strip_prefix(work_dir)
                .with_context(|| format!("工作区文件路径越界: {}", abs_path.display()))?;
            let rel_key = match normalize_rel_path(rel_raw) {
                Ok(key) => key,
                Err(err) => {
                    tracing::warn!("跳过无法规范化的文件路径 {}: {err}", abs_path.display());
                    continue;
                }
            };
            if protected_paths.contains_rel(&rel_key) {
                continue;
            }

            let metadata = entry.metadata().with_context(|| {
                format!("读取文件元数据失败，已中止快照: {}", abs_path.display())
            })?;
            let len = metadata.len();
            if len > MAX_SNAPSHOT_FILE_BYTES {
                files.insert(rel_key, FileEntryState::SkippedLarge { len });
                continue;
            }

            let (state, version, hit) =
                snapshot_single_file(abs_path, &metadata, blobs_dir, stat_cache)?;
            if hit {
                cache_hits += 1;
            } else {
                hashed_files += 1;
            }
            if let (FileEntryState::Present { sha256, len, .. }, Some(mtime)) =
                (&state, version.as_ref().and_then(|v| v.mtime_nanos))
            {
                next_cache.insert(
                    abs_path.to_path_buf(),
                    StatCacheEntry {
                        mtime_nanos: mtime,
                        len: *len,
                        #[cfg(unix)]
                        dev_ino: metadata_dev_ino(&metadata),
                        #[cfg(unix)]
                        ctime_nanos: metadata_ctime_nanos(&metadata),
                        sha256: sha256.clone(),
                    },
                );
            }
            if let Some(ver) = version {
                versions.insert(rel_key.clone(), ver);
            }
            files.insert(rel_key, state);
        }
    }

    // 针对 PreRewind：先判定条目真实类型与当前生效忽略规则（含剪枝目录内规则），
    // 被忽略项仅记录元数据绝不读取内容；因 protected_paths.dirs 被剪枝但当前未被忽略的目标受管文件则精确补扫
    if let Some(ctx) = rewind_ctx
        && !protected_paths.work_dir_excluded
    {
        for (rel_key, target_state) in &ctx.target.files {
            if files.contains_key(rel_key) || protected_paths.files.contains(rel_key) {
                continue;
            }
            if !matches!(target_state, FileEntryState::Present { .. }) {
                continue;
            }
            let Ok(abs_path) = join_safe_rel_path(work_dir, rel_key) else {
                continue;
            };
            if let Some(skip) = &skip_store_dir
                && abs_path.starts_with(skip)
            {
                continue;
            }
            // 若父路径已变成普通文件/符号链接或不存在，该子路径当前不存在，无需标记保护
            if !matches!(
                inspect_target_parent_state(work_dir, rel_key, None),
                Ok(ParentState::Ready)
            ) {
                continue;
            }
            let ancestor_ignored = ignore_rules.record_ancestors_within(work_dir, &abs_path)?;
            match fs::symlink_metadata(&abs_path) {
                Ok(meta) => {
                    let is_dir = meta.file_type().is_dir();
                    if ancestor_ignored || ignore_rules.is_ignored(&abs_path, is_dir) {
                        if !protected_paths.contains_rel(rel_key) {
                            if is_dir {
                                protected_paths.dirs.insert(rel_key.clone());
                            } else {
                                protected_paths.files.insert(rel_key.clone());
                            }
                        }
                    } else if meta.file_type().is_file() && protected_paths.contains_rel(rel_key) {
                        let (state, version, hit) =
                            snapshot_exact_managed_file(&abs_path, &meta, blobs_dir, stat_cache)?;
                        if hit {
                            cache_hits += 1;
                        } else if version.is_some() {
                            hashed_files += 1;
                        }
                        if let Some(ver) = version {
                            versions.insert(rel_key.clone(), ver);
                        }
                        files.insert(rel_key.clone(), state);
                    }
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                    ) => {}
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("检查受保护被忽略文件失败，已中止 PreRewind: {rel_key}")
                    });
                }
            }
        }

        // 针对上次回滚在受保护忽略目录内恢复的缺失文件，仅精确纳管当前未被忽略的路径以便撤销时校验删除
        for rel_key in &ctx.target_protected.recreated_files {
            if files.contains_key(rel_key) || protected_paths.files.contains(rel_key) {
                continue;
            }
            let Ok(abs_path) = join_safe_rel_path(work_dir, rel_key) else {
                continue;
            };
            if let Some(skip) = &skip_store_dir
                && abs_path.starts_with(skip)
            {
                continue;
            }
            if !matches!(
                inspect_target_parent_state(work_dir, rel_key, None),
                Ok(ParentState::Ready)
            ) {
                continue;
            }
            if ignore_rules.record_ancestors_within(work_dir, &abs_path)?
                || ignore_rules.is_ignored(&abs_path, false)
            {
                continue;
            }
            let metadata = match fs::symlink_metadata(&abs_path) {
                Ok(meta) => meta,
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                    ) =>
                {
                    continue;
                }
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("读取待撤销恢复文件元数据失败，已中止 PreRewind: {rel_key}")
                    });
                }
            };
            if !metadata.file_type().is_file() {
                continue;
            }
            let (state, version, hit) =
                snapshot_exact_managed_file(&abs_path, &metadata, blobs_dir, stat_cache)?;
            if hit {
                cache_hits += 1;
            } else if version.is_some() {
                hashed_files += 1;
            }
            if let Some(ver) = version {
                versions.insert(rel_key.clone(), ver);
            }
            files.insert(rel_key.clone(), state);
        }

        // 若 .gitignore 相对目标快照发生变化，轻量遍历元数据以保护回滚前新建且被当前规则忽略的文件/目录
        if gitignore_files_changed(ctx.target, &files) {
            collect_newly_unignored_protected_paths(
                work_dir,
                skip_store_dir.as_deref(),
                &ignore_rules,
                ctx.target_ignore_rules,
                &mut protected_paths,
            )?;
        }
    }

    Ok(ScanOutput {
        files,
        versions,
        protected_paths,
        next_cache,
        ignore_rules,
        cache_hits,
        hashed_files,
    })
}

fn gitignore_files_changed(
    target: &CheckpointRecord,
    current_files: &BTreeMap<String, FileEntryState>,
) -> bool {
    let is_gi = |k: &str| k == ".gitignore" || k.ends_with("/.gitignore");
    let target_gis = target.files.iter().filter(|(k, _)| is_gi(k));
    let current_gis = current_files.iter().filter(|(k, _)| is_gi(k));
    !target_gis.eq(current_gis)
}

fn collect_newly_unignored_protected_paths(
    work_dir: &Path,
    skip_store_dir: Option<&Path>,
    current_ignore_rules: &IgnoreRules,
    target_ignore_rules: &IgnoreRules,
    protected_paths: &mut ProtectedPaths,
) -> Result<()> {
    let mut stack = vec![work_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry_res in
            fs::read_dir(&dir).with_context(|| format!("遍历受保护忽略项失败: {}", dir.display()))?
        {
            let entry = entry_res
                .with_context(|| format!("读取受保护忽略项目录条目失败: {}", dir.display()))?;
            let path = entry.path();
            if entry.file_name() == ".git" {
                continue;
            }
            if skip_store_dir == Some(path.as_path()) {
                continue;
            }
            let ft = entry
                .file_type()
                .with_context(|| format!("读取条目类型失败: {}", path.display()))?;
            if ft.is_symlink() {
                continue;
            }
            let rel_raw = path
                .strip_prefix(work_dir)
                .with_context(|| format!("受保护项路径越界: {}", path.display()))?;
            let Ok(rel_key) = normalize_rel_path(rel_raw) else {
                continue;
            };
            if ft.is_dir() {
                if protected_paths.contains_dir_prefix(&rel_key) {
                    continue;
                }
                if current_ignore_rules.is_ignored(&path, true) {
                    if !target_ignore_rules.is_ignored(&path, true) {
                        protected_paths.dirs.insert(rel_key);
                    }
                    // 剪枝：不进入当前已被忽略的目录内部
                    continue;
                }
                stack.push(path);
            } else if ft.is_file() {
                if is_secret_file(&path) || protected_paths.contains_rel(&rel_key) {
                    continue;
                }
                if current_ignore_rules.is_ignored(&path, false)
                    && !target_ignore_rules.is_ignored(&path, false)
                {
                    protected_paths.files.insert(rel_key);
                }
            }
        }
    }
    Ok(())
}

fn snapshot_exact_managed_file(
    abs_path: &Path,
    metadata: &fs::Metadata,
    blobs_dir: &Path,
    stat_cache: &HashMap<PathBuf, StatCacheEntry>,
) -> Result<(FileEntryState, Option<FileVersion>, bool)> {
    let len = metadata.len();
    if len > MAX_SNAPSHOT_FILE_BYTES {
        return Ok((FileEntryState::SkippedLarge { len }, None, false));
    }
    snapshot_single_file(abs_path, metadata, blobs_dir, stat_cache)
}

fn snapshot_single_file(
    abs_path: &Path,
    metadata: &fs::Metadata,
    blobs_dir: &Path,
    stat_cache: &HashMap<PathBuf, StatCacheEntry>,
) -> Result<(FileEntryState, Option<FileVersion>, bool)> {
    let len = metadata.len();
    let executable = is_executable(metadata);
    let mtime_nanos = metadata_mtime_nanos(metadata);
    #[cfg(unix)]
    let dev_ino = metadata_dev_ino(metadata);

    if let Some(mtime) = mtime_nanos
        && let Some(cached) = stat_cache.get(abs_path)
        && cached.matches_metadata(mtime, len, metadata)
        && blobs_dir.join(&cached.sha256).is_file()
    {
        let state = FileEntryState::Present {
            sha256: cached.sha256.clone(),
            len,
            executable,
        };
        let version = FileVersion {
            len,
            mtime_nanos,
            sha256: cached.sha256.clone(),
            executable,
            #[cfg(unix)]
            dev_ino,
        };
        return Ok((state, Some(version), true));
    }

    match store_blob_from_file(abs_path, blobs_dir, len)
        .with_context(|| format!("快照写入 Blob 失败: {}", abs_path.display()))?
    {
        BlobOutcome::Stored { sha256, len } => {
            let state = FileEntryState::Present {
                sha256: sha256.clone(),
                len,
                executable,
            };
            let version = FileVersion {
                len,
                mtime_nanos,
                sha256,
                executable,
                #[cfg(unix)]
                dev_ino,
            };
            Ok((state, Some(version), false))
        }
        BlobOutcome::TooLarge { len } => Ok((FileEntryState::SkippedLarge { len }, None, false)),
    }
}

/// 仅通过 `.git` 路径元信息定位仓库根目录，绝不打开或读取 `.git` 内部文件
fn find_git_repo_root(work_dir: &Path) -> Option<PathBuf> {
    work_dir
        .ancestors()
        .find(|dir| fs::symlink_metadata(dir.join(".git")).is_ok())
        .map(Path::to_path_buf)
}

fn has_io_error(err: &ignore::Error) -> bool {
    match err {
        ignore::Error::Io(_) => true,
        ignore::Error::Partial(errs) => errs.iter().any(has_io_error),
        ignore::Error::WithLineNumber { err, .. }
        | ignore::Error::WithPath { err, .. }
        | ignore::Error::WithDepth { err, .. } => has_io_error(err),
        _ => false,
    }
}

fn load_dir_gitignore(dir: &Path) -> Result<Option<Gitignore>> {
    let gi_path = dir.join(".gitignore");
    let meta = match fs::symlink_metadata(&gi_path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("检查 .gitignore 失败: {}", gi_path.display()));
        }
    };
    if !meta.file_type().is_file() {
        return Ok(None);
    }

    let mut builder = GitignoreBuilder::new(dir);
    if let Some(err) = builder.add(&gi_path) {
        if has_io_error(&err) {
            return Err(err)
                .with_context(|| format!("读取 .gitignore 失败: {}", gi_path.display()));
        }
        tracing::warn!("忽略 .gitignore 中的无效规则 {}: {err}", gi_path.display());
    }
    let gi = builder
        .build()
        .with_context(|| format!("编译 .gitignore 规则失败: {}", gi_path.display()))?;
    Ok(Some(gi))
}

fn build_target_ignore_rules(
    work_dir: &Path,
    blobs_dir: &Path,
    target: &CheckpointRecord,
    base_root: &Path,
) -> Result<IgnoreRules> {
    let repo_root = (base_root != work_dir).then_some(base_root);
    let mut rules = IgnoreRules::load_ancestors(work_dir, repo_root, false)?;

    for (rel_key, state) in &target.files {
        if rel_key != ".gitignore" && !rel_key.ends_with("/.gitignore") {
            continue;
        }
        let FileEntryState::Present { sha256, len, .. } = state else {
            continue;
        };
        validate_sha256_hex(sha256)?;
        let blob_path = blobs_dir.join(sha256);
        verify_blob_integrity(&blob_path, sha256, *len).with_context(|| {
            format!(
                "快照 {} 的 .gitignore Blob 校验失败（{sha256}，文件: {rel_key}）",
                target.id
            )
        })?;
        let raw = fs::read(&blob_path)
            .with_context(|| format!("读取快照 .gitignore Blob 失败: {rel_key}"))?;
        let content = String::from_utf8_lossy(&raw);
        let dir = if rel_key == ".gitignore" {
            work_dir.to_path_buf()
        } else {
            let abs = join_safe_rel_path(work_dir, rel_key)?;
            abs.parent().unwrap_or(work_dir).to_path_buf()
        };
        let mut builder = GitignoreBuilder::new(&dir);
        for line in content.lines() {
            if let Err(err) = builder.add_line(None, line) {
                if has_io_error(&err) {
                    return Err(err)
                        .with_context(|| format!("解析快照 .gitignore 失败: {rel_key}"));
                }
                tracing::warn!("忽略快照 .gitignore 中的无效规则 {rel_key}: {err}");
            }
        }
        let gi = builder
            .build()
            .with_context(|| format!("编译快照 .gitignore 失败: {rel_key}"))?;
        rules.insert_matcher(dir, gi);
    }

    Ok(rules)
}

fn validate_checkpoint_id(id: &str) -> Result<()> {
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        bail!("无效的快照 ID: {id}");
    }
    Ok(())
}

fn protected_paths_file(store_dir: &Path, id: &str) -> Result<PathBuf> {
    validate_checkpoint_id(id)?;
    Ok(store_dir.join(PROTECTED_DIR_NAME).join(format!("{id}.json")))
}

fn save_protected_paths(
    store_dir: &Path,
    id: &str,
    protected: &ProtectedPaths,
) -> Result<bool> {
    if protected.is_empty() {
        return Ok(false);
    }
    let dir = store_dir.join(PROTECTED_DIR_NAME);
    fs::create_dir_all(&dir)
        .with_context(|| format!("创建受保护路径元数据目录失败: {}", dir.display()))?;
    restrict_dir_permissions(&dir);
    let dest = protected_paths_file(store_dir, id)?;
    let bytes = serde_json::to_vec(protected).context("序列化受保护路径清单失败")?;
    let (temp_path, mut temp_file) = create_temp_file(&dir, ".tmp-protected")?;
    let write_res = (|| -> Result<()> {
        temp_file
            .write_all(&bytes)
            .with_context(|| format!("写入临时受保护路径清单失败: {}", temp_path.display()))?;
        temp_file
            .flush()
            .with_context(|| format!("刷新临时受保护路径清单失败: {}", temp_path.display()))?;
        temp_file
            .sync_all()
            .with_context(|| format!("同步临时受保护路径清单失败: {}", temp_path.display()))?;
        Ok(())
    })();
    drop(temp_file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&temp_path, &dest) {
        let _ = fs::remove_file(&temp_path);
        return Err(err).with_context(|| format!("提交受保护路径清单失败: {}", dest.display()));
    }
    Ok(true)
}

fn load_protected_paths(store_dir: &Path, id: &str) -> Result<ProtectedPaths> {
    let path = protected_paths_file(store_dir, id)?;
    match fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .with_context(|| format!("解析受保护路径清单失败: {}", path.display())),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(ProtectedPaths::default()),
        Err(err) => {
            Err(err).with_context(|| format!("读取受保护路径清单失败: {}", path.display()))
        }
    }
}

fn collect_removable_dirs(dir: &Path, planned_deletes: &BTreeSet<PathBuf>) -> Result<Vec<PathBuf>> {
    let mut dirs = vec![dir.to_path_buf()];
    for entry_res in fs::read_dir(dir).with_context(|| format!("读取目录失败: {}", dir.display()))? {
        let entry = entry_res.with_context(|| format!("遍历目录失败: {}", dir.display()))?;
        let path = entry.path();
        let ft = entry
            .file_type()
            .with_context(|| format!("读取目录项类型失败: {}", path.display()))?;
        if ft.is_dir() {
            dirs.extend(collect_removable_dirs(&path, planned_deletes)?);
        } else if ft.is_file() && planned_deletes.contains(&path) {
            continue;
        } else {
            bail!("目录包含不受管或受保护条目: {}", path.display());
        }
    }
    Ok(dirs)
}

fn inspect_target_parent_state(
    work_dir: &Path,
    rel: &str,
    planned_deletes: Option<&BTreeSet<PathBuf>>,
) -> Result<ParentState> {
    let parts: Vec<_> = Path::new(rel).components().collect();
    if parts.len() <= 1 {
        return Ok(ParentState::Ready);
    }
    let mut cur = work_dir.to_path_buf();
    for comp in &parts[..parts.len() - 1] {
        cur.push(comp.as_os_str());
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                bail!("拒绝穿透符号链接目录操作文件: {rel}");
            }
            Ok(meta) if meta.file_type().is_dir() => {}
            Ok(meta) if meta.file_type().is_file() => {
                if planned_deletes.is_some_and(|set| set.contains(&cur)) {
                    return Ok(ParentState::PlannedDeleteFile);
                }
                bail!("无法恢复文件 {rel}：父路径 {} 被现有普通文件阻塞", cur.display());
            }
            Ok(_) => bail!("无法恢复文件 {rel}：父路径 {} 被现有条目阻塞", cur.display()),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Ok(ParentState::Missing);
            }
            Err(err) => {
                return Err(err).with_context(|| format!("检查父路径失败: {}", cur.display()));
            }
        }
    }
    Ok(ParentState::Ready)
}

fn verify_file_matches_version(path: &Path, expected: &FileVersion) -> Result<()> {
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("读取文件当前状态失败: {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!("文件类型已变化（不再是普通文件）: {}", path.display());
    }
    if meta.len() != expected.len
        || metadata_mtime_nanos(&meta) != expected.mtime_nanos
        || is_executable(&meta) != expected.executable
    {
        bail!("文件元信息已变化: {}", path.display());
    }
    #[cfg(unix)]
    if metadata_dev_ino(&meta) != expected.dev_ino {
        bail!("文件 inode 已变化: {}", path.display());
    }
    let actual_sha = hash_file_sha256(path)?;
    if actual_sha != expected.sha256 {
        bail!("文件内容已变化: {}", path.display());
    }
    Ok(())
}

fn hash_file_sha256(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("打开文件校验哈希失败: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; IO_BUF_BYTES];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("读取文件校验哈希失败: {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

fn verify_blob_integrity(blob_path: &Path, expected_sha256: &str, expected_len: u64) -> Result<()> {
    let meta = fs::metadata(blob_path)
        .with_context(|| format!("缺失 Blob 对象: {}", blob_path.display()))?;
    if !meta.is_file() || meta.len() != expected_len {
        bail!(
            "Blob 大小不匹配或不是普通文件: 预期 {expected_len} 字节，实际 {} 字节",
            meta.len()
        );
    }
    let actual_sha = hash_file_sha256(blob_path)?;
    if actual_sha != expected_sha256 {
        bail!("Blob 内容哈希损坏: 预期 {expected_sha256}，实际 {actual_sha}");
    }
    Ok(())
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

fn with_index_lock<T>(lock_path: &Path, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let mut opts = OpenOptions::new();
    opts.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let lock_file = opts
        .open(lock_path)
        .with_context(|| format!("打开快照索引锁文件失败: {}", lock_path.display()))?;
    lock_file
        .lock()
        .with_context(|| format!("获取快照索引互斥锁失败: {}", lock_path.display()))?;
    let res = f();
    let _ = lock_file.unlock();
    res
}

fn load_index_jsonl_unlocked(
    index_path: &Path,
) -> Result<(Vec<CheckpointRecord>, HashMap<String, usize>)> {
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
    let mut buf: Vec<u8> = Vec::new();
    let mut line_no = 0usize;
    let mut offset = 0u64;
    let mut last_valid_end = 0u64;
    let mut last_valid_had_newline = true;
    // 按字节读取并仅容忍最后一条非空行的损坏/截断（含 UTF-8 多字节字符中途截断）
    let mut pending_err: Option<(usize, serde_json::Error)> = None;

    loop {
        buf.clear();
        let bytes_read = reader
            .read_until(b'\n', &mut buf)
            .with_context(|| format!("读取快照索引失败: {}", index_path.display()))?;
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
                    "解析快照索引第 {prev_line} 行失败: {}",
                    index_path.display()
                )
            });
        }

        match serde_json::from_slice::<CheckpointRecord>(trimmed) {
            Ok(record) => {
                if let Some(&slot) = index_by_id.get(&record.id) {
                    records[slot] = record;
                } else {
                    let slot = records.len();
                    index_by_id.insert(record.id.clone(), slot);
                    records.push(record);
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

fn allocate_unique_id(index_by_id: &HashMap<String, usize>, next_seq: &mut u64) -> String {
    loop {
        let id = format!("cp_{:06}", *next_seq);
        *next_seq = next_seq.saturating_add(1);
        if !index_by_id.contains_key(&id) {
            return id;
        }
    }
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

/// 将 Blob 流式校验写入目标父目录下的临时文件并设置权限
fn stage_verified_blob(
    blob_path: &Path,
    parent: &Path,
    expected_sha256: &str,
    expected_len: u64,
    existing_mode: Option<u32>,
    executable: bool,
) -> Result<PathBuf> {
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

        apply_executable_bit(&temp_file, existing_mode, executable)
            .with_context(|| format!("恢复文件权限失败: {}", temp_path.display()))?;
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
    Ok(temp_path)
}

/// 从内容寻址 Blob 校验哈希并原子替换目标普通文件，同时在 Unix 下恢复可执行权限位
fn atomic_replace_from_blob(
    blob_path: &Path,
    target_path: &Path,
    expected_sha256: &str,
    expected_len: u64,
    executable: bool,
    expected_current: Option<&FileVersion>,
    #[cfg(test)] mut before_commit: Option<(&mut BeforeRestoreHook, &Path, &str)>,
) -> Result<()> {
    let parent = target_path.parent().context("恢复目标文件缺少父目录")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("创建目标父目录失败: {}", parent.display()))?;

    let target_mode = existing_file_mode(target_path);
    let temp_path = stage_verified_blob(
        blob_path,
        parent,
        expected_sha256,
        expected_len,
        target_mode,
        executable,
    )?;

    #[cfg(test)]
    if let Some((hook, work_dir, rel_key)) = before_commit.as_mut() {
        hook(work_dir, rel_key);
    }

    if let Some(expected) = expected_current
        && let Err(err) = verify_file_matches_version(target_path, expected)
    {
        let _ = fs::remove_file(&temp_path);
        return Err(err).context("原子替换前检测到目标文件外部变更");
    }

    if let Err(err) = fs::rename(&temp_path, target_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(err)
            .with_context(|| format!("原子替换目标文件失败: {}", target_path.display()));
    }
    Ok(())
}

/// 从内容寻址 Blob 校验哈希并无覆盖恢复缺失文件（Unix 下用硬链接保证内核级防覆盖）
fn atomic_create_from_blob(
    blob_path: &Path,
    target_path: &Path,
    expected_sha256: &str,
    expected_len: u64,
    executable: bool,
) -> Result<()> {
    let parent = target_path.parent().context("恢复目标文件缺少父目录")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("创建目标父目录失败: {}", parent.display()))?;

    let temp_path = stage_verified_blob(
        blob_path,
        parent,
        expected_sha256,
        expected_len,
        None,
        executable,
    )?;

    #[cfg(unix)]
    {
        match fs::hard_link(&temp_path, target_path) {
            Ok(()) => {
                let _ = fs::remove_file(&temp_path);
                return Ok(());
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                let _ = fs::remove_file(&temp_path);
                bail!("恢复期间目标路径已被外部创建: {}", target_path.display());
            }
            Err(err) if err.kind() == io::ErrorKind::Unsupported => {
                // 极少数不支持硬链接的文件系统回退到存在性检查 + rename
            }
            Err(err) => {
                let _ = fs::remove_file(&temp_path);
                return Err(err)
                    .with_context(|| format!("创建恢复文件失败: {}", target_path.display()));
            }
        }
    }

    if let Err(err) = fs::symlink_metadata(target_path) {
        if err.kind() != io::ErrorKind::NotFound {
            let _ = fs::remove_file(&temp_path);
            return Err(err)
                .with_context(|| format!("检查目标路径失败: {}", target_path.display()));
        }
    } else {
        let _ = fs::remove_file(&temp_path);
        bail!("恢复期间目标路径已被外部创建: {}", target_path.display());
    }

    if let Err(err) = fs::rename(&temp_path, target_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(err)
            .with_context(|| format!("原子恢复目标文件失败: {}", target_path.display()));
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
fn metadata_dev_ino(metadata: &fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (metadata.dev(), metadata.ino())
}

#[cfg(unix)]
fn metadata_ctime_nanos(metadata: &fs::Metadata) -> i128 {
    use std::os::unix::fs::MetadataExt;
    (metadata.ctime() as i128) * 1_000_000_000 + (metadata.ctime_nsec() as i128)
}

#[cfg(unix)]
fn existing_file_mode(path: &Path) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;
    let meta = fs::symlink_metadata(path).ok()?;
    meta.file_type()
        .is_file()
        .then(|| meta.permissions().mode() & 0o7777)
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
fn apply_executable_bit(
    _file: &File,
    _existing_mode: Option<u32>,
    _executable: bool,
) -> io::Result<()> {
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

fn has_git_component(path: &Path) -> bool {
    path.components().any(|c| c.as_os_str() == OsStr::new(".git"))
}

fn validate_store_dir_boundary(work_dir: &Path, store_dir: &Path) -> Result<()> {
    if has_git_component(store_dir) {
        bail!("快照存储目录不能位于 .git 目录内: {}", store_dir.display());
    }
    if store_dir == work_dir {
        bail!(
            "快照存储目录不能与工作目录相同: {}",
            store_dir.display()
        );
    }
    Ok(())
}

fn resolve_path_without_creating(path: &Path) -> Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("无法获取当前工作目录")?
            .join(path)
    };
    let mut resolved = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::Prefix(p) => resolved.push(p.as_os_str()),
            Component::RootDir => resolved.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if let Ok(canon) = fs::canonicalize(&resolved) {
                    resolved = canon;
                }
                resolved.pop();
            }
            Component::Normal(seg) => {
                resolved.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&resolved)
                    && meta.file_type().is_symlink()
                    && let Ok(canon) = fs::canonicalize(&resolved)
                {
                    resolved = canon;
                }
            }
        }
    }
    if let Ok(canon) = fs::canonicalize(&resolved) {
        resolved = canon;
    }
    Ok(resolved)
}

fn is_inside_git_dir(path: &Path, base: &Path) -> bool {
    has_git_component(path.strip_prefix(base).unwrap_or(path))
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

        fs::write(work.join("src/main.rs"), "fn main() { println!(\"v2\"); }\n").unwrap();
        fs::remove_file(work.join("README.md")).unwrap();
        fs::create_dir_all(work.join("src/nested/deep")).unwrap();
        fs::write(work.join("src/nested/deep/new.rs"), "pub fn x() {}\n").unwrap();

        let report = store.rewind_files(&cp1.id).unwrap();
        assert_eq!(report.checkpoint_id, cp1.id);
        let safety_id = report
            .safety_checkpoint_id
            .expect("应生成 PreRewind 安全快照");
        assert_eq!(
            store.get(&safety_id).unwrap().trigger,
            CheckpointTrigger::PreRewind
        );
        assert_eq!(
            report.restored_files,
            vec!["README.md".to_string(), "src/main.rs".to_string()]
        );
        assert_eq!(
            report.deleted_files,
            vec!["src/nested/deep/new.rs".to_string()]
        );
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
        assert_eq!(cp1.file_count, 4);

        fs::write(work.join("lib/app.txt"), "modified-v2\n").unwrap();
        fs::remove_file(work.join("lib/del.txt")).unwrap();
        fs::create_dir_all(work.join("added/sub")).unwrap();
        fs::write(work.join("added/sub/file.txt"), "fresh\n").unwrap();
        fs::write(work.join("ignored.log"), "log-v2\n").unwrap();
        fs::create_dir_all(work.join("build")).unwrap();
        fs::write(work.join("build/out.bin"), "artifact").unwrap();
        fs::write(work.join("added/keep.log"), "stay").unwrap();

        let report = store.rewind_files(&cp1.id).unwrap();
        assert_eq!(report.unchanged_count, 2);
        assert_eq!(
            report.restored_files,
            vec!["lib/app.txt".to_string(), "lib/del.txt".to_string()]
        );
        assert_eq!(
            report.deleted_files,
            vec!["added/sub/file.txt".to_string()]
        );
        assert!(!work.join("added/sub").exists());
        assert!(work.join("added/keep.log").exists());
        assert_eq!(
            fs::read_to_string(work.join("ignored.log")).unwrap(),
            "log-v2\n"
        );
        assert!(work.join("build/out.bin").exists());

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
        assert_eq!(
            fs::read_to_string(work.join("keep.txt")).unwrap(),
            "unchanged\n"
        );
        assert_eq!(
            fs::read_to_string(work.join("ignored.log")).unwrap(),
            "log-v2\n"
        );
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

        let big = File::create(work.join("big.bin")).unwrap();
        big.set_len(MAX_SNAPSHOT_FILE_BYTES + 1).unwrap();
        drop(big);
        fs::write(work.join("grows.bin"), "small").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "filter test", 1)
            .unwrap();
        let rec = store.get(&cp1.id).unwrap();

        for expected in [
            ".gitignore",
            "normal.txt",
            ".env.example",
            "config.example.toml",
            "id_rsa.pub",
            "grows.bin",
        ] {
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
    fn git_subdir_respects_ancestor_gitignore_only_up_to_repo_root() {
        let root = TestDir::new("git_subdir");
        // 在仓库根目录之外放置干扰 .gitignore，验证不会越界生效
        fs::write(root.path().join(".gitignore"), "above_repo.txt\n").unwrap();

        let repo = root.path().join("repo");
        let sub = repo.join("packages/app");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&sub).unwrap();
        run_git(&repo, &["init", "-b", "main"]);
        fs::write(repo.join(".gitignore"), "*.log\nroot_secret/\n").unwrap();
        // 验证不读取 .git/info/exclude
        fs::write(repo.join(".git/info/exclude"), "excluded_only.txt\n").unwrap();
        fs::write(sub.join(".gitignore"), "!kept.log\n").unwrap();

        fs::write(sub.join("app.rs"), "fn app() {}\n").unwrap();
        fs::write(sub.join("ignored.log"), "drop-me\n").unwrap();
        fs::write(sub.join("kept.log"), "keep-me\n").unwrap();
        fs::write(sub.join("above_repo.txt"), "track-me\n").unwrap();
        fs::write(sub.join("excluded_only.txt"), "track-me-too\n").unwrap();
        fs::create_dir_all(sub.join("root_secret")).unwrap();
        fs::write(sub.join("root_secret/a.txt"), "drop-me\n").unwrap();

        let mut store = CheckpointStore::open(sub.clone(), store_dir).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "subdir", 0)
            .unwrap();
        let rec = store.get(&cp1.id).unwrap();

        assert!(rec.files.contains_key("app.rs"));
        assert!(rec.files.contains_key("kept.log"));
        assert!(rec.files.contains_key("above_repo.txt"));
        assert!(rec.files.contains_key("excluded_only.txt"));
        assert!(!rec.files.contains_key("ignored.log"));
        assert!(!rec.files.contains_key("root_secret/a.txt"));

        // 新增一个被仓库根 .gitignore 忽略的文件，回滚不得删除它
        fs::write(sub.join("new.log"), "keep-new-log\n").unwrap();
        fs::write(sub.join("app.rs"), "fn app_v2() {}\n").unwrap();
        store.rewind_files(&cp1.id).unwrap();
        assert_eq!(fs::read_to_string(sub.join("new.log")).unwrap(), "keep-new-log\n");
        assert_eq!(fs::read_to_string(sub.join("app.rs")).unwrap(), "fn app() {}\n");
    }

    #[test]
    fn git_subdir_ignored_by_root_gitignore_is_excluded_and_unreadable_root_gitignore_fails() {
        let root = TestDir::new("git_subdir_ignored");
        let repo = root.path().join("repo");
        let sub = repo.join("packages/app");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&sub).unwrap();
        run_git(&repo, &["init", "-b", "main"]);
        fs::write(repo.join(".gitignore"), "/packages/app/\n").unwrap();
        fs::write(sub.join("inside.txt"), "SHOULD_NOT_BE_STORED_123").unwrap();

        let mut store = CheckpointStore::open(sub.clone(), store_dir.clone()).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "ignored-root", 0)
            .unwrap();
        assert!(store.get(&cp1.id).unwrap().files.is_empty());
        let dumped = collect_store_contents(&store_dir);
        assert!(
            !dumped
                .windows(b"SHOULD_NOT_BE_STORED_123".len())
                .any(|w| w == b"SHOULD_NOT_BE_STORED_123")
        );

        // 新增文件后回滚不得误删被祖先规则排除目录里的文件
        fs::write(sub.join("added.txt"), "keep-me").unwrap();
        store.rewind_files(&cp1.id).unwrap();
        assert_eq!(fs::read_to_string(sub.join("added.txt")).unwrap(), "keep-me");

        // 解除仓库根的忽略规则后再回滚到 cp1：仍不得将排除状态下捕获的空快照误判为空目录而删除原有文件
        fs::write(repo.join(".gitignore"), "").unwrap();
        store.rewind_files(&cp1.id).unwrap();
        assert_eq!(
            fs::read_to_string(sub.join("inside.txt")).unwrap(),
            "SHOULD_NOT_BE_STORED_123"
        );
        assert_eq!(fs::read_to_string(sub.join("added.txt")).unwrap(), "keep-me");
        let dumped_after_unignore = collect_store_contents(&store_dir);
        assert!(
            !dumped_after_unignore
                .windows(b"SHOULD_NOT_BE_STORED_123".len())
                .any(|w| w == b"SHOULD_NOT_BE_STORED_123")
        );

        // 恢复忽略规则验证上级目录被忽略时同样生效
        fs::write(repo.join(".gitignore"), "packages/\n").unwrap();
        let cp2 = store
            .capture(CheckpointTrigger::Manual, "ignored-parent", 1)
            .unwrap();
        assert!(store.get(&cp2.id).unwrap().files.is_empty());

        // 仓库根 .gitignore 可获取元信息但不可读取内容时，必须中止扫描（不得吞掉包装后的 IO 错误）
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let count_before = store.list().len();
            let gi_path = repo.join(".gitignore");
            fs::set_permissions(&gi_path, fs::Permissions::from_mode(0o000)).unwrap();
            let res = store.capture(CheckpointTrigger::Manual, "unreadable-root-gi", 2);
            fs::set_permissions(&gi_path, fs::Permissions::from_mode(0o644)).unwrap();
            assert!(res.is_err(), "祖先 .gitignore 不可读时必须中止快照");
            assert_eq!(store.list().len(), count_before, "失败快照不得提交到索引");
        }
    }

    #[test]
    fn newly_ignored_tracked_file_is_not_overwritten_not_leaked_and_undo_is_lossless() {
        let root = TestDir::new("newly_ignored");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join(".gitignore"), "*.log\n").unwrap();
        fs::write(work.join("data.txt"), "v1-tracked\n").unwrap();
        fs::write(work.join("big_later.txt"), "small-v1\n").unwrap();
        fs::write(work.join("other.txt"), "other-v1\n").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "cp1", 0)
            .unwrap();

        // 将已追踪文件加入 .gitignore 并填入私密内容（其中一份膨胀至 >10 MiB）
        fs::write(work.join(".gitignore"), "*.log\ndata.txt\nbig_later.txt\n").unwrap();
        fs::write(work.join("data.txt"), "PRIVATE_IGNORED_SECRET_8899\n").unwrap();
        let big = File::create(work.join("big_later.txt")).unwrap();
        big.set_len(MAX_SNAPSHOT_FILE_BYTES + 32).unwrap();
        drop(big);
        fs::write(work.join("other.txt"), "other-v2\n").unwrap();

        let report = store.rewind_files(&cp1.id).unwrap();
        let safety_id = report.safety_checkpoint_id.unwrap();
        let safety = store.get(&safety_id).unwrap();

        // PreRewind 不得将当前已忽略文件写入 Blob 或 files 清单
        assert!(!safety.files.contains_key("data.txt"));
        assert!(!safety.files.contains_key("big_later.txt"));
        let dumped = collect_store_contents(&store_dir);
        assert!(
            !dumped
                .windows(b"PRIVATE_IGNORED_SECRET_8899".len())
                .any(|w| w == b"PRIVATE_IGNORED_SECRET_8899"),
            "已忽略文件的私密内容不得写入快照存储"
        );
        // 回滚不得覆盖当前被忽略文件，正常文件照常恢复
        assert_eq!(
            fs::read_to_string(work.join("data.txt")).unwrap(),
            "PRIVATE_IGNORED_SECRET_8899\n"
        );
        assert_eq!(
            fs::metadata(work.join("big_later.txt")).unwrap().len(),
            MAX_SNAPSHOT_FILE_BYTES + 32
        );
        assert_eq!(
            fs::read_to_string(work.join("other.txt")).unwrap(),
            "other-v1\n"
        );
        assert!(!report.restored_files.contains(&"data.txt".to_string()));

        // 通过 PreRewind 撤销回滚：.gitignore 与 other.txt 回到回滚前，data.txt 与大文件无损保留不被误删
        store.rewind_files(&safety_id).unwrap();
        let dumped_after_undo = collect_store_contents(&store_dir);
        assert!(
            !dumped_after_undo
                .windows(b"PRIVATE_IGNORED_SECRET_8899".len())
                .any(|w| w == b"PRIVATE_IGNORED_SECRET_8899"),
            "撤销回滚的 PreRewind 同样不得读取或持久化受保护忽略文件的私密内容"
        );
        assert_eq!(
            fs::read_to_string(work.join(".gitignore")).unwrap(),
            "*.log\ndata.txt\nbig_later.txt\n"
        );
        assert_eq!(
            fs::read_to_string(work.join("data.txt")).unwrap(),
            "PRIVATE_IGNORED_SECRET_8899\n"
        );
        assert_eq!(
            fs::metadata(work.join("big_later.txt")).unwrap().len(),
            MAX_SNAPSHOT_FILE_BYTES + 32
        );
        assert_eq!(
            fs::read_to_string(work.join("other.txt")).unwrap(),
            "other-v2\n"
        );
    }

    #[test]
    fn ignored_dir_rule_and_new_ignored_files_survive_rewind_and_undo_without_leaking() {
        let root = TestDir::new("ignored_dir_and_new");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join(".gitignore"), "*.log\n").unwrap();
        fs::write(work.join("entry"), "was-file\n").unwrap();
        fs::write(work.join("main.rs"), "fn main() {}\n").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "cp1", 0)
            .unwrap();

        // 1. 将目标文件换成带目录专用忽略规则 entry/ 的目录，同时新建被忽略的 local.json 与 dist/
        fs::remove_file(work.join("entry")).unwrap();
        fs::create_dir_all(work.join("entry")).unwrap();
        fs::write(work.join("entry/keep.txt"), "ENTRY_DIR_SECRET_1122").unwrap();
        fs::write(work.join("local.json"), "LOCAL_JSON_SECRET_3344").unwrap();
        fs::create_dir_all(work.join("dist")).unwrap();
        fs::write(work.join("dist/bundle.js"), "DIST_SECRET_5566").unwrap();
        fs::write(work.join(".gitignore"), "*.log\nentry/\nlocal.json\ndist/\n").unwrap();
        fs::write(work.join("main.rs"), "fn main() { let _ = 1; }\n").unwrap();

        // 首次回滚：恢复旧 .gitignore 与 main.rs，但不覆盖也不读取上述忽略目录和文件
        let report = store.rewind_files(&cp1.id).unwrap();
        let safety_id = report.safety_checkpoint_id.unwrap();
        assert_eq!(fs::read_to_string(work.join(".gitignore")).unwrap(), "*.log\n");
        assert_eq!(fs::read_to_string(work.join("main.rs")).unwrap(), "fn main() {}\n");
        assert_eq!(
            fs::read_to_string(work.join("entry/keep.txt")).unwrap(),
            "ENTRY_DIR_SECRET_1122"
        );
        assert_eq!(
            fs::read_to_string(work.join("local.json")).unwrap(),
            "LOCAL_JSON_SECRET_3344"
        );
        assert_eq!(
            fs::read_to_string(work.join("dist/bundle.js")).unwrap(),
            "DIST_SECRET_5566"
        );

        let dumped_after_rewind = collect_store_contents(&store_dir);
        for secret in [
            b"ENTRY_DIR_SECRET_1122".as_slice(),
            b"LOCAL_JSON_SECRET_3344".as_slice(),
            b"DIST_SECRET_5566".as_slice(),
        ] {
            assert!(!dumped_after_rewind.windows(secret.len()).any(|w| w == secret));
        }

        // 撤销回滚：即使当前磁盘 .gitignore 已不含上述规则，也不得读取或删除这些受保护文件/目录子树
        store.rewind_files(&safety_id).unwrap();
        assert_eq!(
            fs::read_to_string(work.join(".gitignore")).unwrap(),
            "*.log\nentry/\nlocal.json\ndist/\n"
        );
        assert_eq!(
            fs::read_to_string(work.join("main.rs")).unwrap(),
            "fn main() { let _ = 1; }\n"
        );
        assert_eq!(
            fs::read_to_string(work.join("entry/keep.txt")).unwrap(),
            "ENTRY_DIR_SECRET_1122"
        );
        assert_eq!(
            fs::read_to_string(work.join("local.json")).unwrap(),
            "LOCAL_JSON_SECRET_3344"
        );
        assert_eq!(
            fs::read_to_string(work.join("dist/bundle.js")).unwrap(),
            "DIST_SECRET_5566"
        );

        let dumped_after_undo = collect_store_contents(&store_dir);
        for secret in [
            b"ENTRY_DIR_SECRET_1122".as_slice(),
            b"LOCAL_JSON_SECRET_3344".as_slice(),
            b"DIST_SECRET_5566".as_slice(),
        ] {
            assert!(!dumped_after_undo.windows(secret.len()).any(|w| w == secret));
        }
    }

    #[test]
    fn undo_deletes_recreated_missing_file_inside_protected_ignored_dir() {
        let root = TestDir::new("recreated_in_protected_dir");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(work.join("dist")).unwrap();
        fs::write(work.join(".gitignore"), "").unwrap();
        fs::write(work.join("dist/a.js"), "tracked-a\n").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "cp1", 0)
            .unwrap();

        // 删除受管 dist/a.js，新增忽略文件 dist/local.js 并加入 dist/ 忽略规则
        fs::remove_file(work.join("dist/a.js")).unwrap();
        fs::write(work.join("dist/local.js"), "DIST_LOCAL_ONLY_SECRET_7788").unwrap();
        fs::write(work.join(".gitignore"), "dist/\n").unwrap();

        // 首次回滚：恢复旧 .gitignore 与缺失的 dist/a.js，同时保护 dist/local.js 不被读取或删除
        let report = store.rewind_files(&cp1.id).unwrap();
        let safety_id = report.safety_checkpoint_id.unwrap();
        assert_eq!(fs::read_to_string(work.join(".gitignore")).unwrap(), "");
        assert_eq!(fs::read_to_string(work.join("dist/a.js")).unwrap(), "tracked-a\n");
        assert_eq!(
            fs::read_to_string(work.join("dist/local.js")).unwrap(),
            "DIST_LOCAL_ONLY_SECRET_7788"
        );
        let dumped_after_rewind = collect_store_contents(&store_dir);
        assert!(
            !dumped_after_rewind
                .windows(b"DIST_LOCAL_ONLY_SECRET_7788".len())
                .any(|w| w == b"DIST_LOCAL_ONLY_SECRET_7788")
        );

        // 撤销回滚：必须删除首次回滚创建的 dist/a.js，并保留且不读取 dist/local.js
        let undo_report = store.rewind_files(&safety_id).unwrap();
        let safety_2_id = undo_report.safety_checkpoint_id.unwrap();
        assert!(undo_report.deleted_files.contains(&"dist/a.js".to_string()));
        assert!(!work.join("dist/a.js").exists(), "回滚前不存在的 dist/a.js 应在撤销后删除");
        assert_eq!(fs::read_to_string(work.join(".gitignore")).unwrap(), "dist/\n");
        assert_eq!(
            fs::read_to_string(work.join("dist/local.js")).unwrap(),
            "DIST_LOCAL_ONLY_SECRET_7788"
        );
        let dumped_after_undo = collect_store_contents(&store_dir);
        assert!(
            !dumped_after_undo
                .windows(b"DIST_LOCAL_ONLY_SECRET_7788".len())
                .any(|w| w == b"DIST_LOCAL_ONLY_SECRET_7788")
        );

        // ISS-027：在 dist/ 已被重新忽略时生成同名 dist/a.js 并复用原 safety_id，不得读取入库或删除
        fs::write(work.join("dist/a.js"), "REBUILT_IGNORED_SECRET_9900").unwrap();
        let reuse_report = store.rewind_files(&safety_id).unwrap();
        assert!(!reuse_report.deleted_files.contains(&"dist/a.js".to_string()));
        assert_eq!(
            fs::read_to_string(work.join("dist/a.js")).unwrap(),
            "REBUILT_IGNORED_SECRET_9900"
        );
        let dumped_after_reuse = collect_store_contents(&store_dir);
        assert!(
            !dumped_after_reuse
                .windows(b"REBUILT_IGNORED_SECRET_9900".len())
                .any(|w| w == b"REBUILT_IGNORED_SECRET_9900")
        );

        // 若根 .gitignore 未忽略 dist/，但被剪枝目录内 dist/.gitignore 忽略 a.js，复用 safety_id 同样不得读取或删除
        fs::write(work.join(".gitignore"), "").unwrap();
        fs::write(work.join("dist/.gitignore"), "a.js\n").unwrap();
        let nested_gi_report = store.rewind_files(&safety_id).unwrap();
        assert!(!nested_gi_report.deleted_files.contains(&"dist/a.js".to_string()));
        assert_eq!(
            fs::read_to_string(work.join("dist/a.js")).unwrap(),
            "REBUILT_IGNORED_SECRET_9900"
        );
        let dumped_after_nested_gi = collect_store_contents(&store_dir);
        assert!(
            !dumped_after_nested_gi
                .windows(b"REBUILT_IGNORED_SECRET_9900".len())
                .any(|w| w == b"REBUILT_IGNORED_SECRET_9900")
        );
        fs::remove_file(work.join("dist/.gitignore")).unwrap();
        fs::remove_file(work.join("dist/a.js")).unwrap();
        fs::write(work.join(".gitignore"), "dist/\n").unwrap();

        // ISS-030：祖先目录 dist/ 已被忽略时，!dist/a.js 反向规则不得绕过剪枝（覆盖 recreated_files 与 target.files 两条精确补扫分支）
        fs::write(work.join(".gitignore"), "dist/\n!dist/a.js\n").unwrap();
        fs::write(work.join("dist/a.js"), "NEGATED_IGNORED_SECRET_1234").unwrap();
        let negated_reuse_report = store.rewind_files(&safety_id).unwrap();
        assert!(!negated_reuse_report.deleted_files.contains(&"dist/a.js".to_string()));
        assert!(!negated_reuse_report.restored_files.contains(&"dist/a.js".to_string()));
        assert_eq!(
            fs::read_to_string(work.join("dist/a.js")).unwrap(),
            "NEGATED_IGNORED_SECRET_1234"
        );
        let negated_s2_report = store.rewind_files(&safety_2_id).unwrap();
        assert!(!negated_s2_report.deleted_files.contains(&"dist/a.js".to_string()));
        assert!(!negated_s2_report.restored_files.contains(&"dist/a.js".to_string()));
        assert_eq!(
            fs::read_to_string(work.join("dist/a.js")).unwrap(),
            "NEGATED_IGNORED_SECRET_1234"
        );
        let dumped_after_negated = collect_store_contents(&store_dir);
        assert!(
            !dumped_after_negated
                .windows(b"NEGATED_IGNORED_SECRET_1234".len())
                .any(|w| w == b"NEGATED_IGNORED_SECRET_1234")
        );
        fs::remove_file(work.join("dist/a.js")).unwrap();
        fs::write(work.join(".gitignore"), "dist/\n").unwrap();

        // 若再次重做回滚到 cp1，应重新恢复 dist/a.js 且依然不读取 dist/local.js
        store.rewind_files(&cp1.id).unwrap();
        assert_eq!(fs::read_to_string(work.join("dist/a.js")).unwrap(), "tracked-a\n");
        assert_eq!(
            fs::read_to_string(work.join("dist/local.js")).unwrap(),
            "DIST_LOCAL_ONLY_SECRET_7788"
        );
        let dumped_after_redo = collect_store_contents(&store_dir);
        assert!(
            !dumped_after_redo
                .windows(b"DIST_LOCAL_ONLY_SECRET_7788".len())
                .any(|w| w == b"DIST_LOCAL_ONLY_SECRET_7788")
        );

        // ISS-028/029：编辑 dist/a.js 后回滚到 undo 生成的 safety_2_id（其 files 与 protected.dirs 重叠），应精确还原且不泄露 dist/local.js
        fs::write(work.join("dist/a.js"), "EDITED_AFTER_REDO\n").unwrap();
        let to_s2_report = store.rewind_files(&safety_2_id).unwrap();
        assert!(to_s2_report.restored_files.contains(&"dist/a.js".to_string()));
        assert_eq!(fs::read_to_string(work.join("dist/a.js")).unwrap(), "tracked-a\n");
        assert_eq!(
            fs::read_to_string(work.join("dist/local.js")).unwrap(),
            "DIST_LOCAL_ONLY_SECRET_7788"
        );
        let dumped_after_s2 = collect_store_contents(&store_dir);
        assert!(
            !dumped_after_s2
                .windows(b"DIST_LOCAL_ONLY_SECRET_7788".len())
                .any(|w| w == b"DIST_LOCAL_ONLY_SECRET_7788")
        );
    }

    #[test]
    fn undo_restores_file_even_when_rewind_reintroduced_gitignore_rule() {
        let root = TestDir::new("undo_reignored");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join(".gitignore"), "*.log\n").unwrap();
        fs::write(work.join("main.rs"), "fn main() {}\n").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "ignore-logs", 0)
            .unwrap();

        // 移除 *.log 规则并新增受管的 a.log
        fs::write(work.join(".gitignore"), "").unwrap();
        fs::write(work.join("a.log"), "tracked-log-content\n").unwrap();

        // 首次回滚会备份 a.log 到 PreRewind，删除 a.log 并恢复旧规则 *.log
        let report = store.rewind_files(&cp1.id).unwrap();
        let safety_id = report.safety_checkpoint_id.unwrap();
        assert!(!work.join("a.log").exists());
        assert_eq!(fs::read_to_string(work.join(".gitignore")).unwrap(), "*.log\n");
        assert!(store.get(&safety_id).unwrap().files.contains_key("a.log"));

        // 撤销回滚必须同时恢复 .gitignore 与已删除的 a.log
        let undo_report = store.rewind_files(&safety_id).unwrap();
        assert!(undo_report.restored_files.contains(&"a.log".to_string()));
        assert_eq!(fs::read_to_string(work.join(".gitignore")).unwrap(), "");
        assert_eq!(
            fs::read_to_string(work.join("a.log")).unwrap(),
            "tracked-log-content\n"
        );
    }

    #[test]
    fn open_rejects_git_dirs_and_same_store_dir_without_creating_anything() {
        let root = TestDir::new("boundary");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        run_git(&repo, &["init", "-b", "main"]);

        let store_in_git = repo.join(".git/checkpoints");
        assert!(CheckpointStore::open(repo.clone(), store_in_git.clone()).is_err());
        assert!(!store_in_git.exists(), "拒绝打开时不得创建 .git 内目录");

        let external_store = root.path().join("ext_store");
        assert!(CheckpointStore::open(repo.join(".git"), external_store.clone()).is_err());
        assert!(!external_store.exists());

        assert!(CheckpointStore::open(repo.clone(), repo.clone()).is_err());
        assert!(!repo.join(BLOBS_DIR_NAME).exists());
        assert!(!repo.join(INDEX_LOCK_FILE_NAME).exists());
    }

    #[cfg(unix)]
    #[test]
    fn capture_fails_on_unreadable_subdir_and_does_not_commit_incomplete_snapshot() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new("unreadable");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        let locked_dir = work.join("locked");
        fs::create_dir_all(&locked_dir).unwrap();
        fs::write(work.join("ok.txt"), "ok").unwrap();
        fs::write(locked_dir.join("inside.txt"), "precious").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir).unwrap();
        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o000)).unwrap();

        let cap_res = store.capture(CheckpointTrigger::Manual, "incomplete", 0);
        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o755)).unwrap();

        assert!(cap_res.is_err(), "扫描遇到不可读目录必须失败");
        assert!(store.list().is_empty(), "失败快照不得提交到索引");

        let cp_ok = store
            .capture(CheckpointTrigger::Manual, "complete", 1)
            .unwrap();
        assert!(store.get(&cp_ok.id).unwrap().files.contains_key("locked/inside.txt"));
        assert_eq!(
            fs::read_to_string(locked_dir.join("inside.txt")).unwrap(),
            "precious"
        );
    }

    #[test]
    fn rewind_preflight_blocks_symlinks_corrupt_blobs_and_nonempty_dirs_atomically() {
        let root = TestDir::new("preflight");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join(".gitignore"), "*.log\n").unwrap();
        fs::write(work.join("entry"), "was-file").unwrap();
        fs::write(work.join("target.txt"), "v1").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "base", 0)
            .unwrap();

        // 场景 A：目标文件变成含被忽略文件的同名目录，同时存在待删除的新增文件；必须整单失败且不删新增文件
        fs::remove_file(work.join("entry")).unwrap();
        fs::create_dir_all(work.join("entry")).unwrap();
        fs::write(work.join("entry/keep.log"), "ignored").unwrap();
        fs::write(work.join("added.txt"), "do-not-delete").unwrap();

        assert!(store.rewind_files(&cp1.id).is_err());
        assert!(work.join("added.txt").exists(), "预检失败时不得先删新增文件");
        assert!(work.join("entry/keep.log").exists());

        // 场景 B：同名目录为空目录时应可自动清理并成功恢复原文件
        fs::remove_file(work.join("entry/keep.log")).unwrap();
        store.rewind_files(&cp1.id).unwrap();
        assert!(work.join("entry").is_file());
        assert_eq!(fs::read_to_string(work.join("entry")).unwrap(), "was-file");
        assert!(!work.join("added.txt").exists());

        // 场景 C：目标文件被替换为符号链接（Unix），必须拒绝不可逆替换并保留原链接与新增文件
        #[cfg(unix)]
        {
            let outside = root.path().join("outside.txt");
            fs::write(&outside, "outside-data").unwrap();
            fs::remove_file(work.join("target.txt")).unwrap();
            std::os::unix::fs::symlink(&outside, work.join("target.txt")).unwrap();
            fs::write(work.join("added2.txt"), "stay").unwrap();

            assert!(store.rewind_files(&cp1.id).is_err());
            assert!(
                fs::symlink_metadata(work.join("target.txt"))
                    .unwrap()
                    .file_type()
                    .is_symlink(),
                "不得不可逆覆盖符号链接"
            );
            assert!(work.join("added2.txt").exists());
            fs::remove_file(work.join("target.txt")).unwrap();
            fs::remove_file(work.join("added2.txt")).unwrap();
            fs::write(work.join("target.txt"), "v1").unwrap();
        }

        // 场景 D：Blob 内容被篡改（长度不变但哈希不符），必须在删除 added3.txt 前预检失败
        let target_sha = match store.get(&cp1.id).unwrap().files.get("target.txt").unwrap() {
            FileEntryState::Present { sha256, .. } => sha256.clone(),
            _ => unreachable!(),
        };
        fs::write(work.join("target.txt"), "v2").unwrap();
        fs::write(work.join("added3.txt"), "keep-me").unwrap();
        fs::write(store_dir.join(BLOBS_DIR_NAME).join(&target_sha), "xx").unwrap();

        assert!(store.rewind_files(&cp1.id).is_err());
        assert!(work.join("added3.txt").exists(), "Blob 损坏预检失败时不得先删文件");
        assert_eq!(fs::read_to_string(work.join("target.txt")).unwrap(), "v2");
    }

    #[test]
    fn rewind_aborts_when_external_write_happens_after_pre_rewind() {
        let root = TestDir::new("toctou");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("a.txt"), "v1").unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "cp1", 0)
            .unwrap();

        fs::write(work.join("a.txt"), "v2").unwrap();
        fs::write(work.join("new.txt"), "new-v1").unwrap();

        // 模拟 PreRewind 扫描完成后、删除执行前发生外部写入
        store.after_pre_rewind_hook = Some(Box::new(|w| {
            fs::write(w.join("new.txt"), "external-write").unwrap();
        }));
        assert!(store.rewind_files(&cp1.id).is_err());
        assert_eq!(
            fs::read_to_string(work.join("new.txt")).unwrap(),
            "external-write",
            "外部新写入的文件不得被误删"
        );
        assert_eq!(fs::read_to_string(work.join("a.txt")).unwrap(), "v2");

        // 模拟 PreRewind 完成后、执行删除与覆盖前外部修改待覆盖文件：必须整单中止且不先删 new.txt
        store.after_pre_rewind_hook = Some(Box::new(|w| {
            fs::write(w.join("a.txt"), "external-edit-a").unwrap();
        }));
        assert!(store.rewind_files(&cp1.id).is_err());
        assert_eq!(
            fs::read_to_string(work.join("a.txt")).unwrap(),
            "external-edit-a",
            "外部新编辑的内容不得被覆盖"
        );
        assert!(work.join("new.txt").exists(), "待覆盖文件冲突预检失败时不得先删 new.txt");
        assert_eq!(
            fs::read_to_string(work.join("new.txt")).unwrap(),
            "external-write"
        );

        // 模拟 PreRewind 完成后外部删除待覆盖文件：必须报告并发冲突而不是重新创建
        store.after_pre_rewind_hook = Some(Box::new(|w| {
            fs::remove_file(w.join("a.txt")).unwrap();
        }));
        assert!(store.rewind_files(&cp1.id).is_err());
        assert!(
            !work.join("a.txt").exists(),
            "PreRewind 后外部删除的文件不得被误判缺失而重建"
        );
        assert!(work.join("new.txt").exists());
    }

    #[test]
    fn multiple_store_instances_allocate_unique_ids_without_losing_records() {
        let root = TestDir::new("multi_instance");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("f.txt"), "v1").unwrap();

        let mut s1 = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let mut s2 = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();

        let c1 = s1.capture(CheckpointTrigger::Manual, "from-s1", 1).unwrap();
        fs::write(work.join("f.txt"), "v2").unwrap();
        let c2 = s2.capture(CheckpointTrigger::Manual, "from-s2", 2).unwrap();
        fs::write(work.join("f.txt"), "v3").unwrap();
        let c3 = s1
            .capture(CheckpointTrigger::TurnPreEdit, "from-s1-again", 3)
            .unwrap();

        assert_ne!(c1.id, c2.id);
        assert_ne!(c2.id, c3.id);
        assert_ne!(c1.id, c3.id);

        let reopened = CheckpointStore::open(work, store_dir).unwrap();
        let ids: Vec<_> = reopened.list().into_iter().map(|s| s.id).collect();
        assert_eq!(ids, vec![c1.id, c2.id, c3.id]);
        assert_eq!(reopened.get(&ids[0]).unwrap().label, "from-s1");
        assert_eq!(reopened.get(&ids[1]).unwrap().label, "from-s2");
        assert_eq!(reopened.get(&ids[2]).unwrap().label, "from-s1-again");
    }

    #[test]
    fn deduplicates_blobs_uses_stat_cache_and_recovers_utf8_torn_index_tail() {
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

        // 模拟进程崩溃在中文 UTF-8 多字节字符中间截断 index.jsonl 末行
        let mut torn_bytes = br#"{"id":"cp_999999","label":""#.to_vec();
        torn_bytes.extend_from_slice(&"中文".as_bytes()[..2]);
        let mut idx_file = OpenOptions::new()
            .append(true)
            .open(store_dir.join(INDEX_FILE_NAME))
            .unwrap();
        idx_file.write_all(&torn_bytes).unwrap();
        drop(idx_file);

        let mut reopened = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        let list = reopened.list();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].id, cp1.id);
        assert_eq!(list[1].id, cp2.id);

        let cp3 = reopened
            .capture(CheckpointTrigger::PreWaveMerge, "third", 3)
            .unwrap();
        assert_ne!(cp3.id, cp2.id);
        let reopened_again = CheckpointStore::open(work.clone(), store_dir.clone()).unwrap();
        assert_eq!(reopened_again.list().len(), 3);
        assert!(reopened_again.get(&cp3.id).is_some());

        // 中间行损坏仍必须报错，不得静默吞掉
        let bad_mid = store_dir.join("bad_mid.jsonl");
        let raw_valid = fs::read_to_string(store_dir.join(INDEX_FILE_NAME)).unwrap();
        let lines: Vec<&str> = raw_valid.lines().collect();
        fs::write(&bad_mid, format!("{}\n{{broken\n{}\n", lines[0], lines[1])).unwrap();
        assert!(load_index_jsonl_unlocked(&bad_mid).is_err());
    }

    #[test]
    fn pre_rewind_bypasses_stat_cache_for_same_mtime_same_len_in_place_edit() {
        let root = TestDir::new("pre_rewind_same_mtime");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();
        let target = work.join("target.txt");
        let untouched = work.join("untouched.txt");
        fs::write(&target, "orig-v1!").unwrap();
        fs::write(&untouched, "stay-put").unwrap();
        let orig_mtime = fs::metadata(&target).unwrap().modified().unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "baseline", 0)
            .unwrap();
        assert_eq!(store.last_capture_hashed_files, 2);
        assert_eq!(store.last_capture_cache_hits, 0);

        // 常规捕获对未变更文件应继续命中缓存
        store
            .capture(CheckpointTrigger::TurnPreEdit, "unchanged", 1)
            .unwrap();
        assert_eq!(store.last_capture_cache_hits, 2);
        assert_eq!(store.last_capture_hashed_files, 0);

        // 显式触发 PreRewind 也必须完全绕过 stat 缓存
        store
            .capture(CheckpointTrigger::PreRewind, "direct-pre-rewind", 1)
            .unwrap();
        assert_eq!(store.last_capture_cache_hits, 0);
        assert_eq!(store.last_capture_hashed_files, 2);

        // 同长度原地修改并回写相同 mtime
        let mut f = OpenOptions::new().write(true).open(&target).unwrap();
        f.write_all(b"edit-v2!").unwrap();
        f.flush().unwrap();
        f.set_modified(orig_mtime).unwrap();
        drop(f);

        // 模拟粗粒度时钟碰撞：令 stat_cache 中条目与篡改后文件的全部 stat 字段完全一致但指向旧 sha256
        let tampered_meta = fs::metadata(&target).unwrap();
        let old_sha = match store.get(&cp1.id).unwrap().files.get("target.txt").unwrap() {
            FileEntryState::Present { sha256, .. } => sha256.clone(),
            _ => unreachable!(),
        };
        store.stat_cache.insert(
            target.clone(),
            StatCacheEntry {
                mtime_nanos: metadata_mtime_nanos(&tampered_meta).unwrap(),
                len: tampered_meta.len(),
                #[cfg(unix)]
                dev_ino: metadata_dev_ino(&tampered_meta),
                #[cfg(unix)]
                ctime_nanos: metadata_ctime_nanos(&tampered_meta),
                sha256: old_sha,
            },
        );

        let report = store.rewind_files(&cp1.id).unwrap();
        assert_eq!(
            store.last_capture_cache_hits, 0,
            "PreRewind 必须绕过 stat_cache 实盘哈希"
        );
        assert_eq!(store.last_capture_hashed_files, 2);
        assert_eq!(report.restored_files, vec!["target.txt".to_string()]);
        assert_eq!(report.unchanged_count, 1);
        assert_eq!(fs::read_to_string(&target).unwrap(), "orig-v1!");

        // 通过 PreRewind 保护快照可撤销还原至修改后的真实内容
        let safety_id = report.safety_checkpoint_id.unwrap();
        store.rewind_files(&safety_id).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "edit-v2!");
        assert_eq!(fs::read_to_string(&untouched).unwrap(), "stay-put");
    }

    #[test]
    fn stat_cache_invalidates_on_preserve_mtime_replace_and_rewind_restores() {
        let root = TestDir::new("preserve_mtime_replace");
        let work = root.path().join("ws");
        let store_dir = root.path().join("store");
        fs::create_dir_all(&work).unwrap();
        let target = work.join("config.rs");
        let untouched = work.join("keep.rs");
        fs::write(&target, "const V: u32 = 1;").unwrap();
        fs::write(&untouched, "const K: u32 = 0;").unwrap();
        let orig_mtime = fs::metadata(&target).unwrap().modified().unwrap();

        let mut store = CheckpointStore::open(work.clone(), store_dir).unwrap();
        let cp1 = store
            .capture(CheckpointTrigger::Manual, "baseline", 0)
            .unwrap();
        assert_eq!(store.last_capture_hashed_files, 2);

        // 模拟 cp -p / tar / 原子替换回写相同 mtime 的新 inode 等长文件
        let staging = work.join(".staging_tmp");
        let mut tmp = File::create(&staging).unwrap();
        tmp.write_all(b"const V: u32 = 9;").unwrap();
        tmp.flush().unwrap();
        tmp.set_modified(orig_mtime).unwrap();
        drop(tmp);
        fs::rename(&staging, &target).unwrap();

        // 常规捕获应精准失效被替换文件并继续命中未改动文件缓存（仅 Unix 具备 dev_ino/ctime_nanos 失效依据）
        let cp2 = store
            .capture(CheckpointTrigger::TurnPreEdit, "after-replace", 1)
            .unwrap();
        #[cfg(unix)]
        {
            assert_eq!(store.last_capture_cache_hits, 1);
            assert_eq!(store.last_capture_hashed_files, 1);
            let sha1 = match store.get(&cp1.id).unwrap().files.get("config.rs").unwrap() {
                FileEntryState::Present { sha256, .. } => sha256.clone(),
                _ => unreachable!(),
            };
            let sha2 = match store.get(&cp2.id).unwrap().files.get("config.rs").unwrap() {
                FileEntryState::Present { sha256, .. } => sha256.clone(),
                _ => unreachable!(),
            };
            assert_ne!(sha1, sha2, "保时间戳替换新 inode 必须重新哈希");
        }
        #[cfg(not(unix))]
        let _ = cp2;

        // 回滚必须恢复原始内容，且 PreRewind 快照可撤销回替换后的内容
        let report = store.rewind_files(&cp1.id).unwrap();
        assert_eq!(store.last_capture_cache_hits, 0);
        assert_eq!(report.restored_files, vec!["config.rs".to_string()]);
        assert_eq!(report.unchanged_count, 1);
        assert_eq!(fs::read_to_string(&target).unwrap(), "const V: u32 = 1;");

        let safety_id = report.safety_checkpoint_id.unwrap();
        store.rewind_files(&safety_id).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "const V: u32 = 9;");
        assert_eq!(fs::read_to_string(&untouched).unwrap(), "const K: u32 = 0;");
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

        fs::remove_file(work.join("entry")).unwrap();
        fs::create_dir_all(work.join("entry")).unwrap();
        fs::write(work.join("entry/child.txt"), "child").unwrap();

        let report = store.rewind_files(&cp1.id).unwrap();
        assert!(work.join("entry").is_file());
        assert_eq!(fs::read_to_string(work.join("entry")).unwrap(), "was-file");

        // 通过 PreRewind 撤销回滚：应顺利删除普通文件 entry 并完整恢复 entry/child.txt
        let safety_id = report.safety_checkpoint_id.unwrap();
        store.rewind_files(&safety_id).unwrap();
        assert!(work.join("entry").is_dir());
        assert_eq!(
            fs::read_to_string(work.join("entry/child.txt")).unwrap(),
            "child"
        );
    }
}
