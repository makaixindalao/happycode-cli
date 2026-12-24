//! 基础设施层：Git Worktree 物理隔离与安全波次合并。

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const BASELINE_COMMIT_MESSAGE: &str = "hac-worktree-base";
const BASELINE_AUTHOR_NAME: &str = "hac";
const BASELINE_AUTHOR_EMAIL: &str = "hac@local";
const MAX_UNIT_ID_LEN: usize = 128;
const OWNERS_DIR_NAME: &str = ".hac-owners";
const UNIT_LOCK_TIMEOUT: Duration = Duration::from_secs(5);
const UNIT_LOCK_RETRY_INTERVAL: Duration = Duration::from_millis(5);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct WorktreeOwnerRecord {
    pid: u32,
    unit_id: String,
    repo_root: PathBuf,
    worktree_path: PathBuf,
    #[serde(default)]
    instance_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TrackedWorktree {
    handle: WorktreeHandle,
    instance_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PidState {
    Alive,
    #[cfg_attr(all(not(unix), not(test)), allow(dead_code))]
    Dead,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PathRepoOwnership {
    Missing,
    SameRepo,
    ForeignOrUnknown(String),
}

/// 单个并行 worker 的 Git Worktree 句柄
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeHandle {
    pub unit_id: String,
    pub path: PathBuf,
    pub base_commit: String,
    pub repo_root: PathBuf,
}

/// 单个 worker 相对基线 commit 的增量变更补丁
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeDiff {
    pub unit_id: String,
    pub modified_files: Vec<String>,
    pub patch: String,
    pub empty: bool,
}

/// 波次合并中的冲突描述（含归档补丁路径）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeConflict {
    pub unit_id: String,
    pub reason: String,
    pub conflicting_files: Vec<String>,
    pub patch_path: Option<PathBuf>,
}

/// 波次合并结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MergeOutcome {
    Clean {
        merged_units: Vec<String>,
        merged_files: Vec<String>,
    },
    Conflict {
        merged_units: Vec<String>,
        conflicts: Vec<MergeConflict>,
    },
}

/// 管理并行 worker 的临时 Git Worktree 生命周期与无损合入。
///
/// 通过临时 `GIT_INDEX_FILE` 构造悬空基线 commit 镜像当前工作区（含未提交改动），
/// 全程不修改主仓库分支、`HEAD` 或真实暂存区；在 `Drop` 时自动执行 `cleanup_all`。
pub struct WorktreeManager {
    repo_root: PathBuf,
    base_dir: PathBuf,
    active: Mutex<BTreeMap<String, TrackedWorktree>>,
    touched: AtomicBool,
}

impl WorktreeManager {
    /// 探测 `work_dir` 是否位于有效的 Git 仓库（且存在 `HEAD` commit）。
    /// 非 Git 目录或空仓库无 commit 时返回 `None`，供上层降级为 `owned_paths` 逻辑隔离。
    pub fn detect(work_dir: &Path, base_dir: PathBuf) -> Option<Self> {
        let output = base_git_command(work_dir)
            .args(["rev-parse", "--show-toplevel"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let raw_root = String::from_utf8(output.stdout).ok()?;
        let trimmed_root = raw_root.trim();
        if trimmed_root.is_empty() {
            return None;
        }
        let root_path = PathBuf::from(trimmed_root);
        let repo_root = fs::canonicalize(&root_path).unwrap_or(root_path);

        let head_output = base_git_command(&repo_root)
            .args(["rev-parse", "--verify", "HEAD"])
            .output()
            .ok()?;
        if !head_output.status.success() {
            return None;
        }

        Some(Self {
            repo_root,
            base_dir,
            active: Mutex::new(BTreeMap::new()),
            touched: AtomicBool::new(false),
        })
    }

    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// 使用临时 `GIT_INDEX_FILE` 构造悬空基线 commit，完整镜像当前工作区（含未提交改动
    /// 及未跟踪非忽略文件），绝不污染主仓库真实 index、分支或 `HEAD`。
    pub fn create_baseline_commit(&self) -> Result<String> {
        let temp_dir = TempDirGuard::new("baseline")?;
        let tmp_index = temp_dir.path().join("index");

        let real_index = self.resolve_git_index_path()?;
        if real_index.is_file() {
            fs::copy(&real_index, &tmp_index).with_context(|| {
                format!(
                    "复制 Git index 失败: {} -> {}",
                    real_index.display(),
                    tmp_index.display()
                )
            })?;
            // 清除临时 index 上的 assume-unchanged / skip-worktree（仅针对磁盘存在的文件），
            // 避免 git add -A 跳过用户本地修改，同时保持主仓库真实 index 原样。
            clear_index_hide_flags(&self.repo_root, &tmp_index)?;
        } else {
            let mut cmd = base_git_command(&self.repo_root);
            cmd.env("GIT_INDEX_FILE", &tmp_index)
                .args(["read-tree", "HEAD"]);
            run_git_checked(cmd, "git read-tree HEAD")?;
        }

        let mut add_cmd = base_git_command(&self.repo_root);
        add_cmd
            .env("GIT_INDEX_FILE", &tmp_index)
            .args(["add", "-A"]);
        run_git_checked(add_cmd, "git add -A (临时 index)")?;

        let mut write_tree_cmd = base_git_command(&self.repo_root);
        write_tree_cmd
            .env("GIT_INDEX_FILE", &tmp_index)
            .args(["write-tree"]);
        let tree_oid = run_git_stdout(write_tree_cmd, "git write-tree")?;

        let mut commit_cmd = base_git_command(&self.repo_root);
        commit_cmd
            .env("GIT_AUTHOR_NAME", BASELINE_AUTHOR_NAME)
            .env("GIT_AUTHOR_EMAIL", BASELINE_AUTHOR_EMAIL)
            .env("GIT_COMMITTER_NAME", BASELINE_AUTHOR_NAME)
            .env("GIT_COMMITTER_EMAIL", BASELINE_AUTHOR_EMAIL)
            .args([
                "-c",
                "commit.gpgsign=false",
                "commit-tree",
                &tree_oid,
                "-p",
                "HEAD",
                "-m",
                BASELINE_COMMIT_MESSAGE,
            ]);
        let commit_oid = run_git_stdout(commit_cmd, "git commit-tree")?;
        if commit_oid.is_empty() {
            bail!("git commit-tree 返回了空的 commit hash");
        }
        Ok(commit_oid)
    }

    /// 在 `base_dir/<unit_id>` 下创建分离头指针（`--detach`）的独立 worktree。
    /// 若目标路径或归属记录已存在，但归属记录确认属于本仓库且所属 PID 已明确退出（且现存目录
    /// 未被其他仓库复用或属无法确认归属状态），则在单元锁内自动回收后重建；否则 fail-closed 拒绝覆盖。
    pub fn create_worktree(&self, unit_id: &str, base_commit: &str) -> Result<WorktreeHandle> {
        self.create_worktree_with(unit_id, base_commit, probe_pid_state)
    }

    fn create_worktree_with(
        &self,
        unit_id: &str,
        base_commit: &str,
        pid_probe: impl Fn(u32) -> PidState,
    ) -> Result<WorktreeHandle> {
        validate_unit_id(unit_id)?;
        let resolved_commit = self.verify_commit(base_commit)?;

        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if active.contains_key(unit_id) {
            bail!("worktree 单元已存在: {unit_id}");
        }

        fs::create_dir_all(&self.base_dir)
            .with_context(|| format!("创建 worktree 根目录失败: {}", self.base_dir.display()))?;
        let base_dir_canon =
            fs::canonicalize(&self.base_dir).unwrap_or_else(|_| self.base_dir.clone());
        let _unit_lock = acquire_unit_lock(&base_dir_canon, unit_id)?;
        let wt_path = base_dir_canon.join(unit_id);
        let owner_path = owner_record_path(&base_dir_canon, unit_id);
        let wt_exists = fs::symlink_metadata(&wt_path).is_ok();
        let owner_exists = fs::symlink_metadata(&owner_path).is_ok();
        if wt_exists || owner_exists {
            let reclaimed = owner_exists
                && self
                    .reclaim_locked_orphan(
                        &base_dir_canon,
                        &owner_path,
                        None,
                        &BTreeSet::new(),
                        &pid_probe,
                    )
                    .is_some();
            if reclaimed {
                tracing::info!(
                    unit_id = %unit_id,
                    path = %wt_path.display(),
                    "检测到已退出进程的孤儿 worktree 或残留归属记录，已在锁内回收并重建"
                );
                let _ = self.run_prune();
            }
            if fs::symlink_metadata(&wt_path).is_ok() {
                bail!("worktree 目标路径已存在，拒绝覆盖: {}", wt_path.display());
            }
            if fs::symlink_metadata(&owner_path).is_ok() {
                bail!("worktree 归属记录已存在，拒绝覆盖: {}", owner_path.display());
            }
        }

        self.touched.store(true, Ordering::SeqCst);

        let instance_id = next_instance_id();
        let owner_record = WorktreeOwnerRecord {
            pid: std::process::id(),
            unit_id: unit_id.to_string(),
            repo_root: self.repo_root.clone(),
            worktree_path: wt_path.clone(),
            instance_id: instance_id.clone(),
        };
        let owner_path = write_owner_record(&base_dir_canon, &owner_record)?;

        let mut cmd = base_git_command(&self.repo_root);
        cmd.args(["worktree", "add", "--detach"])
            .arg(&wt_path)
            .arg(&resolved_commit);
        if let Err(err) = run_git_checked(cmd, "git worktree add --detach") {
            let _ = self.remove_worktree_path(&wt_path);
            let _ = fs::remove_file(&owner_path);
            let _ = self.run_prune();
            drop(_unit_lock);
            remove_empty_owners_dir(&base_dir_canon);
            return Err(err);
        }

        let final_path = fs::canonicalize(&wt_path).unwrap_or(wt_path);
        let handle = WorktreeHandle {
            unit_id: unit_id.to_string(),
            path: final_path,
            base_commit: resolved_commit,
            repo_root: self.repo_root.clone(),
        };
        active.insert(
            unit_id.to_string(),
            TrackedWorktree {
                handle: handle.clone(),
                instance_id,
            },
        );
        Ok(handle)
    }

    /// 在目标 worktree 内暂存全部改动并提取相对 `handle.base_commit` 的精确补丁与文件列表。
    pub fn capture_changes(&self, handle: &WorktreeHandle) -> Result<WorktreeDiff> {
        let base_commit = handle.base_commit.trim();
        if base_commit.is_empty() || base_commit.starts_with('-') {
            bail!("无效的基线 commit: {base_commit:?}");
        }

        let mut add_cmd = base_git_command(&handle.path);
        add_cmd.args(["add", "-A"]);
        run_git_checked(add_cmd, "git add -A (worktree)")?;

        let mut names_cmd = base_git_command(&handle.path);
        names_cmd.args([
            "diff",
            "--cached",
            "--name-only",
            "-z",
            "--no-renames",
            base_commit,
            "--",
        ]);
        let names_output = run_git_output(names_cmd, "git diff --cached --name-only")?;
        let mut modified_files = parse_nul_paths(&names_output.stdout)?;
        modified_files.sort();
        modified_files.dedup();

        if modified_files.is_empty() {
            return Ok(WorktreeDiff {
                unit_id: handle.unit_id.clone(),
                modified_files,
                patch: String::new(),
                empty: true,
            });
        }

        let mut patch_cmd = base_git_command(&handle.path);
        patch_cmd.args([
            "diff",
            "--cached",
            "--binary",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--no-renames",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            base_commit,
            "--",
        ]);
        let patch_output = run_git_output(patch_cmd, "git diff --cached --binary")?;
        let patch = match String::from_utf8(patch_output.stdout) {
            Ok(text) => text,
            Err(_) => build_utf8_safe_patch(&handle.path, base_commit, &modified_files)
                .with_context(|| format!("为单元 {} 生成 ASCII 二进制补丁失败", handle.unit_id))?,
        };

        Ok(WorktreeDiff {
            unit_id: handle.unit_id.clone(),
            modified_files,
            patch,
            empty: false,
        })
    }

    /// 安全合入波次内各 worker 补丁：
    /// 1. 先检查跨 worker 文件重叠（含文件/目录前缀冲突）；
    /// 2. 对无重叠补丁逐一执行 `git apply --check` 再执行 `git apply`；
    /// 3. 凡存在重叠或 `git apply --check` 失败的单元均停止合入，将补丁归档至
    ///    `patch_archive_dir/<unit_id>.patch` 并返回 `MergeOutcome::Conflict`。
    pub fn merge_wave(
        &self,
        diffs: &[WorktreeDiff],
        patch_archive_dir: &Path,
    ) -> Result<MergeOutcome> {
        let mut active_diffs: Vec<&WorktreeDiff> = Vec::new();
        let mut seen_unit_ids: BTreeSet<&str> = BTreeSet::new();

        for diff in diffs {
            if diff.empty || (diff.modified_files.is_empty() && diff.patch.is_empty()) {
                continue;
            }
            validate_unit_id(&diff.unit_id)?;
            if !seen_unit_ids.insert(diff.unit_id.as_str()) {
                bail!("波次内存在重复的 unit_id: {}", diff.unit_id);
            }
            active_diffs.push(diff);
        }

        if active_diffs.is_empty() {
            return Ok(MergeOutcome::Clean {
                merged_units: Vec::new(),
                merged_files: Vec::new(),
            });
        }

        let ignore_case = self.is_case_insensitive();
        let overlaps = detect_wave_overlaps(&active_diffs, ignore_case);
        let mut merged_units: Vec<String> = Vec::new();
        let mut merged_files: BTreeSet<String> = BTreeSet::new();
        let mut conflicts: BTreeMap<usize, MergeConflict> = BTreeMap::new();

        // 阶段一：在修改主工作区之前，先完成已知冲突（跨 worker 重叠 / 空补丁）的归档。
        // 若归档失败，此时主工作区尚未被改动，直接返回 Err 保证状态一致。
        for (idx, diff) in active_diffs.iter().enumerate() {
            if let Some(conflicting_files) = overlaps.get(&idx) {
                let patch_path = archive_patch(patch_archive_dir, &diff.unit_id, &diff.patch)?;
                conflicts.insert(
                    idx,
                    MergeConflict {
                        unit_id: diff.unit_id.clone(),
                        reason: format!("波次内跨 worker 修改重叠: {}", conflicting_files.join(", ")),
                        conflicting_files: conflicting_files.clone(),
                        patch_path: Some(patch_path),
                    },
                );
            } else if diff.patch.trim().is_empty() {
                let patch_path = archive_patch(patch_archive_dir, &diff.unit_id, &diff.patch)?;
                conflicts.insert(
                    idx,
                    MergeConflict {
                        unit_id: diff.unit_id.clone(),
                        reason: "单元声明了修改文件但补丁内容为空".to_string(),
                        conflicting_files: diff.modified_files.clone(),
                        patch_path: Some(patch_path),
                    },
                );
            }
        }

        // 阶段二：逐一校验并合入无重叠补丁；若后续归档失败，保留 merged_units 并以
        // patch_path = None 记录归档错误信息，绝不丢弃已合入状态。
        for (idx, diff) in active_diffs.iter().enumerate() {
            if conflicts.contains_key(&idx) {
                continue;
            }

            let check_output = self.run_git_apply(&diff.patch, true)?;
            if !check_output.status.success() {
                let stderr = String::from_utf8_lossy(&check_output.stderr)
                    .trim()
                    .to_string();
                let conflicting_files =
                    extract_conflicting_files(&stderr, &diff.modified_files);
                let base_reason = if stderr.is_empty() {
                    "git apply --check 失败".to_string()
                } else {
                    format!("git apply --check 失败: {stderr}")
                };
                let (patch_path, reason) =
                    archive_conflict_with_reason(patch_archive_dir, &diff.unit_id, &diff.patch, base_reason);
                conflicts.insert(
                    idx,
                    MergeConflict {
                        unit_id: diff.unit_id.clone(),
                        reason,
                        conflicting_files,
                        patch_path,
                    },
                );
                continue;
            }

            let apply_output = self.run_git_apply(&diff.patch, false)?;
            if !apply_output.status.success() {
                let stderr = String::from_utf8_lossy(&apply_output.stderr)
                    .trim()
                    .to_string();
                let conflicting_files =
                    extract_conflicting_files(&stderr, &diff.modified_files);
                let base_reason = if stderr.is_empty() {
                    "git apply 失败".to_string()
                } else {
                    format!("git apply 失败: {stderr}")
                };
                let (patch_path, reason) =
                    archive_conflict_with_reason(patch_archive_dir, &diff.unit_id, &diff.patch, base_reason);
                conflicts.insert(
                    idx,
                    MergeConflict {
                        unit_id: diff.unit_id.clone(),
                        reason,
                        conflicting_files,
                        patch_path,
                    },
                );
                continue;
            }

            merged_units.push(diff.unit_id.clone());
            for file in &diff.modified_files {
                merged_files.insert(file.clone());
            }
        }

        if conflicts.is_empty() {
            Ok(MergeOutcome::Clean {
                merged_units,
                merged_files: merged_files.into_iter().collect(),
            })
        } else {
            Ok(MergeOutcome::Conflict {
                merged_units,
                conflicts: conflicts.into_values().collect(),
            })
        }
    }

    /// 强制移除本管理器持有的指定 worktree 并清理对应 git 元数据与归属记录。
    pub fn remove_worktree(&self, handle: &WorktreeHandle) {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tracked) = active.get(&handle.unit_id) else {
            tracing::warn!(
                unit_id = %handle.unit_id,
                path = %handle.path.display(),
                "忽略非当前管理器持有的 worktree 移除请求"
            );
            return;
        };
        if resolve_path(&tracked.handle.path) != resolve_path(&handle.path) {
            tracing::warn!(
                unit_id = %handle.unit_id,
                expected = %tracked.handle.path.display(),
                actual = %handle.path.display(),
                "忽略路径不匹配的 worktree 移除请求"
            );
            return;
        }
        let tracked_path = tracked.handle.path.clone();
        let instance_id = tracked.instance_id.clone();
        let base_dir_canon = resolve_path(&self.base_dir);
        let unit_lock = match try_acquire_unit_lock(&base_dir_canon, &handle.unit_id) {
            Ok(Some(lock)) => Some(lock),
            Ok(None) => {
                match acquire_unit_lock(&base_dir_canon, &handle.unit_id) {
                    Ok(lock) => Some(lock),
                    Err(err) => {
                        tracing::warn!(
                            unit_id = %handle.unit_id,
                            error = %err,
                            "获取 worktree 单元锁失败，跳过移除以保护并发操作"
                        );
                        return;
                    }
                }
            }
            Err(err) => {
                tracing::warn!(
                    unit_id = %handle.unit_id,
                    error = %err,
                    "创建 worktree 单元锁失败，跳过移除"
                );
                return;
            }
        };
        if !owner_record_matches_instance(&base_dir_canon, &handle.unit_id, &instance_id) {
            tracing::warn!(
                unit_id = %handle.unit_id,
                "归属记录代次不匹配，拒绝移除可能已被重建的 worktree"
            );
            return;
        }
        if self.remove_worktree_path(&tracked_path) {
            remove_owner_record_if_matches(&base_dir_canon, &handle.unit_id, &instance_id);
            active.remove(&handle.unit_id);
        }
        let _ = self.run_prune();
        drop(unit_lock);
        remove_empty_owners_dir(&base_dir_canon);
    }

    /// 扫描 `base_dir` 下归属记录确认属于本仓库且所属进程已明确退出的孤儿 worktree，
    /// 回收其目录、归属记录与未持有锁文件，执行 `git worktree prune` 并尝试移除空目录。
    /// 绝不触碰当前管理器活跃句柄或存活/未知 PID 状态的 worktree。
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn reclaim_orphans(&self) {
        self.reclaim_orphans_with(probe_pid_state);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn reclaim_orphans_with(&self, pid_probe: impl Fn(u32) -> PidState) {
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let active_units: BTreeSet<String> = active.keys().cloned().collect();
        let mut removed_paths: BTreeSet<PathBuf> = BTreeSet::new();
        self.reclaim_orphans_inner(&active_units, &mut removed_paths, &pid_probe);
    }

    /// 扫描 `self.base_dir` 以及 `worktrees_root` 下包含 `.hac-owners` 的同级历史会话子目录，
    /// 回收归属记录确认属于本仓库且所属进程已明确退出的孤儿 worktree、归属记录与空会话目录，
    /// 并在全部扫描结束后统一执行一次 `git worktree prune`。
    ///
    /// 仅当 `worktrees_root` 真实存在、为非符号链接目录、不等于仓库目录且 `self.base_dir`
    /// 为其直接子目录时才执行同级扫描，绝不触碰无关目录、其他仓库孤儿、当前进程或
    /// `Alive`/`Unknown` PID 状态的活跃 worktree。
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn reclaim_orphans_under_root(&self, worktrees_root: &Path) {
        self.reclaim_orphans_under_root_with(worktrees_root, probe_pid_state);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn reclaim_orphans_under_root_with(
        &self,
        worktrees_root: &Path,
        pid_probe: impl Fn(u32) -> PidState,
    ) {
        let active_units: BTreeSet<String> = {
            let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            active.keys().cloned().collect()
        };
        let mut removed_paths: BTreeSet<PathBuf> = BTreeSet::new();
        self.reclaim_orphans_in_dir(&self.base_dir, &active_units, &mut removed_paths, &pid_probe);

        let base_dir_canon = resolve_path(&self.base_dir);
        let repo_root_canon = resolve_path(&self.repo_root);
        // 通过路径组件消除尾部分隔符与末尾 `.`，保留原始末级目录名，避免 Unix 上
        // 对 `link/` 或 `link/.` 调用 symlink_metadata 时提前解引用符号链接。
        let root_path: PathBuf = worktrees_root.components().collect();
        let root_meta = fs::symlink_metadata(&root_path).ok();
        let root_is_real_dir = root_meta
            .as_ref()
            .is_some_and(|meta| !meta.file_type().is_symlink() && meta.is_dir());
        if root_is_real_dir {
            let root_canon = resolve_path(&root_path);
            if root_canon == repo_root_canon
                || base_dir_canon.parent() != Some(root_canon.as_path())
            {
                tracing::warn!(
                    worktrees_root = %worktrees_root.display(),
                    base_dir = %self.base_dir.display(),
                    repo_root = %self.repo_root.display(),
                    "worktrees_root 等于仓库目录或并非 base_dir 直接父目录，跳过跨会话孤儿扫描"
                );
            } else if let Ok(entries) = fs::read_dir(&root_canon) {
                let empty_active: BTreeSet<String> = BTreeSet::new();
                for entry in entries.flatten() {
                    let child_path = entry.path();
                    let Ok(meta) = fs::symlink_metadata(&child_path) else {
                        continue;
                    };
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        continue;
                    }
                    let child_canon = resolve_path(&child_path);
                    if child_canon == base_dir_canon || child_canon == repo_root_canon {
                        continue;
                    }
                    let has_owners_dir = fs::symlink_metadata(owners_dir(&child_canon))
                        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
                    if !has_owners_dir {
                        continue;
                    }
                    self.reclaim_orphans_in_dir(
                        &child_canon,
                        &empty_active,
                        &mut removed_paths,
                        &pid_probe,
                    );
                }
            }
        } else if root_meta.is_some() {
            tracing::warn!(
                worktrees_root = %worktrees_root.display(),
                "worktrees_root 为符号链接或非目录，跳过跨会话孤儿扫描"
            );
        }

        let _ = self.run_prune();
    }

    /// 清理本管理器持有的全部 worktree，以及 `base_dir` 下归属记录确认属于本仓库且
    /// 所属进程已明确退出的孤儿 worktree；若 `base_dir` 为空则一并移除。
    pub fn cleanup_all(&self) {
        self.cleanup_all_with(probe_pid_state);
    }

    fn cleanup_all_with(&self, pid_probe: impl Fn(u32) -> PidState) {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let tracked: Vec<TrackedWorktree> = active.values().cloned().collect();

        let base_dir_canon = resolve_path(&self.base_dir);
        let mut removed_paths: BTreeSet<PathBuf> = BTreeSet::new();

        for item in tracked {
            let key = resolve_path(&item.handle.path);
            let Ok(unit_lock) = acquire_unit_lock(&base_dir_canon, &item.handle.unit_id) else {
                tracing::warn!(
                    unit_id = %item.handle.unit_id,
                    "获取 worktree 单元锁失败，跳过清理以保护并发操作"
                );
                continue;
            };
            if !owner_record_matches_instance(
                &base_dir_canon,
                &item.handle.unit_id,
                &item.instance_id,
            ) {
                tracing::warn!(
                    unit_id = %item.handle.unit_id,
                    "归属记录代次不匹配，跳过清理可能已被重建的 worktree"
                );
                continue;
            }
            if self.remove_worktree_path(&item.handle.path) {
                remove_owner_record_if_matches(
                    &base_dir_canon,
                    &item.handle.unit_id,
                    &item.instance_id,
                );
                active.remove(&item.handle.unit_id);
                removed_paths.insert(key);
            }
            drop(unit_lock);
        }

        let active_units: BTreeSet<String> = active.keys().cloned().collect();
        self.reclaim_orphans_inner(&active_units, &mut removed_paths, &pid_probe);
        self.touched.store(!active.is_empty(), Ordering::SeqCst);
    }

    fn reclaim_orphans_inner(
        &self,
        active_units: &BTreeSet<String>,
        removed_paths: &mut BTreeSet<PathBuf>,
        pid_probe: &impl Fn(u32) -> PidState,
    ) {
        self.reclaim_orphans_in_dir(&self.base_dir, active_units, removed_paths, pid_probe);
        let _ = self.run_prune();
    }

    fn reclaim_orphans_in_dir(
        &self,
        target_base_dir: &Path,
        active_units: &BTreeSet<String>,
        removed_paths: &mut BTreeSet<PathBuf>,
        pid_probe: &impl Fn(u32) -> PidState,
    ) {
        let is_real_dir = fs::symlink_metadata(target_base_dir)
            .is_ok_and(|meta| !meta.file_type().is_symlink() && meta.is_dir());
        if !is_real_dir {
            return;
        }
        let base_dir_canon = resolve_path(target_base_dir);
        let has_owners_dir = fs::symlink_metadata(owners_dir(&base_dir_canon))
            .is_ok_and(|meta| !meta.file_type().is_symlink() && meta.is_dir());
        if has_owners_dir {
            for (owner_path, snapshot) in load_owner_records(&base_dir_canon) {
                if active_units.contains(&snapshot.unit_id) {
                    continue;
                }
                if let Some(removed_path) = self.reclaim_orphan_candidate(
                    &base_dir_canon,
                    &owner_path,
                    &snapshot,
                    removed_paths,
                    pid_probe,
                ) {
                    removed_paths.insert(removed_path);
                }
            }
            cleanup_unowned_lock_files(&base_dir_canon);
            remove_empty_owners_dir(&base_dir_canon);
        }

        let _ = fs::remove_dir(&base_dir_canon);
    }

    fn reclaim_orphan_candidate(
        &self,
        target_base_dir_canon: &Path,
        owner_path: &Path,
        snapshot: &WorktreeOwnerRecord,
        already_removed: &BTreeSet<PathBuf>,
        pid_probe: &impl Fn(u32) -> PidState,
    ) -> Option<PathBuf> {
        if validate_unit_id(&snapshot.unit_id).is_err() {
            return None;
        }
        if snapshot.pid == std::process::id() {
            return None;
        }
        let Ok(Some(_unit_lock)) = try_acquire_unit_lock(target_base_dir_canon, &snapshot.unit_id)
        else {
            return None;
        };

        // 持锁期间重新读取并核验完整归属记录（含 instance_id 代次与 PID），
        // 避免并发回收或同名单元重建后使用过期快照误删新工作副本。
        self.reclaim_locked_orphan(
            target_base_dir_canon,
            owner_path,
            Some(snapshot),
            already_removed,
            pid_probe,
        )
    }

    /// 在调用方已持有对应 `unit_id` 单元锁的前提下，重新读取并核验归属记录确属本仓库、
    /// 所属进程已明确退出，且现存工作副本的实际 Git 归属亦属于本仓库；满足条件时删除 worktree 与归属记录。
    fn reclaim_locked_orphan(
        &self,
        base_dir_canon: &Path,
        owner_path: &Path,
        expected: Option<&WorktreeOwnerRecord>,
        already_removed: &BTreeSet<PathBuf>,
        pid_probe: &impl Fn(u32) -> PidState,
    ) -> Option<PathBuf> {
        if !fs::symlink_metadata(owner_path).is_ok_and(|meta| meta.is_file()) {
            return None;
        }
        let repo_root_canon = resolve_path(&self.repo_root);
        let current = read_owner_record(owner_path)?;
        if let Some(snapshot) = expected
            && current != *snapshot
        {
            return None;
        }
        if validate_unit_id(&current.unit_id).is_err() {
            return None;
        }
        if current.pid == std::process::id() {
            return None;
        }
        if owner_path.file_name().and_then(OsStr::to_str)
            != Some(format!("{}.json", current.unit_id).as_str())
        {
            return None;
        }
        if resolve_path(&current.repo_root) != repo_root_canon {
            return None;
        }
        let expected_path = base_dir_canon.join(&current.unit_id);
        let owner_wt_canon = resolve_path(&current.worktree_path);
        if owner_wt_canon != expected_path
            || owner_wt_canon == repo_root_canon
            || owner_wt_canon == base_dir_canon
            || !owner_wt_canon.starts_with(base_dir_canon)
        {
            return None;
        }
        match pid_probe(current.pid) {
            PidState::Dead => {}
            PidState::Alive => return None,
            PidState::Unknown => {
                tracing::warn!(
                    unit_id = %current.unit_id,
                    pid = current.pid,
                    "无法确认 worktree 所属进程是否已退出，保留现场不回收"
                );
                return None;
            }
        }
        if already_removed.contains(&owner_wt_canon) {
            let _ = fs::remove_file(owner_path);
            return Some(owner_wt_canon);
        }
        match self.check_worktree_dir_ownership(&expected_path) {
            PathRepoOwnership::Missing | PathRepoOwnership::SameRepo => {}
            PathRepoOwnership::ForeignOrUnknown(reason) => {
                tracing::warn!(
                    unit_id = %current.unit_id,
                    path = %expected_path.display(),
                    reason = %reason,
                    "目标路径实际 Git 归属与归属记录不一致或无法确认，拒绝回收"
                );
                return None;
            }
        }
        if self.remove_worktree_path_in(base_dir_canon, &owner_wt_canon) {
            let _ = fs::remove_file(owner_path);
            return Some(owner_wt_canon);
        }
        None
    }

    fn check_worktree_dir_ownership(&self, path: &Path) -> PathRepoOwnership {
        let meta = match fs::symlink_metadata(path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return PathRepoOwnership::Missing;
            }
            Err(err) => {
                return PathRepoOwnership::ForeignOrUnknown(format!("读取路径元数据失败: {err}"));
            }
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return PathRepoOwnership::ForeignOrUnknown("目标路径不是普通目录".to_string());
        }
        if fs::symlink_metadata(path.join(".git")).is_err() {
            return PathRepoOwnership::ForeignOrUnknown(
                "目标目录缺少 .git 元数据，无法确认归属".to_string(),
            );
        }
        let Some(expected_common_dir) = resolve_git_common_dir(&self.repo_root) else {
            return PathRepoOwnership::ForeignOrUnknown("无法解析当前仓库 git common dir".to_string());
        };
        let Some(target_toplevel) = resolve_git_toplevel(path) else {
            return PathRepoOwnership::ForeignOrUnknown("无法解析目标目录 Git 顶层路径".to_string());
        };
        if target_toplevel != resolve_path(path) {
            return PathRepoOwnership::ForeignOrUnknown("目标目录并非独立 Git 工作副本根".to_string());
        }
        let Some(target_common_dir) = resolve_git_common_dir(path) else {
            return PathRepoOwnership::ForeignOrUnknown("无法解析目标目录 git common dir".to_string());
        };
        if target_common_dir != expected_common_dir {
            return PathRepoOwnership::ForeignOrUnknown("目标目录实际归属于其他 Git 仓库".to_string());
        }
        PathRepoOwnership::SameRepo
    }

    fn resolve_git_index_path(&self) -> Result<PathBuf> {
        let mut cmd = base_git_command(&self.repo_root);
        cmd.args(["rev-parse", "--git-path", "index"]);
        let raw = run_git_stdout(cmd, "git rev-parse --git-path index")?;
        let path = PathBuf::from(raw);
        if path.is_absolute() {
            Ok(path)
        } else {
            Ok(self.repo_root.join(path))
        }
    }

    fn verify_commit(&self, commit: &str) -> Result<String> {
        let trimmed = commit.trim();
        if trimmed.is_empty() || trimmed.starts_with('-') {
            bail!("无效的基线 commit: {trimmed:?}");
        }
        let spec = format!("{trimmed}^{{commit}}");
        let mut cmd = base_git_command(&self.repo_root);
        cmd.args(["rev-parse", "--verify", &spec]);
        run_git_stdout(cmd, "git rev-parse --verify commit")
    }

    fn run_git_apply(&self, patch: &str, check_only: bool) -> Result<Output> {
        let mut cmd = base_git_command(&self.repo_root);
        cmd.args(["apply", "--whitespace=nowarn"]);
        if check_only {
            cmd.arg("--check");
        }
        cmd.arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().context("启动 git apply 失败")?;
        let stdin = child.stdin.take();
        let patch_bytes = patch.as_bytes();
        let output = std::thread::scope(|scope| {
            scope.spawn(move || {
                if let Some(mut pipe) = stdin {
                    let _ = pipe.write_all(patch_bytes);
                }
            });
            child.wait_with_output()
        })
        .context("等待 git apply 结束失败")?;
        Ok(output)
    }

    fn is_case_insensitive(&self) -> bool {
        if is_fs_case_insensitive(&self.repo_root) {
            return true;
        }
        let Ok(output) = base_git_command(&self.repo_root)
            .args(["config", "--bool", "core.ignorecase"])
            .output()
        else {
            return false;
        };
        output.status.success() && String::from_utf8_lossy(&output.stdout).trim() == "true"
    }

    fn remove_worktree_path(&self, path: &Path) -> bool {
        self.remove_worktree_path_in(&self.base_dir, path)
    }

    fn remove_worktree_path_in(&self, target_base_dir: &Path, path: &Path) -> bool {
        let target_canon = resolve_path(path);
        let base_canon = resolve_path(target_base_dir);
        let repo_canon = resolve_path(&self.repo_root);
        if target_canon == repo_canon
            || target_canon == base_canon
            || !target_canon.starts_with(&base_canon)
        {
            tracing::warn!(
                path = %path.display(),
                base_dir = %target_base_dir.display(),
                "拒绝删除目标会话目录之外或指向主仓库的 worktree 路径"
            );
            return false;
        }

        let mut cmd = base_git_command(&self.repo_root);
        cmd.args(["worktree", "remove", "--force"]).arg(path);
        let git_removed = match cmd.output() {
            Ok(output) if output.status.success() => true,
            Ok(output) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                tracing::warn!(
                    path = %path.display(),
                    stderr = %stderr.trim(),
                    "git worktree remove --force 拒绝或失败，核验注册状态后再决定是否清理目录"
                );
                false
            }
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "调用 git worktree remove --force 失败，核验注册状态后再决定是否清理目录"
                );
                false
            }
        };

        if git_removed {
            return !path.exists();
        }

        // Git 拒绝删除时严禁无条件递归删除：仅当确认该路径已不在 git worktree list 中时
        // 才清理残留未注册目录；若仍被 Git 跟踪或无法查询注册表，则保留现场并告警。
        let Some(listed) = self.list_worktree_paths() else {
            tracing::warn!(
                path = %path.display(),
                "无法查询 git worktree list，拒绝直接删除目录"
            );
            return false;
        };
        if listed
            .iter()
            .any(|registered| resolve_path(registered) == target_canon)
        {
            tracing::warn!(
                path = %path.display(),
                "worktree 仍被 Git 注册（可能已锁定或权限受限），拒绝直接递归删除目录"
            );
            return false;
        }

        if fs::symlink_metadata(path).is_ok() {
            match self.check_worktree_dir_ownership(path) {
                PathRepoOwnership::SameRepo => {}
                PathRepoOwnership::Missing => return true,
                PathRepoOwnership::ForeignOrUnknown(reason) => {
                    tracing::warn!(
                        path = %path.display(),
                        reason = %reason,
                        "目标路径实际 Git 归属与当前仓库不一致或无法确认，拒绝递归删除目录"
                    );
                    return false;
                }
            }
            if let Err(err) = fs::remove_dir_all(path) {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "清理未注册残留 worktree 目录失败"
                );
                return false;
            }
        }
        true
    }

    fn list_worktree_paths(&self) -> Option<Vec<PathBuf>> {
        let output = base_git_command(&self.repo_root)
            .args(["worktree", "list", "--porcelain"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        Some(
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .filter_map(|line| {
                    let stripped = line.strip_prefix("worktree ")?;
                    let path = stripped.strip_suffix('\r').unwrap_or(stripped);
                    if path.is_empty() {
                        None
                    } else {
                        Some(PathBuf::from(path))
                    }
                })
                .collect(),
        )
    }

    fn run_prune(&self) -> Result<()> {
        let mut cmd = base_git_command(&self.repo_root);
        cmd.args(["worktree", "prune"]);
        if let Err(err) = run_git_checked(cmd, "git worktree prune") {
            tracing::warn!(error = %err, "git worktree prune 失败");
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for WorktreeManager {
    fn drop(&mut self) {
        let has_active = !self.active.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        if has_active || self.touched.load(Ordering::SeqCst) {
            self.cleanup_all();
        }
    }
}

fn next_instance_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}-{nanos}-{seq}", std::process::id())
}

fn owners_dir(base_dir: &Path) -> PathBuf {
    base_dir.join(OWNERS_DIR_NAME)
}

fn owner_record_path(base_dir: &Path, unit_id: &str) -> PathBuf {
    owners_dir(base_dir).join(format!("{unit_id}.json"))
}

fn unit_lock_path(base_dir: &Path, unit_id: &str) -> PathBuf {
    owners_dir(base_dir).join(format!("{unit_id}.lock"))
}

struct UnitLockGuard {
    file: File,
    path: PathBuf,
}

impl Drop for UnitLockGuard {
    fn drop(&mut self) {
        // 仅在路径仍指向当前持锁的同一 inode 时删除锁文件，且必须在释放 file 句柄之前执行，
        // 避免 unlink 竞态；若进程崩溃/被强杀未执行 Drop，内核仍会自动释放文件锁。
        if file_matches_path(&self.file, &self.path) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn file_matches_path(file: &File, path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let Ok(fd_meta) = file.metadata() else {
            return false;
        };
        let Ok(path_meta) = fs::symlink_metadata(path) else {
            return false;
        };
        fd_meta.dev() == path_meta.dev() && fd_meta.ino() == path_meta.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = (file, path);
        true
    }
}

fn try_acquire_unit_lock(base_dir: &Path, unit_id: &str) -> Result<Option<UnitLockGuard>> {
    try_open_unit_lock(base_dir, unit_id, true)
}

fn try_open_unit_lock(
    base_dir: &Path,
    unit_id: &str,
    create: bool,
) -> Result<Option<UnitLockGuard>> {
    let dir = owners_dir(base_dir);
    let path = unit_lock_path(base_dir, unit_id);
    for _ in 0..16 {
        if create {
            fs::create_dir_all(&dir)
                .with_context(|| format!("创建 worktree 锁目录失败: {}", dir.display()))?;
        }
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(create).truncate(false);
        let file = match opts.open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if create {
                    continue;
                }
                return Ok(None);
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("打开 worktree 单元锁失败: {}", path.display()));
            }
        };
        match file.try_lock() {
            Ok(()) => {
                // 若在 open 与 try_lock 之间该路径已被旧持锁者 unlink 或替换为新 inode，则重试。
                if !file_matches_path(&file, &path) {
                    continue;
                }
                return Ok(Some(UnitLockGuard { file, path }));
            }
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Error(err)) => {
                return Err(err)
                    .with_context(|| format!("获取 worktree 单元文件锁失败: {}", path.display()));
            }
        }
    }
    Ok(None)
}

/// 清理没有对应 `.json` 归属记录且当前未被任何存活进程持锁的残留 `.lock` 文件。
fn cleanup_unowned_lock_files(base_dir: &Path) {
    let dir = owners_dir(base_dir);
    let Ok(entries) = fs::read_dir(&dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(OsStr::to_str) != Some("lock") {
            continue;
        }
        let Some(unit_id) = path.file_stem().and_then(OsStr::to_str) else {
            continue;
        };
        if validate_unit_id(unit_id).is_err() {
            continue;
        }
        if owner_record_path(base_dir, unit_id).exists() {
            continue;
        }
        // 以非创建模式尝试获取 OS 锁：若仍被持锁则跳过；若空闲则在 drop 中校验 inode 后删除。
        match try_open_unit_lock(base_dir, unit_id, false) {
            Ok(Some(_guard)) => {}
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "探测无归属残留锁文件失败，保留现场"
                );
            }
        }
    }
}

fn acquire_unit_lock(base_dir: &Path, unit_id: &str) -> Result<UnitLockGuard> {
    let deadline = Instant::now() + UNIT_LOCK_TIMEOUT;
    loop {
        if let Some(guard) = try_acquire_unit_lock(base_dir, unit_id)? {
            return Ok(guard);
        }
        if Instant::now() >= deadline {
            bail!("等待 worktree 单元锁超时: {unit_id}");
        }
        std::thread::sleep(UNIT_LOCK_RETRY_INTERVAL);
    }
}

fn write_owner_record(base_dir: &Path, record: &WorktreeOwnerRecord) -> Result<PathBuf> {
    let dir = owners_dir(base_dir);
    fs::create_dir_all(&dir)
        .with_context(|| format!("创建 worktree 归属记录目录失败: {}", dir.display()))?;
    let path = owner_record_path(base_dir, &record.unit_id);
    let json = serde_json::to_vec(record).context("序列化 worktree 归属记录失败")?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .with_context(|| format!("创建 worktree 归属记录失败（可能已被占用）: {}", path.display()))?;
    if let Err(err) = file.write_all(&json) {
        let _ = fs::remove_file(&path);
        return Err(err).with_context(|| format!("写入 worktree 归属记录失败: {}", path.display()));
    }
    Ok(path)
}

fn read_owner_record(path: &Path) -> Option<WorktreeOwnerRecord> {
    let raw = fs::read(path).ok()?;
    match serde_json::from_slice::<WorktreeOwnerRecord>(&raw) {
        Ok(record) => Some(record),
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "跳过无法解析的 worktree 归属记录"
            );
            None
        }
    }
}

fn owner_record_matches_instance(base_dir: &Path, unit_id: &str, instance_id: &str) -> bool {
    let path = owner_record_path(base_dir, unit_id);
    if !path.exists() {
        return true;
    }
    read_owner_record(&path).is_some_and(|record| record.instance_id == instance_id)
}

fn remove_owner_record_if_matches(base_dir: &Path, unit_id: &str, instance_id: &str) {
    let path = owner_record_path(base_dir, unit_id);
    if !path.exists() {
        return;
    }
    if read_owner_record(&path).is_some_and(|record| record.instance_id == instance_id)
        && let Err(err) = fs::remove_file(&path)
    {
        tracing::warn!(path = %path.display(), error = %err, "删除 worktree 归属记录失败");
    }
}

fn remove_empty_owners_dir(base_dir: &Path) {
    let dir = owners_dir(base_dir);
    if dir.exists() {
        let _ = fs::remove_dir(&dir);
    }
}

fn load_owner_records(base_dir: &Path) -> Vec<(PathBuf, WorktreeOwnerRecord)> {
    let dir = owners_dir(base_dir);
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut records = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(OsStr::to_str) != Some("json") {
            continue;
        }
        if let Some(record) = read_owner_record(&path) {
            records.push((path, record));
        }
    }
    records
}

/// 区分进程状态为存活、明确已退出、无法确认三种结果。
/// 仅在 `ps` 自检通过且 `kill -0` 明确报告 `No such process` 时返回 `Dead`。
fn probe_pid_state(pid: u32) -> PidState {
    #[cfg(unix)]
    {
        probe_pid_state_with(OsStr::new("ps"), OsStr::new("kill"), pid)
    }
    #[cfg(not(unix))]
    {
        if pid == std::process::id() {
            PidState::Alive
        } else {
            PidState::Unknown
        }
    }
}

#[cfg(unix)]
fn probe_pid_state_with(ps_bin: &OsStr, kill_bin: &OsStr, pid: u32) -> PidState {
    if pid == 0 {
        return PidState::Unknown;
    }
    let self_pid = std::process::id();
    if pid == self_pid {
        return PidState::Alive;
    }

    let pid_str = pid.to_string();
    let Ok(output) = Command::new(ps_bin)
        .env("LC_ALL", "C")
        .args(["-p", &pid_str, "-o", "pid="])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
    else {
        return PidState::Unknown;
    };

    if output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        return if stdout.trim() == pid_str {
            PidState::Alive
        } else {
            PidState::Unknown
        };
    }

    // ps 返回非零时，仅当退出码为 1 且 stdout/stderr 均为空时才进入候选“已退出”二次校验，
    // 任何参数不兼容、权限错误或异常退出码一律保守返回 Unknown。
    if output.status.code() != Some(1)
        || !output.stdout.trim_ascii().is_empty()
        || !output.stderr.trim_ascii().is_empty()
    {
        return PidState::Unknown;
    }

    // 自检 ps 对当前存活进程可正常工作，避免受限/异常 ps 包装器导致误判。
    let self_str = self_pid.to_string();
    let Ok(self_check) = Command::new(ps_bin)
        .env("LC_ALL", "C")
        .args(["-p", &self_str, "-o", "pid="])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
    else {
        return PidState::Unknown;
    };
    if !self_check.status.success()
        || String::from_utf8_lossy(&self_check.stdout).trim() != self_str
    {
        return PidState::Unknown;
    }

    // 使用 kill -0 复核以区分 hidepid/跨用户 EPERM 与真正的 ESRCH（No such process）。
    let Ok(kill_out) = Command::new(kill_bin)
        .env("LC_ALL", "C")
        .args(["-0", &pid_str])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
    else {
        return PidState::Unknown;
    };
    if kill_out.status.success() {
        return PidState::Alive;
    }
    let stderr = String::from_utf8_lossy(&kill_out.stderr).to_ascii_lowercase();
    if stderr.contains("no such process") {
        PidState::Dead
    } else {
        PidState::Unknown
    }
}

/// 探测 `repo_root` 所在文件系统是否大小写不敏感。
fn is_fs_case_insensitive(repo_root: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let Ok(lower) = fs::symlink_metadata(repo_root.join(".git")) else {
            return false;
        };
        let Ok(upper) = fs::symlink_metadata(repo_root.join(".GIT")) else {
            return false;
        };
        lower.dev() == upper.dev() && lower.ino() == upper.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = repo_root;
        false
    }
}

/// 清除临时 index 上妨碍 `git add -A` 检查本地工作区改动的标记。
/// - `assume-unchanged`：无条件清除（仅作用于临时 index）；
/// - `skip-worktree`：仅在工作区磁盘存在对应文件时清除，避免破坏 sparse-checkout。
fn clear_index_hide_flags(repo_root: &Path, tmp_index: &Path) -> Result<()> {
    let mut cmd = base_git_command(repo_root);
    cmd.env("GIT_INDEX_FILE", tmp_index)
        .args(["ls-files", "-v", "-z"]);
    let output = run_git_output(cmd, "git ls-files -v (临时 index)")?;

    let mut assume_unchanged: Vec<u8> = Vec::new();
    let mut skip_worktree: Vec<u8> = Vec::new();

    for entry in output.stdout.split(|&b| b == 0) {
        if entry.len() < 3 || entry[1] != b' ' {
            continue;
        }
        let tag = entry[0];
        let path_bytes = &entry[2..];
        if tag.is_ascii_lowercase() {
            assume_unchanged.extend_from_slice(path_bytes);
            assume_unchanged.push(0);
        }
        if (tag == b'S' || tag == b's') && worktree_path_exists(repo_root, path_bytes) {
            skip_worktree.extend_from_slice(path_bytes);
            skip_worktree.push(0);
        }
    }

    if !assume_unchanged.is_empty() {
        run_update_index_stdin(
            repo_root,
            tmp_index,
            "--no-assume-unchanged",
            &assume_unchanged,
        )?;
    }
    if !skip_worktree.is_empty() {
        run_update_index_stdin(repo_root, tmp_index, "--no-skip-worktree", &skip_worktree)?;
    }
    Ok(())
}

fn worktree_path_exists(repo_root: &Path, rel_bytes: &[u8]) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        fs::symlink_metadata(repo_root.join(OsStr::from_bytes(rel_bytes))).is_ok()
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(rel_bytes)
            .is_ok_and(|rel| fs::symlink_metadata(repo_root.join(rel)).is_ok())
    }
}

fn run_update_index_stdin(
    repo_root: &Path,
    tmp_index: &Path,
    flag: &str,
    nul_paths: &[u8],
) -> Result<()> {
    let mut cmd = base_git_command(repo_root);
    cmd.env("GIT_INDEX_FILE", tmp_index)
        .args(["update-index", flag, "-z", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .with_context(|| format!("启动 git update-index {flag} 失败"))?;
    let stdin = child.stdin.take();
    let output = std::thread::scope(|scope| {
        scope.spawn(move || {
            if let Some(mut pipe) = stdin {
                let _ = pipe.write_all(nul_paths);
            }
        });
        child.wait_with_output()
    })
    .with_context(|| format!("等待 git update-index {flag} 结束失败"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "git update-index {flag} 失败 ({}): {}",
            output.status,
            stderr.trim()
        );
    }
    Ok(())
}

/// 当整份 diff 包含 Git 判定为文本的非 UTF-8 字节（例如 GBK/Latin-1 且无 NUL）时，
/// 逐文件回退：UTF-8 文件保留原样统一 diff，非 UTF-8 文件（以及存在子路径的文件/目录替换）
/// 借助独立临时仓库按精确路径生成可无损 `git apply` 的补丁，避免目录 pathspec 重复包含子文件。
fn build_utf8_safe_patch(
    wt_path: &Path,
    base_commit: &str,
    modified_files: &[String],
) -> Result<String> {
    let mut deletes = String::new();
    let mut others = String::new();
    for file in modified_files {
        let has_descendant = modified_files
            .iter()
            .any(|other| path_has_dir_prefix(other, file));
        let pathspec = format!(":(literal){file}");
        let entry_is_deleted = lookup_index_entry(wt_path, file)?.is_none()
            && lookup_tree_entry(wt_path, base_commit, file)?.is_some();

        let chunk = if has_descendant {
            let text_attempt = build_isolated_file_patch(wt_path, base_commit, file, false)?;
            match text_attempt {
                Some(text) => text,
                None => build_isolated_file_patch(wt_path, base_commit, file, true)?
                    .context("ASCII 二进制补丁输出包含非 UTF-8 字节")?,
            }
        } else {
            let mut file_cmd = base_git_command(wt_path);
            file_cmd.args([
                "diff",
                "--cached",
                "--binary",
                "--no-ext-diff",
                "--no-textconv",
                "--no-color",
                "--no-renames",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                base_commit,
                "--",
                &pathspec,
            ]);
            let output = run_git_output(file_cmd, "git diff --cached --binary (单文件)")?;
            match String::from_utf8(output.stdout) {
                Ok(text) => text,
                Err(_) => build_isolated_file_patch(wt_path, base_commit, file, true)?
                    .context("ASCII 二进制补丁输出包含非 UTF-8 字节")?,
            }
        };

        // 先输出删除再输出新增/修改，确保文件与目录双向替换可被 git apply 顺利执行。
        if entry_is_deleted {
            deletes.push_str(&chunk);
        } else {
            others.push_str(&chunk);
        }
    }
    deletes.push_str(&others);
    Ok(deletes)
}

fn build_isolated_file_patch(
    wt_path: &Path,
    base_commit: &str,
    rel_path: &str,
    force_binary: bool,
) -> Result<Option<String>> {
    let temp = TempDirGuard::new("binpatch")?;
    let repo = temp.path().join("r");
    fs::create_dir_all(&repo)
        .with_context(|| format!("创建临时补丁仓库失败: {}", repo.display()))?;
    run_git_checked(
        {
            let mut cmd = base_git_command(&repo);
            cmd.args(["init", "--quiet"]);
            cmd
        },
        "git init (临时补丁仓库)",
    )?;
    if force_binary {
        let info_dir = repo.join(".git").join("info");
        fs::create_dir_all(&info_dir)?;
        fs::write(info_dir.join("attributes"), "* binary\n")?;
    }

    let blob_file = temp.path().join("blob");

    let old_entry = lookup_tree_entry(wt_path, base_commit, rel_path)?;
    if let Some((mode, oid)) = old_entry {
        let tmp_oid = copy_blob_to_temp_repo(wt_path, &repo, &blob_file, &oid)?;
        stage_cacheinfo(&repo, &mode, &tmp_oid, rel_path)?;
    }
    let old_tree = run_git_stdout(
        {
            let mut cmd = base_git_command(&repo);
            cmd.args(["write-tree"]);
            cmd
        },
        "git write-tree (临时补丁基线)",
    )?;

    run_git_checked(
        {
            let mut cmd = base_git_command(&repo);
            cmd.args(["read-tree", "--empty"]);
            cmd
        },
        "git read-tree --empty (临时补丁仓库)",
    )?;

    let new_entry = lookup_index_entry(wt_path, rel_path)?;
    if let Some((mode, oid)) = new_entry {
        let tmp_oid = copy_blob_to_temp_repo(wt_path, &repo, &blob_file, &oid)?;
        stage_cacheinfo(&repo, &mode, &tmp_oid, rel_path)?;
    }

    let mut diff_cmd = base_git_command(&repo);
    diff_cmd.args([
        "diff",
        "--cached",
        "--binary",
        "--full-index",
        "--no-ext-diff",
        "--no-textconv",
        "--no-color",
        "--no-renames",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        &old_tree,
        "--",
    ]);
    let output = run_git_output(diff_cmd, "git diff --cached --binary (单文件隔离)")?;
    Ok(String::from_utf8(output.stdout).ok())
}

fn lookup_tree_entry(
    wt_path: &Path,
    commit: &str,
    rel_path: &str,
) -> Result<Option<(String, String)>> {
    let pathspec = format!(":(literal){rel_path}");
    let mut cmd = base_git_command(wt_path);
    cmd.args(["ls-tree", "-z", commit, "--", &pathspec]);
    let output = run_git_output(cmd, "git ls-tree")?;
    for entry in output.stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let Some(tab) = entry.iter().position(|&b| b == b'\t') else {
            continue;
        };
        let path = &entry[tab + 1..];
        if path != rel_path.as_bytes() {
            continue;
        }
        let meta = &entry[..tab];
        let meta_str = std::str::from_utf8(meta).context("git ls-tree 元数据非 UTF-8")?;
        let mut parts = meta_str.split_whitespace();
        let (Some(mode), Some(kind), Some(oid)) = (parts.next(), parts.next(), parts.next()) else {
            bail!("无法解析 git ls-tree 输出: {meta_str:?}");
        };
        // 仅将精确匹配的 blob 条目视为文件；目录（tree）或子模块（commit）按不存在处理。
        if kind != "blob" {
            return Ok(None);
        }
        return Ok(Some((mode.to_string(), oid.to_string())));
    }
    Ok(None)
}

fn lookup_index_entry(wt_path: &Path, rel_path: &str) -> Result<Option<(String, String)>> {
    let pathspec = format!(":(literal){rel_path}");
    let mut cmd = base_git_command(wt_path);
    cmd.args(["ls-files", "-s", "-z", "--", &pathspec]);
    let output = run_git_output(cmd, "git ls-files -s")?;
    for entry in output.stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let Some(tab) = entry.iter().position(|&b| b == b'\t') else {
            continue;
        };
        let path = &entry[tab + 1..];
        if path != rel_path.as_bytes() {
            continue;
        }
        let meta = &entry[..tab];
        let meta_str = std::str::from_utf8(meta).context("git ls-files 元数据非 UTF-8")?;
        let mut parts = meta_str.split_whitespace();
        let (Some(mode), Some(oid), Some(stage)) = (parts.next(), parts.next(), parts.next())
        else {
            bail!("无法解析 git ls-files -s 输出: {meta_str:?}");
        };
        if mode == "160000" || stage != "0" {
            return Ok(None);
        }
        return Ok(Some((mode.to_string(), oid.to_string())));
    }
    Ok(None)
}

fn copy_blob_to_temp_repo(
    src_repo: &Path,
    dst_repo: &Path,
    blob_file: &Path,
    oid: &str,
) -> Result<String> {
    let out_file = File::create(blob_file)
        .with_context(|| format!("创建临时 blob 文件失败: {}", blob_file.display()))?;
    let mut cat_cmd = base_git_command(src_repo);
    cat_cmd
        .args(["cat-file", "blob", oid])
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::piped());
    let output = cat_cmd.output().context("执行 git cat-file blob 失败")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "git cat-file blob {oid} 失败 ({}): {}",
            output.status,
            stderr.trim()
        );
    }

    let mut hash_cmd = base_git_command(dst_repo);
    hash_cmd
        .args(["hash-object", "-w", "--no-filters", "--"])
        .arg(blob_file);
    run_git_stdout(hash_cmd, "git hash-object -w")
}

fn stage_cacheinfo(repo: &Path, mode: &str, oid: &str, rel_path: &str) -> Result<()> {
    let spec = format!("{mode},{oid},{rel_path}");
    let mut cmd = base_git_command(repo);
    cmd.args(["update-index", "--add", "--cacheinfo", &spec]);
    run_git_checked(cmd, "git update-index --cacheinfo")
}

/// 校验 `unit_id`，防止路径穿越、选项注入与非法目录名。
fn validate_unit_id(unit_id: &str) -> Result<()> {
    if unit_id.is_empty() || unit_id.len() > MAX_UNIT_ID_LEN {
        bail!("unit_id 长度必须在 1..={MAX_UNIT_ID_LEN} 之间: {unit_id:?}");
    }
    if unit_id.contains("..") {
        bail!("unit_id 不能包含 '..': {unit_id:?}");
    }
    let mut chars = unit_id.chars();
    let Some(first) = chars.next() else {
        bail!("unit_id 不能为空");
    };
    if !(first.is_ascii_alphanumeric() || first == '_') {
        bail!("unit_id 首字符必须为 ASCII 字母、数字或 '_': {unit_id:?}");
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.') {
        bail!("unit_id 包含非法字符（仅允许 ASCII 字母/数字/._-）: {unit_id:?}");
    }
    Ok(())
}

/// 检查波次内所有非空 diff 之间的文件重叠（含 file vs directory 前缀冲突）。
/// 当 `ignore_case` 为 `true` 时使用大小写折叠键做冲突检测，同时保留原始路径用于报告。
/// 返回 `diff_idx -> sorted conflicting files`。
fn detect_wave_overlaps(
    diffs: &[&WorktreeDiff],
    ignore_case: bool,
) -> BTreeMap<usize, Vec<String>> {
    let mut file_owners: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut dir_owners: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut key_to_raw: BTreeMap<(usize, String), BTreeSet<String>> = BTreeMap::new();

    for (idx, diff) in diffs.iter().enumerate() {
        for raw_file in &diff.modified_files {
            let file_key = normalize_path_key(raw_file, ignore_case);
            file_owners.entry(file_key.clone()).or_default().insert(idx);
            key_to_raw
                .entry((idx, file_key))
                .or_default()
                .insert(raw_file.clone());
            for ancestor in path_ancestors(raw_file) {
                let dir_key = normalize_path_key(&ancestor, ignore_case);
                dir_owners.entry(dir_key).or_default().insert(idx);
            }
        }
    }

    let mut conflicts: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();

    for (file_key, owners) in &file_owners {
        if owners.len() > 1 {
            for &idx in owners {
                if let Some(raws) = key_to_raw.get(&(idx, file_key.clone())) {
                    conflicts.entry(idx).or_default().extend(raws.iter().cloned());
                }
            }
        }
        if let Some(sub_owners) = dir_owners.get(file_key)
            && (owners.len() > 1 || sub_owners.iter().any(|owner| !owners.contains(owner)))
        {
            for &idx in owners {
                if let Some(raws) = key_to_raw.get(&(idx, file_key.clone())) {
                    conflicts.entry(idx).or_default().extend(raws.iter().cloned());
                }
            }
            for &sub_idx in sub_owners {
                for sub_file in &diffs[sub_idx].modified_files {
                    let sub_key = normalize_path_key(sub_file, ignore_case);
                    if path_has_dir_prefix(&sub_key, file_key) {
                        conflicts
                            .entry(sub_idx)
                            .or_default()
                            .insert(sub_file.clone());
                    }
                }
            }
        }
    }

    conflicts
        .into_iter()
        .map(|(idx, files)| (idx, files.into_iter().collect()))
        .collect()
}

fn normalize_path_key(path: &str, ignore_case: bool) -> String {
    if ignore_case {
        path.to_lowercase()
    } else {
        path.to_string()
    }
}

fn path_ancestors(path: &str) -> Vec<String> {
    let mut ancestors = Vec::new();
    let mut search_from = 0;
    while let Some(rel) = path[search_from..].find('/') {
        let pos = search_from + rel;
        if pos > 0 {
            ancestors.push(path[..pos].to_string());
        }
        search_from = pos + 1;
    }
    ancestors
}

fn path_has_dir_prefix(path: &str, dir_prefix: &str) -> bool {
    path.strip_prefix(dir_prefix)
        .is_some_and(|rest| rest.starts_with('/'))
}

fn archive_patch(archive_dir: &Path, unit_id: &str, patch: &str) -> Result<PathBuf> {
    fs::create_dir_all(archive_dir)
        .with_context(|| format!("创建补丁归档目录失败: {}", archive_dir.display()))?;
    let patch_path = archive_dir.join(format!("{unit_id}.patch"));
    fs::write(&patch_path, patch.as_bytes())
        .with_context(|| format!("写入冲突补丁失败: {}", patch_path.display()))?;
    Ok(patch_path)
}

fn archive_conflict_with_reason(
    archive_dir: &Path,
    unit_id: &str,
    patch: &str,
    base_reason: String,
) -> (Option<PathBuf>, String) {
    match archive_patch(archive_dir, unit_id, patch) {
        Ok(path) => (Some(path), base_reason),
        Err(err) => (None, format!("{base_reason}; 归档补丁失败: {err:#}")),
    }
}

fn extract_conflicting_files(stderr: &str, modified_files: &[String]) -> Vec<String> {
    let known: BTreeSet<&str> = modified_files.iter().map(String::as_str).collect();
    let mut found: BTreeSet<String> = BTreeSet::new();

    for line in stderr.lines() {
        let Some(rest) = line.trim().strip_prefix("error:") else {
            continue;
        };
        let rest = rest.trim();

        if let Some(after) = rest.strip_prefix("patch failed:") {
            let target = after.trim();
            if let Some((path, _line)) = target.rsplit_once(':')
                && known.contains(path)
            {
                found.insert(path.to_string());
                continue;
            }
        }

        if let Some(start) = rest.find('\'')
            && let Some(end_rel) = rest[start + 1..].find('\'')
        {
            let candidate = &rest[start + 1..start + 1 + end_rel];
            if known.contains(candidate) {
                found.insert(candidate.to_string());
                continue;
            }
        }

        if let Some((path, _msg)) = rest.split_once(": ")
            && known.contains(path)
        {
            found.insert(path.to_string());
        }
    }

    if found.is_empty() {
        modified_files.to_vec()
    } else {
        found.into_iter().collect()
    }
}

fn parse_nul_paths(bytes: &[u8]) -> Result<Vec<String>> {
    let mut paths = Vec::new();
    for chunk in bytes.split(|&b| b == 0) {
        if chunk.is_empty() {
            continue;
        }
        let s = std::str::from_utf8(chunk)
            .context("git diff --name-only 输出包含非 UTF-8 文件路径")?;
        paths.push(s.to_string());
    }
    Ok(paths)
}

fn base_git_command(cwd: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.current_dir(cwd)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .stdin(Stdio::null());
    cmd
}

fn resolve_git_toplevel(dir: &Path) -> Option<PathBuf> {
    let output = base_git_command(dir)
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = String::from_utf8(output.stdout).ok()?;
    let trimmed = raw.trim_end_matches(&['\r', '\n'][..]);
    if trimmed.is_empty() {
        return None;
    }
    Some(resolve_path(Path::new(trimmed)))
}

fn resolve_git_common_dir(dir: &Path) -> Option<PathBuf> {
    let output = base_git_command(dir)
        .args(["rev-parse", "--git-common-dir"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = String::from_utf8(output.stdout).ok()?;
    let trimmed = raw.trim_end_matches(&['\r', '\n'][..]);
    if trimmed.is_empty() {
        return None;
    }
    let path = PathBuf::from(trimmed);
    let abs = if path.is_absolute() {
        path
    } else {
        dir.join(path)
    };
    Some(resolve_path(&abs))
}

fn run_git_output(mut cmd: Command, label: &str) -> Result<Output> {
    let output = cmd
        .output()
        .with_context(|| format!("执行 {label} 失败"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if !stderr.trim().is_empty() {
            stderr.trim()
        } else {
            stdout.trim()
        };
        bail!("{label} 执行失败 ({}): {detail}", output.status);
    }
    Ok(output)
}

fn run_git_checked(cmd: Command, label: &str) -> Result<()> {
    run_git_output(cmd, label)?;
    Ok(())
}

fn run_git_stdout(cmd: Command, label: &str) -> Result<String> {
    let output = run_git_output(cmd, label)?;
    let text = String::from_utf8(output.stdout)
        .with_context(|| format!("{label} 输出包含非 UTF-8 内容"))?;
    Ok(text.trim().to_string())
}

/// 尽可能解析符号链接（包括末级尚不存在的路径，避免 macOS `/var` 与 `/private/var` 不一致）。
fn resolve_path(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let mut suffix: Vec<&OsStr> = Vec::new();
    let mut current = path;
    while let Some(name) = current.file_name() {
        suffix.push(name);
        let Some(parent) = current.parent() else {
            break;
        };
        if parent.as_os_str().is_empty() {
            break;
        }
        if let Ok(mut canon) = fs::canonicalize(parent) {
            for part in suffix.into_iter().rev() {
                if part != OsStr::new(".") && !part.is_empty() {
                    canon.push(part);
                }
            }
            return canon;
        }
        current = parent;
    }
    let mut normalized = PathBuf::new();
    for component in path.components() {
        if !matches!(component, Component::CurDir) {
            normalized.push(component);
        }
    }
    normalized
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hac_wt_{label}_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)
            .with_context(|| format!("创建临时目录失败: {}", dir.display()))?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            let guard = TempDirGuard::new(label).expect("create test temp dir");
            let path = fs::canonicalize(guard.path()).unwrap_or_else(|_| guard.path().to_path_buf());
            std::mem::forget(guard);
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

    fn git(dir: &Path, args: &[&str]) -> String {
        let output = base_git_command(dir)
            .args(args)
            .output()
            .expect("spawn git");
        assert!(
            output.status.success(),
            "git {:?} failed in {}:\nstdout: {}\nstderr: {}",
            args,
            dir.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout)
            .expect("utf8 git stdout")
            .trim()
            .to_string()
    }

    fn init_repo_with_commit(dir: &Path) {
        git(dir, &["init", "-b", "main"]);
        git(dir, &["config", "user.name", "Test User"]);
        git(dir, &["config", "user.email", "test@example.com"]);
        fs::write(dir.join(".gitignore"), "*.log\n").unwrap();
        fs::write(dir.join("tracked.txt"), "v1\n").unwrap();
        fs::write(dir.join("staged.txt"), "s1\n").unwrap();
        fs::write(dir.join("deleted.txt"), "gone\n").unwrap();
        fs::write(dir.join("shared.txt"), "base-line\n").unwrap();
        fs::write(dir.join("independent.txt"), "ind-base\n").unwrap();
        git(dir, &["add", "-A"]);
        git(dir, &["commit", "-m", "initial commit"]);
    }

    fn snapshot_repo_state(repo: &Path) -> (String, String, String, String, Vec<u8>) {
        let head = git(repo, &["rev-parse", "HEAD"]);
        let branches = git(repo, &["branch", "--list", "--all"]);
        let cached_diff = git(repo, &["diff", "--cached"]);
        let status = git(repo, &["-c", "core.fsmonitor=false", "status", "--porcelain"]);
        let index_rel = git(repo, &["rev-parse", "--git-path", "index"]);
        let index_path = if Path::new(&index_rel).is_absolute() {
            PathBuf::from(index_rel)
        } else {
            repo.join(index_rel)
        };
        let index_bytes = fs::read(index_path).expect("read .git/index");
        (head, branches, cached_diff, status, index_bytes)
    }

    fn worktree_count(repo: &Path) -> usize {
        git(repo, &["worktree", "list", "--porcelain"])
            .lines()
            .filter(|l| l.starts_with("worktree "))
            .count()
    }

    #[test]
    fn detect_returns_none_for_non_git_dir() {
        let root = TestDir::new("non_git");
        let base_dir = root.path().join("wts");
        let work_dir = root.path().join("plain");
        fs::create_dir_all(&work_dir).unwrap();
        assert!(WorktreeManager::detect(&work_dir, base_dir).is_none());
    }

    #[test]
    fn detect_returns_none_for_empty_repo_without_head() {
        let root = TestDir::new("empty_repo");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        git(&repo, &["init"]);
        assert!(WorktreeManager::detect(&repo, root.path().join("wts")).is_none());
    }

    #[test]
    fn detect_succeeds_for_normal_repo_and_linked_worktree() {
        let root = TestDir::new("detect_linked");
        let repo = root.path().join("repo");
        let linked = root.path().join("linked");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);
        git(&repo, &["worktree", "add", "--detach", linked.to_str().unwrap(), "HEAD"]);

        let mgr_main = WorktreeManager::detect(&repo, root.path().join("wts_main"))
            .expect("main repo detected");
        assert_eq!(mgr_main.repo_root(), repo.as_path());

        let mgr_linked = WorktreeManager::detect(&linked, root.path().join("wts_linked"))
            .expect("linked worktree detected");
        assert_eq!(mgr_linked.repo_root(), linked.as_path());

        // 验证在 linked worktree（.git 为文件而非目录）下同样能构造基线 commit
        fs::write(linked.join("extra_dirty.txt"), "dirty-in-linked\n").unwrap();
        let before = snapshot_repo_state(&linked);
        let base = mgr_linked.create_baseline_commit().expect("baseline in linked");
        let wt = mgr_linked.create_worktree("u1", &base).expect("worktree in linked");
        assert_eq!(
            fs::read_to_string(wt.path.join("extra_dirty.txt")).unwrap(),
            "dirty-in-linked\n"
        );
        assert_eq!(snapshot_repo_state(&linked), before);
        mgr_linked.cleanup_all();

        git(&repo, &["worktree", "remove", "--force", linked.to_str().unwrap()]);
    }

    #[test]
    fn baseline_commit_on_clean_repo_does_not_pollute_refs_or_index() {
        let root = TestDir::new("clean_repo");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        let before = snapshot_repo_state(&repo);
        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");

        assert_eq!(git(&repo, &["rev-parse", &format!("{base}^{{tree}}")]), git(&repo, &["rev-parse", "HEAD^{tree}"]));
        assert_eq!(git(&repo, &["rev-parse", &format!("{base}^")]), before.0);
        assert_eq!(snapshot_repo_state(&repo), before);

        let wt = mgr.create_worktree("clean-u1", &base).expect("create wt");
        let diff = mgr.capture_changes(&wt).expect("capture");
        assert!(diff.empty);
        assert!(diff.modified_files.is_empty());
        assert!(diff.patch.is_empty());

        mgr.cleanup_all();
        assert_eq!(worktree_count(&repo), 1);
        assert_eq!(snapshot_repo_state(&repo), before);
    }

    #[test]
    fn baseline_commit_mirrors_dirty_workspace_without_polluting_main_repo() {
        let root = TestDir::new("dirty_repo");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        // 构造复合脏工作区：未暂存修改、已暂存+再修改、未暂存删除、未跟踪文件、被忽略文件
        fs::write(repo.join("tracked.txt"), "v2\n").unwrap();
        fs::write(repo.join("staged.txt"), "s2\n").unwrap();
        git(&repo, &["add", "staged.txt"]);
        fs::write(repo.join("staged.txt"), "s3\n").unwrap();
        fs::remove_file(repo.join("deleted.txt")).unwrap();
        fs::write(repo.join("untracked.txt"), "hello-untracked\n").unwrap();
        fs::write(repo.join("ignored.log"), "should-ignore\n").unwrap();

        let before = snapshot_repo_state(&repo);
        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt = mgr.create_worktree("dirty-u1", &base).expect("create wt");

        assert_eq!(fs::read_to_string(wt.path.join("tracked.txt")).unwrap(), "v2\n");
        assert_eq!(fs::read_to_string(wt.path.join("staged.txt")).unwrap(), "s3\n");
        assert!(!wt.path.join("deleted.txt").exists());
        assert_eq!(
            fs::read_to_string(wt.path.join("untracked.txt")).unwrap(),
            "hello-untracked\n"
        );
        assert!(!wt.path.join("ignored.log").exists());

        let diff = mgr.capture_changes(&wt).expect("capture untouched");
        assert!(diff.empty);

        // 主仓库 HEAD、分支、暂存区 diff、status 与 .git/index 字节流必须完全未受污染
        assert_eq!(snapshot_repo_state(&repo), before);

        mgr.cleanup_all();
        assert_eq!(worktree_count(&repo), 1);
        assert_eq!(snapshot_repo_state(&repo), before);
    }

    #[test]
    fn parallel_worktrees_non_overlapping_changes_merge_cleanly() {
        let root = TestDir::new("parallel_clean");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        // 主工作区预先带有未提交修改
        fs::write(repo.join("tracked.txt"), "dirty-base\n").unwrap();
        fs::write(repo.join("pre_untracked.txt"), "keep-me\n").unwrap();
        let index_before = snapshot_repo_state(&repo).4;
        let head_before = git(&repo, &["rev-parse", "HEAD"]);
        let branches_before = git(&repo, &["branch", "--list", "--all"]);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt1 = mgr.create_worktree("u1", &base).expect("wt1");
        let wt2 = mgr.create_worktree("u2", &base).expect("wt2");

        let (diff1, diff2) = std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                fs::write(wt1.path.join("worker1.rs"), "pub fn one() {}\n").unwrap();
                fs::write(wt1.path.join("tracked.txt"), "dirty-base\nfrom-u1\n").unwrap();
                mgr.capture_changes(&wt1).expect("capture u1")
            });
            let h2 = s.spawn(|| {
                fs::create_dir_all(wt2.path.join("nested")).unwrap();
                fs::write(wt2.path.join("nested/worker2.rs"), "pub fn two() {}\n").unwrap();
                fs::write(wt2.path.join("independent.txt"), "ind-from-u2\n").unwrap();
                mgr.capture_changes(&wt2).expect("capture u2")
            });
            (h1.join().unwrap(), h2.join().unwrap())
        });

        let outcome = mgr.merge_wave(&[diff1, diff2], &archive).expect("merge_wave");
        assert_eq!(
            outcome,
            MergeOutcome::Clean {
                merged_units: vec!["u1".to_string(), "u2".to_string()],
                merged_files: vec![
                    "independent.txt".to_string(),
                    "nested/worker2.rs".to_string(),
                    "tracked.txt".to_string(),
                    "worker1.rs".to_string(),
                ],
            }
        );
        assert!(!archive.exists());

        assert_eq!(
            fs::read_to_string(repo.join("worker1.rs")).unwrap(),
            "pub fn one() {}\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("nested/worker2.rs")).unwrap(),
            "pub fn two() {}\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("tracked.txt")).unwrap(),
            "dirty-base\nfrom-u1\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("independent.txt")).unwrap(),
            "ind-from-u2\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("pre_untracked.txt")).unwrap(),
            "keep-me\n"
        );

        assert_eq!(git(&repo, &["rev-parse", "HEAD"]), head_before);
        assert_eq!(git(&repo, &["branch", "--list", "--all"]), branches_before);
        assert_eq!(snapshot_repo_state(&repo).4, index_before);

        mgr.cleanup_all();
        assert_eq!(worktree_count(&repo), 1);
        assert!(!mgr.base_dir().exists());
    }

    #[test]
    fn parallel_worktrees_overlapping_file_returns_conflict_and_archives_patches() {
        let root = TestDir::new("parallel_conflict");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt1 = mgr.create_worktree("u1", &base).expect("wt1");
        let wt2 = mgr.create_worktree("u2", &base).expect("wt2");
        let wt3 = mgr.create_worktree("u3", &base).expect("wt3");

        fs::write(wt1.path.join("shared.txt"), "u1-change\n").unwrap();
        fs::write(wt1.path.join("only_u1.txt"), "from-u1\n").unwrap();
        fs::write(wt2.path.join("shared.txt"), "u2-change\n").unwrap();
        fs::write(wt2.path.join("only_u2.txt"), "from-u2\n").unwrap();
        fs::write(wt3.path.join("independent.txt"), "u3-change\n").unwrap();

        let d1 = mgr.capture_changes(&wt1).unwrap();
        let d2 = mgr.capture_changes(&wt2).unwrap();
        let d3 = mgr.capture_changes(&wt3).unwrap();

        let outcome = mgr.merge_wave(&[d1, d2, d3], &archive).expect("merge_wave");
        match outcome {
            MergeOutcome::Conflict {
                merged_units,
                conflicts,
            } => {
                assert_eq!(merged_units, vec!["u3".to_string()]);
                assert_eq!(conflicts.len(), 2);

                assert_eq!(conflicts[0].unit_id, "u1");
                assert_eq!(conflicts[0].conflicting_files, vec!["shared.txt".to_string()]);
                let p1 = conflicts[0].patch_path.clone().expect("u1 patch path");
                assert_eq!(p1, archive.join("u1.patch"));
                assert!(fs::read_to_string(&p1).unwrap().contains("u1-change"));

                assert_eq!(conflicts[1].unit_id, "u2");
                assert_eq!(conflicts[1].conflicting_files, vec!["shared.txt".to_string()]);
                let p2 = conflicts[1].patch_path.clone().expect("u2 patch path");
                assert_eq!(p2, archive.join("u2.patch"));
                assert!(fs::read_to_string(&p2).unwrap().contains("u2-change"));
            }
            other => panic!("expected Conflict, got {other:?}"),
        }

        // 冲突单元绝未盲目写入主工作区，独立无冲突单元 u3 已合入
        assert_eq!(fs::read_to_string(repo.join("shared.txt")).unwrap(), "base-line\n");
        assert!(!repo.join("only_u1.txt").exists());
        assert!(!repo.join("only_u2.txt").exists());
        assert_eq!(
            fs::read_to_string(repo.join("independent.txt")).unwrap(),
            "u3-change\n"
        );

        mgr.cleanup_all();
        assert_eq!(worktree_count(&repo), 1);
    }

    #[test]
    fn merge_wave_detects_main_workspace_conflict_via_apply_check() {
        let root = TestDir::new("main_conflict");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt1 = mgr.create_worktree("u1", &base).expect("wt1");

        fs::write(wt1.path.join("tracked.txt"), "worker-edit\n").unwrap();
        let d1 = mgr.capture_changes(&wt1).unwrap();

        // worker 执行期间主工作区也被外部修改
        fs::write(repo.join("tracked.txt"), "user-concurrent-edit\n").unwrap();

        let outcome = mgr.merge_wave(&[d1], &archive).expect("merge_wave");
        match outcome {
            MergeOutcome::Conflict {
                merged_units,
                conflicts,
            } => {
                assert!(merged_units.is_empty());
                assert_eq!(conflicts.len(), 1);
                assert_eq!(conflicts[0].unit_id, "u1");
                assert_eq!(conflicts[0].conflicting_files, vec!["tracked.txt".to_string()]);
                let patch_path = conflicts[0].patch_path.clone().expect("patch path");
                assert!(patch_path.is_file());
                assert!(fs::read_to_string(&patch_path).unwrap().contains("worker-edit"));
            }
            other => panic!("expected Conflict, got {other:?}"),
        }
        assert_eq!(
            fs::read_to_string(repo.join("tracked.txt")).unwrap(),
            "user-concurrent-edit\n"
        );

        mgr.cleanup_all();
    }

    #[test]
    fn merge_wave_detects_file_vs_directory_overlap() {
        let root = TestDir::new("file_dir_overlap");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt1 = mgr.create_worktree("u1", &base).expect("wt1");
        let wt2 = mgr.create_worktree("u2", &base).expect("wt2");

        fs::write(wt1.path.join("entry"), "file\n").unwrap();
        fs::create_dir_all(wt2.path.join("entry")).unwrap();
        fs::write(wt2.path.join("entry/child.txt"), "nested\n").unwrap();

        let d1 = mgr.capture_changes(&wt1).unwrap();
        let d2 = mgr.capture_changes(&wt2).unwrap();

        let outcome = mgr.merge_wave(&[d1, d2], &archive).expect("merge_wave");
        match outcome {
            MergeOutcome::Conflict {
                merged_units,
                conflicts,
            } => {
                assert!(merged_units.is_empty());
                assert_eq!(conflicts.len(), 2);
                assert!(archive.join("u1.patch").is_file());
                assert!(archive.join("u2.patch").is_file());
            }
            other => panic!("expected Conflict, got {other:?}"),
        }
        assert!(!repo.join("entry").exists());

        mgr.cleanup_all();
    }

    fn dead_pid_for_test() -> u32 {
        #[cfg(unix)]
        {
            let mut child = Command::new("sh")
                .args(["-c", "exit 0"])
                .spawn()
                .expect("spawn short-lived process");
            assert!(child.wait().expect("wait short-lived process").success());
            child.id()
        }
        #[cfg(not(unix))]
        {
            999_999_999
        }
    }

    #[test]
    fn cleanup_and_drop_and_orphan_recovery_leave_no_residue() {
        let root = TestDir::new("cleanup");
        let repo = root.path().join("repo");
        let base_dir = root.path().join("wts");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);
        let before = snapshot_repo_state(&repo);

        let mgr = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt1 = mgr.create_worktree("u1", &base).expect("wt1");
        let wt2 = mgr.create_worktree("u2", &base).expect("wt2");
        assert_eq!(worktree_count(&repo), 3);

        mgr.remove_worktree(&wt1);
        assert!(!wt1.path.exists());
        assert!(wt2.path.exists());
        assert_eq!(worktree_count(&repo), 2);

        mgr.cleanup_all();
        assert!(!wt2.path.exists());
        assert!(!base_dir.exists());
        assert_eq!(worktree_count(&repo), 1);
        assert_eq!(snapshot_repo_state(&repo), before);

        // 验证 Drop 自动清理
        {
            let mgr_drop = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
            let wt3 = mgr_drop.create_worktree("u3", &base).expect("wt3");
            assert!(wt3.path.exists());
            assert_eq!(worktree_count(&repo), 2);
        }
        assert!(!base_dir.exists());
        assert_eq!(worktree_count(&repo), 1);

        // 模拟所属进程已退出后留下的带归属记录的孤儿 worktree
        let dead_pid = dead_pid_for_test();
        #[cfg(unix)]
        assert_eq!(
            probe_pid_state(dead_pid),
            PidState::Dead,
            "expected exited child pid to be Dead"
        );
        #[cfg(not(unix))]
        assert_eq!(
            probe_pid_state(dead_pid),
            PidState::Unknown,
            "expected non-unix probe_pid_state to stay conservative"
        );

        let orphan_path = base_dir.join("orphan");
        fs::create_dir_all(&base_dir).unwrap();
        git(
            &repo,
            &[
                "worktree",
                "add",
                "--detach",
                orphan_path.to_str().unwrap(),
                &base,
            ],
        );
        let orphan_owner = WorktreeOwnerRecord {
            pid: dead_pid,
            unit_id: "orphan".to_string(),
            repo_root: repo.clone(),
            worktree_path: orphan_path.clone(),
            instance_id: "orphan-gen-1".to_string(),
        };
        write_owner_record(&base_dir, &orphan_owner).expect("write orphan owner record");
        assert!(orphan_path.exists());
        assert_eq!(worktree_count(&repo), 2);

        let mgr_recover = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
        #[cfg(unix)]
        mgr_recover.cleanup_all();
        #[cfg(not(unix))]
        {
            mgr_recover.cleanup_all_with(|_| PidState::Unknown);
            assert!(orphan_path.exists(), "Unknown PID must preserve orphan worktree");
            mgr_recover.cleanup_all_with(|pid| {
                if pid == dead_pid {
                    PidState::Dead
                } else {
                    PidState::Unknown
                }
            });
        }
        assert!(!orphan_path.exists());
        assert!(!base_dir.exists());
        assert_eq!(worktree_count(&repo), 1);
        assert_eq!(snapshot_repo_state(&repo), before);
    }

    #[cfg(unix)]
    #[test]
    fn pid_probe_abnormal_ps_returns_unknown_and_preserves_worktree() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new("pid_probe_unknown");
        let repo = root.path().join("repo");
        let base_dir = root.path().join("wts");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        // 场景 1：ps 以退出码 1 且携带 stderr 错误退出 -> Unknown
        let fake_ps_err = root.path().join("ps_err.sh");
        fs::write(&fake_ps_err, "#!/bin/sh\necho 'permission denied' >&2\nexit 1\n").unwrap();
        let mut perms = fs::metadata(&fake_ps_err).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_ps_err, perms).unwrap();
        assert_eq!(
            probe_pid_state_with(fake_ps_err.as_os_str(), OsStr::new("kill"), 999_999_999),
            PidState::Unknown
        );

        // 场景 2：ps 静默退出码 1（连自身 PID 也查不到）-> 自检失败返回 Unknown
        let fake_ps_silent = root.path().join("ps_silent.sh");
        fs::write(&fake_ps_silent, "#!/bin/sh\nexit 1\n").unwrap();
        let mut perms2 = fs::metadata(&fake_ps_silent).unwrap().permissions();
        perms2.set_mode(0o755);
        fs::set_permissions(&fake_ps_silent, perms2).unwrap();
        assert_eq!(
            probe_pid_state_with(fake_ps_silent.as_os_str(), OsStr::new("kill"), 999_999_999),
            PidState::Unknown
        );

        // 场景 3：ps 返回异常退出码 2 -> Unknown
        let fake_ps_exit2 = root.path().join("ps_exit2.sh");
        fs::write(&fake_ps_exit2, "#!/bin/sh\nexit 2\n").unwrap();
        let mut perms3 = fs::metadata(&fake_ps_exit2).unwrap().permissions();
        perms3.set_mode(0o755);
        fs::set_permissions(&fake_ps_exit2, perms3).unwrap();
        assert_eq!(
            probe_pid_state_with(fake_ps_exit2.as_os_str(), OsStr::new("kill"), 999_999_999),
            PidState::Unknown
        );

        // 验证当探测结果为 Unknown 时，其他管理器的 worktree 与未提交文件必须保留
        let wt_path = base_dir.join("other");
        fs::create_dir_all(&base_dir).unwrap();
        let base = git(&repo, &["rev-parse", "HEAD"]);
        git(
            &repo,
            &["worktree", "add", "--detach", wt_path.to_str().unwrap(), &base],
        );
        fs::write(wt_path.join("wip.txt"), "keep-me\n").unwrap();
        let other_owner = WorktreeOwnerRecord {
            pid: 999_999_999,
            unit_id: "other".to_string(),
            repo_root: repo.clone(),
            worktree_path: wt_path.clone(),
            instance_id: "other-gen-1".to_string(),
        };
        let owner_path = write_owner_record(&base_dir, &other_owner).expect("write owner");

        let mgr = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
        mgr.cleanup_all_with(|pid| {
            probe_pid_state_with(fake_ps_err.as_os_str(), OsStr::new("kill"), pid)
        });
        assert!(wt_path.is_dir());
        assert_eq!(fs::read_to_string(wt_path.join("wip.txt")).unwrap(), "keep-me\n");
        assert!(owner_path.is_file());

        // 清理测试现场
        let _ = fs::remove_file(&owner_path);
        remove_empty_owners_dir(&base_dir);
        git(&repo, &["worktree", "remove", "--force", wt_path.to_str().unwrap()]);
    }

    #[test]
    fn stale_orphan_snapshot_and_active_lock_do_not_delete_recreated_worktree() {
        let root = TestDir::new("orphan_race");
        let repo = root.path().join("repo");
        let base_dir = root.path().join("wts");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        let dead_pid = dead_pid_for_test();

        let base = git(&repo, &["rev-parse", "HEAD"]);
        let wt_path = base_dir.join("u1");
        fs::create_dir_all(&base_dir).unwrap();
        git(
            &repo,
            &["worktree", "add", "--detach", wt_path.to_str().unwrap(), &base],
        );
        let old_owner = WorktreeOwnerRecord {
            pid: dead_pid,
            unit_id: "u1".to_string(),
            repo_root: repo.clone(),
            worktree_path: wt_path.clone(),
            instance_id: "old-gen-1".to_string(),
        };
        let owner_path = write_owner_record(&base_dir, &old_owner).expect("write old owner");

        let mgr_a = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect a");
        let mgr_b = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect b");

        // 模拟管理器 B 已提前读取过期快照
        let stale_snapshot = old_owner.clone();

        // 若单元锁正被持有，管理器 B 必须跳过而不删除
        let base_dir_canon = resolve_path(&base_dir);
        {
            let _held = acquire_unit_lock(&base_dir, "u1").expect("acquire lock");
            assert!(
                mgr_b
                    .reclaim_orphan_candidate(
                        &base_dir_canon,
                        &owner_path,
                        &stale_snapshot,
                        &BTreeSet::new(),
                        &|_| PidState::Dead,
                    )
                    .is_none()
            );
            assert!(wt_path.is_dir());
            assert!(owner_path.is_file());
        }

        // 管理器 A 完成孤儿回收并立即重建同名单元 u1（新 instance_id）
        #[cfg(unix)]
        mgr_a.cleanup_all();
        #[cfg(not(unix))]
        {
            mgr_a.cleanup_all_with(|_| PidState::Unknown);
            assert!(wt_path.is_dir(), "Unknown PID must preserve orphan worktree");
            mgr_a.cleanup_all_with(|pid| {
                if pid == dead_pid {
                    PidState::Dead
                } else {
                    PidState::Unknown
                }
            });
        }
        assert!(!wt_path.exists());
        let new_wt = mgr_a.create_worktree("u1", &base).expect("recreate u1");
        fs::write(new_wt.path.join("new_wip.txt"), "new-generation-wip\n").unwrap();
        let new_owner = read_owner_record(&owner_path).expect("read new owner");
        assert_ne!(new_owner.instance_id, stale_snapshot.instance_id);

        // 管理器 B 恢复执行并尝试用过期快照回收（即使强行模拟 Dead），也必须拒绝删除新副本
        assert!(
            mgr_b
                .reclaim_orphan_candidate(
                    &base_dir_canon,
                    &owner_path,
                    &stale_snapshot,
                    &BTreeSet::new(),
                    &|_| PidState::Dead,
                )
                .is_none()
        );
        assert!(new_wt.path.is_dir());
        assert_eq!(
            fs::read_to_string(new_wt.path.join("new_wip.txt")).unwrap(),
            "new-generation-wip\n"
        );
        assert_eq!(read_owner_record(&owner_path).unwrap(), new_owner);

        mgr_a.cleanup_all();
        assert!(!new_wt.path.exists());
        assert_eq!(worktree_count(&repo), 1);
    }

    #[test]
    fn unit_lock_crash_helper() {
        let Ok(lock_path) = std::env::var("HAC_TEST_LOCK_HELPER") else {
            return;
        };
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .expect("open helper lock");
        file.try_lock().expect("acquire helper lock");
        println!("LOCKED");
        std::io::stdout().flush().expect("flush stdout");
        let mut buf = String::new();
        let _ = std::io::stdin().read_line(&mut buf);
    }

    #[test]
    fn lock_file_left_by_killed_process_allows_orphan_recovery_and_recreate() {
        use std::io::{BufRead, BufReader};

        let root = TestDir::new("lock_crash_recovery");
        let repo = root.path().join("repo");
        let base_dir = root.path().join("wts");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        let dead_pid = dead_pid_for_test();

        let base = git(&repo, &["rev-parse", "HEAD"]);
        let wt_path = base_dir.join("u1");
        fs::create_dir_all(owners_dir(&base_dir)).unwrap();
        git(
            &repo,
            &["worktree", "add", "--detach", wt_path.to_str().unwrap(), &base],
        );
        let orphan_owner = WorktreeOwnerRecord {
            pid: dead_pid,
            unit_id: "u1".to_string(),
            repo_root: repo.clone(),
            worktree_path: wt_path.clone(),
            instance_id: "orphan-gen-lock".to_string(),
        };
        let owner_path = write_owner_record(&base_dir, &orphan_owner).expect("write owner");
        let lock_path = unit_lock_path(&base_dir, "u1");

        // 启动独立子进程持有 OS 文件锁，确认活跃持锁者不会被抢占
        let current_exe = std::env::current_exe().expect("current_exe");
        let mut child = Command::new(current_exe)
            .args([
                "--exact",
                "worktree::tests::unit_lock_crash_helper",
                "--nocapture",
            ])
            .env("HAC_TEST_LOCK_HELPER", &lock_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn lock helper");

        let stdout = child.stdout.take().expect("helper stdout");
        let mut reader = BufReader::new(stdout);
        let mut locked = false;
        let mut line = String::new();
        loop {
            line.clear();
            let read = reader.read_line(&mut line).expect("read helper line");
            if read == 0 {
                break;
            }
            if line.contains("LOCKED") {
                locked = true;
                break;
            }
        }
        assert!(locked, "helper did not report LOCKED before exit");

        let mgr = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
        assert!(
            try_acquire_unit_lock(&base_dir, "u1")
                .expect("try lock")
                .is_none(),
            "active child lock holder must not be preempted"
        );
        mgr.cleanup_all();
        assert!(wt_path.is_dir());
        assert!(owner_path.is_file());

        // 强杀子进程（模拟 SIGKILL/Ctrl+C 跳过 Drop），残留 .lock 文件仍在磁盘
        child.kill().expect("kill lock helper");
        let _ = child.wait();
        assert!(lock_path.is_file(), "stale lock file should remain on disk");

        // 后续管理器应立即取得锁、回收孤儿并清理 .lock / .json / base_dir
        #[cfg(unix)]
        mgr.cleanup_all();
        #[cfg(not(unix))]
        {
            mgr.cleanup_all_with(|_| PidState::Unknown);
            assert!(wt_path.is_dir(), "Unknown PID must preserve orphan worktree");
            mgr.cleanup_all_with(|pid| {
                if pid == dead_pid {
                    PidState::Dead
                } else {
                    PidState::Unknown
                }
            });
        }
        assert!(!wt_path.exists());
        assert!(!owner_path.exists());
        assert!(!lock_path.exists());
        assert!(!base_dir.exists());
        assert_eq!(worktree_count(&repo), 1);

        // 同名单元应可立即重建而不超时
        let recreated = mgr.create_worktree("u1", &base).expect("recreate u1");
        assert!(recreated.path.is_dir());
        mgr.cleanup_all();
        assert!(!base_dir.exists());
        assert_eq!(worktree_count(&repo), 1);

        // 无归属记录的残留 .lock 文件（未持锁）应被 cleanup_all 自动清除，活跃持锁则保留
        fs::create_dir_all(owners_dir(&base_dir)).unwrap();
        let unowned_stale_lock = unit_lock_path(&base_dir, "stale-no-owner");
        fs::write(&unowned_stale_lock, b"").unwrap();
        let held_unowned =
            acquire_unit_lock(&base_dir, "active-no-owner").expect("hold unowned lock");
        let held_lock_path = unit_lock_path(&base_dir, "active-no-owner");

        mgr.cleanup_all();
        assert!(!unowned_stale_lock.exists(), "unowned stale lock must be removed");
        assert!(held_lock_path.is_file(), "actively held unowned lock must be kept");

        drop(held_unowned);
        mgr.cleanup_all();
        assert!(!base_dir.exists());
    }

    #[test]
    fn shared_base_dir_drop_and_cleanup_do_not_delete_other_managers_worktree() {
        let root = TestDir::new("shared_base_dir");
        let repo = root.path().join("repo");
        let base_dir = root.path().join("wts");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        // 预先存在的 base_dir 内含有调用方文件，未操作过 worktree 的实例析构不得触碰
        fs::create_dir_all(&base_dir).unwrap();
        let sentinel = base_dir.join("keep.txt");
        fs::write(&sentinel, "do-not-delete\n").unwrap();
        {
            let _probe = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
        }
        assert!(sentinel.is_file());

        let mgr1 = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect mgr1");
        let base = mgr1.create_baseline_commit().expect("baseline");
        let wt1 = mgr1.create_worktree("u1", &base).expect("wt1");
        fs::write(wt1.path.join("wip.txt"), "important-work\n").unwrap();

        // 第二个管理器共享 base_dir，未创建任何 worktree，提前析构不得删除 wt1
        {
            let _mgr2 = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect mgr2");
        }
        assert!(wt1.path.is_dir());
        assert_eq!(
            fs::read_to_string(wt1.path.join("wip.txt")).unwrap(),
            "important-work\n"
        );
        assert_eq!(worktree_count(&repo), 2);

        // 第三个管理器显式调用 cleanup_all 与跨管理器 remove_worktree 均不得删除 wt1
        let mgr3 = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect mgr3");
        mgr3.remove_worktree(&wt1);
        mgr3.cleanup_all();
        assert!(wt1.path.is_dir());
        assert_eq!(
            fs::read_to_string(wt1.path.join("wip.txt")).unwrap(),
            "important-work\n"
        );
        assert_eq!(worktree_count(&repo), 2);

        // 第四个管理器在同 base_dir 创建 u2 后析构，仅清理 u2，不影响 u1
        let wt2_path = {
            let mgr4 = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect mgr4");
            let wt2 = mgr4.create_worktree("u2", &base).expect("wt2");
            assert_eq!(worktree_count(&repo), 3);
            wt2.path
        };
        assert!(!wt2_path.exists());
        assert!(wt1.path.is_dir());
        assert_eq!(worktree_count(&repo), 2);

        // 无归属记录的外部 worktree 也不得被 cleanup_all 误删
        let external = base_dir.join("external");
        git(
            &repo,
            &[
                "worktree",
                "add",
                "--detach",
                external.to_str().unwrap(),
                &base,
            ],
        );
        mgr1.cleanup_all();
        assert!(!wt1.path.exists());
        assert!(external.is_dir());
        assert!(sentinel.is_file());

        git(
            &repo,
            &["worktree", "remove", "--force", external.to_str().unwrap()],
        );
    }

    #[test]
    fn locked_worktree_is_not_recursively_deleted_when_git_refuses() {
        let root = TestDir::new("locked_wt");
        let repo = root.path().join("repo");
        let base_dir = root.path().join("wts");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        let mgr = WorktreeManager::detect(&repo, base_dir).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt = mgr.create_worktree("locked-u1", &base).expect("wt");
        fs::write(wt.path.join("uncommitted.txt"), "must-survive\n").unwrap();

        git(&repo, &["worktree", "lock", wt.path.to_str().unwrap()]);
        mgr.remove_worktree(&wt);
        assert!(wt.path.is_dir());
        assert_eq!(
            fs::read_to_string(wt.path.join("uncommitted.txt")).unwrap(),
            "must-survive\n"
        );
        assert_eq!(worktree_count(&repo), 2);

        git(&repo, &["worktree", "unlock", wt.path.to_str().unwrap()]);
        mgr.cleanup_all();
        assert!(!wt.path.exists());
        assert_eq!(worktree_count(&repo), 1);
    }

    #[test]
    fn capture_and_merge_disable_textconv() {
        let root = TestDir::new("textconv");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        fs::write(repo.join(".gitattributes"), "*.secret diff=redact\n").unwrap();
        fs::write(repo.join("existing.secret"), "old-raw\n").unwrap();
        git(&repo, &["add", ".gitattributes", "existing.secret"]);
        git(&repo, &["commit", "-m", "add secret attr"]);
        git(&repo, &["config", "diff.redact.textconv", "printf REDACTED\\n"]);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt = mgr.create_worktree("u1", &base).expect("wt");

        fs::write(wt.path.join("existing.secret"), "updated-raw-secret\n").unwrap();
        fs::write(wt.path.join("added.secret"), "new-raw-secret\n").unwrap();

        let diff = mgr.capture_changes(&wt).expect("capture");
        assert!(
            !diff.patch.contains("REDACTED"),
            "patch must not contain textconv output: {}",
            diff.patch
        );

        let outcome = mgr.merge_wave(&[diff], &archive).expect("merge");
        assert!(matches!(outcome, MergeOutcome::Clean { .. }));
        assert_eq!(
            fs::read_to_string(repo.join("existing.secret")).unwrap(),
            "updated-raw-secret\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("added.secret")).unwrap(),
            "new-raw-secret\n"
        );

        mgr.cleanup_all();
    }

    #[test]
    fn merge_wave_archives_known_overlaps_before_modifying_main_workspace() {
        let root = TestDir::new("archive_before_apply");
        let repo = root.path().join("repo");
        let unwritable_archive = root.path().join("archive_file");
        fs::create_dir_all(&repo).unwrap();
        fs::write(&unwritable_archive, "not-a-directory").unwrap();
        init_repo_with_commit(&repo);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt1 = mgr.create_worktree("u1", &base).expect("wt1");
        let wt2 = mgr.create_worktree("u2", &base).expect("wt2");
        let wt3 = mgr.create_worktree("u3", &base).expect("wt3");

        fs::write(wt1.path.join("independent.txt"), "u1-should-not-apply\n").unwrap();
        fs::write(wt2.path.join("shared.txt"), "u2-overlap\n").unwrap();
        fs::write(wt3.path.join("shared.txt"), "u3-overlap\n").unwrap();

        let d1 = mgr.capture_changes(&wt1).unwrap();
        let d2 = mgr.capture_changes(&wt2).unwrap();
        let d3 = mgr.capture_changes(&wt3).unwrap();

        let err = mgr.merge_wave(&[d1, d2, d3], &unwritable_archive);
        assert!(err.is_err(), "expected archive failure to error before apply");
        assert_eq!(
            fs::read_to_string(repo.join("independent.txt")).unwrap(),
            "ind-base\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("shared.txt")).unwrap(),
            "base-line\n"
        );

        mgr.cleanup_all();
    }

    #[test]
    fn merge_wave_preserves_merged_units_when_later_conflict_archive_fails() {
        let root = TestDir::new("archive_fail_after_merge");
        let repo = root.path().join("repo");
        let unwritable_archive = root.path().join("archive_file");
        fs::create_dir_all(&repo).unwrap();
        fs::write(&unwritable_archive, "not-a-directory").unwrap();
        init_repo_with_commit(&repo);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt1 = mgr.create_worktree("u1", &base).expect("wt1");
        let wt2 = mgr.create_worktree("u2", &base).expect("wt2");

        fs::write(wt1.path.join("independent.txt"), "u1-merged\n").unwrap();
        fs::write(wt2.path.join("tracked.txt"), "u2-worker-edit\n").unwrap();

        let d1 = mgr.capture_changes(&wt1).unwrap();
        let d2 = mgr.capture_changes(&wt2).unwrap();

        // 主工作区并发修改 tracked.txt，使 u2 在阶段二 git apply --check 失败且无法归档
        fs::write(repo.join("tracked.txt"), "user-concurrent-edit\n").unwrap();

        let outcome = mgr
            .merge_wave(&[d1, d2], &unwritable_archive)
            .expect("must return Conflict rather than dropping merged_units");
        match outcome {
            MergeOutcome::Conflict {
                merged_units,
                conflicts,
            } => {
                assert_eq!(merged_units, vec!["u1".to_string()]);
                assert_eq!(conflicts.len(), 1);
                assert_eq!(conflicts[0].unit_id, "u2");
                assert_eq!(conflicts[0].patch_path, None);
                assert!(conflicts[0].reason.contains("归档补丁失败"));
            }
            other => panic!("expected Conflict, got {other:?}"),
        }

        assert_eq!(
            fs::read_to_string(repo.join("independent.txt")).unwrap(),
            "u1-merged\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("tracked.txt")).unwrap(),
            "user-concurrent-edit\n"
        );

        mgr.cleanup_all();
    }

    #[test]
    fn detect_wave_overlaps_case_insensitive_preserves_raw_paths() {
        let d1 = WorktreeDiff {
            unit_id: "u1".to_string(),
            modified_files: vec!["Foo.rs".to_string(), "Entry".to_string()],
            patch: "p1".to_string(),
            empty: false,
        };
        let d2 = WorktreeDiff {
            unit_id: "u2".to_string(),
            modified_files: vec!["foo.rs".to_string(), "entry/child.txt".to_string()],
            patch: "p2".to_string(),
            empty: false,
        };

        let ci = detect_wave_overlaps(&[&d1, &d2], true);
        assert_eq!(
            ci.get(&0).unwrap(),
            &vec!["Entry".to_string(), "Foo.rs".to_string()]
        );
        assert_eq!(
            ci.get(&1).unwrap(),
            &vec!["entry/child.txt".to_string(), "foo.rs".to_string()]
        );

        let cs = detect_wave_overlaps(&[&d1, &d2], false);
        assert!(cs.is_empty());
    }

    #[test]
    fn parallel_worktrees_case_collision_blocked_on_case_insensitive_fs() {
        let root = TestDir::new("case_collision");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);
        if !is_fs_case_insensitive(&repo) {
            return;
        }

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt1 = mgr.create_worktree("u1", &base).expect("wt1");
        let wt2 = mgr.create_worktree("u2", &base).expect("wt2");

        fs::write(wt1.path.join("Foo.rs"), "pub fn upper() {}\n").unwrap();
        fs::write(wt2.path.join("foo.rs"), "pub fn lower() {}\n").unwrap();

        let d1 = mgr.capture_changes(&wt1).unwrap();
        let d2 = mgr.capture_changes(&wt2).unwrap();

        let outcome = mgr.merge_wave(&[d1, d2], &archive).expect("merge_wave");
        match outcome {
            MergeOutcome::Conflict {
                merged_units,
                conflicts,
            } => {
                assert!(merged_units.is_empty());
                assert_eq!(conflicts.len(), 2);
                assert_eq!(conflicts[0].conflicting_files, vec!["Foo.rs".to_string()]);
                assert_eq!(conflicts[1].conflicting_files, vec!["foo.rs".to_string()]);
                assert!(archive.join("u1.patch").is_file());
                assert!(archive.join("u2.patch").is_file());
            }
            other => panic!("expected Conflict, got {other:?}"),
        }
        assert!(!repo.join("foo.rs").exists());
        assert!(!repo.join("Foo.rs").exists());

        mgr.cleanup_all();
    }

    #[test]
    fn capture_and_merge_handle_non_utf8_text_without_nul() {
        let root = TestDir::new("non_utf8_text");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        // 即使仓库显式声明 *.txt 为文本 diff，仍必须无损捕获并应用无 NUL 的非 UTF-8 字节
        let initial_latin1 = b"caf\xe9\n".to_vec();
        let updated_latin1 = b"na\xefve\n".to_vec();
        let added_gbk = b"\xc4\xe3\xba\xc3\n".to_vec();
        assert!(!initial_latin1.contains(&0));
        assert!(!updated_latin1.contains(&0));
        assert!(!added_gbk.contains(&0));

        fs::write(repo.join(".gitattributes"), "*.txt text diff\n").unwrap();
        fs::write(repo.join("latin1.txt"), &initial_latin1).unwrap();
        git(&repo, &["add", ".gitattributes", "latin1.txt"]);
        git(&repo, &["commit", "-m", "add latin1 text"]);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt = mgr.create_worktree("u1", &base).expect("wt");

        fs::write(wt.path.join("latin1.txt"), &updated_latin1).unwrap();
        fs::write(wt.path.join("gbk.txt"), &added_gbk).unwrap();
        fs::write(wt.path.join("ok.rs"), "pub fn ok() {}\n").unwrap();

        let diff = mgr.capture_changes(&wt).expect("capture non-utf8 text");
        assert!(diff.patch.contains("GIT binary patch"));
        assert!(diff.patch.contains("pub fn ok() {}"));

        let outcome = mgr.merge_wave(&[diff], &archive).expect("merge");
        assert!(matches!(outcome, MergeOutcome::Clean { .. }));
        assert_eq!(fs::read(repo.join("latin1.txt")).unwrap(), updated_latin1);
        assert_eq!(fs::read(repo.join("gbk.txt")).unwrap(), added_gbk);
        assert_eq!(
            fs::read_to_string(repo.join("ok.rs")).unwrap(),
            "pub fn ok() {}\n"
        );

        mgr.cleanup_all();
    }

    #[test]
    fn capture_and_merge_handle_non_utf8_file_and_dir_replacements() {
        let root = TestDir::new("non_utf8_file_dir_replace");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        // 方向 1：基线为目录 docs/a.txt，worker 将 docs 目录替换为无 NUL 的 Latin-1 文件 docs
        fs::create_dir_all(repo.join("docs")).unwrap();
        fs::write(repo.join("docs/a.txt"), "old-child\n").unwrap();
        git(&repo, &["add", "docs/a.txt"]);
        git(&repo, &["commit", "-m", "add docs dir"]);

        let latin1_file = b"caf\xe9-doc\n".to_vec();
        assert!(!latin1_file.contains(&0));

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base1 = mgr.create_baseline_commit().expect("baseline 1");
        let wt1 = mgr.create_worktree("dir_to_file", &base1).expect("wt1");

        fs::remove_dir_all(wt1.path.join("docs")).unwrap();
        fs::write(wt1.path.join("docs"), &latin1_file).unwrap();

        let d1 = mgr
            .capture_changes(&wt1)
            .expect("capture dir->non-utf8 file");
        let o1 = mgr.merge_wave(&[d1], &archive).expect("merge dir->file");
        assert!(matches!(o1, MergeOutcome::Clean { .. }), "got {o1:?}");
        assert!(repo.join("docs").is_file());
        assert_eq!(fs::read(repo.join("docs")).unwrap(), latin1_file);
        assert!(!repo.join("docs/a.txt").exists());
        mgr.remove_worktree(&wt1);

        // 方向 2：基线为无 NUL 的 Latin-1 文件 docs，worker 将其替换为目录 docs/a.txt（非 UTF-8）
        let gbk_child = b"\xc4\xe3\xba\xc3-child\n".to_vec();
        assert!(!gbk_child.contains(&0));

        let base2 = mgr.create_baseline_commit().expect("baseline 2");
        let wt2 = mgr.create_worktree("file_to_dir", &base2).expect("wt2");

        fs::remove_file(wt2.path.join("docs")).unwrap();
        fs::create_dir_all(wt2.path.join("docs")).unwrap();
        fs::write(wt2.path.join("docs/a.txt"), &gbk_child).unwrap();

        let d2 = mgr
            .capture_changes(&wt2)
            .expect("capture non-utf8 file->dir");
        let o2 = mgr.merge_wave(&[d2], &archive).expect("merge file->dir");
        assert!(matches!(o2, MergeOutcome::Clean { .. }), "got {o2:?}");
        assert!(repo.join("docs").is_dir());
        assert_eq!(fs::read(repo.join("docs/a.txt")).unwrap(), gbk_child);

        mgr.cleanup_all();
    }

    #[test]
    fn baseline_commit_captures_assume_unchanged_local_edits_without_polluting_index() {
        let root = TestDir::new("assume_unchanged");
        let repo = root.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        git(&repo, &["update-index", "--assume-unchanged", "tracked.txt"]);
        fs::write(repo.join("tracked.txt"), "hidden-local-edit\n").unwrap();
        let ls_before = git(&repo, &["ls-files", "-v", "tracked.txt"]);
        assert!(ls_before.starts_with("h "), "expected assume-unchanged tag: {ls_before}");
        let before = snapshot_repo_state(&repo);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt = mgr.create_worktree("u1", &base).expect("wt");

        assert_eq!(
            fs::read_to_string(wt.path.join("tracked.txt")).unwrap(),
            "hidden-local-edit\n"
        );
        assert_eq!(git(&repo, &["ls-files", "-v", "tracked.txt"]), ls_before);
        assert_eq!(snapshot_repo_state(&repo), before);

        mgr.cleanup_all();
        assert_eq!(snapshot_repo_state(&repo), before);
    }

    #[test]
    fn invalid_unit_id_is_rejected() {
        for bad in [
            "",
            ".",
            "..",
            "a/b",
            "a\\b",
            "../escape",
            "-flag",
            ".hidden",
            "a..b",
            "a b",
            "u:1",
        ] {
            assert!(
                validate_unit_id(bad).is_err(),
                "expected invalid unit_id to fail: {bad:?}"
            );
        }
        for good in ["u1", "u5-a1", "worker_2", "task.1", "A9_z-0"] {
            assert!(
                validate_unit_id(good).is_ok(),
                "expected valid unit_id to pass: {good:?}"
            );
        }
    }

    #[test]
    fn capture_and_merge_handle_unicode_empty_delete_and_binary() {
        let root = TestDir::new("special_files");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let base = mgr.create_baseline_commit().expect("baseline");
        let wt = mgr.create_worktree("u1", &base).expect("wt");

        let binary_data = vec![0x00u8, 0x01, 0x02, 0xfe, 0xff, 0x10];
        fs::write(wt.path.join("文档.txt"), "中文内容\n").unwrap();
        fs::write(wt.path.join("empty.txt"), "").unwrap();
        fs::remove_file(wt.path.join("deleted.txt")).unwrap();
        fs::write(wt.path.join("blob.bin"), &binary_data).unwrap();

        let diff = mgr.capture_changes(&wt).expect("capture");
        assert!(!diff.empty);
        assert_eq!(
            diff.modified_files,
            vec![
                "blob.bin".to_string(),
                "deleted.txt".to_string(),
                "empty.txt".to_string(),
                "文档.txt".to_string(),
            ]
        );

        let outcome = mgr.merge_wave(&[diff], &archive).expect("merge");
        assert!(matches!(outcome, MergeOutcome::Clean { .. }));
        assert_eq!(fs::read_to_string(repo.join("文档.txt")).unwrap(), "中文内容\n");
        assert_eq!(fs::read_to_string(repo.join("empty.txt")).unwrap(), "");
        assert!(!repo.join("deleted.txt").exists());
        assert_eq!(fs::read(repo.join("blob.bin")).unwrap(), binary_data);

        mgr.cleanup_all();
    }

    #[test]
    fn empty_diff_wave_returns_clean_without_creating_archive_dir() {
        let root = TestDir::new("empty_wave");
        let repo = root.path().join("repo");
        let archive = root.path().join("archive");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);

        let mgr = WorktreeManager::detect(&repo, root.path().join("wts")).expect("detect");
        let empty = WorktreeDiff {
            unit_id: "u1".to_string(),
            modified_files: Vec::new(),
            patch: String::new(),
            empty: true,
        };
        let outcome = mgr.merge_wave(&[empty], &archive).expect("merge");
        assert_eq!(
            outcome,
            MergeOutcome::Clean {
                merged_units: Vec::new(),
                merged_files: Vec::new(),
            }
        );
        assert!(!archive.exists());
    }

    #[cfg(unix)]
    struct ChildGuard(Option<std::process::Child>);

    #[cfg(unix)]
    impl ChildGuard {
        fn spawn_sleeper() -> Self {
            let child = Command::new("sh")
                .args(["-c", "sleep 60"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn live child");
            Self(Some(child))
        }

        fn id(&self) -> u32 {
            self.0.as_ref().expect("live child").id()
        }
    }

    #[cfg(unix)]
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    #[cfg(unix)]
    fn spawn_dead_pid() -> u32 {
        let mut child = Command::new("sh")
            .args(["-c", "exit 0"])
            .spawn()
            .expect("spawn short-lived process");
        assert!(child.wait().expect("wait short-lived process").success());
        child.id()
    }

    fn create_owned_worktree(
        repo: &Path,
        base_dir: &Path,
        unit_id: &str,
        base_commit: &str,
        pid: u32,
        instance_id: &str,
    ) -> (PathBuf, PathBuf) {
        let wt_path = base_dir.join(unit_id);
        fs::create_dir_all(base_dir).unwrap();
        git(
            repo,
            &[
                "worktree",
                "add",
                "--detach",
                wt_path.to_str().unwrap(),
                base_commit,
            ],
        );
        let owner = WorktreeOwnerRecord {
            pid,
            unit_id: unit_id.to_string(),
            repo_root: repo.to_path_buf(),
            worktree_path: wt_path.clone(),
            instance_id: instance_id.to_string(),
        };
        let owner_path = write_owner_record(base_dir, &owner).expect("write owner record");
        (wt_path, owner_path)
    }

    fn write_stale_owner_only(
        repo: &Path,
        base_dir: &Path,
        unit_id: &str,
        pid: u32,
        instance_id: &str,
    ) -> (PathBuf, PathBuf) {
        let wt_path = base_dir.join(unit_id);
        let owner = WorktreeOwnerRecord {
            pid,
            unit_id: unit_id.to_string(),
            repo_root: repo.to_path_buf(),
            worktree_path: wt_path.clone(),
            instance_id: instance_id.to_string(),
        };
        let owner_path = write_owner_record(base_dir, &owner).expect("write stale owner record");
        (wt_path, owner_path)
    }

    #[test]
    fn reclaim_orphans_reclaims_dead_pid_and_preserves_active_live_unknown_and_foreign() {
        let root = TestDir::new("reclaim_orphans");
        let repo = root.path().join("repo");
        let other_repo = root.path().join("other_repo");
        let base_dir = root.path().join("wts");
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&other_repo).unwrap();
        init_repo_with_commit(&repo);
        init_repo_with_commit(&other_repo);
        let base = git(&repo, &["rev-parse", "HEAD"]);
        let other_base = git(&other_repo, &["rev-parse", "HEAD"]);

        let dead_pid = 888_888_001u32;
        let live_pid = 888_888_002u32;
        let unknown_pid = 888_888_003u32;
        let probe = |pid: u32| {
            if pid == dead_pid {
                PidState::Dead
            } else if pid == live_pid {
                PidState::Alive
            } else {
                PidState::Unknown
            }
        };

        // 混合场景：仅回收本仓库死 PID 孤儿与无归属未持有锁文件，保留活跃/存活/未知/他仓库及实际归属冲突目录
        let mgr = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
        let active_wt = mgr.create_worktree("active_u", &base).expect("active wt");
        let (dead_wt, dead_owner) =
            create_owned_worktree(&repo, &base_dir, "dead_u", &base, dead_pid, "dead-gen");
        let (live_wt, live_owner) =
            create_owned_worktree(&repo, &base_dir, "live_u", &base, live_pid, "live-gen");
        let (unknown_wt, unknown_owner) = create_owned_worktree(
            &repo,
            &base_dir,
            "unknown_u",
            &base,
            unknown_pid,
            "unknown-gen",
        );
        let (foreign_wt, foreign_owner) = create_owned_worktree(
            &other_repo,
            &base_dir,
            "foreign_u",
            &other_base,
            dead_pid,
            "foreign-gen",
        );
        // 旧 JSON 声称属于本仓库且 PID 已退出，但目录实际已被 other_repo 的 worktree 复用
        let (reused_wt, reused_owner) =
            write_stale_owner_only(&repo, &base_dir, "reused_other_wt", dead_pid, "stale-gen");
        git(
            &other_repo,
            &[
                "worktree",
                "add",
                "--detach",
                reused_wt.to_str().unwrap(),
                &other_base,
            ],
        );
        fs::write(reused_wt.join("other_wip.txt"), "must-survive\n").unwrap();

        let (plain_dir, plain_owner) =
            write_stale_owner_only(&repo, &base_dir, "reused_plain", dead_pid, "plain-gen");
        fs::create_dir_all(&plain_dir).unwrap();
        fs::write(plain_dir.join("user_file.txt"), "keep-plain\n").unwrap();

        let stale_lock = unit_lock_path(&base_dir, "stale-no-owner");
        fs::write(&stale_lock, b"").unwrap();

        mgr.reclaim_orphans_with(probe);

        assert!(!dead_wt.exists());
        assert!(!dead_owner.exists());
        assert!(!unit_lock_path(&base_dir, "dead_u").exists());
        assert!(!stale_lock.exists());

        assert!(active_wt.path.is_dir());
        assert!(live_wt.is_dir());
        assert!(live_owner.is_file());
        assert!(unknown_wt.is_dir());
        assert!(unknown_owner.is_file());
        assert!(foreign_wt.is_dir());
        assert!(foreign_owner.is_file());
        assert!(reused_wt.is_dir());
        assert_eq!(
            fs::read_to_string(reused_wt.join("other_wip.txt")).unwrap(),
            "must-survive\n"
        );
        assert!(reused_owner.is_file());
        assert!(plain_dir.is_dir());
        assert_eq!(
            fs::read_to_string(plain_dir.join("user_file.txt")).unwrap(),
            "keep-plain\n"
        );
        assert!(plain_owner.is_file());
        assert!(base_dir.is_dir());

        // 清理混合场景现场
        mgr.remove_worktree(&active_wt);
        for (r, wt, owner) in [
            (&repo, &live_wt, &live_owner),
            (&repo, &unknown_wt, &unknown_owner),
            (&other_repo, &foreign_wt, &foreign_owner),
            (&other_repo, &reused_wt, &reused_owner),
        ] {
            let _ = fs::remove_file(owner);
            git(r, &["worktree", "remove", "--force", wt.to_str().unwrap()]);
        }
        let _ = fs::remove_file(&plain_owner);
        let _ = fs::remove_dir_all(&plain_dir);
        remove_empty_owners_dir(&base_dir);
        let _ = fs::remove_dir(&base_dir);
        assert_eq!(worktree_count(&repo), 1);
    }

    #[test]
    fn create_worktree_reclaims_dead_orphan_and_rejects_live_unknown_or_mismatched_paths() {
        let root = TestDir::new("create_reclaim");
        let repo = root.path().join("repo");
        let other_repo = root.path().join("other_repo");
        let base_dir = root.path().join("wts");
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&other_repo).unwrap();
        init_repo_with_commit(&repo);
        init_repo_with_commit(&other_repo);
        let base = git(&repo, &["rev-parse", "HEAD"]);
        let other_base = git(&other_repo, &["rev-parse", "HEAD"]);

        let dead_pid = 888_888_101u32;
        let live_pid = 888_888_102u32;
        let unknown_pid = 888_888_103u32;
        let probe = |pid: u32| {
            if pid == dead_pid {
                PidState::Dead
            } else if pid == live_pid {
                PidState::Alive
            } else {
                PidState::Unknown
            }
        };

        let mgr = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");

        // 1. 死 PID 孤儿（归属本仓库且目录确属本仓库）：在锁内回收并重建
        let (dead_wt, dead_owner) =
            create_owned_worktree(&repo, &base_dir, "u_recover", &base, dead_pid, "old-dead-gen");
        fs::write(dead_wt.join("crash_wip.txt"), "stale\n").unwrap();

        let rebuilt = mgr
            .create_worktree_with("u_recover", &base, probe)
            .expect("dead orphan should be reclaimed and rebuilt");
        assert!(rebuilt.path.is_dir());
        assert!(!rebuilt.path.join("crash_wip.txt").exists());
        let rebuilt_owner = read_owner_record(&dead_owner).expect("rebuilt owner record");
        assert_eq!(rebuilt_owner.pid, std::process::id());
        assert_ne!(rebuilt_owner.instance_id, "old-dead-gen");
        mgr.remove_worktree(&rebuilt);

        // 2. 仅残留死 PID 归属记录、目录尚未创建（模拟 write_owner_record 与 git worktree add 之间崩溃）
        let (only_json_wt, only_json_owner) =
            write_stale_owner_only(&repo, &base_dir, "u_only_json_dead", dead_pid, "json-only-gen");
        assert!(!only_json_wt.exists());
        assert!(only_json_owner.is_file());
        let rebuilt_json = mgr
            .create_worktree_with("u_only_json_dead", &base, probe)
            .expect("dead owner-only record should self-heal and create worktree");
        assert!(rebuilt_json.path.is_dir());
        let rebuilt_json_owner =
            read_owner_record(&only_json_owner).expect("rebuilt json-only owner");
        assert_eq!(rebuilt_json_owner.pid, std::process::id());
        assert_ne!(rebuilt_json_owner.instance_id, "json-only-gen");
        mgr.remove_worktree(&rebuilt_json);

        // 3. 仅残留存活/未知/他仓库/损坏的归属记录：严格拒绝覆盖
        let (_lj_wt, live_json_owner) =
            write_stale_owner_only(&repo, &base_dir, "u_only_json_live", live_pid, "lj");
        assert!(
            mgr.create_worktree_with("u_only_json_live", &base, probe)
                .is_err()
        );
        assert!(live_json_owner.is_file());

        let (_uj_wt, unknown_json_owner) =
            write_stale_owner_only(&repo, &base_dir, "u_only_json_unknown", unknown_pid, "uj");
        assert!(
            mgr.create_worktree_with("u_only_json_unknown", &base, probe)
                .is_err()
        );
        assert!(unknown_json_owner.is_file());

        let (_fj_wt, foreign_json_owner) =
            write_stale_owner_only(&other_repo, &base_dir, "u_only_json_foreign", dead_pid, "fj");
        assert!(
            mgr.create_worktree_with("u_only_json_foreign", &base, probe)
                .is_err()
        );
        assert!(foreign_json_owner.is_file());

        let corrupt_json_owner = owner_record_path(&base_dir, "u_only_json_corrupt");
        fs::write(&corrupt_json_owner, b"{not json").unwrap();
        assert!(
            mgr.create_worktree_with("u_only_json_corrupt", &base, probe)
                .is_err()
        );
        assert!(corrupt_json_owner.is_file());

        // 4. 旧 JSON 归属本仓库且 PID 已死，但同路径已被 other_repo 工作副本或独立仓库复用：必须拒绝删除
        let (reused_wt, reused_owner) =
            write_stale_owner_only(&repo, &base_dir, "u_reused_other_wt", dead_pid, "reused-wt");
        git(
            &other_repo,
            &[
                "worktree",
                "add",
                "--detach",
                reused_wt.to_str().unwrap(),
                &other_base,
            ],
        );
        fs::write(reused_wt.join("other_wip.txt"), "keep-other-wt\n").unwrap();
        let reused_err = mgr
            .create_worktree_with("u_reused_other_wt", &base, probe)
            .expect_err("reused path owned by another repo must fail closed");
        assert!(reused_err.to_string().contains("拒绝覆盖"), "got: {reused_err}");
        assert_eq!(
            fs::read_to_string(reused_wt.join("other_wip.txt")).unwrap(),
            "keep-other-wt\n"
        );
        assert!(reused_owner.is_file());

        let (standalone_repo, standalone_owner) =
            write_stale_owner_only(&repo, &base_dir, "u_reused_standalone", dead_pid, "standalone");
        fs::create_dir_all(&standalone_repo).unwrap();
        init_repo_with_commit(&standalone_repo);
        fs::write(standalone_repo.join("solo_wip.txt"), "keep-solo\n").unwrap();
        let standalone_err = mgr
            .create_worktree_with("u_reused_standalone", &base, probe)
            .expect_err("reused standalone repo must fail closed");
        assert!(
            standalone_err.to_string().contains("拒绝覆盖"),
            "got: {standalone_err}"
        );
        assert_eq!(
            fs::read_to_string(standalone_repo.join("solo_wip.txt")).unwrap(),
            "keep-solo\n"
        );
        assert!(standalone_owner.is_file());

        // 5. 存活 PID / Unknown PID / 同进程 PID / 无归属目录 / 他仓库记录：严格拒绝覆盖
        let (live_wt, live_owner) =
            create_owned_worktree(&repo, &base_dir, "u_live", &base, live_pid, "live-gen");
        fs::write(live_wt.join("live_wip.txt"), "keep-live\n").unwrap();
        let live_err = mgr
            .create_worktree_with("u_live", &base, probe)
            .expect_err("live PID worktree must not be overwritten");
        assert!(live_err.to_string().contains("拒绝覆盖"), "got: {live_err}");
        assert_eq!(
            fs::read_to_string(live_wt.join("live_wip.txt")).unwrap(),
            "keep-live\n"
        );
        assert!(live_owner.is_file());

        let (unknown_wt, unknown_owner) = create_owned_worktree(
            &repo,
            &base_dir,
            "u_unknown",
            &base,
            unknown_pid,
            "unknown-gen",
        );
        fs::write(unknown_wt.join("unknown_wip.txt"), "keep-unknown\n").unwrap();
        let unknown_err = mgr
            .create_worktree_with("u_unknown", &base, probe)
            .expect_err("unknown PID worktree must not be overwritten");
        assert!(
            unknown_err.to_string().contains("拒绝覆盖"),
            "got: {unknown_err}"
        );
        assert_eq!(
            fs::read_to_string(unknown_wt.join("unknown_wip.txt")).unwrap(),
            "keep-unknown\n"
        );
        assert!(unknown_owner.is_file());

        let mgr_other = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect other");
        let same_wt = mgr_other
            .create_worktree("u_same_pid", &base)
            .expect("create same pid wt");
        let same_err = mgr
            .create_worktree_with("u_same_pid", &base, probe)
            .expect_err("same-process worktree must not be overwritten");
        assert!(same_err.to_string().contains("拒绝覆盖"), "got: {same_err}");
        assert!(same_wt.path.is_dir());

        let unowned_dir = base_dir.join("u_unowned");
        fs::create_dir_all(&unowned_dir).unwrap();
        fs::write(unowned_dir.join("keep.txt"), "keep-unowned\n").unwrap();
        let unowned_err = mgr
            .create_worktree_with("u_unowned", &base, probe)
            .expect_err("unowned path must not be overwritten");
        assert!(
            unowned_err.to_string().contains("拒绝覆盖"),
            "got: {unowned_err}"
        );
        assert_eq!(
            fs::read_to_string(unowned_dir.join("keep.txt")).unwrap(),
            "keep-unowned\n"
        );

        let (foreign_wt, foreign_owner) = create_owned_worktree(
            &other_repo,
            &base_dir,
            "u_foreign",
            &other_base,
            dead_pid,
            "foreign-gen",
        );
        let foreign_err = mgr
            .create_worktree_with("u_foreign", &base, probe)
            .expect_err("foreign repo orphan must not be overwritten");
        assert!(
            foreign_err.to_string().contains("拒绝覆盖"),
            "got: {foreign_err}"
        );
        assert!(foreign_wt.is_dir());
        assert!(foreign_owner.is_file());

        // 清理测试现场
        mgr_other.remove_worktree(&same_wt);
        for (r, wt, owner) in [
            (&repo, &live_wt, &live_owner),
            (&repo, &unknown_wt, &unknown_owner),
            (&other_repo, &foreign_wt, &foreign_owner),
            (&other_repo, &reused_wt, &reused_owner),
        ] {
            let _ = fs::remove_file(owner);
            git(r, &["worktree", "remove", "--force", wt.to_str().unwrap()]);
        }
        for owner in [
            live_json_owner,
            unknown_json_owner,
            foreign_json_owner,
            corrupt_json_owner,
            standalone_owner,
        ] {
            let _ = fs::remove_file(owner);
        }
        let _ = fs::remove_dir_all(&standalone_repo);
        let _ = fs::remove_dir_all(&unowned_dir);
        remove_empty_owners_dir(&base_dir);
        let _ = fs::remove_dir(&base_dir);
        assert_eq!(worktree_count(&repo), 1);
    }

    #[cfg(unix)]
    #[test]
    fn public_reclaim_orphans_and_create_worktree_use_real_unix_pid_probe() {
        let root = TestDir::new("unix_real_pid_reclaim");
        let repo = root.path().join("repo");
        let base_dir = root.path().join("wts");
        fs::create_dir_all(&repo).unwrap();
        init_repo_with_commit(&repo);
        let base = git(&repo, &["rev-parse", "HEAD"]);

        let dead_pid = spawn_dead_pid();
        assert_eq!(probe_pid_state(dead_pid), PidState::Dead);
        let live_child = ChildGuard::spawn_sleeper();
        let live_pid = live_child.id();

        // 1. 公开 reclaim_orphans() 独立回收仅含死 PID 孤儿与无归属残留锁的目录
        let (solo_dead_wt, solo_dead_owner) =
            create_owned_worktree(&repo, &base_dir, "solo_dead", &base, dead_pid, "solo-gen");
        let solo_stale_lock = unit_lock_path(&base_dir, "solo-stale");
        fs::write(&solo_stale_lock, b"").unwrap();
        assert_eq!(worktree_count(&repo), 2);

        let mgr_solo = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect solo");
        mgr_solo.reclaim_orphans();
        assert!(!solo_dead_wt.exists());
        assert!(!solo_dead_owner.exists());
        assert!(!solo_stale_lock.exists());
        assert!(!owners_dir(&base_dir).exists());
        assert!(!base_dir.exists());
        assert_eq!(worktree_count(&repo), 1);

        // 2. 公开 create_worktree() 对真实死 PID 孤儿自愈重建，对真实存活 PID 严格拒绝覆盖
        let mgr = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
        let (dead_wt, dead_owner) =
            create_owned_worktree(&repo, &base_dir, "u_dead", &base, dead_pid, "dead-gen");
        fs::write(dead_wt.join("stale.txt"), "stale\n").unwrap();
        let rebuilt = mgr
            .create_worktree("u_dead", &base)
            .expect("dead orphan should rebuild");
        assert!(!rebuilt.path.join("stale.txt").exists());
        assert_ne!(
            read_owner_record(&dead_owner).unwrap().instance_id,
            "dead-gen"
        );
        mgr.remove_worktree(&rebuilt);

        let (live_wt, live_owner) =
            create_owned_worktree(&repo, &base_dir, "u_live", &base, live_pid, "live-gen");
        let err = mgr
            .create_worktree("u_live", &base)
            .expect_err("live child worktree must be rejected");
        assert!(err.to_string().contains("拒绝覆盖"), "got: {err}");
        assert!(live_wt.is_dir());
        assert!(live_owner.is_file());

        drop(live_child);
        let _ = fs::remove_file(&live_owner);
        git(
            &repo,
            &["worktree", "remove", "--force", live_wt.to_str().unwrap()],
        );
        remove_empty_owners_dir(&base_dir);
        let _ = fs::remove_dir(&base_dir);
        assert_eq!(worktree_count(&repo), 1);
    }

    #[test]
    fn reclaim_orphans_under_root_reclaims_dead_history_and_enforces_boundaries() {
        let root = TestDir::new("reclaim_under_root");
        let repo = root.path().join("repo");
        let other_repo = root.path().join("other_repo");
        let worktrees_root = root.path().join("worktrees");
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&other_repo).unwrap();
        fs::create_dir_all(&worktrees_root).unwrap();
        init_repo_with_commit(&repo);
        init_repo_with_commit(&other_repo);
        let base = git(&repo, &["rev-parse", "HEAD"]);
        let other_base = git(&other_repo, &["rev-parse", "HEAD"]);

        let dead_pid = 888_888_201u32;
        let live_pid = 888_888_202u32;
        let unknown_pid = 888_888_203u32;
        let self_pid = std::process::id();
        let probe = |pid: u32| {
            if pid == dead_pid || pid == self_pid {
                PidState::Dead
            } else if pid == live_pid {
                PidState::Alive
            } else {
                PidState::Unknown
            }
        };

        // 1. 历史会话目录 sess_old_dead：本仓库死 PID 孤儿 + 无归属残留锁
        let sess_old_dead = worktrees_root.join("sess_old_dead");
        let (dead_wt, dead_owner) =
            create_owned_worktree(&repo, &sess_old_dead, "dead_u", &base, dead_pid, "dead-gen");
        let dead_stale_lock = unit_lock_path(&sess_old_dead, "stale-lock");
        fs::write(&dead_stale_lock, b"").unwrap();

        // 2. 历史会话目录 sess_old_alive：Alive 与 Unknown PID 并发 worktree 均应完整保留
        let sess_old_alive = worktrees_root.join("sess_old_alive");
        let (live_wt, live_owner) =
            create_owned_worktree(&repo, &sess_old_alive, "live_u", &base, live_pid, "live-gen");
        let (unknown_wt, unknown_owner) = create_owned_worktree(
            &repo,
            &sess_old_alive,
            "unknown_u",
            &base,
            unknown_pid,
            "unknown-gen",
        );

        // 3. 历史会话目录 sess_old_self：即使 pid_probe 返回 Dead，也不得回收当前进程 PID
        let sess_old_self = worktrees_root.join("sess_old_self");
        let (self_wt, self_owner) =
            create_owned_worktree(&repo, &sess_old_self, "self_u", &base, self_pid, "self-gen");

        // 4. 历史会话目录 sess_other_repo：归属另一 Git 仓库且 PID 为 Dead，必须保留
        let sess_other_repo = worktrees_root.join("sess_other_repo");
        let (foreign_wt, foreign_owner) = create_owned_worktree(
            &other_repo,
            &sess_other_repo,
            "foreign_u",
            &other_base,
            dead_pid,
            "foreign-gen",
        );

        // 5. 无关空目录（不含 .hac-owners）与同级普通文件必须完整保留
        let unrelated_empty_dir = worktrees_root.join("unrelated_empty_dir");
        fs::create_dir_all(&unrelated_empty_dir).unwrap();
        let unrelated_file = worktrees_root.join("README.txt");
        fs::write(&unrelated_file, "keep\n").unwrap();

        // 6. 软链会话目录应跳过（unix）
        #[cfg(unix)]
        let (symlink_target, symlink_dir, symlink_wt, symlink_owner) = {
            let target = root.path().join("external_sess_target");
            let (wt, owner) =
                create_owned_worktree(&repo, &target, "sym_u", &base, dead_pid, "sym-gen");
            let link = worktrees_root.join("sess_symlink");
            std::os::unix::fs::symlink(&target, &link).expect("create session symlink");
            (target, link, wt, owner)
        };

        // 7. 误传非直接父目录（root.path()）、符号链接根（unix）或 repo_root 时必须安全拒绝同级扫描
        let sess_new = worktrees_root.join("sess_new");
        assert!(!sess_new.exists());
        let mgr_new = WorktreeManager::detect(&repo, sess_new.clone()).expect("detect sess_new");

        mgr_new.reclaim_orphans_under_root_with(root.path(), probe);
        assert!(dead_wt.is_dir(), "非直接父目录误传时不得扫描并回收 sess_old_dead");
        assert!(dead_owner.is_file());

        let repo_sess_dead = repo.join("repo_sess_dead");
        let (repo_dead_wt, repo_dead_owner) = create_owned_worktree(
            &repo,
            &repo_sess_dead,
            "repo_dead_u",
            &base,
            dead_pid,
            "rd-gen",
        );
        let mgr_in_repo =
            WorktreeManager::detect(&repo, repo.join("sess_in_repo")).expect("detect mgr_in_repo");
        mgr_in_repo.reclaim_orphans_under_root_with(&repo, probe);
        assert!(repo_dead_wt.is_dir(), "传入 repo_root 时不得扫描并回收同级目录");
        let _ = fs::remove_file(&repo_dead_owner);
        git(
            &repo,
            &["worktree", "remove", "--force", repo_dead_wt.to_str().unwrap()],
        );
        remove_empty_owners_dir(&repo_sess_dead);
        let _ = fs::remove_dir(&repo_sess_dead);

        #[cfg(unix)]
        {
            let link_root = root.path().join("worktrees_link");
            std::os::unix::fs::symlink(&worktrees_root, &link_root).expect("create root symlink");
            let link_root_slash = link_root.join("");
            let link_root_dot = link_root.join(".");
            let link_root_dot_slash = link_root.join(".").join(".");
            assert!(link_root_slash.to_string_lossy().ends_with('/'));
            assert!(link_root_dot.to_string_lossy().ends_with("/."));
            assert!(link_root_dot_slash.to_string_lossy().ends_with("/./."));
            for bad_root in [link_root.as_path(), link_root_slash.as_path(), link_root_dot.as_path(), link_root_dot_slash.as_path()] {
                mgr_new.reclaim_orphans_under_root_with(bad_root, probe);
                assert!(
                    dead_wt.is_dir(),
                    "传入符号链接根目录 {} 时不得扫描并回收 sess_old_dead",
                    bad_root.display()
                );
            }
            let _ = fs::remove_file(&link_root);
        }

        // 8. 传入合法 worktrees_root 执行跨会话孤儿回收（此时 sess_new 尚未创建）
        mgr_new.reclaim_orphans_under_root_with(&worktrees_root, probe);

        assert!(!sess_new.exists(), "尚未创建的新会话目录不应被副作用创建");
        assert!(!dead_wt.exists());
        assert!(!dead_owner.exists());
        assert!(!dead_stale_lock.exists());
        assert!(!owners_dir(&sess_old_dead).exists());
        assert!(!sess_old_dead.exists());

        assert!(live_wt.is_dir());
        assert!(live_owner.is_file());
        assert!(unknown_wt.is_dir());
        assert!(unknown_owner.is_file());
        assert!(self_wt.is_dir());
        assert!(self_owner.is_file());
        assert!(foreign_wt.is_dir());
        assert!(foreign_owner.is_file());
        assert!(unrelated_empty_dir.is_dir());
        assert!(unrelated_file.is_file());
        #[cfg(unix)]
        {
            assert!(symlink_dir.is_symlink());
            assert!(symlink_target.is_dir());
            assert!(symlink_wt.is_dir());
            assert!(symlink_owner.is_file());
        }

        // 9. 验证 remove_worktree_path_in 严格拒绝目标会话目录之外的路径
        assert!(!mgr_new.remove_worktree_path_in(&sess_old_dead, &live_wt));
        assert!(live_wt.is_dir());

        // 清理测试现场
        for (r, wt, owner) in [
            (&repo, &live_wt, &live_owner),
            (&repo, &unknown_wt, &unknown_owner),
            (&repo, &self_wt, &self_owner),
            (&other_repo, &foreign_wt, &foreign_owner),
        ] {
            let _ = fs::remove_file(owner);
            git(r, &["worktree", "remove", "--force", wt.to_str().unwrap()]);
        }
        #[cfg(unix)]
        {
            let _ = fs::remove_file(&symlink_owner);
            git(
                &repo,
                &["worktree", "remove", "--force", symlink_wt.to_str().unwrap()],
            );
            let _ = fs::remove_file(&symlink_dir);
            remove_empty_owners_dir(&symlink_target);
        }
        for dir in [&sess_old_alive, &sess_old_self, &sess_other_repo] {
            remove_empty_owners_dir(dir);
            let _ = fs::remove_dir(dir);
        }

        // 10. 公开接口 reclaim_orphans_under_root() 使用真实 probe_pid_state 跨会话回收死 PID 孤儿
        let real_dead_pid = dead_pid_for_test();
        let sess_real_dead = worktrees_root.join("sess_real_dead");
        let (real_dead_wt, real_dead_owner) = create_owned_worktree(
            &repo,
            &sess_real_dead,
            "real_dead_u",
            &base,
            real_dead_pid,
            "real-dead-gen",
        );
        mgr_new.reclaim_orphans_under_root(&worktrees_root);
        #[cfg(unix)]
        {
            assert!(!real_dead_wt.exists());
            assert!(!real_dead_owner.exists());
            assert!(!sess_real_dead.exists());
        }
        #[cfg(not(unix))]
        {
            assert!(real_dead_wt.is_dir());
            assert!(real_dead_owner.is_file());
            let _ = fs::remove_file(&real_dead_owner);
            git(
                &repo,
                &["worktree", "remove", "--force", real_dead_wt.to_str().unwrap()],
            );
            remove_empty_owners_dir(&sess_real_dead);
            let _ = fs::remove_dir(&sess_real_dead);
        }
        assert!(unrelated_empty_dir.is_dir());
        assert_eq!(worktree_count(&repo), 1);
        assert_eq!(worktree_count(&other_repo), 1);
    }
}
