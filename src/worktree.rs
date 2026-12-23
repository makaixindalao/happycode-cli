//! 基础设施层：Git Worktree 物理隔离与安全波次合并。
#![allow(dead_code)]

use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const BASELINE_COMMIT_MESSAGE: &str = "hac-worktree-base";
const BASELINE_AUTHOR_NAME: &str = "hac";
const BASELINE_AUTHOR_EMAIL: &str = "hac@local";
const MAX_UNIT_ID_LEN: usize = 128;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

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
    active: Mutex<BTreeMap<String, WorktreeHandle>>,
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
    pub fn create_worktree(&self, unit_id: &str, base_commit: &str) -> Result<WorktreeHandle> {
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
        let wt_path = base_dir_canon.join(unit_id);
        if wt_path.exists() {
            bail!("worktree 目标路径已存在，拒绝覆盖: {}", wt_path.display());
        }

        self.touched.store(true, Ordering::SeqCst);

        let mut cmd = base_git_command(&self.repo_root);
        cmd.args(["worktree", "add", "--detach"])
            .arg(&wt_path)
            .arg(&resolved_commit);
        if let Err(err) = run_git_checked(cmd, "git worktree add --detach") {
            if wt_path.exists() {
                let _ = fs::remove_dir_all(&wt_path);
            }
            let _ = self.run_prune();
            return Err(err);
        }

        let final_path = fs::canonicalize(&wt_path).unwrap_or(wt_path);
        let handle = WorktreeHandle {
            unit_id: unit_id.to_string(),
            path: final_path,
            base_commit: resolved_commit,
            repo_root: self.repo_root.clone(),
        };
        active.insert(unit_id.to_string(), handle.clone());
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
            "--no-color",
            "--no-renames",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            base_commit,
            "--",
        ]);
        let patch_output = run_git_output(patch_cmd, "git diff --cached --binary")?;
        let patch = String::from_utf8(patch_output.stdout)
            .with_context(|| format!("单元 {} 的 diff 补丁包含非 UTF-8 字节", handle.unit_id))?;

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

        let overlaps = detect_wave_overlaps(&active_diffs);
        let mut merged_units: Vec<String> = Vec::new();
        let mut merged_files: BTreeSet<String> = BTreeSet::new();
        let mut conflicts: Vec<MergeConflict> = Vec::new();

        for (idx, diff) in active_diffs.iter().enumerate() {
            if let Some(conflicting_files) = overlaps.get(&idx) {
                let patch_path = archive_patch(patch_archive_dir, &diff.unit_id, &diff.patch)?;
                conflicts.push(MergeConflict {
                    unit_id: diff.unit_id.clone(),
                    reason: format!("波次内跨 worker 修改重叠: {}", conflicting_files.join(", ")),
                    conflicting_files: conflicting_files.clone(),
                    patch_path: Some(patch_path),
                });
                continue;
            }

            if diff.patch.trim().is_empty() {
                let patch_path = archive_patch(patch_archive_dir, &diff.unit_id, &diff.patch)?;
                conflicts.push(MergeConflict {
                    unit_id: diff.unit_id.clone(),
                    reason: "单元声明了修改文件但补丁内容为空".to_string(),
                    conflicting_files: diff.modified_files.clone(),
                    patch_path: Some(patch_path),
                });
                continue;
            }

            let check_output = self.run_git_apply(&diff.patch, true)?;
            if !check_output.status.success() {
                let stderr = String::from_utf8_lossy(&check_output.stderr)
                    .trim()
                    .to_string();
                let conflicting_files =
                    extract_conflicting_files(&stderr, &diff.modified_files);
                let patch_path = archive_patch(patch_archive_dir, &diff.unit_id, &diff.patch)?;
                let reason = if stderr.is_empty() {
                    "git apply --check 失败".to_string()
                } else {
                    format!("git apply --check 失败: {stderr}")
                };
                conflicts.push(MergeConflict {
                    unit_id: diff.unit_id.clone(),
                    reason,
                    conflicting_files,
                    patch_path: Some(patch_path),
                });
                continue;
            }

            let apply_output = self.run_git_apply(&diff.patch, false)?;
            if !apply_output.status.success() {
                let stderr = String::from_utf8_lossy(&apply_output.stderr)
                    .trim()
                    .to_string();
                let conflicting_files =
                    extract_conflicting_files(&stderr, &diff.modified_files);
                let patch_path = archive_patch(patch_archive_dir, &diff.unit_id, &diff.patch)?;
                let reason = if stderr.is_empty() {
                    "git apply 失败".to_string()
                } else {
                    format!("git apply 失败: {stderr}")
                };
                conflicts.push(MergeConflict {
                    unit_id: diff.unit_id.clone(),
                    reason,
                    conflicting_files,
                    patch_path: Some(patch_path),
                });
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
                conflicts,
            })
        }
    }

    /// 强制移除指定 worktree 并清理对应 git 元数据与残留目录。
    pub fn remove_worktree(&self, handle: &WorktreeHandle) {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        self.remove_worktree_path(&handle.path);
        active.remove(&handle.unit_id);
        let _ = self.run_prune();
    }

    /// 清理本管理器跟踪的及 `base_dir` 下所有残留的临时 worktree，并在为空时移除 `base_dir`。
    pub fn cleanup_all(&self) {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let tracked: Vec<WorktreeHandle> = active.values().cloned().collect();
        active.clear();

        let base_dir_canon = resolve_path(&self.base_dir);
        let repo_root_canon = resolve_path(&self.repo_root);
        let mut removed_paths: BTreeSet<PathBuf> = BTreeSet::new();

        for handle in tracked {
            let key = resolve_path(&handle.path);
            if removed_paths.insert(key) {
                self.remove_worktree_path(&handle.path);
            }
        }

        if self.base_dir.exists() || self.touched.load(Ordering::SeqCst) {
            for listed in self.list_worktree_paths() {
                let listed_canon = resolve_path(&listed);
                if listed_canon != repo_root_canon
                    && listed_canon != base_dir_canon
                    && listed_canon.starts_with(&base_dir_canon)
                    && removed_paths.insert(listed_canon)
                {
                    self.remove_worktree_path(&listed);
                }
            }
        }

        let _ = self.run_prune();

        if self.base_dir.exists() {
            let _ = fs::remove_dir(&self.base_dir);
        }
        self.touched.store(false, Ordering::SeqCst);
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

    fn remove_worktree_path(&self, path: &Path) {
        let target_canon = resolve_path(path);
        let base_canon = resolve_path(&self.base_dir);
        let repo_canon = resolve_path(&self.repo_root);
        if target_canon == repo_canon
            || target_canon == base_canon
            || !target_canon.starts_with(&base_canon)
        {
            tracing::warn!(
                path = %path.display(),
                base_dir = %self.base_dir.display(),
                "拒绝删除 base_dir 之外或指向主仓库的 worktree 路径"
            );
            return;
        }

        let mut cmd = base_git_command(&self.repo_root);
        cmd.args(["worktree", "remove", "--force"]).arg(path);
        match cmd.output() {
            Ok(output) if !output.status.success() => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                tracing::warn!(
                    path = %path.display(),
                    stderr = %stderr.trim(),
                    "git worktree remove --force 返回非零状态，继续清理目录"
                );
            }
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "调用 git worktree remove --force 失败，继续清理目录"
                );
            }
            Ok(_) => {}
        }

        if path.exists()
            && let Err(err) = fs::remove_dir_all(path)
        {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "清理残留 worktree 目录失败"
            );
        }
    }

    fn list_worktree_paths(&self) -> Vec<PathBuf> {
        let Ok(output) = base_git_command(&self.repo_root)
            .args(["worktree", "list", "--porcelain"])
            .output()
        else {
            return Vec::new();
        };
        if !output.status.success() {
            return Vec::new();
        }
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
            .collect()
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
        if has_active || self.touched.load(Ordering::SeqCst) || self.base_dir.exists() {
            self.cleanup_all();
        }
    }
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
/// 返回 `diff_idx -> sorted conflicting files`。
fn detect_wave_overlaps(diffs: &[&WorktreeDiff]) -> BTreeMap<usize, Vec<String>> {
    let mut file_owners: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut dir_owners: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();

    for (idx, diff) in diffs.iter().enumerate() {
        for raw_file in &diff.modified_files {
            file_owners
                .entry(raw_file.clone())
                .or_default()
                .insert(idx);
            for ancestor in path_ancestors(raw_file) {
                dir_owners.entry(ancestor).or_default().insert(idx);
            }
        }
    }

    let mut conflicts: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();

    for (file, owners) in &file_owners {
        if owners.len() > 1 {
            for &idx in owners {
                conflicts.entry(idx).or_default().insert(file.clone());
            }
        }
        if let Some(sub_owners) = dir_owners.get(file)
            && (owners.len() > 1
                || sub_owners.iter().any(|owner| !owners.contains(owner)))
        {
            for &idx in owners {
                conflicts.entry(idx).or_default().insert(file.clone());
            }
            for &sub_idx in sub_owners {
                for sub_file in &diffs[sub_idx].modified_files {
                    if path_has_dir_prefix(sub_file, file) {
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

        // 模拟异常中断（跳过 Drop）后由新实例回收孤儿 worktree
        let orphan_path = {
            let mgr_crash = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
            let wt_orphan = mgr_crash.create_worktree("orphan", &base).expect("orphan");
            let path = wt_orphan.path.clone();
            std::mem::forget(mgr_crash);
            path
        };
        assert!(orphan_path.exists());
        assert_eq!(worktree_count(&repo), 2);

        let mgr_recover = WorktreeManager::detect(&repo, base_dir.clone()).expect("detect");
        mgr_recover.cleanup_all();
        assert!(!orphan_path.exists());
        assert!(!base_dir.exists());
        assert_eq!(worktree_count(&repo), 1);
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
}
