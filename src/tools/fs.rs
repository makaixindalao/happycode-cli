use anyhow::{Context, Result, bail};
use serde::Deserialize;
use similar::TextDiff;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::UNIX_EPOCH;

use crate::project::sha256_hex;

use super::{ToolBox, ensure_writable_target};
use crate::atomic_file;
use crate::memory::MAX_MEMORY_WRITE_BYTES;

/// 单次文件读取与目录列举上限
const MAX_READ_LINES: usize = 400;
const MAX_READ_OUTPUT_BYTES: usize = 24 * 1024;
/// 读入内存的单文件体积硬上限（16 MiB），防止超大日志/二进制文件触发 OOM
const MAX_READ_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_DIR_ENTRIES: usize = 200;
/// `edit_file` 执行回执与审批变更预览的 Diff 行数上限
const MAX_EDIT_DIFF_LINES: usize = 32;
const MAX_PREVIEW_DIFF_LINES: usize = 40;
const MAX_NEW_FILE_PREVIEW_LINES: usize = 25;
/// 单行最多显示多少字符：压缩过的 JSON 之类，一行就可能有上兆
const MAX_DIFF_LINE_CHARS: usize = 300;

#[derive(Deserialize)]
struct ListDirArgs {
    #[serde(default)]
    path: Option<String>,
}

#[derive(Deserialize)]
struct ReadFileArgs {
    path: String,
    #[serde(default)]
    start_line: Option<usize>,
    #[serde(default)]
    end_line: Option<usize>,
    #[serde(default)]
    byte_offset: Option<usize>,
}

#[derive(Deserialize)]
struct WriteFileArgs {
    path: String,
    content: String,
}

#[derive(Debug, Clone, Eq)]
pub(super) struct FileDigest {
    #[allow(dead_code)]
    mtime_nanos: Option<i128>,
    len: u64,
    sha256: String,
}

impl PartialEq for FileDigest {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.sha256 == other.sha256
    }
}

impl FileDigest {
    fn from_metadata_and_bytes(meta: &fs::Metadata, bytes: &[u8]) -> Self {
        Self {
            mtime_nanos: file_mtime_nanos(meta),
            len: bytes.len() as u64,
            sha256: sha256_hex(bytes),
        }
    }
}

/// 线程安全的文件读取摘要跟踪器：按 `(len, sha256)` 拦截读后外部内容篡改（不受 `touch`/`git` 等纯 mtime 变更影响）
#[derive(Debug, Default)]
pub(super) struct FileReadTracker {
    records: Mutex<HashMap<PathBuf, FileDigest>>,
}

impl FileReadTracker {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn record(&self, canonical_path: PathBuf, digest: FileDigest) {
        self.records
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(canonical_path, digest);
    }

    pub(super) fn get(&self, canonical_path: &Path) -> Option<FileDigest> {
        self.records
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(canonical_path)
            .cloned()
    }

    /// 清空全部已记录的 `(mtime_nanos, len, sha256)` 摘要
    pub(super) fn clear(&self) {
        self.records
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    pub(super) fn check_digest(
        &self,
        canonical_path: &Path,
        current: &FileDigest,
        display_path: &str,
    ) -> Result<()> {
        if let Some(expected) = self.get(canonical_path)
            && &expected != current
        {
            bail!(
                "文件 {display_path} 在上次 read_file 读取后已被外部修改，已拒绝覆盖。请先重新调用 read_file 核对最新内容后再编辑。"
            );
        }
        Ok(())
    }
}

fn file_mtime_nanos(meta: &fs::Metadata) -> Option<i128> {
    let mtime = meta.modified().ok()?;
    match mtime.duration_since(UNIX_EPOCH) {
        Ok(d) => Some(d.as_nanos() as i128),
        Err(e) => Some(-(e.duration().as_nanos() as i128)),
    }
}

fn read_file_with_digest(path: &Path) -> Result<(Vec<u8>, FileDigest)> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if meta.len() > MAX_READ_FILE_BYTES {
        bail!(
            "文件体积过大（{} 字节，超过 {} MiB 上限），已拒绝整文件读入内存；请改用 grep 检索关键词，或通过 bash 使用 head/tail/sed 分段查看。",
            meta.len(),
            MAX_READ_FILE_BYTES / (1024 * 1024)
        );
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_READ_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_READ_FILE_BYTES {
        bail!(
            "文件体积超过 {} MiB 上限，已拒绝整文件读入内存；请改用 grep 检索关键词，或通过 bash 使用 head/tail/sed 分段查看。",
            MAX_READ_FILE_BYTES / (1024 * 1024)
        );
    }
    let digest = FileDigest::from_metadata_and_bytes(&meta, &bytes);
    Ok((bytes, digest))
}

fn digest_after_write(path: &Path, bytes: &[u8]) -> Option<FileDigest> {
    let meta = fs::metadata(path).ok()?;
    Some(FileDigest::from_metadata_and_bytes(&meta, bytes))
}

#[derive(Deserialize)]
struct EditFileArgs {
    path: String,
    old_string: String,
    new_string: String,
    #[serde(default)]
    replace_all: bool,
}

enum EditPlan {
    NoChange {
        display_path: String,
    },
    Apply {
        file_path: PathBuf,
        rel_path: String,
        content: String,
        updated: String,
        start_line: usize,
        replaced_count: usize,
        replace_all: bool,
    },
}

impl ToolBox {
    pub(super) fn exec_list_dir(&self, arguments_json: &str) -> Result<String> {
        let args: ListDirArgs = if arguments_json.trim().is_empty() {
            ListDirArgs { path: None }
        } else {
            serde_json::from_str(arguments_json).context("list_dir 参数 JSON 格式无效")?
        };

        let raw_path = args.path.as_deref().unwrap_or(".");
        let Some(dir_path) = self.resolve_safe_list_dir(raw_path)? else {
            return Ok("(空目录，尚无项目记忆)".to_string());
        };

        if !dir_path.is_dir() {
            bail!("目标路径不是目录: {raw_path}");
        }

        let mut entries = Vec::new();
        for item in fs::read_dir(&dir_path).with_context(|| format!("无法读取目录: {raw_path}"))? {
            let entry = item?;
            let name = entry.file_name().to_string_lossy().to_string();
            let metadata = entry.metadata()?;
            let is_dir = metadata.is_dir();
            let size = metadata.len();
            entries.push((is_dir, name, size));
        }

        // 目录排在前面，同类型按名称排序，输出稳定易读
        entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        if entries.is_empty() {
            return Ok("(空目录)".to_string());
        }

        let total = entries.len();
        let mut lines = Vec::new();
        for (is_dir, name, size) in entries.into_iter().take(MAX_DIR_ENTRIES) {
            if is_dir {
                lines.push(format!("[dir]  {name}/"));
            } else {
                lines.push(format!("[file] {name} ({size} B)"));
            }
        }

        if total > MAX_DIR_ENTRIES {
            lines.push(format!(
                "... (目录共 {total} 项，已截断仅显示前 {MAX_DIR_ENTRIES} 项)"
            ));
        }

        Ok(lines.join("\n"))
    }

    pub(super) fn exec_read_file(&self, arguments_json: &str) -> Result<String> {
        let args: ReadFileArgs =
            serde_json::from_str(arguments_json).context("read_file 参数 JSON 格式无效")?;

        let file_path = self.resolve_safe_read_path(&args.path)?;
        if !file_path.is_file() {
            bail!("目标路径不是文件: {}", args.path);
        }

        let (bytes, digest) =
            read_file_with_digest(&file_path).with_context(|| format!("读取文件失败: {}", args.path))?;
        let content = String::from_utf8(bytes)
            .map_err(|_| anyhow::anyhow!("无法读取文件（可能是二进制文件或非 UTF-8 编码）"))?;

        let all_lines: Vec<&str> = content.lines().collect();
        let total_lines = all_lines.len();
        if total_lines == 0 {
            self.read_tracker.record(file_path, digest);
            return Ok("(空文件)".to_string());
        }

        let start = args.start_line.unwrap_or(1).max(1);
        if start > total_lines {
            bail!("文件共 {total_lines} 行，请求的 start_line={start} 超出范围");
        }

        let requested_end = args.end_line.unwrap_or(total_lines).min(total_lines);
        if requested_end < start {
            bail!("end_line ({requested_end}) 不能小于 start_line ({start})");
        }

        let requested_offset = args.byte_offset.unwrap_or(0);
        let first_line = all_lines[start - 1];
        if requested_offset > 0 && requested_offset >= first_line.len() {
            bail!(
                "第 {start} 行共 {} 字节，请求的 byte_offset={requested_offset} 超出范围",
                first_line.len()
            );
        }
        let effective_offset = first_line.floor_char_boundary(requested_offset);

        self.read_tracker.record(file_path, digest);

        let max_end = (start + MAX_READ_LINES - 1).min(requested_end);
        let mut out = String::new();
        let mut last_rendered_line = start - 1;
        let mut truncated_by_bytes = false;

        for line_no in start..=max_end {
            let full_line = all_lines[line_no - 1];
            let (body, line_start_offset, prefix) = if line_no == start && effective_offset > 0 {
                (
                    &full_line[effective_offset..],
                    effective_offset,
                    format!("{line_no:>4} | [offset={effective_offset}] "),
                )
            } else {
                (full_line, 0usize, format!("{line_no:>4} | "))
            };
            let formatted = format!("{prefix}{body}\n");
            if out.len() + formatted.len() > MAX_READ_OUTPUT_BYTES {
                if out.is_empty() {
                    let body_budget = MAX_READ_OUTPUT_BYTES
                        .saturating_sub(prefix.len() + 1)
                        .max(1);
                    let mut cut = body.floor_char_boundary(body_budget.min(body.len()));
                    if cut == 0
                        && let Some(ch) = body.chars().next()
                    {
                        cut = ch.len_utf8();
                    }
                    out.push_str(&prefix);
                    out.push_str(&body[..cut]);
                    out.push('\n');

                    let next_offset = line_start_offset + cut;
                    if next_offset < full_line.len() {
                        if line_no < total_lines {
                            out.push_str(&format!(
                                "... (第 {line_no} 行共 {} 字节，已显示字节 {line_start_offset}..{next_offset}；如需继续读取该行请调用 read_file 并设置 start_line={line_no}, byte_offset={next_offset}；如需跳至下一行请设置 start_line={})",
                                full_line.len(),
                                line_no + 1
                            ));
                        } else {
                            out.push_str(&format!(
                                "... (第 {line_no} 行共 {} 字节，已显示字节 {line_start_offset}..{next_offset}；如需继续读取该行请调用 read_file 并设置 start_line={line_no}, byte_offset={next_offset})",
                                full_line.len()
                            ));
                        }
                        return Ok(out);
                    }
                    last_rendered_line = line_no;
                }
                truncated_by_bytes = true;
                break;
            }
            out.push_str(&formatted);
            last_rendered_line = line_no;
        }

        let truncated_by_lines = max_end < requested_end || last_rendered_line < total_lines;
        if truncated_by_bytes || truncated_by_lines {
            let next_start = last_rendered_line + 1;
            if next_start <= total_lines {
                out.push_str(&format!(
                    "... (已显示第 {start}-{last_rendered_line} 行，文件共 {total_lines} 行；如需继续请调用 read_file 并设置 start_line={next_start})"
                ));
            } else {
                out.push_str(&format!(
                    "... (已达到单次 {MAX_READ_OUTPUT_BYTES} 字节上限，文件共 {total_lines} 行)"
                ));
            }
        }

        Ok(out)
    }

    pub(super) fn exec_write_file(&self, arguments_json: &str) -> Result<String> {
        let args: WriteFileArgs =
            serde_json::from_str(arguments_json).context("write_file 参数 JSON 格式无效")?;

        let file_path = self.resolve_safe_write_path(&args.path)?;
        ensure_writable_target(&file_path, &args.path)?;
        if self.is_in_memory_write_dir(&file_path) && args.content.len() > MAX_MEMORY_WRITE_BYTES {
            bail!(
                "记忆文件超过单文件大小上限（{} 字节），请精炼内容后保存",
                MAX_MEMORY_WRITE_BYTES
            );
        }

        let existed = file_path.exists();
        if existed && file_path.is_dir() {
            bail!("目标路径是目录，无法写入文件: {}", args.path);
        }
        if existed && self.read_tracker.get(&file_path).is_some() {
            let (_bytes, current_digest) = read_file_with_digest(&file_path)
                .with_context(|| format!("读取文件状态失败: {}", args.path))?;
            let display_path = self.display_relative(&file_path);
            self.read_tracker
                .check_digest(&file_path, &current_digest, &display_path)?;
        }

        if let Some(parent) = file_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建父目录失败: {}", parent.display()))?;
        }

        atomic_file::replace(&file_path, args.content.as_bytes())
            .with_context(|| format!("写入文件失败: {}", args.path))?;

        let canonical_path = file_path.canonicalize().unwrap_or_else(|_| file_path.clone());
        if let Some(digest) = digest_after_write(&canonical_path, args.content.as_bytes()) {
            self.read_tracker.record(canonical_path, digest);
        }

        let action = if existed { "覆盖写入" } else { "新建" };
        let line_count = args.content.lines().count();
        let byte_count = args.content.len();
        Ok(format!(
            "已{action} {}（{line_count} 行，{byte_count} 字节）",
            self.display_relative(&file_path)
        ))
    }

    pub(super) fn exec_edit_file(&self, arguments_json: &str) -> Result<String> {
        match self.prepare_edit(arguments_json)? {
            EditPlan::NoChange { display_path } => {
                bail!("没有修改 {display_path}：old_string 与 new_string 完全一致")
            }
            EditPlan::Apply {
                file_path,
                rel_path,
                content,
                updated,
                start_line,
                replaced_count,
                replace_all,
            } => {
                atomic_file::replace(&file_path, updated.as_bytes())
                    .with_context(|| format!("写入文件失败: {rel_path}"))?;

                if let Some(digest) = digest_after_write(&file_path, updated.as_bytes()) {
                    self.read_tracker.record(file_path, digest);
                }

                let preview =
                    build_unified_diff(&content, &updated, &rel_path, MAX_EDIT_DIFF_LINES);
                if replace_all {
                    Ok(format!(
                        "已修改 {rel_path}（替换 {replaced_count} 处，首处从第 {start_line} 行起）：\n{preview}"
                    ))
                } else {
                    Ok(format!(
                        "已修改 {rel_path}（从第 {start_line} 行起）：\n{preview}"
                    ))
                }
            }
        }
    }

    /// 只读预览 `read_file` 将读取的目标范围
    pub(super) fn preview_read_file(&self, arguments_json: &str) -> Option<String> {
        let args: ReadFileArgs = serde_json::from_str(arguments_json).ok()?;
        let path = args.path.trim();
        if path.is_empty() {
            return None;
        }
        let range = match (args.start_line, args.end_line, args.byte_offset) {
            (Some(s), Some(e), Some(o)) if o > 0 => format!("（L{s}-L{e}，offset={o}）"),
            (Some(s), None, Some(o)) if o > 0 => format!("（从 L{s} offset={o} 起）"),
            (None, None, Some(o)) if o > 0 => format!("（L1 offset={o} 起）"),
            (Some(s), Some(e), _) => format!("（L{s}-L{e}）"),
            (Some(s), None, _) => format!("（从 L{s} 起）"),
            (None, Some(e), _) => format!("（至 L{e}）"),
            (None, None, _) => String::new(),
        };
        Some(format!("读取文件：{path}{range}"))
    }

    /// 只读预览 `list_dir` 将列出的目录
    pub(super) fn preview_list_dir(&self, arguments_json: &str) -> Option<String> {
        let args: ListDirArgs = if arguments_json.trim().is_empty() {
            ListDirArgs { path: None }
        } else {
            serde_json::from_str(arguments_json).ok()?
        };
        let path = args.path.as_deref().unwrap_or(".").trim();
        let display = if path.is_empty() { "." } else { path };
        Some(format!("列出目录：{display}"))
    }

    /// 只读预览 `write_file` 将产生的变更（绝不创建父目录或写入磁盘）
    pub(super) fn preview_write_file(&self, arguments_json: &str) -> Option<String> {
        let args: WriteFileArgs = serde_json::from_str(arguments_json).ok()?;
        let file_path = self.resolve_safe_write_path(&args.path).ok()?;
        ensure_writable_target(&file_path, &args.path).ok()?;

        let existed = file_path.exists();
        if existed && file_path.is_dir() {
            return None;
        }

        let rel_path = self.display_relative(&file_path);
        if existed {
            let meta = fs::metadata(&file_path).ok()?;
            if meta.len() > MAX_READ_FILE_BYTES {
                return Some(build_new_file_preview(
                    &args.content,
                    &rel_path,
                    "覆盖超大文件",
                ));
            }
            let bytes = fs::read(&file_path).ok()?;
            match String::from_utf8(bytes) {
                Ok(old_content) => Some(build_unified_diff(
                    &old_content,
                    &args.content,
                    &rel_path,
                    MAX_PREVIEW_DIFF_LINES,
                )),
                Err(_) => Some(build_new_file_preview(
                    &args.content,
                    &rel_path,
                    "覆盖非 UTF-8 文件",
                )),
            }
        } else {
            Some(build_new_file_preview(&args.content, &rel_path, "新建文件"))
        }
    }

    /// 只读预览 `edit_file` 将产生的 Unified Diff（绝不落盘修改）
    pub(super) fn preview_edit_file(&self, arguments_json: &str) -> Option<String> {
        match self.prepare_edit(arguments_json).ok()? {
            EditPlan::NoChange { display_path } => Some(format!("(无内容变更：{display_path})")),
            EditPlan::Apply {
                rel_path,
                content,
                updated,
                ..
            } => Some(build_unified_diff(
                &content,
                &updated,
                &rel_path,
                MAX_PREVIEW_DIFF_LINES,
            )),
        }
    }

    /// 校验参数、安全路径与唯一匹配，并计算更新后的文本（供 `exec_edit_file` 与 `preview_edit_file` 复用）
    fn prepare_edit(&self, arguments_json: &str) -> Result<EditPlan> {
        let args: EditFileArgs =
            serde_json::from_str(arguments_json).context("edit_file 参数 JSON 格式无效")?;

        if args.old_string.is_empty() {
            bail!("old_string 不能为空；如需新建或整体覆写文件请使用 write_file");
        }

        let file_path = self.resolve_safe_write_path(&args.path)?;
        if !file_path.is_file() {
            bail!("目标路径不是文件: {}", args.path);
        }
        ensure_writable_target(&file_path, &args.path)?;

        let rel_path = self.display_relative(&file_path);
        let (bytes, current_digest) =
            read_file_with_digest(&file_path).with_context(|| format!("读取文件失败: {}", args.path))?;
        self.read_tracker
            .check_digest(&file_path, &current_digest, &rel_path)?;

        if args.old_string == args.new_string {
            return Ok(EditPlan::NoChange {
                display_path: args.path,
            });
        }

        let content = String::from_utf8(bytes)
            .map_err(|_| anyhow::anyhow!("无法编辑非 UTF-8 文件: {}", args.path))?;

        // 跨平台换行符兼容：
        // 1. 原文件是 CRLF 而模型给的 old_string 是多行 LF 时，归一化 old_string 后匹配；
        // 2. 只要原文件是 CRLF 且 new_string 含纯 LF（含单行改多行场景），同样归一化为 CRLF 保持换行风格一致。
        let is_crlf = content.contains("\r\n");
        let needle = if !content.contains(&args.old_string)
            && is_crlf
            && !args.old_string.contains("\r\n")
            && args.old_string.contains('\n')
        {
            args.old_string.replace('\n', "\r\n")
        } else {
            args.old_string
        };
        let replacement = if is_crlf
            && !args.new_string.contains("\r\n")
            && args.new_string.contains('\n')
        {
            args.new_string.replace('\n', "\r\n")
        } else {
            args.new_string
        };

        let matches: Vec<(usize, &str)> = content.match_indices(&needle).collect();
        let replaced_count = matches.len();
        if replaced_count == 0 {
            bail!(
                "在 {} 中未找到匹配的 old_string，请先用 read_file 核对准确代码、空行与缩进后再重试。",
                args.path
            );
        }
        if !args.replace_all && replaced_count > 1 {
            bail!(
                "old_string 在 {} 中匹配到 {replaced_count} 处，无法确定要修改哪一处；请补充更多前后上下文行使其唯一匹配，或设置 replace_all=true 替换全部。",
                args.path
            );
        }

        let pos = matches[0].0;
        let updated = if args.replace_all {
            content.replace(&needle, &replacement)
        } else {
            let mut single =
                String::with_capacity(content.len() - needle.len() + replacement.len());
            single.push_str(&content[..pos]);
            single.push_str(&replacement);
            single.push_str(&content[pos + needle.len()..]);
            single
        };

        if self.is_in_memory_write_dir(&file_path) && updated.len() > MAX_MEMORY_WRITE_BYTES {
            bail!(
                "记忆文件超过单文件大小上限（{} 字节），请精炼内容后保存",
                MAX_MEMORY_WRITE_BYTES
            );
        }

        let start_line = content[..pos].matches('\n').count() + 1;

        Ok(EditPlan::Apply {
            file_path,
            rel_path,
            content,
            updated,
            start_line,
            replaced_count,
            replace_all: args.replace_all,
        })
    }
}

/// 基于 `similar::TextDiff` 生成带上下文的 Unified Diff，并按最大行数截断
fn build_unified_diff(old: &str, new: &str, rel_path: &str, max_lines: usize) -> String {
    let diff = TextDiff::from_lines(old, new);
    let raw = diff
        .unified_diff()
        .context_radius(3)
        .header(rel_path, rel_path)
        .to_string();

    let lines: Vec<&str> = raw.lines().collect();
    if lines.is_empty() {
        return format!("(无内容变更：{rel_path})");
    }

    let shown = lines.iter().enumerate().take(max_lines);
    let mut shown: Vec<String> = shown
        .map(|(at, line)| {
            let change = match line.chars().nth(MAX_DIFF_LINE_CHARS) {
                Some(_) => change_start(&lines, at),
                None => 0,
            };
            clip_line(line, change)
        })
        .collect();
    if lines.len() > max_lines {
        shown.push(format!("... (其余 {} 行已省略)", lines.len() - max_lines));
    }
    shown.join("\n")
}

/// 过长的行只显示 `focus`（第几个字符）附近的一段，行首的增删标记保留
fn clip_line(line: &str, focus: usize) -> String {
    const LEAD: usize = 60;
    let total = line.chars().count();
    if total <= MAX_DIFF_LINE_CHARS {
        return line.to_string();
    }
    let start = focus.saturating_sub(LEAD).max(1);
    let part: String = line.chars().skip(start).take(MAX_DIFF_LINE_CHARS).collect();
    let mark = line.chars().next().unwrap_or(' ');
    let before = if start > 1 { "…" } else { "" };
    let after = if start + MAX_DIFF_LINE_CHARS < total { "…" } else { "" };
    format!("{mark}{before}{part}{after} (此行共 {total} 字符，只显示一部分)")
}

/// 被修改的行从第几个字符开始与原来不同。同一处改动里增删的行数相等时逐行对应，
/// 否则与最相似的那一行比较
fn change_start(lines: &[&str], at: usize) -> usize {
    let (this, other) = match lines[at].chars().next() {
        Some('-') => ('-', '+'),
        Some('+') => ('+', '-'),
        _ => return 0,
    };
    let in_change = |line: &&str| line.starts_with(['-', '+', '\\']);
    let start = lines[..at].iter().rposition(|line| !in_change(line)).map_or(0, |at| at + 1);
    let change = || lines[start..].iter().copied().take_while(in_change);
    let shared = |line: &str| {
        let pairs = lines[at].chars().skip(1).zip(line.chars().skip(1));
        pairs.take_while(|(this, that)| this == that).count() + 1
    };
    let mut others = change().filter(|line| line.starts_with(other));
    if change().filter(|line| line.starts_with(this)).count() == others.clone().count() {
        let nth = lines[start..at].iter().filter(|line| line.starts_with(this)).count();
        return others.nth(nth).map_or(0, shared);
    }
    others.map(shared).max().unwrap_or(0)
}

/// 生成新建文件（或覆盖非 UTF-8 文件）时的变更预览
fn build_new_file_preview(content: &str, rel_path: &str, label: &str) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    let mut out = vec![format!("+++ {rel_path} ({label}，共 {total} 行)")];

    for line in lines.iter().take(MAX_NEW_FILE_PREVIEW_LINES) {
        out.push(clip_line(&format!("+ {line}"), 0));
    }

    if total > MAX_NEW_FILE_PREVIEW_LINES {
        let omitted = total - MAX_NEW_FILE_PREVIEW_LINES;
        out.push(format!("... (其余 {omitted} 行已省略)"));
    }

    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_lines_are_shown_around_the_change() {
        let diff = |old: &str, new: &str| build_unified_diff(old, new, "a", 20);
        let long = "x".repeat(800);
        let row = |status: &str, id: u8| format!("{{\"status\":\"{status}\",\"payload\":\"{long}\",\"id\":{id}}}\n");

        let shown = diff(&format!("{long}OLD\n"), &format!("{long}NEW\n"));
        assert!(shown.contains("OLD") && shown.contains("NEW"));
        // 增删的行数不等时，与最相似的一行比较
        let shown = diff(&format!("{long}OLD\n"), &format!("intro\n{long}NEW\n"));
        assert!(shown.contains("OLD") && shown.contains("NEW"));
        // 相邻两行互换状态，各自显示变化的地方
        let old = row("active", 1) + &row("paused", 2);
        let shown = diff(&old, &(row("paused", 1) + &row("active", 2)));
        assert_eq!((shown.matches("active").count(), shown.matches("paused").count()), (2, 2), "{shown}");
    }

    #[test]
    fn file_digest_equality_ignores_mtime_and_detects_content_changes() {
        let a = FileDigest {
            mtime_nanos: Some(1_000),
            len: 5,
            sha256: "abc".to_string(),
        };
        let b = FileDigest {
            mtime_nanos: Some(9_999),
            len: 5,
            sha256: "abc".to_string(),
        };
        let c = FileDigest {
            mtime_nanos: Some(1_000),
            len: 5,
            sha256: "def".to_string(),
        };
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn read_file_with_digest_rejects_oversized_file_before_oom() {
        let path = std::env::temp_dir().join(format!(
            "hac_fs_oversized_{}.bin",
            std::process::id()
        ));
        let file = File::create(&path).unwrap();
        file.set_len(MAX_READ_FILE_BYTES + 1).unwrap();
        drop(file);

        let err = read_file_with_digest(&path).unwrap_err().to_string();
        assert!(err.contains("16 MiB"), "{err}");
        assert!(err.contains("grep"), "{err}");

        let _ = fs::remove_file(&path);
    }
}
