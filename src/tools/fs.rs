use anyhow::{Context, Result, bail};
use serde::Deserialize;
use similar::TextDiff;
use std::fs;
use std::path::PathBuf;

use super::{MAX_OUTPUT_BYTES, ToolBox, ensure_writable_target};

/// 单次文件读取与目录列举上限
const MAX_READ_LINES: usize = 200;
const MAX_DIR_ENTRIES: usize = 200;
/// `edit_file` 执行回执与审批变更预览的 Diff 行数上限
const MAX_EDIT_DIFF_LINES: usize = 32;
const MAX_PREVIEW_DIFF_LINES: usize = 40;
const MAX_NEW_FILE_PREVIEW_LINES: usize = 25;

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
}

#[derive(Deserialize)]
struct WriteFileArgs {
    path: String,
    content: String,
}

#[derive(Deserialize)]
struct EditFileArgs {
    path: String,
    old_string: String,
    new_string: String,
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
        let dir_path = self.resolve_safe_path(raw_path)?;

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

        let bytes = fs::read(&file_path).with_context(|| format!("读取文件失败: {}", args.path))?;
        let content = String::from_utf8(bytes)
            .map_err(|_| anyhow::anyhow!("无法读取文件（可能是二进制文件或非 UTF-8 编码）"))?;

        let all_lines: Vec<&str> = content.lines().collect();
        let total_lines = all_lines.len();
        if total_lines == 0 {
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

        let max_end = (start + MAX_READ_LINES - 1).min(requested_end);
        let mut out = String::new();
        let mut last_rendered_line = start - 1;
        let mut truncated_by_bytes = false;

        for line_no in start..=max_end {
            let formatted = format!("{line_no:>4} | {}\n", all_lines[line_no - 1]);
            if out.len() + formatted.len() > MAX_OUTPUT_BYTES {
                if out.is_empty() {
                    let cut = formatted.floor_char_boundary(MAX_OUTPUT_BYTES);
                    out.push_str(&formatted[..cut]);
                    out.push('\n');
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
                    "... (已达到单次 {MAX_OUTPUT_BYTES} 字节上限，文件共 {total_lines} 行)"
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

        let existed = file_path.exists();
        if existed && file_path.is_dir() {
            bail!("目标路径是目录，无法写入文件: {}", args.path);
        }

        if let Some(parent) = file_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建父目录失败: {}", parent.display()))?;
        }

        fs::write(&file_path, &args.content)
            .with_context(|| format!("写入文件失败: {}", args.path))?;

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
            EditPlan::NoChange { display_path } => Ok(format!(
                "未做修改：{display_path} 的 old_string 与 new_string 完全一致。"
            )),
            EditPlan::Apply {
                file_path,
                rel_path,
                content,
                updated,
                start_line,
            } => {
                fs::write(&file_path, &updated)
                    .with_context(|| format!("写入文件失败: {rel_path}"))?;

                let preview =
                    build_unified_diff(&content, &updated, &rel_path, MAX_EDIT_DIFF_LINES);
                Ok(format!(
                    "已修改 {rel_path}（从第 {start_line} 行起）：\n{preview}"
                ))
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
        let range = match (args.start_line, args.end_line) {
            (Some(s), Some(e)) => format!("（L{s}-L{e}）"),
            (Some(s), None) => format!("（从 L{s} 起）"),
            (None, Some(e)) => format!("（至 L{e}）"),
            (None, None) => String::new(),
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

        let file_path = self.resolve_safe_path(&args.path)?;
        if !file_path.is_file() {
            bail!("目标路径不是文件: {}", args.path);
        }
        ensure_writable_target(&file_path, &args.path)?;

        if args.old_string == args.new_string {
            return Ok(EditPlan::NoChange {
                display_path: args.path,
            });
        }

        let bytes = fs::read(&file_path).with_context(|| format!("读取文件失败: {}", args.path))?;
        let content = String::from_utf8(bytes)
            .map_err(|_| anyhow::anyhow!("无法编辑非 UTF-8 文件: {}", args.path))?;

        // 跨平台换行符兼容：若原文件是 CRLF 而模型传了 LF，自动按原文件换行风格匹配并保留
        let (needle, replacement) = if !content.contains(&args.old_string)
            && content.contains("\r\n")
            && !args.old_string.contains("\r\n")
        {
            (
                args.old_string.replace('\n', "\r\n"),
                args.new_string.replace('\n', "\r\n"),
            )
        } else {
            (args.old_string, args.new_string)
        };

        let matches: Vec<(usize, &str)> = content.match_indices(&needle).collect();
        match matches.len() {
            0 => bail!(
                "在 {} 中未找到匹配的 old_string，请先用 read_file 核对准确代码、空行与缩进后再重试。",
                args.path
            ),
            1 => {}
            n => bail!(
                "old_string 在 {} 中匹配到 {n} 处，无法确定要修改哪一处；请补充更多前后上下文行使其唯一匹配。",
                args.path
            ),
        }

        let pos = matches[0].0;
        let mut updated = String::with_capacity(content.len() - needle.len() + replacement.len());
        updated.push_str(&content[..pos]);
        updated.push_str(&replacement);
        updated.push_str(&content[pos + needle.len()..]);

        let start_line = content[..pos].matches('\n').count() + 1;
        let rel_path = self.display_relative(&file_path);

        Ok(EditPlan::Apply {
            file_path,
            rel_path,
            content,
            updated,
            start_line,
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

    if lines.len() <= max_lines {
        lines.join("\n")
    } else {
        let omitted = lines.len() - max_lines;
        let mut head = lines[..max_lines].join("\n");
        head.push_str(&format!("\n... (其余 {omitted} 行已省略)"));
        head
    }
}

/// 生成新建文件（或覆盖非 UTF-8 文件）时的变更预览
fn build_new_file_preview(content: &str, rel_path: &str, label: &str) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    let mut out = vec![format!("+++ {rel_path} ({label}，共 {total} 行)")];

    for line in lines.iter().take(MAX_NEW_FILE_PREVIEW_LINES) {
        out.push(format!("+ {line}"));
    }

    if total > MAX_NEW_FILE_PREVIEW_LINES {
        let omitted = total - MAX_NEW_FILE_PREVIEW_LINES;
        out.push(format!("... (其余 {omitted} 行已省略)"));
    }

    out.join("\n")
}
