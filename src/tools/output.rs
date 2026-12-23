use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// 单次超大输出归档文件递增序号
static OUTPUT_SEQ: AtomicU64 = AtomicU64::new(1);
/// 头部保留占比（35% 头部 + 65% 尾部，优先保证末尾编译/测试错误完整）
const HEAD_PERCENT: usize = 35;

/// 将超大工具输出按 **Head 35% + Tail 65%** 截断（UTF-8 字符边界与行边界优先对齐）。
///
/// - 当 `content.len() <= max_bytes` 时原样返回，不创建归档文件；
/// - 当超出 `max_bytes` 且提供了 `outputs_dir` 时，原子落盘全文至
///   `<outputs_dir>/<tool_name>_<seq>.log`，并在省略提示中返回归档绝对路径，
///   引导模型按需使用 `read_file` 分段查阅。
#[cfg_attr(not(test), allow(dead_code))]
pub fn format_large_output(
    tool_name: &str,
    content: &str,
    max_bytes: usize,
    outputs_dir: Option<&Path>,
) -> String {
    format_large_output_with_meta(tool_name, content, max_bytes, outputs_dir, None)
}

/// 同 [`format_large_output`]，并允许携带采集不完整说明（如单流超出 2 MiB 上限或管道收尾超时）。
/// 当存在 `capture_note` 时，归档提示会明确标注仅保存部分采集输出，避免误导为“完整输出”。
pub fn format_large_output_with_meta(
    tool_name: &str,
    content: &str,
    max_bytes: usize,
    outputs_dir: Option<&Path>,
    capture_note: Option<&str>,
) -> String {
    if content.len() <= max_bytes {
        return match capture_note {
            Some(note) => format!("{content}\n... [{note}] ..."),
            None => content.to_string(),
        };
    }

    let (head, tail, omitted_bytes, omitted_lines) = split_head_tail(content, max_bytes);
    let saved_path = spill_archive(tool_name, content, outputs_dir);
    let archive_notice = format_archive_notice(saved_path.as_deref(), capture_note);
    let notice = format!(
        "... [已省略中间 {omitted_bytes} 字节（约 {omitted_lines} 行）；{archive_notice}] ..."
    );

    let mut out = String::with_capacity(head.len() + notice.len() + tail.len() + 2);
    out.push_str(head);
    if !head.is_empty() && !head.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&notice);
    if !tail.is_empty() {
        out.push('\n');
        out.push_str(tail);
    }
    out
}

/// 仅对单个文本段执行 Head 35% + Tail 65% 截断（用于双流各自保留尾部的场景）。
pub fn truncate_head_tail(content: &str, max_bytes: usize) -> String {
    if content.len() <= max_bytes {
        return content.to_string();
    }
    let (head, tail, omitted_bytes, omitted_lines) = split_head_tail(content, max_bytes);
    let notice = format!("... [已省略该流中间 {omitted_bytes} 字节（约 {omitted_lines} 行）] ...");
    let mut out = String::with_capacity(head.len() + notice.len() + tail.len() + 2);
    out.push_str(head);
    if !head.is_empty() && !head.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&notice);
    if !tail.is_empty() {
        out.push('\n');
        out.push_str(tail);
    }
    out
}

/// 将采集结果原子落盘至 `outputs_dir`（若提供）；失败时记录告警并返回 `None`。
pub fn spill_archive(
    tool_name: &str,
    content: &str,
    outputs_dir: Option<&Path>,
) -> Option<PathBuf> {
    outputs_dir.and_then(|dir| match spill_output_atomic(dir, tool_name, content) {
        Ok(path) => Some(path),
        Err(err) => {
            tracing::warn!(
                tool = %tool_name,
                dir = %dir.display(),
                error = %err,
                "超大工具输出落盘失败，仅返回 Head+Tail 截断结果"
            );
            None
        }
    })
}

/// 构造统一的归档完整性提示文案（供单流与双流输出共用单一真值源）。
pub fn format_archive_notice(saved_path: Option<&Path>, capture_note: Option<&str>) -> String {
    match (saved_path, capture_note) {
        (Some(path), None) => format!(
            "完整输出已保存至 {}，如需查阅请调用 read_file 分段读取该路径",
            path.display()
        ),
        (Some(path), Some(note)) => format!(
            "部分采集输出（{note}）已保存至 {}，如需查阅请调用 read_file 分段读取该路径",
            path.display()
        ),
        (None, None) => "未落盘完整输出，请缩小命令或搜索范围".to_string(),
        (None, Some(note)) => format!("未落盘采集输出（{note}），请缩小命令或搜索范围"),
    }
}

fn split_head_tail(content: &str, max_bytes: usize) -> (&str, &str, usize, usize) {
    let head_budget = ((max_bytes as u128) * (HEAD_PERCENT as u128) / 100) as usize;
    let tail_budget = max_bytes.saturating_sub(head_budget);

    let head_end = choose_head_end(content, head_budget);
    let tail_start = choose_tail_start(content, head_end, tail_budget);

    let head = &content[..head_end];
    let tail = &content[tail_start..];
    let omitted = &content[head_end..tail_start];
    (head, tail, omitted.len(), count_omitted_lines(omitted))
}

/// 在头部预算内优先对齐到换行符之后（若单行过长则退回到 UTF-8 字符边界）
fn choose_head_end(content: &str, head_budget: usize) -> usize {
    let raw_end = content.floor_char_boundary(head_budget.min(content.len()));
    match content[..raw_end].rfind('\n') {
        Some(pos) if pos + 1 >= raw_end / 2 => pos + 1,
        _ => raw_end,
    }
}

/// 在尾部预算内优先对齐到首个换行符之后，确保尾部报错从完整行首开始展示
fn choose_tail_start(content: &str, head_end: usize, tail_budget: usize) -> usize {
    let min_start = content.len().saturating_sub(tail_budget).max(head_end);
    let raw_start = content.ceil_char_boundary(min_start.min(content.len()));
    let tail_len = content.len().saturating_sub(raw_start);
    let max_skip = tail_len / 2;

    match content[raw_start..].find('\n') {
        Some(rel) if rel <= max_skip && raw_start + rel + 1 < content.len() => raw_start + rel + 1,
        _ => raw_start,
    }
}

fn count_omitted_lines(omitted: &str) -> usize {
    if omitted.is_empty() {
        return 0;
    }
    let newlines = omitted.bytes().filter(|&b| b == b'\n').count();
    if omitted.ends_with('\n') {
        newlines
    } else {
        newlines + 1
    }
}

fn sanitize_tool_name(tool_name: &str) -> String {
    let sanitized: String = tool_name
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || *ch == '_' || *ch == '-')
        .collect();
    if sanitized.is_empty() {
        "tool".to_string()
    } else {
        sanitized
    }
}

/// 原子落盘完整输出至 `<outputs_dir>/<tool_name>_<seq>.log`（避免覆写已有日志与半写脏文件）
fn spill_output_atomic(
    outputs_dir: &Path,
    tool_name: &str,
    content: &str,
) -> std::io::Result<PathBuf> {
    fs::create_dir_all(outputs_dir)?;
    let abs_dir = outputs_dir.canonicalize().unwrap_or_else(|_| {
        if outputs_dir.is_absolute() {
            outputs_dir.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(outputs_dir))
                .unwrap_or_else(|_| outputs_dir.to_path_buf())
        }
    });

    let safe_tool = sanitize_tool_name(tool_name);
    let pid = std::process::id();

    loop {
        let seq = OUTPUT_SEQ.fetch_add(1, Ordering::Relaxed);
        let final_path = abs_dir.join(format!("{safe_tool}_{seq}.log"));
        if final_path.exists() {
            continue;
        }

        let tmp_path = abs_dir.join(format!(".{safe_tool}_{seq}.{pid}.tmp"));
        let mut tmp_file = match OpenOptions::new().write(true).create_new(true).open(&tmp_path) {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        };

        if let Err(err) = tmp_file
            .write_all(content.as_bytes())
            .and_then(|()| tmp_file.sync_all())
        {
            drop(tmp_file);
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        drop(tmp_file);

        // 优先使用 hard_link 实现原子“不覆写”提交；若目标并发抢占则递增 seq 重试
        match fs::hard_link(&tmp_path, &final_path) {
            Ok(()) => {
                let _ = fs::remove_file(&tmp_path);
                return Ok(final_path);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                let _ = fs::remove_file(&tmp_path);
                continue;
            }
            Err(_) => {
                // 个别文件系统不支持 hard_link 时退回原子 rename
                let res = fs::rename(&tmp_path, &final_path);
                if res.is_err() {
                    let _ = fs::remove_file(&tmp_path);
                }
                return res.map(|()| final_path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("hac_output_{label}_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn small_output_is_returned_verbatim_without_spilling() {
        let dir = make_temp_dir("small");
        let text = "exit_code: 0\nhello world";
        let out = format_large_output("bash", text, 1024, Some(&dir));
        assert_eq!(out, text);
        assert!(fs::read_dir(&dir).unwrap().next().is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn large_output_keeps_head_tail_spills_atomically_and_increments_seq() {
        let dir = make_temp_dir("large");
        let mut lines = vec!["HEADER_BEGIN: cargo test".to_string()];
        for i in 1..=200 {
            lines.push(format!("middle filler line {i:03} abcdefghijklmnopqrstuvwxyz"));
        }
        lines.push("error[E0308]: mismatched types at src/main.rs:42".to_string());
        let full = lines.join("\n");

        let first = format_large_output("bash", &full, 1000, Some(&dir));
        assert!(first.contains("HEADER_BEGIN: cargo test"), "{first}");
        assert!(
            first.contains("error[E0308]: mismatched types at src/main.rs:42"),
            "{first}"
        );
        assert!(!first.contains("middle filler line 100"), "{first}");
        assert!(first.contains("read_file"), "{first}");

        // 提取归档路径并验证全文一致、无遗留临时文件、是绝对路径
        let archive_path_str = first
            .split("完整输出已保存至 ")
            .nth(1)
            .and_then(|s| s.split('，').next())
            .expect("省略提示应包含归档路径");
        let archive_path = PathBuf::from(archive_path_str);
        assert!(archive_path.is_absolute());
        assert_eq!(fs::read_to_string(&archive_path).unwrap(), full);
        assert!(archive_path_str.contains("/bash_"));
        assert!(archive_path_str.ends_with(".log"));

        // 确认尾字节占比明显大于头字节占比（35% / 65%）
        let marker_pos = first.find("... [已省略中间").unwrap();
        let head_part = &first[..marker_pos];
        let tail_start = first.find("] ...\n").unwrap() + "] ...\n".len();
        let tail_part = &first[tail_start..];
        assert!(tail_part.len() > head_part.len());

        // 二次调用递增序号，不覆盖首份归档
        let second = format_large_output("bash", &full, 1000, Some(&dir));
        let second_path_str = second
            .split("完整输出已保存至 ")
            .nth(1)
            .and_then(|s| s.split('，').next())
            .unwrap();
        assert_ne!(archive_path_str, second_path_str);

        let entries: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().all(|name| !name.ends_with(".tmp")));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn large_output_with_capture_note_marks_archive_partial() {
        let dir = make_temp_dir("partial");
        let full = "HEAD\n".to_string() + &"filler line 1234567890\n".repeat(40) + "TAIL\n";
        let out = format_large_output_with_meta(
            "bash",
            &full,
            200,
            Some(&dir),
            Some("stdout 超过单流上限，仅保留头尾"),
        );
        assert!(out.contains("部分采集输出（stdout 超过单流上限，仅保留头尾）已保存至"));
        assert!(!out.contains("完整输出已保存至"));

        let small = format_large_output_with_meta(
            "bash",
            "short",
            200,
            Some(&dir),
            Some("stdout 管道收尾超时"),
        );
        assert!(small.contains("stdout 管道收尾超时"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn large_output_respects_utf8_boundaries_and_sanitizes_tool_name() {
        let dir = make_temp_dir("utf8");
        let full = format!(
            "开头中文日志\n{}\n末尾报错信息：类型不匹配",
            "测试行内容🚀".repeat(80)
        );
        let out = format_large_output("../evil/tool", &full, 300, Some(&dir));
        assert!(out.contains("开头中文日志"), "{out}");
        assert!(out.contains("末尾报错信息：类型不匹配"), "{out}");
        assert!(out.contains("eviltool_"), "{out}");

        // 极小预算或无落盘目录也不 panic
        let tiny = format_large_output("bash", &full, 0, None);
        assert!(tiny.contains("未落盘完整输出"));
        let tiny_small = format_large_output("bash", &full, 5, None);
        assert!(tiny_small.contains("已省略中间"));

        fs::remove_dir_all(dir).unwrap();
    }
}
