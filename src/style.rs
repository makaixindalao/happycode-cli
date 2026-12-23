//! 交互层公共基础：语义化配色角色，以及按终端显示宽度处理文本的工具函数。
//!
//! 只使用 16 色 ANSI 与粗细变化，由用户自己的终端主题决定具体色值，深浅背景都可读；
//! 每种状态都同时带有文字或符号，不单靠颜色区分。

use regex::Regex;
use std::env;
use std::path::Path;
use std::sync::LazyLock;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// 焦点：提示符、运行中的转圈、菜单选中项、非默认模式
pub const ACCENT: &str = "\x1b[36m";
pub const ACCENT_STRONG: &str = "\x1b[1;36m";
/// 行内代码等字面量
pub const CODE: &str = "\x1b[36m";
/// 主次层级：名称与标题加粗，元信息与工具输出弱化
pub const STRONG: &str = "\x1b[1m";
pub const MUTED: &str = "\x1b[2m";
/// 结果状态
pub const SUCCESS: &str = "\x1b[32m";
pub const WARNING: &str = "\x1b[33m";
pub const DANGER: &str = "\x1b[31m";
pub const RESET: &str = "\x1b[0m";

/// 输入行提示符，输入框与运行底栏共用
pub const PROMPT: &str = "❯ ";

pub fn paint(use_color: bool, role: &str, text: &str) -> String {
    if use_color && !text.is_empty() {
        format!("{role}{text}{RESET}")
    } else {
        text.to_string()
    }
}

/// 压成单行并截断到不超过 `max_cols` 列，截断处以 `…` 结尾
pub fn fit(text: &str, max_cols: usize) -> String {
    let line = strip_control(text).replace('\n', " ⏎ ").replace('\t', "  ");
    if line.width() <= max_cols {
        return line;
    }
    let mut out = String::new();
    let mut used = 0;
    for ch in line.chars() {
        let width = ch.width().unwrap_or(0);
        if used + width + 1 > max_cols {
            break;
        }
        used += width;
        out.push(ch);
    }
    if max_cols > 0 {
        out.push('…');
    }
    out
}

/// 右侧补空格到 `cols` 列（中文按 2 列计）
pub fn pad(text: &str, cols: usize) -> String {
    format!("{text}{}", " ".repeat(cols.saturating_sub(text.width())))
}

/// 去掉外部文本（模型输出、文件内容、命令输出）里的 ANSI 序列与控制字符，保留换行和制表符，
/// 避免它们移动光标、改写底栏或伪造界面
pub fn strip_control(text: &str) -> String {
    static CONTROL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|[\x00-\x08\x0b-\x1f\x7f-\x{9f}]")
            .expect("内置正则应有效")
    });
    CONTROL.replace_all(text, "").into_owned()
}

/// 将 Token 数量格式化为紧凑可读字符串（如 `1.2k`、`100k`、`1.05M`）
pub fn format_tokens(n: u64) -> String {
    let trim = |s: String| s.trim_end_matches('0').trim_end_matches('.').to_string();
    if n >= 1_000_000 {
        format!("{}M", trim(format!("{:.2}", n as f64 / 1_000_000.0)))
    } else if n >= 1_000 {
        format!("{}k", trim(format!("{:.1}", n as f64 / 1_000.0)))
    } else {
        n.to_string()
    }
}

/// 将耗时格式化为 `0.8s` / `12s` / `2m 05s`
pub fn format_elapsed(ms: u64) -> String {
    match ms / 1000 {
        0..10 => format!("{:.1}s", ms as f64 / 1000.0),
        secs @ 10..60 => format!("{secs}s"),
        secs => format!("{}m {:02}s", secs / 60, secs % 60),
    }
}

/// 将用户主目录前缀折叠为 `~`，降低长路径视觉噪音
pub fn shorten_home(path: &Path) -> String {
    if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        let home_path = Path::new(&home);
        if let Ok(rel) = path.strip_prefix(home_path) {
            if rel.as_os_str().is_empty() {
                return "~".to_string();
            }
            return format!("~/{}", rel.display());
        }
    }
    path.display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_truncates_by_display_width() {
        assert_eq!(fit("cargo test", 10), "cargo test");
        assert_eq!(fit("cargo test", 6), "cargo…");
        assert_eq!(fit("检查错误处理", 7), "检查错…");
        assert_eq!(fit("a\nb", 10), "a ⏎ b");
        for cols in 0..14 {
            assert!(fit("检查 error 处理", cols).width() <= cols, "{cols}");
        }
        assert_eq!(pad("模式", 6), "模式  ");
    }

    #[test]
    fn strip_control_removes_escapes_but_keeps_layout() {
        assert_eq!(
            strip_control("\x1b[31mred\x1b[0m\tok\r\n\x1b]0;title\x07\x1b[2Jend"),
            "red\tok\nend"
        );
    }

    #[test]
    fn numbers_are_compact() {
        assert_eq!(format_tokens(42), "42");
        assert_eq!(format_tokens(1_500), "1.5k");
        assert_eq!(format_tokens(100_000), "100k");
        assert_eq!(format_tokens(1_000_000), "1M");
        assert_eq!(format_tokens(1_250_000), "1.25M");
        assert_eq!(format_elapsed(840), "0.8s");
        assert_eq!(format_elapsed(12_400), "12s");
        assert_eq!(format_elapsed(125_000), "2m 05s");
    }
}
