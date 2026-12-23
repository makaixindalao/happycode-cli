//! 交互层：输入框与运行底栏共用的边线和状态栏，保证两种状态下外观与位置一致。

use std::path::PathBuf;
use unicode_width::UnicodeWidthStr;

use crate::permission::AgentMode;
use crate::style::{
    ACCENT, DANGER, MUTED, STRONG, WARNING, format_tokens, paint, shorten_home,
};

/// 状态栏的渲染数据
#[derive(Debug, Clone)]
pub struct StatusInfo {
    pub model: String,
    pub reasoning_effort: Option<String>,
    pub used_tokens: u64,
    pub context_window: u64,
    pub mode: AgentMode,
    pub work_dir: PathBuf,
}

/// 横贯终端的边线
pub fn rule(cols: usize, use_color: bool) -> String {
    paint(use_color, MUTED, &"─".repeat(cols))
}

/// 渲染状态栏；宽度不足时从右往左整段舍弃，保证不折行
pub fn render_status(info: &StatusInfo, cols: usize, use_color: bool) -> String {
    let pct = info
        .used_tokens
        .saturating_mul(100)
        .checked_div(info.context_window)
        .unwrap_or(0);
    let (mode_role, mode) = match info.mode {
        AgentMode::Build => (MUTED, "build"),
        AgentMode::Plan => (ACCENT, "plan 规划"),
    };
    let segments = [
        (STRONG, info.model.clone()),
        (
            MUTED,
            format!("思考 {}", info.reasoning_effort.as_deref().unwrap_or("默认")),
        ),
        (
            usage_role(pct),
            format!(
                "上下文 {}/{} ({pct}%)",
                format_tokens(info.used_tokens),
                format_tokens(info.context_window)
            ),
        ),
        (mode_role, mode.to_string()),
        (MUTED, shorten_home(&info.work_dir)),
    ];

    let separator = paint(use_color, MUTED, " · ");
    let mut out = String::new();
    let mut used = 0;
    for (role, text) in segments {
        let (lead, lead_width) = if out.is_empty() {
            ("  ", 2)
        } else {
            (separator.as_str(), 3)
        };
        used += lead_width + text.width();
        if used > cols {
            break;
        }
        out.push_str(lead);
        out.push_str(&paint(use_color, role, &text));
    }
    out
}

/// 上下文占用配色：60% 起警告，80% 起危险，与两级自动压缩水位一致
fn usage_role(pct: u64) -> &'static str {
    match pct {
        80.. => DANGER,
        60.. => WARNING,
        _ => MUTED,
    }
}

#[cfg(test)]
pub fn sample_status(mode: AgentMode) -> StatusInfo {
    StatusInfo {
        model: "deepseek-v4-pro".to_string(),
        reasoning_effort: Some("high".to_string()),
        used_tokens: 12_300,
        context_window: 100_000,
        mode,
        work_dir: PathBuf::from("/srv/demo"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shows_all_fields_and_defaults() {
        assert_eq!(
            render_status(&sample_status(AgentMode::Plan), 120, false),
            "  deepseek-v4-pro · 思考 high · 上下文 12.3k/100k (12%) · plan 规划 · /srv/demo"
        );
        assert_eq!(
            render_status(&sample_status(AgentMode::Build), 120, false),
            "  deepseek-v4-pro · 思考 high · 上下文 12.3k/100k (12%) · build · /srv/demo"
        );

        let unset = StatusInfo {
            reasoning_effort: None,
            context_window: 0,
            ..sample_status(AgentMode::Build)
        };
        let line = render_status(&unset, 120, false);
        assert!(line.contains("思考 默认") && line.contains("(0%)"), "{line}");
    }

    #[test]
    fn drops_trailing_segments_to_fit_width() {
        let info = sample_status(AgentMode::Build);
        let full = render_status(&info, 200, false);
        for cols in 0..=full.width() {
            let line = render_status(&info, cols, false);
            assert!(line.width() <= cols, "{cols}: {line}");
            assert!(full.starts_with(&line));
        }
        assert_eq!(render_status(&info, full.width(), false), full);
        assert_eq!(
            render_status(&info, 40, false),
            "  deepseek-v4-pro · 思考 high"
        );
    }

    #[test]
    fn colors_context_by_usage() {
        let at = |used_tokens| {
            let info = StatusInfo {
                used_tokens,
                ..sample_status(AgentMode::Build)
            };
            render_status(&info, 120, true)
        };
        assert!(at(10_000).contains("\x1b[2m上下文"));
        assert!(at(60_000).contains("\x1b[33m上下文"));
        assert!(at(80_000).contains("\x1b[31m上下文"));
    }
}
