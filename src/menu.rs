//! 交互层：`/` 命令菜单的过滤、选择与绘制。空闲时的输入框与模型运行期间的底栏共用同一份菜单，
//! 保证两种状态下的候选、按键与外观一致。

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use unicode_width::UnicodeWidthStr;

use crate::style::{ACCENT_STRONG, MUTED, fit, pad, paint};

/// 菜单最多同时显示的条数
pub const MENU_MAX_ROWS: usize = 10;

/// 计算滚动窗口起点、可见行数及是否溢出
pub fn window_range(total: usize, selected: usize, max_rows: usize) -> (usize, usize, bool) {
    let overflow = total > max_rows;
    let visible = if overflow {
        max_rows.saturating_sub(1).max(1)
    } else {
        total
    };
    let start = (selected + 1).saturating_sub(visible);
    (start, visible, overflow)
}

/// 命令菜单的一项
#[derive(Debug, Clone)]
pub struct MenuItem {
    /// 含开头的 `/`；带空格的是某条命令的选项，输入到空格之后才列出
    pub command: String,
    pub summary: String,
    /// 是否为当前生效的选项；菜单打开时默认停在它上面
    pub current: bool,
}

/// 输入 `/` 时弹出的命令菜单，按前缀过滤
#[derive(Default)]
pub struct Menu {
    pub items: Vec<MenuItem>,
    /// 放回来等待确认的内容：没有改动时不弹菜单，以免回车执行的是补全出来的命令
    pub resubmit: Option<String>,
    /// 屏幕上能给菜单的行数；为 0 时不弹出，回车与方向键也就不会作用于看不见的菜单
    pub max_rows: usize,
    line: String,
    matches: Vec<usize>,
    selected: usize,
}

impl Menu {
    /// 输入变化时重新过滤；`recalled` 表示该行是用 ↑↓ 翻出的历史，此时不弹菜单以免抢占方向键
    pub fn update(&mut self, line: &str, recalled: bool) {
        let same_line_open = line == self.line && !self.matches.is_empty();
        // 若同一输入行上菜单已因搜索退出等交互而展示，后续重绘不再被历史行抑制误关闭；
        // 提交后被退回等待确认的内容也不自动弹菜单
        let open = (!recalled || same_line_open)
            && self.resubmit.as_deref() != Some(line)
            && self.max_rows > 0
            && line.starts_with('/');
        self.matches = if open {
            (0..self.items.len())
                .filter(|&i| {
                    let command = &self.items[i].command;
                    command.starts_with(line) && command.contains(' ') == line.contains(' ')
                })
                .collect()
        } else {
            Vec::new()
        };
        if !same_line_open {
            self.line = line.to_string();
            self.selected = self
                .matches
                .iter()
                .position(|&i| self.items[i].command == line)
                .or_else(|| self.matches.iter().position(|&i| self.items[i].current))
                .unwrap_or(0);
        }
        // 候选可能在输入不变时减少（如切换模型后思考等级变少）
        self.selected = self.selected.min(self.matches.len().saturating_sub(1));
    }

    /// 菜单针对 `line` 打开时，返回当前选中项
    pub fn current(&self, line: &str) -> Option<&MenuItem> {
        if line != self.line {
            return None;
        }
        self.matches.get(self.selected).map(|&i| &self.items[i])
    }

    pub fn step(&mut self, down: bool) {
        let count = self.matches.len();
        if count > 0 {
            self.selected = (self.selected + if down { 1 } else { count - 1 }) % count;
        }
    }

    pub fn render(&self, cols: usize, use_color: bool) -> Vec<String> {
        // 放不下时滚动显示，保证选中项可见，并注明总数
        let (start, visible, overflow) =
            window_range(self.matches.len(), self.selected, self.max_rows);
        let name_cols = self
            .matches
            .iter()
            .map(|&i| self.items[i].command.width())
            .max()
            .unwrap_or(0)
            .min(cols / 2)
            .min(cols.saturating_sub(5));

        let mut rows: Vec<String> = self
            .matches
            .iter()
            .enumerate()
            .skip(start)
            .take(visible)
            .map(|(at, &i)| {
                let item = &self.items[i];
                let name = pad(&fit(&item.command, name_cols), name_cols);
                // 选中标记、名称间距与行尾各留出空间，保证不折行
                let summary = fit(&item.summary, cols.saturating_sub(name_cols + 5));
                if at == self.selected {
                    let name = paint(use_color, ACCENT_STRONG, &format!("❯ {name}"));
                    format!("{name}  {summary}")
                } else {
                    format!("  {name}  {}", paint(use_color, MUTED, &summary))
                }
            })
            .collect();
        if overflow && self.max_rows > 1 {
            let position = format!(
                "  {}/{} · ↑↓ 查看更多",
                self.selected + 1,
                self.matches.len()
            );
            rows.push(paint(use_color, MUTED, &fit(&position, cols.saturating_sub(1))));
        }
        rows
    }
}

/// 可克隆的菜单句柄。空闲输入框与运行底栏共用一份，草稿在两者之间交接时选中项不变
#[derive(Clone, Default)]
pub struct SharedMenu(Arc<Mutex<Menu>>);

impl SharedMenu {
    #[cfg(test)]
    pub fn new(menu: Menu) -> Self {
        Self(Arc::new(Mutex::new(menu)))
    }

    pub fn set_items(&self, items: Vec<MenuItem>) {
        self.lock().items = items;
    }

    pub fn lock(&self) -> MutexGuard<'_, Menu> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
pub fn menu_with(max_rows: usize) -> Menu {
    let items = ["/help", "/model", "/mode", "/compact", "/clear"]
        .map(|command| MenuItem {
            command: command.to_string(),
            summary: "说明".to_string(),
            current: false,
        })
        .to_vec();
    Menu {
        items,
        max_rows,
        ..Menu::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_options_are_listed_only_after_the_space() {
        let items = ["/config", "/config send now", "/config send queue"]
            .map(|command| MenuItem {
                command: command.into(),
                summary: String::new(),
                current: false,
            })
            .to_vec();
        let mut menu = Menu {
            items,
            max_rows: 10,
            ..Menu::default()
        };
        for (line, count) in [("/con", 1), ("/config", 1), ("/config ", 2), ("/config send q", 1), ("/config x", 0)] {
            menu.update(line, false);
            assert_eq!(menu.matches.len(), count, "{line}");
        }

        // 选项菜单默认停在当前生效的一项，直接回车不会误改
        menu.items[2].current = true;
        menu.update("/config ", false);
        assert_eq!(menu.current("/config ").unwrap().command, "/config send queue");
    }

    #[test]
    fn menu_filters_by_prefix_and_wraps_selection() {
        let mut menu = menu_with(10);
        let chosen = |menu: &Menu, line: &str| menu.current(line).map(|i| i.command.clone());

        menu.update("/", false);
        assert_eq!(menu.matches.len(), 5);
        assert_eq!(chosen(&menu, "/").as_deref(), Some("/help"));
        menu.step(false);
        assert_eq!(chosen(&menu, "/").as_deref(), Some("/clear"));
        menu.step(true);
        assert_eq!(chosen(&menu, "/").as_deref(), Some("/help"));

        // 重绘不改变选中项；完整输入的命令优先于同前缀的其他命令
        menu.step(true);
        menu.update("/", false);
        assert_eq!(chosen(&menu, "/").as_deref(), Some("/model"));
        menu.update("/mode", false);
        assert_eq!(chosen(&menu, "/mode").as_deref(), Some("/mode"));

        // 进入参数、普通文本、绝对路径或翻阅历史时关闭
        for (line, recalled) in [("/mode ", false), ("hi", false), ("/usr", false), ("/help", true)] {
            menu.update(line, recalled);
            assert_eq!(chosen(&menu, line), None, "{line}");
        }
    }

    #[test]
    fn menu_scrolls_to_selection_and_never_wraps() {
        let mut menu = menu_with(3);
        menu.update("/", false);
        menu.step(false);
        let rows = menu.render(40, false);
        assert_eq!(rows.len(), 3);
        assert!(rows[1].starts_with("❯ /clear"), "{rows:?}");
        assert!(rows[2].contains("5/5"));
        for cols in 8..60 {
            for row in menu.render(cols, false) {
                assert!(row.width() < cols, "{cols}: {row}");
            }
        }
    }

    #[test]
    fn returned_text_is_not_completed_until_edited() {
        let mut menu = menu_with(8);
        menu.resubmit = Some("/mod".to_string());
        menu.update("/mod", false);
        assert!(menu.current("/mod").is_none());
        menu.update("/mode", false);
        assert!(menu.current("/mode").is_some());
    }
}
