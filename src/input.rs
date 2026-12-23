//! 交互层：带上下边线与状态栏的输入框、`/` 命令菜单、`Tab`/`Shift+Tab` 权限模式切换、Ctrl+C 双击退出。
//!
//! 上边线属于提示符；下边线、命令菜单与状态栏借 rustyline 的 Hint 画在光标下方，提交时自动擦除。

use rustyline::completion::Completer;
use rustyline::config::BellStyle;
use rustyline::error::ReadlineError;
use rustyline::highlight::{CmdKind, Highlighter};
use rustyline::hint::{Hint, Hinter};
use rustyline::history::{DefaultHistory, SearchDirection};
use rustyline::validate::Validator;
use rustyline::{
    Cmd, ColorMode, CompletionType, ConditionalEventHandler, Config, Context, Editor, Event,
    EventContext, EventHandler, Helper, KeyCode, KeyEvent, Modifiers, Movement, RepeatCount,
};
use std::borrow::Cow;
use std::cell::Cell;
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use unicode_width::UnicodeWidthStr;

use crate::composer::Draft;
use crate::permission::AgentMode;
use crate::status::{StatusInfo, render_status, rule};
use crate::style::{ACCENT_STRONG, MUTED, PROMPT, STRONG, WARNING, fit, pad, paint};

const EXIT_NOTICE: &str = "  再按一次 Ctrl+C 退出";
/// 菜单最多同时显示的命令条数
const MENU_MAX_ROWS: usize = 10;
/// 输入框与状态栏占用的行数，外加给上文留出的最小空间
const RESERVED_ROWS: usize = 8;

pub struct InputBox {
    editor: Editor<InputHelper, DefaultHistory>,
    exit_guard: ExitGuard,
    menu: SharedMenu,
    mode: SharedMode,
    use_color: bool,
}

impl InputBox {
    pub fn new(
        commands: Vec<MenuItem>,
        initial_mode: AgentMode,
        use_color: bool,
    ) -> rustyline::Result<Self> {
        let exit_guard = ExitGuard::default();
        let menu = SharedMenu::new(commands);
        let mode = SharedMode::new(initial_mode);
        let config = Config::builder()
            // 底部内容常驻后，行尾按 → 会被视作「补全 Hint」并响铃，因此关闭铃声
            .bell_style(BellStyle::None)
            // 单个候选直接补全，不进入循环选择
            .completion_type(CompletionType::List)
            // 是否着色由 `use_color` 统一决定；这里只保证 Highlighter 始终生效
            .color_mode(ColorMode::Forced)
            .build();
        let mut editor = Editor::with_config(config)?;
        editor.set_helper(Some(InputHelper {
            footer: None,
            exit_guard: exit_guard.clone(),
            menu: menu.clone(),
            mode: mode.clone(),
            submitted: Cell::new(false),
            use_color,
        }));
        editor.bind_sequence(
            KeyEvent::ctrl('C'),
            EventHandler::Conditional(Box::new(exit_guard.clone())),
        );
        for (code, down) in [(KeyCode::Up, false), (KeyCode::Down, true)] {
            editor.bind_sequence(
                KeyEvent(code, Modifiers::NONE),
                EventHandler::Conditional(Box::new(MenuKey {
                    menu: menu.clone(),
                    down,
                })),
            );
        }
        // Tab：命令菜单关闭时切换 build / plan，命令菜单打开时回退给默认补全
        editor.bind_sequence(
            KeyEvent(KeyCode::Tab, Modifiers::NONE),
            EventHandler::Conditional(Box::new(ModeToggle {
                menu: menu.clone(),
                mode: mode.clone(),
                exit_guard: exit_guard.clone(),
                allow_menu_complete: true,
            })),
        );
        // Shift+Tab（BackTab / Tab+SHIFT）：随时切换 build / plan
        for key in [
            KeyEvent(KeyCode::BackTab, Modifiers::NONE),
            KeyEvent(KeyCode::Tab, Modifiers::SHIFT),
        ] {
            editor.bind_sequence(
                key,
                EventHandler::Conditional(Box::new(ModeToggle {
                    menu: menu.clone(),
                    mode: mode.clone(),
                    exit_guard: exit_guard.clone(),
                    allow_menu_complete: false,
                })),
            );
        }
        Ok(Self {
            editor,
            exit_guard,
            menu,
            mode,
            use_color,
        })
    }

    /// 返回当前输入框状态栏中的权限模式（可能已在输入期间通过 Tab / Shift+Tab 切换）
    pub fn mode(&self) -> AgentMode {
        self.mode.get()
    }

    /// 绘制输入框并读取一行；连按两次 Ctrl+C 与 Ctrl+D 一样返回 `ReadlineError::Eof`
    /// `draft` 是预先填入的内容，如上一轮运行期间没来得及发出的输入
    pub fn read_line(&mut self, status: &StatusInfo, draft: &Draft) -> rustyline::Result<String> {
        self.exit_guard.disarm();
        self.mode.set(status.mode);

        // 输出不是终端时没有宽度可言，退化为普通提示符
        let Some((cols, rows)) = self.editor.dimensions() else {
            return self.editor.readline_with_initial(PROMPT, draft.split());
        };
        let (cols, rows) = (usize::from(cols), usize::from(rows));
        {
            let mut menu = self.menu.lock();
            menu.max_rows = rows.saturating_sub(RESERVED_ROWS).min(MENU_MAX_ROWS);
            let (left, right) = draft.split();
            menu.resubmit = draft.is_resubmit().then(|| format!("{left}{right}"));
        }
        if let Some(helper) = self.editor.helper_mut() {
            helper.submitted.set(false);
            helper.footer = Some(Footer {
                rule: rule(cols, self.use_color),
                status: status.clone(),
                cols,
            });
        }

        let raw = format!("{}\n{PROMPT}", rule(cols, false));
        let styled = format!(
            "{}\n{}",
            rule(cols, self.use_color),
            paint(self.use_color, ACCENT_STRONG, PROMPT)
        );
        let result = self
            .editor
            .readline_with_initial(&(raw, styled), draft.split());

        // 标准输入不是终端时 rustyline 不绘制提示符，也就没有需要修整的内容
        if !io::stdin().is_terminal() {
            return result;
        }
        match result {
            // 没有内容的输入框不留在历史画面里（空行 + 提示符共 2 行）
            Ok(line) if line.is_empty() => {
                emit("\x1b[2A\x1b[J");
                Ok(line)
            }
            Err(ReadlineError::Eof) => {
                emit("\x1b[2A\x1b[J");
                Err(ReadlineError::Eof)
            }
            Ok(line) => Ok(self.resolve_menu_choice(line)),
            Err(err) => Err(err),
        }
    }

    /// 终端是否有足够空间弹出菜单
    pub fn can_show_menu(&mut self) -> bool {
        self.editor
            .dimensions()
            .is_some_and(|(_, rows)| usize::from(rows) > RESERVED_ROWS)
    }

    pub fn set_menu(&mut self, items: Vec<MenuItem>) {
        self.menu.lock().items = items;
    }

    pub fn add_history(&mut self, line: &str) {
        let _ = self.editor.add_history_entry(line);
    }

    /// 菜单打开时按回车，执行选中的命令，并把画面上未输完的前缀改写成完整命令
    fn resolve_menu_choice(&self, line: String) -> String {
        let Some(chosen) = self.menu.lock().current(&line).map(|i| i.command.clone()) else {
            return line;
        };
        if chosen != line {
            let prompt = paint(self.use_color, ACCENT_STRONG, PROMPT);
            let command = paint(self.use_color, STRONG, &chosen);
            emit(&format!("\x1b[1A\r{prompt}{command}\x1b[K\n"));
        }
        chosen
    }
}

fn emit(text: &str) {
    let mut stdout = io::stdout().lock();
    let _ = stdout.write_all(text.as_bytes());
    let _ = stdout.flush();
}

/// Ctrl+C 双击退出状态：首次按下清空输入并给出提示，提示仍在时再次按下才退出
#[derive(Clone, Default)]
struct ExitGuard(Arc<AtomicBool>);

impl ExitGuard {
    fn is_armed(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    fn disarm(&self) {
        self.0.store(false, Ordering::Relaxed);
    }

    fn on_ctrl_c(&self, line: &str) -> Cmd {
        if line.is_empty() && self.is_armed() {
            return Cmd::EndOfFile;
        }
        self.0.store(true, Ordering::Relaxed);
        if line.is_empty() {
            Cmd::Repaint
        } else {
            Cmd::Kill(Movement::WholeBuffer)
        }
    }
}

impl ConditionalEventHandler for ExitGuard {
    fn handle(&self, _: &Event, _: RepeatCount, _: bool, ctx: &EventContext) -> Option<Cmd> {
        Some(self.on_ctrl_c(ctx.line()))
    }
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
struct Menu {
    items: Vec<MenuItem>,
    /// 放回来等待确认的内容：没有改动时不弹菜单，以免回车执行的是补全出来的命令
    resubmit: Option<String>,
    max_rows: usize,
    line: String,
    matches: Vec<usize>,
    selected: usize,
}

impl Menu {
    /// 输入变化时重新过滤；`recalled` 表示该行是用 ↑↓ 翻出的历史，此时不弹菜单以免抢占方向键
    fn update(&mut self, line: &str, recalled: bool) {
        let open = !recalled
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
        if line != self.line {
            self.line = line.to_string();
            self.selected = self
                .matches
                .iter()
                .position(|&i| self.items[i].command == line)
                .or_else(|| self.matches.iter().position(|&i| self.items[i].current))
                .unwrap_or(0);
        }
    }

    /// 菜单针对 `line` 打开时，返回当前选中项
    fn current(&self, line: &str) -> Option<&MenuItem> {
        if line != self.line {
            return None;
        }
        self.matches.get(self.selected).map(|&i| &self.items[i])
    }

    fn step(&mut self, down: bool) {
        let count = self.matches.len();
        if count > 0 {
            self.selected = (self.selected + if down { 1 } else { count - 1 }) % count;
        }
    }

    fn render(&self, cols: usize, use_color: bool) -> Vec<String> {
        // 放不下时滚动显示，保证选中项可见，并注明总数
        let overflow = self.matches.len() > self.max_rows;
        let visible = if overflow {
            self.max_rows.saturating_sub(1).max(1)
        } else {
            self.matches.len()
        };
        let start = (self.selected + 1).saturating_sub(visible);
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
            let position = format!("  {}/{} · ↑↓ 查看更多", self.selected + 1, self.matches.len());
            rows.push(paint(use_color, MUTED, &fit(&position, cols.saturating_sub(1))));
        }
        rows
    }
}

#[derive(Clone)]
struct SharedMenu(Arc<Mutex<Menu>>);

impl SharedMenu {
    fn new(items: Vec<MenuItem>) -> Self {
        Self(Arc::new(Mutex::new(Menu {
            items,
            ..Menu::default()
        })))
    }

    fn lock(&self) -> MutexGuard<'_, Menu> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// 菜单打开时由 ↑↓ 移动选中项，否则保持默认的历史翻阅
struct MenuKey {
    menu: SharedMenu,
    down: bool,
}

impl ConditionalEventHandler for MenuKey {
    fn handle(&self, _: &Event, _: RepeatCount, _: bool, ctx: &EventContext) -> Option<Cmd> {
        let mut menu = self.menu.lock();
        menu.current(ctx.line())?;
        menu.step(self.down);
        Some(Cmd::Repaint)
    }
}

/// 共享权限模式状态：输入框按 Tab / Shift+Tab 时即时翻转并重绘状态栏
#[derive(Clone)]
struct SharedMode(Arc<Mutex<AgentMode>>);

impl SharedMode {
    fn new(mode: AgentMode) -> Self {
        Self(Arc::new(Mutex::new(mode)))
    }

    fn get(&self) -> AgentMode {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set(&self, mode: AgentMode) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = mode;
    }

    fn toggle(&self) -> AgentMode {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = guard.toggle();
        *guard
    }
}

/// Tab / Shift+Tab 切换 `build` / `plan` 权限模式（`/` 命令菜单打开且按普通 Tab 时交给菜单补全）
struct ModeToggle {
    menu: SharedMenu,
    mode: SharedMode,
    exit_guard: ExitGuard,
    allow_menu_complete: bool,
}

impl ModeToggle {
    fn on_toggle(&self, line: &str, pos: usize) -> Option<Cmd> {
        if self.allow_menu_complete
            && pos == line.len()
            && self.menu.lock().current(line).is_some()
        {
            return None;
        }
        self.exit_guard.disarm();
        self.mode.toggle();
        Some(Cmd::Repaint)
    }
}

impl ConditionalEventHandler for ModeToggle {
    fn handle(&self, _: &Event, _: RepeatCount, _: bool, ctx: &EventContext) -> Option<Cmd> {
        self.on_toggle(ctx.line(), ctx.pos())
    }
}

/// 光标下方内容的固定部分
struct Footer {
    rule: String,
    status: StatusInfo,
    cols: usize,
}

/// 仅用于展示的 Hint：`completion` 恒为 `None`，避免行尾按 → 把底部内容写进输入
struct FooterHint(String);

impl Hint for FooterHint {
    fn display(&self) -> &str {
        &self.0
    }

    fn completion(&self) -> Option<&str> {
        None
    }
}

struct InputHelper {
    footer: Option<Footer>,
    exit_guard: ExitGuard,
    menu: SharedMenu,
    mode: SharedMode,
    /// 本行已提交：上边线让位为空行、输入加粗，使历史画面里只留下干净的提问
    submitted: Cell<bool>,
    use_color: bool,
}

impl Hinter for InputHelper {
    type Hint = FooterHint;

    fn hint(&self, line: &str, _pos: usize, ctx: &Context<'_>) -> Option<FooterHint> {
        // 重新开始输入即撤销退出意图，使「提示可见」与「再按即退出」始终一致
        if !line.is_empty() {
            self.exit_guard.disarm();
        }
        let recalled = ctx
            .history()
            .get(ctx.history_index(), SearchDirection::Forward)
            .is_ok_and(|found| found.is_some_and(|entry| entry.entry == line));
        let mut menu = self.menu.lock();
        menu.update(line, recalled);

        let footer = self.footer.as_ref()?;
        // 行首空格不可省：输入恰好占满整行时终端处于「待换行」状态，
        // 需要一个可见字符触发真实换行，光标行号才能与 rustyline 的布局计算一致。
        // 随后的 `ESC[J` 清掉下方内容，避免窗口缩窄、旧内容重排后残留
        let mut text = format!(" \x1b[J\n{}\n", footer.rule);
        let rows = menu.render(footer.cols, self.use_color);
        for row in &rows {
            text.push_str(row);
            text.push('\n');
        }
        // 菜单与状态栏分属两组，空一行隔开
        if !rows.is_empty() {
            text.push('\n');
        }
        if self.exit_guard.is_armed() {
            text.push_str(&paint(self.use_color, WARNING, EXIT_NOTICE));
        } else {
            let mut status = footer.status.clone();
            status.mode = self.mode.get();
            text.push_str(&render_status(&status, footer.cols, self.use_color));
        }
        Some(FooterHint(text))
    }
}

impl Completer for InputHelper {
    type Candidate = String;

    /// Tab 补全为菜单选中的命令，并补一个空格以便继续输入参数
    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<String>)> {
        let menu = self.menu.lock();
        let chosen = menu.current(line).filter(|_| pos == line.len());
        Ok((
            0,
            chosen
                .map(|item| format!("{} ", item.command))
                .into_iter()
                .collect(),
        ))
    }
}

impl Highlighter for InputHelper {
    fn highlight<'l>(&self, line: &'l str, _pos: usize) -> Cow<'l, str> {
        if self.submitted.get() {
            Cow::Owned(paint(self.use_color, STRONG, line))
        } else {
            Cow::Borrowed(line)
        }
    }

    fn highlight_prompt<'b, 's: 'b, 'p: 'b>(
        &'s self,
        prompt: &'p str,
        _default: bool,
    ) -> Cow<'b, str> {
        match prompt.split_once('\n') {
            Some((_, rest)) if self.submitted.get() => Cow::Owned(format!("\n{rest}")),
            _ => Cow::Borrowed(prompt),
        }
    }

    fn highlight_char(&self, _line: &str, _pos: usize, kind: CmdKind) -> bool {
        if kind == CmdKind::ForcedRefresh {
            self.submitted.set(true);
        }
        false
    }
}

impl Validator for InputHelper {}
impl Helper for InputHelper {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::permission::AgentMode;
    use crate::status::sample_status;
    use rustyline::history::History;

    fn menu_with(max_rows: usize) -> Menu {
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

    fn helper(exit_guard: ExitGuard, menu: Menu) -> InputHelper {
        InputHelper {
            footer: Some(Footer {
                rule: rule(80, false),
                status: sample_status(AgentMode::Build),
                cols: 80,
            }),
            exit_guard,
            menu: SharedMenu(Arc::new(Mutex::new(menu))),
            mode: SharedMode::new(AgentMode::Build),
            submitted: Cell::new(false),
            use_color: false,
        }
    }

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
    fn tab_toggles_mode_when_menu_closed_and_yields_to_menu_when_open() {
        let exit_guard = ExitGuard::default();
        let helper = helper(exit_guard.clone(), menu_with(10));
        let tab = ModeToggle {
            menu: helper.menu.clone(),
            mode: helper.mode.clone(),
            exit_guard: exit_guard.clone(),
            allow_menu_complete: true,
        };
        let shift_tab = ModeToggle {
            menu: helper.menu.clone(),
            mode: helper.mode.clone(),
            exit_guard: exit_guard.clone(),
            allow_menu_complete: false,
        };

        let history = DefaultHistory::new();
        let ctx = Context::new(&history);
        let shown = |line: &str| helper.hint(line, line.len(), &ctx).unwrap().0;

        assert!(shown("").contains("build"));

        // 空行按 Tab 切到 plan，状态栏实时刷新；同时取消退出警戒
        exit_guard.on_ctrl_c("");
        assert_eq!(tab.on_toggle("", 0), Some(Cmd::Repaint));
        assert_eq!(helper.mode.get(), AgentMode::Plan);
        assert!(shown("").contains("plan 规划"));

        // `/` 菜单打开时，普通 Tab 让位给命令补全，不切换模式；Shift+Tab 仍可直接切换
        let _ = shown("/mo");
        assert_eq!(tab.on_toggle("/mo", 3), None);
        assert_eq!(helper.mode.get(), AgentMode::Plan);
        assert_eq!(shift_tab.on_toggle("/mo", 3), Some(Cmd::Repaint));
        assert_eq!(helper.mode.get(), AgentMode::Build);
    }

    #[test]
    fn ctrl_c_clears_input_first_and_exits_on_second_press() {
        let guard = ExitGuard::default();
        assert_eq!(guard.on_ctrl_c("草稿"), Cmd::Kill(Movement::WholeBuffer));
        assert_eq!(guard.on_ctrl_c(""), Cmd::EndOfFile);

        guard.disarm();
        assert_eq!(guard.on_ctrl_c(""), Cmd::Repaint);
        assert_eq!(guard.on_ctrl_c(""), Cmd::EndOfFile);
    }

    #[test]
    fn typing_cancels_pending_exit_and_restores_status() {
        let exit_guard = ExitGuard::default();
        let helper = helper(exit_guard.clone(), menu_with(10));
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);
        let shown = |line: &str| helper.hint(line, line.len(), &ctx).unwrap().0;

        assert!(shown("").contains("deepseek-v4-pro"));
        exit_guard.on_ctrl_c("");
        assert!(shown("").contains(EXIT_NOTICE));
        assert!(shown("a").contains("deepseek-v4-pro"));
        assert!(shown("").contains("deepseek-v4-pro"));
        assert_eq!(exit_guard.on_ctrl_c(""), Cmd::Repaint);
        assert!(FooterHint(shown("")).completion().is_none());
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

    #[test]
    fn recalled_history_does_not_open_the_menu() {
        let helper = helper(ExitGuard::default(), menu_with(10));
        let mut history = DefaultHistory::new();
        history.add("/help").unwrap();
        let typing = Context::new(&history);
        assert!(helper.hint("/help", 5, &typing).unwrap().0.contains("❯ /help"));
        let (_, completed) = helper.complete("/help", 5, &typing).unwrap();
        assert_eq!(completed, ["/help "]);
    }

    #[test]
    fn submitted_line_replaces_the_rule_with_a_blank_row() {
        let helper = helper(ExitGuard::default(), menu_with(10));
        assert_eq!(helper.highlight_prompt("──\n❯ ", true), "──\n❯ ");
        helper.highlight_char("hi", 2, CmdKind::ForcedRefresh);
        assert_eq!(helper.highlight_prompt("──\n❯ ", true), "\n❯ ");
    }
}
