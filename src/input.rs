//! 交互层：带上下边线与状态栏的输入框、`/` 命令菜单、`@path` 文件引用补全、
//! `Tab`/`Shift+Tab` 权限模式切换、多行输入与 `$EDITOR`、通用终端选择器、Ctrl+C 双击退出。
//!
//! 上边线属于提示符；下边线、菜单与状态栏借 rustyline 的 Hint 画在光标下方，提交时自动擦除。

use ignore::WalkBuilder;
use rustyline::completion::Completer;
use rustyline::config::BellStyle;
use rustyline::error::ReadlineError;
use rustyline::highlight::{CmdKind, Highlighter};
use rustyline::hint::{Hint, Hinter};
use rustyline::history::{DefaultHistory, SearchDirection};
use rustyline::line_buffer::LineBuffer;
use rustyline::validate::Validator;
use rustyline::{
    At, Changeset, Cmd, ColorMode, CompletionType, ConditionalEventHandler, Config, Context,
    Editor, Event, EventContext, EventHandler, Helper, KeyCode, KeyEvent, Modifiers, Movement,
    RepeatCount, Word,
};
use std::borrow::Cow;
use std::cell::Cell;
use std::cmp::Reverse;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::composer::Draft;
use crate::permission::AgentMode;
use crate::status::{StatusInfo, render_status, rule};
use crate::style::{ACCENT_STRONG, MUTED, PROMPT, STRONG, WARNING, fit, pad, paint};

const EXIT_NOTICE: &str = "  再按一次 Ctrl+C 退出";
/// 菜单最多同时显示的条数
const MENU_MAX_ROWS: usize = 10;
/// `@path` 索引最多缓存的相对路径数量，避免误入超大目录时卡顿
const MAX_INDEX_FILES: usize = 20_000;
/// `@path` 模糊检索保留的候选上限，支持 ↑↓ 滚动浏览
const MAX_FILE_MATCHES: usize = 100;
/// 输入框与状态栏占用的行数，外加给上文留出的最小空间
const RESERVED_ROWS: usize = 8;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

pub struct InputBox {
    editor: Editor<InputHelper, DefaultHistory>,
    exit_guard: ExitGuard,
    open_editor: EditorTrigger,
    inserting_newline: Arc<AtomicBool>,
    non_default_prompt: Arc<AtomicBool>,
    search_exit_move: SharedSearchExitMove,
    pending_move: SharedCursorMove,
    menu: SharedMenu,
    file_menu: SharedFileMenu,
    file_index: SharedFileIndex,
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
        let open_editor = EditorTrigger::default();
        let inserting_newline = Arc::new(AtomicBool::new(false));
        let non_default_prompt = Arc::new(AtomicBool::new(false));
        let search_exit_move = SharedSearchExitMove::default();
        let pending_move = SharedCursorMove::default();
        let menu = SharedMenu::new(commands);
        let file_menu = SharedFileMenu::default();
        let file_index = SharedFileIndex::lazy_cwd();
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
            open_editor: open_editor.clone(),
            inserting_newline: inserting_newline.clone(),
            non_default_prompt: non_default_prompt.clone(),
            search_exit_move: search_exit_move.clone(),
            pending_move: pending_move.clone(),
            menu: menu.clone(),
            file_menu: file_menu.clone(),
            file_index: file_index.clone(),
            mode: mode.clone(),
            submitted: Cell::new(false),
            use_color,
        }));
        editor.bind_sequence(
            KeyEvent::ctrl('C'),
            EventHandler::Conditional(Box::new(exit_guard.clone())),
        );
        // Ctrl+J 与 Alt+Enter（含发送 ESC LF 的终端）插入换行而不提交，且不误标为已提交
        for key in [
            KeyEvent::ctrl('J'),
            KeyEvent(KeyCode::Enter, Modifiers::ALT),
            KeyEvent(KeyCode::Char('J'), Modifiers::CTRL | Modifiers::ALT),
        ] {
            editor.bind_sequence(
                key,
                EventHandler::Conditional(Box::new(NewlineKey {
                    inserting_newline: inserting_newline.clone(),
                    search_exit_move: search_exit_move.clone(),
                })),
            );
        }
        // Ctrl+G 唤起外部编辑器编辑多行文本并回填（非 TTY 时安全忽略）
        editor.bind_sequence(
            KeyEvent::ctrl('G'),
            EventHandler::Conditional(Box::new(ExternalEditorKey {
                exit_guard: exit_guard.clone(),
                open_editor: open_editor.clone(),
            })),
        );
        // Enter：优先交回 / 命令菜单提交；@path 菜单已展示时插入补全；行尾反斜杠时续行
        editor.bind_sequence(
            KeyEvent(KeyCode::Enter, Modifiers::NONE),
            EventHandler::Conditional(Box::new(EnterKey {
                menu: menu.clone(),
                file_menu: file_menu.clone(),
                search_exit_move: search_exit_move.clone(),
                pending_move: pending_move.clone(),
                non_default_prompt: non_default_prompt.clone(),
            })),
        );
        // 含 `@` 或 `@path` 菜单打开时，光标移动后强制刷新 Hint，避免菜单状态滞后
        for (key, kind) in [
            (KeyEvent(KeyCode::Left, Modifiers::NONE), CursorMove::Backward),
            (KeyEvent::ctrl('B'), CursorMove::Backward),
            (KeyEvent(KeyCode::Right, Modifiers::NONE), CursorMove::Forward),
            (KeyEvent::ctrl('F'), CursorMove::Forward),
            (KeyEvent(KeyCode::Home, Modifiers::NONE), CursorMove::Home),
            (KeyEvent::ctrl('A'), CursorMove::Home),
            (KeyEvent(KeyCode::End, Modifiers::NONE), CursorMove::End),
            (KeyEvent::ctrl('E'), CursorMove::End),
            (KeyEvent::alt('b'), CursorMove::PrevWord),
            (KeyEvent::alt('B'), CursorMove::PrevWord),
            (KeyEvent(KeyCode::Left, Modifiers::ALT), CursorMove::PrevWord),
            (KeyEvent(KeyCode::Left, Modifiers::CTRL), CursorMove::PrevWord),
            (KeyEvent::alt('f'), CursorMove::NextWord),
            (KeyEvent::alt('F'), CursorMove::NextWord),
            (KeyEvent(KeyCode::Right, Modifiers::ALT), CursorMove::NextWord),
            (KeyEvent(KeyCode::Right, Modifiers::CTRL), CursorMove::NextWord),
        ] {
            editor.bind_sequence(
                key,
                EventHandler::Conditional(Box::new(CursorMoveKey {
                    file_menu: file_menu.clone(),
                    search_exit_move: search_exit_move.clone(),
                    pending_move: pending_move.clone(),
                    non_default_prompt: non_default_prompt.clone(),
                    kind,
                })),
            );
        }
        for (code, down) in [(KeyCode::Up, false), (KeyCode::Down, true)] {
            editor.bind_sequence(
                KeyEvent(code, Modifiers::NONE),
                EventHandler::Conditional(Box::new(MenuKey {
                    menu: menu.clone(),
                    file_menu: file_menu.clone(),
                    search_exit_move: search_exit_move.clone(),
                    pending_move: pending_move.clone(),
                    non_default_prompt: non_default_prompt.clone(),
                    down,
                })),
            );
        }
        // Tab：菜单关闭时切换 build / plan，`/` 或 `@path` 菜单已展示时回退给补全
        editor.bind_sequence(
            KeyEvent(KeyCode::Tab, Modifiers::NONE),
            EventHandler::Conditional(Box::new(ModeToggle {
                menu: menu.clone(),
                file_menu: file_menu.clone(),
                search_exit_move: search_exit_move.clone(),
                pending_move: pending_move.clone(),
                non_default_prompt: non_default_prompt.clone(),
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
                    file_menu: file_menu.clone(),
                    search_exit_move: search_exit_move.clone(),
                    pending_move: pending_move.clone(),
                    non_default_prompt: non_default_prompt.clone(),
                    mode: mode.clone(),
                    exit_guard: exit_guard.clone(),
                    allow_menu_complete: false,
                })),
            );
        }
        Ok(Self {
            editor,
            exit_guard,
            open_editor,
            inserting_newline,
            non_default_prompt,
            search_exit_move,
            pending_move,
            menu,
            file_menu,
            file_index,
            mode,
            use_color,
        })
    }

    /// 返回当前输入框状态栏中的权限模式（可能已在输入期间通过 Tab / Shift+Tab 切换）
    pub fn mode(&self) -> AgentMode {
        self.mode.get()
    }

    /// 设置 `@path` 补全使用的文件索引（供调用方显式绑定工作目录）
    pub fn set_file_index(&mut self, index: FileIndex) {
        self.file_index.set(index);
    }

    /// 刷新 `@path` 文件索引缓存
    pub fn refresh_file_index(&mut self) {
        self.file_index.refresh();
    }

    /// 标记 `@path` 文件索引过期，下次触发补全时按需刷新
    pub fn mark_file_index_dirty(&mut self) {
        self.file_index.mark_dirty();
    }

    /// 绘制输入框并读取一行（支持多行输入）；连按两次 Ctrl+C 与 Ctrl+D 一样返回 `ReadlineError::Eof`
    /// `draft` 是预先填入的内容，如上一轮运行期间没来得及发出的输入
    pub fn read_line(&mut self, status: &StatusInfo, draft: &Draft) -> rustyline::Result<String> {
        self.mode.set(status.mode);
        let mut current_draft = draft.clone();

        loop {
            self.exit_guard.disarm();
            self.open_editor.clear();
            self.inserting_newline.store(false, Ordering::Relaxed);
            self.non_default_prompt.store(false, Ordering::Relaxed);
            self.search_exit_move.clear();
            self.pending_move.clear();
            self.file_menu.lock().close();

            // stdin 非终端、输出无窗口尺寸或 TERM 属于 rustyline 不支持的终端类型时走直接读取：
            // 正确消费行尾反斜杠续行且 EOF 不丢弃末行
            let dims = self.editor.dimensions();
            let term = env::var("TERM").ok();
            let unsupported_term = term.as_deref().is_some_and(is_unsupported_term_name);
            let Some((cols, rows)) = dims.filter(|_| {
                !should_use_direct_reader(io::stdin().is_terminal(), dims, term.as_deref())
            }) else {
                let prompt = (dims.is_none() || unsupported_term).then_some(PROMPT);
                return read_direct_with_continuations(
                    &mut io::stdin().lock(),
                    io::stdout(),
                    prompt,
                );
            };
            let (cols, rows) = (usize::from(cols), usize::from(rows));
            let max_rows = rows.saturating_sub(RESERVED_ROWS).min(MENU_MAX_ROWS);
            {
                let mut menu = self.menu.lock();
                menu.max_rows = max_rows;
                let (left, right) = current_draft.split();
                menu.resubmit = current_draft
                    .is_resubmit()
                    .then(|| format!("{left}{right}"));
            }
            self.file_menu.lock().max_rows = max_rows;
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
                .readline_with_initial(&(raw, styled), current_draft.split());

            // Ctrl+G 已在 rustyline 内部恢复终端规范模式，这里安全唤起外部编辑器并回填草稿
            if self.open_editor.take() {
                if let Ok(line) = result {
                    let edited = edit_in_external_editor(&line).unwrap_or(line);
                    current_draft = Draft::from(edited);
                    continue;
                }
                return result;
            }

            // 标准输入不是终端时 rustyline 不绘制提示符，也就没有需要修整的内容
            if !io::stdin().is_terminal() {
                return result;
            }
            return match result {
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
            };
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

/// 标记 Ctrl+G 请求退出 rustyline 以唤起外部编辑器
#[derive(Clone, Default)]
struct EditorTrigger(Arc<AtomicBool>);

impl EditorTrigger {
    fn arm(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    fn is_armed(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    fn clear(&self) {
        self.0.store(false, Ordering::Relaxed);
    }

    fn take(&self) -> bool {
        self.0.swap(false, Ordering::Relaxed)
    }
}

struct ExternalEditorKey {
    exit_guard: ExitGuard,
    open_editor: EditorTrigger,
}

impl ConditionalEventHandler for ExternalEditorKey {
    fn handle(&self, _: &Event, _: RepeatCount, _: bool, _: &EventContext) -> Option<Cmd> {
        if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
            return Some(Cmd::Noop);
        }
        self.exit_guard.disarm();
        self.open_editor.arm();
        // 使用 AcceptLine 立即返回当前缓冲全文并绕过续行校验，且自动恢复规范终端模式
        Some(Cmd::AcceptLine)
    }
}

/// 判断输入末尾是否以奇数个连续反斜杠结尾（行尾反斜杠续行）
pub(crate) fn ends_with_continuation(input: &str) -> bool {
    let backslashes = input.chars().rev().take_while(|&ch| ch == '\\').count();
    backslashes % 2 == 1
}

/// 与 rustyline 19.0.0 `UNSUPPORTED_TERM` 对齐的哑终端列表
fn is_unsupported_term_name(term: &str) -> bool {
    ["dumb", "cons25", "emacs"]
        .iter()
        .any(|name| name.eq_ignore_ascii_case(term))
}

fn should_use_direct_reader(
    stdin_is_tty: bool,
    dims: Option<(u16, u16)>,
    term: Option<&str>,
) -> bool {
    !stdin_is_tty || dims.is_none() || term.is_some_and(is_unsupported_term_name)
}

/// 在光标位于行尾且存在反斜杠续行时，交由 `Cmd::Complete` 调用 `LineBuffer::replace`
/// 以确保光标同步推进到换行符之后
fn apply_continuation(line: &str, pos: usize) -> Option<Cmd> {
    if pos == line.len() && ends_with_continuation(line) {
        Some(Cmd::Complete)
    } else {
        None
    }
}

/// 非 TTY / 哑终端直接读取：仅在确实读到下一行时才消费行尾续行反斜杠，EOF 时保留已读末行
fn read_direct_with_continuations(
    reader: &mut impl BufRead,
    mut writer: impl Write,
    prompt: Option<&str>,
) -> rustyline::Result<String> {
    if let Some(prompt) = prompt {
        writer.write_all(prompt.as_bytes())?;
        writer.flush()?;
    }
    let mut out = String::new();
    let mut line = String::new();
    let mut has_line = false;
    let mut pending_continuation = false;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return if has_line {
                Ok(out)
            } else {
                Err(ReadlineError::Eof)
            };
        }
        if pending_continuation {
            out.pop();
            out.push('\n');
        }
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') {
                line.pop();
            }
        }
        has_line = true;
        out.push_str(&line);
        if ends_with_continuation(&line) {
            pending_continuation = true;
            continue;
        }
        return Ok(out);
    }
}

/// 解析 `$VISUAL` / `$EDITOR` / `vi`
fn resolve_editor_command() -> String {
    env::var("VISUAL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| env::var("EDITOR").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| "vi".to_string())
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn init_temp_file(path: PathBuf, write_fn: impl FnOnce() -> io::Result<()>) -> io::Result<TempFileGuard> {
    // 先接管临时文件清理守卫，确保 write_all / flush 失败时同样删除已创建文件
    let guard = TempFileGuard(path);
    write_fn()?;
    Ok(guard)
}

fn create_editor_temp_file(initial: &str) -> io::Result<TempFileGuard> {
    let dir = env::temp_dir();
    let pid = std::process::id();
    for _ in 0..8 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("hac-input-{pid}-{nanos}-{seq}.md"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&path) {
            Ok(mut file) => {
                return init_temp_file(path, || {
                    file.write_all(initial.as_bytes())?;
                    file.flush()
                });
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "无法创建外部编辑器临时文件",
    ))
}

fn normalize_edited_text(initial: &str, edited: String) -> String {
    let normalized = edited.replace("\r\n", "\n");
    if !initial.ends_with('\n') && normalized.ends_with('\n') {
        normalized[..normalized.len() - 1].to_string()
    } else {
        normalized
    }
}

fn edit_in_external_editor(initial: &str) -> io::Result<String> {
    let guard = create_editor_temp_file(initial)?;
    let editor = resolve_editor_command();
    let status = run_editor_command(&editor, &guard.0)?;
    if !status.success() {
        return Err(io::Error::other(format!("外部编辑器异常退出: {status}")));
    }
    let content = fs::read_to_string(&guard.0)?;
    Ok(normalize_edited_text(initial, content))
}

#[cfg(unix)]
fn run_editor_command(editor: &str, path: &Path) -> io::Result<std::process::ExitStatus> {
    Command::new("sh")
        .arg("-c")
        .arg(format!("{editor} \"$1\""))
        .arg("hac-editor")
        .arg(path)
        .status()
}

#[cfg(not(unix))]
fn run_editor_command(editor: &str, path: &Path) -> io::Result<std::process::ExitStatus> {
    let mut parts = editor.split_whitespace();
    let program = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "编辑器命令为空"))?;
    Command::new(program).args(parts).arg(path).status()
}

/// 遵守 `.gitignore`、跳过 `.git` 与密钥文件的工作区相对路径索引
#[derive(Debug, Clone)]
pub struct FileIndex {
    root: PathBuf,
    files: Vec<String>,
    version: u64,
}

impl FileIndex {
    /// 构建指定根目录的初始文件索引
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let mut index = Self {
            root: root.into(),
            files: Vec::new(),
            version: 0,
        };
        index.refresh();
        index
    }

    #[allow(dead_code)] // 供外部与测试读取缓存列表
    pub fn files(&self) -> &[String] {
        &self.files
    }

    /// 重新扫描根目录并更新缓存
    pub fn refresh(&mut self) {
        let mut files = Vec::new();
        let mut walker = WalkBuilder::new(&self.root);
        walker
            .hidden(true)
            .git_ignore(true)
            .require_git(false)
            .follow_links(false)
            .sort_by_file_path(Path::cmp);

        for entry in walker.build() {
            let Ok(entry) = entry else { continue };
            let Some(ft) = entry.file_type() else { continue };
            if !ft.is_file() {
                continue;
            }
            let path = entry.path();
            if is_inside_git_dir(path, &self.root) || is_secret_file(path) {
                continue;
            }
            let Ok(rel) = path.strip_prefix(&self.root) else {
                continue;
            };
            files.push(rel.to_string_lossy().replace('\\', "/"));
            if files.len() >= MAX_INDEX_FILES {
                break;
            }
        }
        files.sort();
        files.dedup();
        self.files = files;
        self.version = self.version.wrapping_add(1);
    }

    /// 按模糊子序列/路径段相关性打分检索，最多返回 `limit` 条相对路径
    pub fn search(&self, query: &str, limit: usize) -> Vec<String> {
        if limit == 0 {
            return Vec::new();
        }
        if query.is_empty() {
            return self.files.iter().take(limit).cloned().collect();
        }
        let mut scored: Vec<(i64, &str)> = self
            .files
            .iter()
            .filter_map(|path| fuzzy_score(path, query).map(|score| (score, path.as_str())))
            .collect();
        scored.sort_by(|a, b| {
            Reverse(a.0)
                .cmp(&Reverse(b.0))
                .then_with(|| a.1.len().cmp(&b.1.len()))
                .then_with(|| a.1.cmp(b.1))
        });
        scored
            .into_iter()
            .take(limit)
            .map(|(_, path)| path.to_string())
            .collect()
    }
}

fn is_inside_git_dir(path: &Path, base: &Path) -> bool {
    path.strip_prefix(base)
        .unwrap_or(path)
        .components()
        .any(|c| c.as_os_str() == ".git")
}

/// 跳过包含密钥或凭据的文件，防止误把敏感文件引用进对话上下文
fn is_secret_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "config.toml"
            | ".env"
            | ".npmrc"
            | ".pypirc"
            | ".netrc"
            | "credentials.json"
            | "secrets.toml"
            | "secrets.json"
            | "secrets.yaml"
            | "secrets.yml"
            | "id_rsa"
            | "id_ed25519"
            | "id_ecdsa"
            | "id_dsa"
    ) || (lower.starts_with(".env.") && !lower.ends_with(".example"))
    {
        return true;
    }
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some("pem" | "key" | "p12" | "pfx" | "jks" | "keystore")
    )
}

/// 计算相对路径对查询词的模糊子序列/路径段匹配分，不匹配返回 `None`
pub fn fuzzy_score(path: &str, query: &str) -> Option<i64> {
    if query.is_empty() {
        return Some(0);
    }
    let p_chars: Vec<char> = path.chars().collect();
    let q_chars: Vec<char> = query.chars().collect();
    if q_chars.len() > p_chars.len() {
        return None;
    }
    // 单字符一对一转小写，确保字符下标与原字符数组严格对齐
    let p_lower: Vec<char> = p_chars
        .iter()
        .map(|&c| c.to_lowercase().next().unwrap_or(c))
        .collect();
    let q_lower: Vec<char> = q_chars
        .iter()
        .map(|&c| c.to_lowercase().next().unwrap_or(c))
        .collect();

    if !is_subsequence(&p_lower, &q_lower) {
        return None;
    }

    let file_start = p_chars.iter().rposition(|&c| c == '/').map_or(0, |i| i + 1);
    let base_score = if q_chars.len() <= 64 && p_chars.len() <= 512 {
        fuzzy_dp_score(&p_chars, &p_lower, &q_chars, &q_lower, file_start)?
    } else {
        fuzzy_greedy_score(&p_chars, &p_lower, &q_chars, &q_lower, file_start)?
    };

    let filename = &p_lower[file_start..];
    let bonus = if filename == q_lower.as_slice() {
        200
    } else if filename.starts_with(&q_lower) {
        120
    } else if p_lower.starts_with(&q_lower) {
        60
    } else {
        0
    };
    Some(base_score + bonus - (p_chars.len() as i64 / 4))
}

fn is_subsequence(haystack: &[char], needle: &[char]) -> bool {
    let mut it = haystack.iter();
    needle.iter().all(|target| it.any(|c| c == target))
}

fn char_match_bonus(
    p_chars: &[char],
    q_char: char,
    idx: usize,
    file_start: usize,
) -> i64 {
    let mut score = 10;
    if idx == 0 || matches!(p_chars[idx - 1], '/' | '_' | '-' | '.') {
        score += 14;
    } else if p_chars[idx].is_uppercase() && p_chars[idx - 1].is_lowercase() {
        score += 8;
    }
    if idx >= file_start {
        score += 12;
    }
    if p_chars[idx] == q_char {
        score += 2;
    }
    score
}

fn fuzzy_dp_score(
    p_chars: &[char],
    p_lower: &[char],
    q_chars: &[char],
    q_lower: &[char],
    file_start: usize,
) -> Option<i64> {
    let p_len = p_lower.len();
    let mut prev: Vec<Option<i64>> = p_lower
        .iter()
        .enumerate()
        .map(|(j, &pc)| {
            (pc == q_lower[0]).then(|| char_match_bonus(p_chars, q_chars[0], j, file_start))
        })
        .collect();

    for i in 1..q_lower.len() {
        let mut curr: Vec<Option<i64>> = vec![None; p_len];
        let mut best_gap: Option<i64> = None;
        for j in 0..p_len {
            if j >= 2
                && let Some(score) = prev[j - 2]
            {
                let candidate = score + (j - 2) as i64;
                best_gap = Some(best_gap.map_or(candidate, |cur| cur.max(candidate)));
            }
            if p_lower[j] != q_lower[i] {
                continue;
            }
            let bonus = char_match_bonus(p_chars, q_chars[i], j, file_start);
            let consecutive = j
                .checked_sub(1)
                .and_then(|p| prev[p])
                .map(|s| s + bonus + 16);
            let gapped = best_gap.map(|g| g - (j - 1) as i64 + bonus);
            curr[j] = match (consecutive, gapped) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
        }
        prev = curr;
    }
    prev.into_iter().flatten().max()
}

fn fuzzy_greedy_score(
    p_chars: &[char],
    p_lower: &[char],
    q_chars: &[char],
    q_lower: &[char],
    file_start: usize,
) -> Option<i64> {
    let mut total = 0i64;
    let mut last_idx: Option<usize> = None;
    let mut start = 0usize;
    for (qi, &qc) in q_lower.iter().enumerate() {
        let rel = p_lower[start..].iter().position(|&pc| pc == qc)?;
        let idx = start + rel;
        total += char_match_bonus(p_chars, q_chars[qi], idx, file_start);
        if let Some(prev) = last_idx {
            if idx == prev + 1 {
                total += 16;
            } else {
                total -= (idx - prev - 1) as i64;
            }
        }
        last_idx = Some(idx);
        start = idx + 1;
    }
    Some(total)
}

/// 共享的文件索引，默认懒加载当前工作目录，避免构建 `InputBox` 时产生启动 I/O
#[derive(Clone)]
struct SharedFileIndex(Arc<Mutex<LazyFileIndex>>);

#[derive(Default)]
struct LazyFileIndex {
    index: Option<FileIndex>,
    lazy_cwd: bool,
    tried_cwd: bool,
    dirty: bool,
}

impl SharedFileIndex {
    fn lazy_cwd() -> Self {
        Self(Arc::new(Mutex::new(LazyFileIndex {
            index: None,
            lazy_cwd: true,
            tried_cwd: false,
            dirty: false,
        })))
    }

    #[cfg(test)]
    fn from_index(index: FileIndex) -> Self {
        Self(Arc::new(Mutex::new(LazyFileIndex {
            index: Some(index),
            lazy_cwd: false,
            tried_cwd: true,
            dirty: false,
        })))
    }

    fn set(&self, index: FileIndex) {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        guard.index = Some(index);
        guard.lazy_cwd = false;
        guard.tried_cwd = true;
        guard.dirty = false;
    }

    fn mark_dirty(&self) {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        guard.dirty = true;
    }

    fn refresh(&self) {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        guard.dirty = false;
        if let Some(index) = &mut guard.index {
            index.refresh();
        } else if guard.lazy_cwd
            && let Ok(cwd) = env::current_dir()
            && cwd.parent().is_some()
        {
            guard.index = Some(FileIndex::new(cwd));
            guard.tried_cwd = true;
        }
    }

    fn search(&self, query: &str, limit: usize) -> (u64, Vec<String>) {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.index.is_none() && guard.lazy_cwd && !guard.tried_cwd {
            guard.tried_cwd = true;
            guard.dirty = false;
            if let Ok(cwd) = env::current_dir()
                && cwd.parent().is_some()
            {
                guard.index = Some(FileIndex::new(cwd));
            }
        } else if guard.dirty {
            guard.dirty = false;
            if let Some(index) = &mut guard.index {
                index.refresh();
            }
        }
        match &guard.index {
            Some(index) => (index.version, index.search(query, limit)),
            None => (0, Vec::new()),
        }
    }
}

/// 提取光标处的 `@path` 词元，返回 `@` 的字节偏移及去掉 `@` 后的查询字符串
fn at_token(line: &str, pos: usize) -> Option<(usize, &str)> {
    if !line.is_char_boundary(pos) {
        return None;
    }
    if line[pos..].chars().next().is_some_and(|ch| !ch.is_whitespace()) {
        return None;
    }
    let before = &line[..pos];
    let word_start = before
        .char_indices()
        .rev()
        .find(|(_, ch)| ch.is_whitespace())
        .map_or(0, |(at, ch)| at + ch.len_utf8());
    let word = &before[word_start..];
    let rel_at = word.rfind('@')?;
    let at_pos = word_start + rel_at;
    let prev = line[..at_pos].chars().next_back();
    let valid_boundary = prev.is_none_or(|ch| {
        ch.is_whitespace()
            || matches!(
                ch,
                '(' | '[' | '{' | '"' | '\'' | ',' | ';' | ':' | '，' | '；' | '：'
            )
    });
    if !valid_boundary {
        return None;
    }
    let query = &line[at_pos + 1..pos];
    (!query.chars().any(char::is_control)).then_some((at_pos, query))
}

/// 计算滚动窗口起点、可见行数及是否溢出
fn window_range(total: usize, selected: usize, max_rows: usize) -> (usize, usize, bool) {
    let overflow = total > max_rows;
    let visible = if overflow {
        max_rows.saturating_sub(1).max(1)
    } else {
        total
    };
    let start = (selected + 1).saturating_sub(visible);
    (start, visible, overflow)
}

/// 光标处 `@path` 模糊补全菜单（单一真值源：仅在 `hint()` 渲染到屏幕时更新，避免未展示菜单被误拦截）
#[derive(Default)]
struct FileMenu {
    max_rows: usize,
    line: String,
    pos: usize,
    index_version: u64,
    at_start: usize,
    matches: Vec<String>,
    selected: usize,
}

impl FileMenu {
    fn is_open(&self) -> bool {
        !self.matches.is_empty()
    }

    fn close(&mut self) {
        self.line.clear();
        self.pos = 0;
        self.at_start = 0;
        self.matches.clear();
        self.selected = 0;
    }

    fn update(&mut self, line: &str, pos: usize, recalled: bool, index: &SharedFileIndex) {
        let same_cursor = line == self.line && pos == self.pos;
        // 若同一光标位置上菜单已因搜索退出等交互而展示，后续重绘不再被历史行抑制误关闭
        if self.max_rows == 0
            || (recalled && pos == line.len() && !(same_cursor && self.is_open()))
        {
            self.close();
            return;
        }
        let Some((at_start, query)) = at_token(line, pos) else {
            self.close();
            return;
        };
        let (version, results) = index.search(query, MAX_FILE_MATCHES);
        if !same_cursor || version != self.index_version {
            self.line = line.to_string();
            self.pos = pos;
            self.index_version = version;
            self.at_start = at_start;
            self.matches = results;
            if same_cursor {
                self.selected = self.selected.min(self.matches.len().saturating_sub(1));
            } else {
                self.selected = 0;
            }
        }
    }

    fn current(&self, line: &str, pos: usize) -> Option<(usize, &str)> {
        if line != self.line || pos != self.pos {
            return None;
        }
        self.matches
            .get(self.selected)
            .map(|path| (self.at_start, path.as_str()))
    }

    fn step(&mut self, down: bool) {
        let count = self.matches.len();
        if count > 0 {
            self.selected = (self.selected + if down { 1 } else { count - 1 }) % count;
        }
    }

    fn render(&self, cols: usize, use_color: bool) -> Vec<String> {
        if self.matches.is_empty() || self.max_rows == 0 {
            return Vec::new();
        }
        let (start, visible, overflow) =
            window_range(self.matches.len(), self.selected, self.max_rows);
        let mut rows: Vec<String> = self
            .matches
            .iter()
            .enumerate()
            .skip(start)
            .take(visible)
            .map(|(at, path)| {
                let shown = fit(&format!("@{path}"), cols.saturating_sub(3));
                if at == self.selected {
                    paint(use_color, ACCENT_STRONG, &format!("❯ {shown}"))
                } else {
                    format!("  {shown}")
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

#[derive(Clone, Default)]
struct SharedFileMenu(Arc<Mutex<FileMenu>>);

impl SharedFileMenu {
    fn lock(&self) -> MutexGuard<'_, FileMenu> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CursorMove {
    Backward,
    Forward,
    Home,
    End,
    PrevWord,
    NextWord,
    LineUp,
    LineDown,
}

impl CursorMove {
    fn reverse(self) -> Self {
        match self {
            Self::Backward => Self::Forward,
            Self::Forward => Self::Backward,
            Self::PrevWord => Self::NextWord,
            Self::NextWord => Self::PrevWord,
            Self::LineUp => Self::LineDown,
            Self::LineDown => Self::LineUp,
            other => other,
        }
    }
}

fn byte_offset_for_col(slice: &str, target_col: usize) -> usize {
    let mut used = 0usize;
    for (idx, ch) in slice.char_indices() {
        let width = ch.width().unwrap_or(0);
        if used + width > target_col {
            return idx;
        }
        used += width;
    }
    slice.len()
}

fn move_cursor_line_up(
    buf: &str,
    pos: usize,
    n: RepeatCount,
    prompt_cols: usize,
) -> Option<usize> {
    let cur_nl = buf[..pos].rfind('\n')?;
    let cur_col = buf[cur_nl + 1..pos].width();
    let mut dest_end = cur_nl;
    let mut dest_start = buf[..cur_nl].rfind('\n').map_or(0, |i| i + 1);
    for _ in 1..n {
        if dest_start == 0 {
            break;
        }
        dest_end = dest_start - 1;
        dest_start = buf[..dest_end].rfind('\n').map_or(0, |i| i + 1);
    }
    let dest_offset = if dest_start == 0 { prompt_cols } else { 0 };
    let target_col = cur_col.saturating_sub(dest_offset);
    Some(dest_start + byte_offset_for_col(&buf[dest_start..dest_end], target_col))
}

fn move_cursor_line_down(
    buf: &str,
    pos: usize,
    n: RepeatCount,
    prompt_cols: usize,
) -> Option<usize> {
    let rel_nl = buf[pos..].find('\n')?;
    let cur_start = buf[..pos].rfind('\n').map_or(0, |i| i + 1);
    let cur_offset = if cur_start == 0 { prompt_cols } else { 0 };
    let target_col = cur_offset + buf[cur_start..pos].width();
    let mut dest_start = pos + rel_nl + 1;
    let mut dest_end = buf[dest_start..]
        .find('\n')
        .map_or(buf.len(), |v| dest_start + v);
    for _ in 1..n {
        if dest_end == buf.len() {
            break;
        }
        dest_start = dest_end + 1;
        dest_end = buf[dest_start..]
            .find('\n')
            .map_or(buf.len(), |v| dest_start + v);
    }
    Some(dest_start + byte_offset_for_col(&buf[dest_start..dest_end], target_col))
}

struct NoopListener;

impl rustyline::line_buffer::DeleteListener for NoopListener {
    fn delete(&mut self, _: usize, _: &str, _: rustyline::line_buffer::Direction) {}
}

impl rustyline::line_buffer::ChangeListener for NoopListener {
    fn insert_char(&mut self, _: usize, _: char) {}
    fn insert_str(&mut self, _: usize, _: &str) {}
    fn replace(&mut self, _: usize, _: &str, _: &str) {}
}

fn apply_cursor_move(line: &mut LineBuffer, kind: CursorMove, n: RepeatCount) {
    match kind {
        CursorMove::Backward => {
            line.move_backward(n);
        }
        CursorMove::Forward => {
            line.move_forward(n);
        }
        CursorMove::Home => {
            line.move_home();
        }
        CursorMove::End => {
            line.move_end();
        }
        CursorMove::PrevWord => {
            line.move_to_prev_word(Word::Emacs, n);
        }
        CursorMove::NextWord => {
            line.move_to_next_word(At::AfterEnd, Word::Emacs, n);
        }
        CursorMove::LineUp => {
            if let Some(target) = move_cursor_line_up(line.as_str(), line.pos(), n, PROMPT.width())
            {
                line.set_pos(target);
            }
        }
        CursorMove::LineDown => {
            if let Some(target) =
                move_cursor_line_down(line.as_str(), line.pos(), n, PROMPT.width())
            {
                line.set_pos(target);
            }
        }
    }
}

fn preview_cursor_move(line: &str, pos: usize, kind: CursorMove, n: RepeatCount) -> usize {
    let mut buf = LineBuffer::with_capacity(line.len());
    let mut noop = NoopListener;
    buf.update(line, pos, &mut noop);
    apply_cursor_move(&mut buf, kind, n);
    buf.pos()
}

/// 记录反向搜索期间以原生移动键退出时的目标动作，供 `refresh_line() -> hint()` 按移动后光标计算菜单
#[derive(Clone, Default)]
struct SharedSearchExitMove(Arc<Mutex<Option<(CursorMove, RepeatCount)>>>);

impl SharedSearchExitMove {
    fn set(&self, kind: CursorMove, n: RepeatCount) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some((kind, n));
    }

    fn take(&self) -> Option<(CursorMove, RepeatCount)> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    fn clear(&self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// 快捷键插入换行前设置标记，防止 `command::execute` 的 `ForcedRefresh` 误判为已提交；
/// 反向历史搜索期间同样直接返回 `Cmd::Newline`，避免回退原生 `Ctrl+J` 意外提交
struct NewlineKey {
    inserting_newline: Arc<AtomicBool>,
    search_exit_move: SharedSearchExitMove,
}

impl NewlineKey {
    fn on_newline(&self) -> Option<Cmd> {
        self.search_exit_move.clear();
        self.inserting_newline.store(true, Ordering::Relaxed);
        Some(Cmd::Newline)
    }
}

impl ConditionalEventHandler for NewlineKey {
    fn handle(&self, _: &Event, _: RepeatCount, _: bool, _: &EventContext) -> Option<Cmd> {
        self.on_newline()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingCursorMove {
    Queued(CursorMove, RepeatCount),
    Applying(CursorMove, RepeatCount),
}

/// 经由 `Cmd::Complete -> Completer::update -> refresh_line` 执行光标移动并同步刷新 `@path` 菜单
#[derive(Clone, Default)]
struct SharedCursorMove(Arc<Mutex<Option<PendingCursorMove>>>);

impl SharedCursorMove {
    fn queue(&self, kind: CursorMove, n: RepeatCount) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) =
            Some(PendingCursorMove::Queued(kind, n));
    }

    fn prepare_complete(&self) -> bool {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(PendingCursorMove::Queued(kind, n)) = *guard {
            *guard = Some(PendingCursorMove::Applying(kind, n));
            true
        } else {
            false
        }
    }

    fn take_for_apply(&self) -> Option<(CursorMove, RepeatCount)> {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        match *guard {
            Some(PendingCursorMove::Applying(kind, n)) => {
                *guard = None;
                Some((kind, n))
            }
            _ => None,
        }
    }

    fn clear(&self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

struct CursorMoveKey {
    file_menu: SharedFileMenu,
    search_exit_move: SharedSearchExitMove,
    pending_move: SharedCursorMove,
    non_default_prompt: Arc<AtomicBool>,
    kind: CursorMove,
}

impl CursorMoveKey {
    fn on_move(&self, line: &str, pos: usize, n: RepeatCount, positive: bool) -> Option<Cmd> {
        let kind = if positive {
            self.kind
        } else {
            self.kind.reverse()
        };
        if self.non_default_prompt.load(Ordering::Relaxed) {
            // 行尾按 → 若回退原生会命中 Cmd::CompleteHint 导致搜索提示卡死，改用 Repaint 恢复提示符
            if kind == CursorMove::Forward && pos == line.len() {
                self.search_exit_move.clear();
                return Some(Cmd::Repaint);
            }
            self.search_exit_move.set(kind, n);
            return None;
        }
        if !line.contains('@') && !self.file_menu.lock().is_open() {
            return None;
        }
        self.pending_move.queue(kind, n);
        Some(Cmd::Complete)
    }
}

impl ConditionalEventHandler for CursorMoveKey {
    fn handle(&self, _: &Event, n: RepeatCount, positive: bool, ctx: &EventContext) -> Option<Cmd> {
        self.on_move(ctx.line(), ctx.pos(), n, positive)
    }
}

/// 菜单已渲染时由 ↑↓ 移动选中项；多行编辑且含 `@` 时跨行移动也经 `Cmd::Complete` 刷新菜单
struct MenuKey {
    menu: SharedMenu,
    file_menu: SharedFileMenu,
    search_exit_move: SharedSearchExitMove,
    pending_move: SharedCursorMove,
    non_default_prompt: Arc<AtomicBool>,
    down: bool,
}

impl MenuKey {
    fn on_step(&self, line: &str, pos: usize, n: RepeatCount) -> Option<Cmd> {
        if self.non_default_prompt.load(Ordering::Relaxed) {
            self.search_exit_move.clear();
            // 显式 Repaint 退出反向搜索并恢复默认提示符，避免历史末项无刷新返回
            return Some(Cmd::Repaint);
        }
        {
            let mut menu = self.menu.lock();
            if menu.current(line).is_some() {
                menu.step(self.down);
                return Some(Cmd::Repaint);
            }
        }
        {
            let mut file_menu = self.file_menu.lock();
            if file_menu.current(line, pos).is_some() {
                file_menu.step(self.down);
                return Some(Cmd::Repaint);
            }
        }
        let has_target_line = if self.down {
            line[pos..].contains('\n')
        } else {
            line[..pos].contains('\n')
        };
        if has_target_line && line.contains('@') {
            let kind = if self.down {
                CursorMove::LineDown
            } else {
                CursorMove::LineUp
            };
            self.pending_move.queue(kind, n);
            return Some(Cmd::Complete);
        }
        None
    }
}

impl ConditionalEventHandler for MenuKey {
    fn handle(&self, _: &Event, n: RepeatCount, _: bool, ctx: &EventContext) -> Option<Cmd> {
        self.on_step(ctx.line(), ctx.pos(), n)
    }
}

/// 回车处理：`/` 命令菜单优先提交；仅当 `@path` 菜单已渲染时插入补全；行尾反斜杠则续行
struct EnterKey {
    menu: SharedMenu,
    file_menu: SharedFileMenu,
    search_exit_move: SharedSearchExitMove,
    pending_move: SharedCursorMove,
    non_default_prompt: Arc<AtomicBool>,
}

impl EnterKey {
    fn on_enter(&self, line: &str, pos: usize) -> Option<Cmd> {
        self.search_exit_move.clear();
        if self.non_default_prompt.load(Ordering::Relaxed) {
            return None;
        }
        if self.menu.lock().current(line).is_some() {
            return None;
        }
        if self.file_menu.lock().current(line, pos).is_some() {
            self.pending_move.clear();
            return Some(Cmd::Complete);
        }
        let cmd = apply_continuation(line, pos);
        if cmd == Some(Cmd::Complete) {
            self.pending_move.clear();
        }
        cmd
    }
}

impl ConditionalEventHandler for EnterKey {
    fn handle(&self, _: &Event, _: RepeatCount, _: bool, ctx: &EventContext) -> Option<Cmd> {
        self.on_enter(ctx.line(), ctx.pos())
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

/// Tab / Shift+Tab 切换 `build` / `plan` 权限模式（仅在菜单已渲染且按普通 Tab 时交给菜单补全）
struct ModeToggle {
    menu: SharedMenu,
    file_menu: SharedFileMenu,
    search_exit_move: SharedSearchExitMove,
    pending_move: SharedCursorMove,
    non_default_prompt: Arc<AtomicBool>,
    mode: SharedMode,
    exit_guard: ExitGuard,
    allow_menu_complete: bool,
}

impl ModeToggle {
    fn on_toggle(&self, line: &str, pos: usize) -> Option<Cmd> {
        self.search_exit_move.clear();
        if self.non_default_prompt.load(Ordering::Relaxed) {
            // 避免回退原生 Tab 产生被主循环忽略的 Cmd::Complete / CompleteBackward 导致提示滞留
            return Some(Cmd::Repaint);
        }
        if self.allow_menu_complete {
            if pos == line.len() && self.menu.lock().current(line).is_some() {
                self.pending_move.clear();
                return None;
            }
            if self.file_menu.lock().current(line, pos).is_some() {
                self.pending_move.clear();
                return None;
            }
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
    open_editor: EditorTrigger,
    inserting_newline: Arc<AtomicBool>,
    non_default_prompt: Arc<AtomicBool>,
    search_exit_move: SharedSearchExitMove,
    pending_move: SharedCursorMove,
    menu: SharedMenu,
    file_menu: SharedFileMenu,
    file_index: SharedFileIndex,
    mode: SharedMode,
    /// 本行已提交：上边线让位为空行、输入加粗，使历史画面里只留下干净的提问
    submitted: Cell<bool>,
    use_color: bool,
}

impl Hinter for InputHelper {
    type Hint = FooterHint;

    fn hint(&self, line: &str, pos: usize, ctx: &Context<'_>) -> Option<FooterHint> {
        // 重新开始输入即撤销退出意图，使「提示可见」与「再按即退出」始终一致
        if !line.is_empty() {
            self.exit_guard.disarm();
        }
        let search_exit = self.search_exit_move.take();
        let effective_pos = match search_exit {
            Some((kind, n)) => preview_cursor_move(line, pos, kind, n),
            None => pos,
        };
        let recalled = search_exit.is_none()
            && ctx
                .history()
                .get(ctx.history_index(), SearchDirection::Forward)
                .is_ok_and(|found| found.is_some_and(|entry| entry.entry == line));
        let mut menu = self.menu.lock();
        menu.update(line, recalled);
        let cmd_open = menu.current(line).is_some();

        let mut file_menu = self.file_menu.lock();
        if cmd_open {
            file_menu.close();
        } else {
            file_menu.update(line, effective_pos, recalled, &self.file_index);
        }

        let footer = self.footer.as_ref()?;
        // 行首空格不可省：输入恰好占满整行时终端处于「待换行」状态，
        // 需要一个可见字符触发真实换行，光标行号才能与 rustyline 的布局计算一致。
        // 随后的 `ESC[J` 清掉下方内容，避免窗口缩窄、旧内容重排后残留
        let mut text = format!(" \x1b[J\n{}\n", footer.rule);
        let rows = if cmd_open {
            menu.render(footer.cols, self.use_color)
        } else {
            file_menu.render(footer.cols, self.use_color)
        };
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

    /// 统一处理光标移动重绘、`/` 命令补全、已展示的 `@path` 补全与行尾反斜杠续行替换
    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<String>)> {
        if self.pending_move.prepare_complete() {
            return Ok((pos, vec![String::new()]));
        }
        let cmd_open = {
            let menu = self.menu.lock();
            if pos == line.len()
                && let Some(item) = menu.current(line)
            {
                return Ok((0, vec![format!("{} ", item.command)]));
            }
            menu.current(line).is_some()
        };
        if !cmd_open {
            let file_menu = self.file_menu.lock();
            if let Some((at_start, path)) = file_menu.current(line, pos) {
                return Ok((at_start, vec![format!("@{path} ")]));
            }
        }
        if pos == line.len() && ends_with_continuation(line) {
            return Ok((pos - 1, vec!["\n".to_string()]));
        }
        Ok((0, Vec::new()))
    }

    fn update(&self, line: &mut LineBuffer, start: usize, elected: &str, cl: &mut Changeset) {
        self.apply_update(line, start, elected, cl);
    }
}

impl InputHelper {
    fn apply_update(
        &self,
        line: &mut LineBuffer,
        start: usize,
        elected: &str,
        cl: &mut impl rustyline::line_buffer::ChangeListener,
    ) {
        if let Some((kind, n)) = self.pending_move.take_for_apply() {
            apply_cursor_move(line, kind, n);
            return;
        }
        let end = line.pos();
        line.replace(start..end, elected, cl);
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
        default: bool,
    ) -> Cow<'b, str> {
        self.non_default_prompt.store(!default, Ordering::Relaxed);
        match prompt.split_once('\n') {
            Some((_, rest)) if default && self.submitted.get() => Cow::Owned(format!("\n{rest}")),
            _ => Cow::Borrowed(prompt),
        }
    }

    fn highlight_char(&self, _line: &str, _pos: usize, kind: CmdKind) -> bool {
        match kind {
            CmdKind::ForcedRefresh => {
                let newline = self.inserting_newline.swap(false, Ordering::Relaxed);
                if !self.open_editor.is_armed() && !newline {
                    self.submitted.set(true);
                }
            }
            CmdKind::Other => {
                self.inserting_newline.store(false, Ordering::Relaxed);
            }
            _ => {}
        }
        false
    }
}

// 非 TTY 直接读取已由 `read_direct_with_continuations` 处理续行与 EOF；
// 交互式行尾反斜杠续行由 `EnterKey` + `Cmd::Complete` 精确替换并推进光标
impl Validator for InputHelper {}

impl Helper for InputHelper {}

/// 当前环境是否支持终端交互选择器（非 Unix 目标恒返回 `false`）
pub fn supports_interactive_selector() -> bool {
    #[cfg(unix)]
    {
        supports_interactive_selector_for(
            io::stdin().is_terminal(),
            io::stdout().is_terminal(),
            env::var_os("TERM").as_deref(),
        )
    }
    #[cfg(not(unix))]
    {
        false
    }
}

#[cfg(any(unix, test))]
fn supports_interactive_selector_for(
    stdin_is_tty: bool,
    stdout_is_tty: bool,
    term: Option<&std::ffi::OsStr>,
) -> bool {
    stdin_is_tty && stdout_is_tty && term.is_none_or(|t| t != "dumb")
}

/// 通用终端交互选择器（供 `/sessions`、`/rewind` 等复用）。
/// TTY 下支持 `↑↓` / `j` / `k` 移动、`Enter` 确认、`Esc` / `q` / `Ctrl+C` 取消；
/// 非 TTY、哑终端、非 Unix 或空列表时返回 `Ok(None)`，由调用方回退静态展示。
pub fn select_interactive(
    title: &str,
    items: &[(String, String)],
    use_color: bool,
) -> io::Result<Option<usize>> {
    if items.is_empty() || !supports_interactive_selector() {
        return Ok(None);
    }
    #[cfg(unix)]
    {
        select_interactive_unix(title, items, use_color)
    }
    #[cfg(not(unix))]
    {
        let _ = (title, use_color);
        Ok(None)
    }
}

/// 设置面板的一行：一个设置项和它的全部取值
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingRow {
    pub label: &'static str,
    /// 每个取值的名称与说明
    pub options: Vec<(&'static str, &'static str)>,
    /// 当前取值在 `options` 中的位置
    pub selected: usize,
}

/// 设置面板：`↑↓` 选设置项，`←→` / 空格 / 回车切换取值，`Esc` / `q` / `Ctrl+C` 关闭。
/// 每次切换立即以（设置项, 取值）的位置调用 `on_change`，它返回的提醒显示在面板里
pub fn edit_settings(
    title: &str,
    settings: Vec<SettingRow>,
    use_color: bool,
    on_change: impl FnMut(usize, usize) -> Option<String>,
) -> io::Result<()> {
    if settings.is_empty() || !supports_interactive_selector() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        edit_settings_unix(title, settings, use_color, on_change)
    }
    #[cfg(not(unix))]
    {
        let _ = (title, use_color, on_change);
        Ok(())
    }
}

#[cfg(any(unix, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectorKey {
    Up,
    Down,
    /// 切到上一个 / 下一个取值，只在设置面板中有效
    Prev,
    Next,
    Confirm,
    Cancel,
    Other,
}

#[cfg(any(unix, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectorAction {
    Move(usize),
    Confirm(usize),
    Cancel,
    Ignore,
}

#[cfg(any(unix, test))]
fn apply_selector_key(key: SelectorKey, selected: usize, count: usize) -> SelectorAction {
    if count == 0 {
        return SelectorAction::Cancel;
    }
    match key {
        SelectorKey::Up => SelectorAction::Move((selected + count - 1) % count),
        SelectorKey::Down => SelectorAction::Move((selected + 1) % count),
        SelectorKey::Confirm => SelectorAction::Confirm(selected),
        SelectorKey::Cancel => SelectorAction::Cancel,
        SelectorKey::Prev | SelectorKey::Next | SelectorKey::Other => SelectorAction::Ignore,
    }
}

#[cfg(any(unix, test))]
impl SettingRow {
    /// 切到下一个或上一个取值，首尾相接
    fn switch(&mut self, forward: bool) {
        let count = self.options.len();
        if count > 0 {
            let step = if forward { 1 } else { count - 1 };
            self.selected = (self.selected + step) % count;
        }
    }
}

#[cfg(any(unix, test))]
fn render_settings(
    title: &str,
    settings: &[SettingRow],
    focus: usize,
    warning: Option<&str>,
    cols: usize,
    use_color: bool,
) -> Vec<String> {
    let max_cols = cols.saturating_sub(1);
    // 选中标记、间距与尖括号共占 8 列，其余分给名称和取值
    let text_cols = max_cols.saturating_sub(8);
    let label_cols = settings
        .iter()
        .map(|setting| setting.label.width())
        .max()
        .unwrap_or(0)
        .min(text_cols / 2);
    let value_cols = text_cols - label_cols;

    let mut out = Vec::with_capacity(settings.len() + 3);
    out.push(format!("  {}", paint(use_color, STRONG, &fit(title, max_cols.saturating_sub(2)))));
    for (at, setting) in settings.iter().enumerate() {
        let focused = at == focus;
        let label = pad(&fit(setting.label, label_cols), label_cols);
        // 尖括号按最长的取值固定位置，切换时只有里面的文字变化
        let width = setting
            .options
            .iter()
            .map(|(name, _)| name.width())
            .max()
            .unwrap_or(0)
            .min(value_cols);
        let name = setting.options.get(setting.selected).map_or("", |(name, _)| *name);
        let name = fit(name, width);
        let left = " ".repeat(width.saturating_sub(name.width()) / 2);
        let value = pad(&format!("{left}{name}"), width);
        out.push(if focused {
            paint(use_color, ACCENT_STRONG, &format!("❯ {label}  < {value} >"))
        } else {
            format!("  {label}  < {value} >")
        });
    }

    let summary = settings
        .get(focus)
        .and_then(|setting| setting.options.get(setting.selected))
        .map_or("", |(_, summary)| *summary);
    out.push(match warning {
        Some(text) => paint(use_color, WARNING, &fit(&format!("  ! {text}"), max_cols)),
        None => fit(&format!("  {summary}"), max_cols),
    });
    let hint = "  ↑↓ 选择 · ←→/空格/回车 切换 · Esc 关闭";
    out.push(paint(use_color, MUTED, &fit(hint, max_cols)));
    out
}

#[cfg(any(unix, test))]
fn render_selector_rows(
    title: &str,
    items: &[(String, String)],
    selected: usize,
    cols: usize,
    rows: usize,
    use_color: bool,
) -> Vec<String> {
    let max_visible = rows.saturating_sub(4).clamp(1, MENU_MAX_ROWS);
    let (start, visible, overflow) = window_range(items.len(), selected, max_visible);
    let label_cols = items
        .iter()
        .map(|(label, _)| label.width())
        .max()
        .unwrap_or(0)
        .min(cols / 2)
        .min(cols.saturating_sub(5));

    let mut out = Vec::with_capacity(visible + 3);
    let title_text = fit(title, cols.saturating_sub(3));
    out.push(format!("  {}", paint(use_color, STRONG, &title_text)));

    for (at, (label, summary)) in items.iter().enumerate().skip(start).take(visible) {
        let name = pad(&fit(label, label_cols), label_cols);
        let desc = fit(summary, cols.saturating_sub(label_cols + 5));
        let row = if at == selected {
            let head = paint(use_color, ACCENT_STRONG, &format!("❯ {name}"));
            if desc.is_empty() {
                head
            } else {
                format!("{head}  {desc}")
            }
        } else if desc.is_empty() {
            format!("  {name}")
        } else {
            format!("  {name}  {}", paint(use_color, MUTED, &desc))
        };
        out.push(row);
    }

    let hint = if overflow {
        format!(
            "  {}/{} · ↑↓/j/k 选择 · Enter 确认 · Esc/q 取消",
            selected + 1,
            items.len()
        )
    } else {
        "  ↑↓/j/k 选择 · Enter 确认 · Esc/q 取消".to_string()
    };
    out.push(paint(use_color, MUTED, &fit(&hint, cols.saturating_sub(1))));
    out
}

#[cfg(unix)]
struct SelectorGuard {
    original: rustix::termios::Termios,
    drawn_rows: usize,
}

#[cfg(unix)]
impl SelectorGuard {
    fn enter() -> io::Result<Self> {
        use rustix::termios::{LocalModes, OptionalActions, SpecialCodeIndex};
        let stdin = io::stdin();
        let original = rustix::termios::tcgetattr(&stdin).map_err(io::Error::from)?;
        let mut raw = original.clone();
        raw.local_modes
            .remove(LocalModes::ECHO | LocalModes::ICANON | LocalModes::ISIG | LocalModes::IEXTEN);
        raw.special_codes[SpecialCodeIndex::VMIN] = 1;
        raw.special_codes[SpecialCodeIndex::VTIME] = 0;
        rustix::termios::tcsetattr(&stdin, OptionalActions::Now, &raw).map_err(io::Error::from)?;
        emit("\x1b[?25l");
        Ok(Self {
            original,
            drawn_rows: 0,
        })
    }

    fn draw(&mut self, rows: &[String]) {
        let mut buf = String::from("\x1b[?2026h");
        if self.drawn_rows > 1 {
            buf.push_str(&format!("\r\x1b[{}A", self.drawn_rows - 1));
        } else if self.drawn_rows == 1 {
            buf.push('\r');
        }
        buf.push_str("\x1b[J");
        buf.push_str(&rows.join("\r\n"));
        buf.push_str("\x1b[?2026l");
        emit(&buf);
        self.drawn_rows = rows.len();
    }

    fn clear(&mut self) {
        if self.drawn_rows > 0 {
            let mut buf = String::new();
            if self.drawn_rows > 1 {
                buf.push_str(&format!("\r\x1b[{}A", self.drawn_rows - 1));
            } else {
                buf.push('\r');
            }
            buf.push_str("\x1b[J");
            emit(&buf);
            self.drawn_rows = 0;
        }
    }
}

#[cfg(unix)]
impl Drop for SelectorGuard {
    fn drop(&mut self) {
        self.clear();
        emit("\x1b[?25h");
        let _ = rustix::termios::tcsetattr(
            io::stdin(),
            rustix::termios::OptionalActions::Now,
            &self.original,
        );
    }
}

#[cfg(unix)]
fn select_interactive_unix(
    title: &str,
    items: &[(String, String)],
    use_color: bool,
) -> io::Result<Option<usize>> {
    let mut guard = SelectorGuard::enter()?;
    let mut selected = 0usize;
    let mut pending = Vec::new();
    loop {
        let (cols, rows) = crate::screen::terminal_size().unwrap_or((80, 24));
        let frame = render_selector_rows(title, items, selected, cols, rows, use_color);
        guard.draw(&frame);
        let key = read_selector_key(&mut pending)?;
        match apply_selector_key(key, selected, items.len()) {
            SelectorAction::Move(next) => selected = next,
            SelectorAction::Confirm(idx) => return Ok(Some(idx)),
            SelectorAction::Cancel => return Ok(None),
            SelectorAction::Ignore => {}
        }
    }
}

#[cfg(unix)]
fn edit_settings_unix(
    title: &str,
    mut settings: Vec<SettingRow>,
    use_color: bool,
    mut on_change: impl FnMut(usize, usize) -> Option<String>,
) -> io::Result<()> {
    let mut guard = SelectorGuard::enter()?;
    let mut focus = 0usize;
    let mut warning: Option<String> = None;
    let mut pending = Vec::new();
    loop {
        let (cols, _) = crate::screen::terminal_size().unwrap_or((80, 24));
        guard.draw(&render_settings(title, &settings, focus, warning.as_deref(), cols, use_color));
        let forward = match read_selector_key(&mut pending)? {
            SelectorKey::Next | SelectorKey::Confirm => true,
            SelectorKey::Prev => false,
            key => match apply_selector_key(key, focus, settings.len()) {
                SelectorAction::Move(next) => {
                    focus = next;
                    warning = None;
                    continue;
                }
                SelectorAction::Cancel => return Ok(()),
                SelectorAction::Confirm(_) | SelectorAction::Ignore => continue,
            },
        };
        settings[focus].switch(forward);
        warning = on_change(focus, settings[focus].selected);
    }
}

#[cfg(unix)]
fn read_selector_key(pending: &mut Vec<u8>) -> io::Result<SelectorKey> {
    if pending.is_empty() && !read_stdin_chunk(pending, None)? {
        return Ok(SelectorKey::Cancel);
    }
    let first = pending[0];
    if first != 0x1b {
        pending.remove(0);
        return Ok(match first {
            0x03 | b'q' | b'Q' => SelectorKey::Cancel,
            b'\r' | b'\n' => SelectorKey::Confirm,
            b'j' | b'J' | 0x0e => SelectorKey::Down,
            b'k' | b'K' | 0x10 => SelectorKey::Up,
            b'h' | b'H' => SelectorKey::Prev,
            b'l' | b'L' | b' ' => SelectorKey::Next,
            _ => SelectorKey::Other,
        });
    }

    // 等待短超时以区分单独按下 Esc 与方向键转义序列
    if pending.len() == 1 {
        let _ = read_stdin_chunk(pending, Some(50))?;
    }
    if pending.len() == 1 {
        pending.remove(0);
        return Ok(SelectorKey::Cancel);
    }
    if matches!(pending[1], b'[' | b'O') {
        if pending.len() == 2 {
            let _ = read_stdin_chunk(pending, Some(50))?;
        }
        if pending.len() >= 3 {
            let kind = pending[2];
            pending.drain(..3);
            return Ok(match kind {
                b'A' => SelectorKey::Up,
                b'B' => SelectorKey::Down,
                b'C' => SelectorKey::Next,
                b'D' => SelectorKey::Prev,
                _ => SelectorKey::Other,
            });
        }
        pending.clear();
        return Ok(SelectorKey::Cancel);
    }
    pending.remove(0);
    Ok(SelectorKey::Other)
}

#[cfg(unix)]
fn read_stdin_chunk(buf: &mut Vec<u8>, timeout_ms: Option<u32>) -> io::Result<bool> {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    let stdin = io::stdin();
    let mut chunk = [0u8; 32];
    loop {
        if let Some(ms) = timeout_ms {
            let timeout = Timespec {
                tv_sec: 0,
                tv_nsec: i64::from(ms) * 1_000_000,
            };
            match poll(&mut [PollFd::new(&stdin, PollFlags::IN)], Some(&timeout)) {
                Ok(0) => return Ok(false),
                Ok(_) => {}
                Err(rustix::io::Errno::INTR) => continue,
                Err(err) => return Err(io::Error::from(err)),
            }
        }
        match rustix::io::read(&stdin, &mut chunk) {
            Ok(0) => return Ok(false),
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                return Ok(true);
            }
            Err(rustix::io::Errno::INTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
}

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
            open_editor: EditorTrigger::default(),
            inserting_newline: Arc::new(AtomicBool::new(false)),
            non_default_prompt: Arc::new(AtomicBool::new(false)),
            search_exit_move: SharedSearchExitMove::default(),
            pending_move: SharedCursorMove::default(),
            menu: SharedMenu(Arc::new(Mutex::new(menu))),
            file_menu: SharedFileMenu(Arc::new(Mutex::new(FileMenu {
                max_rows: 10,
                ..FileMenu::default()
            }))),
            file_index: SharedFileIndex::default_empty(),
            mode: SharedMode::new(AgentMode::Build),
            submitted: Cell::new(false),
            use_color: false,
        }
    }

    impl SharedFileIndex {
        fn default_empty() -> Self {
            Self(Arc::new(Mutex::new(LazyFileIndex::default())))
        }
    }

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("happycode_input_{label}_{nanos}_{seq}"));
        fs::create_dir_all(&dir).unwrap();
        dir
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
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            mode: helper.mode.clone(),
            exit_guard: exit_guard.clone(),
            allow_menu_complete: true,
        };
        let shift_tab = ModeToggle {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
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

    #[test]
    fn file_index_respects_gitignore_git_and_secret_files_and_refreshes() {
        let dir = make_temp_dir("file_index");
        fs::write(dir.join(".gitignore"), "target/\n*.log\n").unwrap();
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("target")).unwrap();
        fs::create_dir_all(dir.join(".git")).unwrap();
        fs::create_dir_all(dir.join("keys")).unwrap();

        fs::write(dir.join("src/agent.rs"), "").unwrap();
        fs::write(dir.join("src/agents.rs"), "").unwrap();
        fs::write(dir.join("src/input.rs"), "").unwrap();
        fs::write(dir.join("target/debug.rs"), "").unwrap();
        fs::write(dir.join("run.log"), "").unwrap();
        fs::write(dir.join(".git/config"), "").unwrap();
        fs::write(dir.join("config.toml"), "api_key = 'x'").unwrap();
        fs::write(dir.join(".env"), "SECRET=1").unwrap();
        fs::write(dir.join(".env.local"), "SECRET=2").unwrap();
        fs::write(dir.join("keys/server.pem"), "PEM").unwrap();
        fs::write(dir.join("keys/app.key"), "KEY").unwrap();
        fs::write(dir.join("credentials.json"), "{}").unwrap();

        let mut index = FileIndex::new(&dir);
        assert_eq!(
            index.files(),
            &["src/agent.rs", "src/agents.rs", "src/input.rs"]
        );

        // 新增文件在 refresh 后进入索引
        fs::write(dir.join("src/status.rs"), "").unwrap();
        index.refresh();
        assert!(index.files().contains(&"src/status.rs".to_string()));

        // 模糊打分：文件名连续前缀优于跨目录分散子序列
        let ranked = index.search("ag", 10);
        assert_eq!(ranked[0], "src/agent.rs");
        assert_eq!(ranked[1], "src/agents.rs");
        assert!(!ranked.contains(&"src/input.rs".to_string()));
        assert!(fuzzy_score("a_dir/g.rs", "ag").unwrap() < fuzzy_score("src/agent.rs", "ag").unwrap());
        assert_eq!(fuzzy_score("src/input.rs", "zzz"), None);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn at_path_completion_menu_does_not_disturb_slash_menu() {
        let dir = make_temp_dir("at_menu");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/agent.rs"), "").unwrap();
        fs::write(dir.join("src/agents.rs"), "").unwrap();
        fs::write(dir.join("src/input.rs"), "").unwrap();
        fs::write(dir.join("a_dir_g.rs"), "").unwrap();

        let mut helper = helper(ExitGuard::default(), menu_with(10));
        helper.file_index = SharedFileIndex::from_index(FileIndex::new(&dir));
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);

        let enter = EnterKey {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
        };
        let tab = ModeToggle {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            mode: helper.mode.clone(),
            exit_guard: helper.exit_guard.clone(),
            allow_menu_complete: true,
        };

        // 邮箱地址不触发 @path 补全
        assert_eq!(at_token("user@example.com", 16), None);
        // 光标后紧跟非空白不触发
        assert_eq!(at_token("检查 @ag的逻辑", 10), None);
        // 多行与行中均能识别 @ 词元
        assert_eq!(at_token("第一行\n@ag", 13), Some((10, "ag")));
        assert_eq!(at_token("检查 @ag 的逻辑", 10), Some((7, "ag")));

        // 行首 `/` 仍由命令菜单接管
        let slash_hint = helper.hint("/he", 3, &ctx).unwrap().0;
        assert!(slash_hint.contains("❯ /help"));
        assert!(helper.file_menu.lock().current("/he", 3).is_none());
        assert_eq!(enter.on_enter("/he", 3), None);

        // `检查 @ag` 弹出 @path 菜单，Tab/Enter 补全且带尾随空格
        let line = "检查 @ag";
        let hint = helper.hint(line, line.len(), &ctx).unwrap().0;
        assert!(hint.contains("❯ @src/agent.rs"), "{hint}");
        assert_eq!(tab.on_toggle(line, line.len()), None);
        assert_eq!(enter.on_enter(line, line.len()), Some(Cmd::Complete));
        let (start, items) = helper.complete(line, line.len(), &ctx).unwrap();
        assert_eq!(start, 7);
        assert_eq!(items, ["@src/agent.rs "]);

        // 下移选中第二项后补全目标跟着切换
        helper.file_menu.lock().step(true);
        let (_, items) = helper.complete(line, line.len(), &ctx).unwrap();
        assert_eq!(items, ["@src/agents.rs "]);

        // 窄屏渲染不折行
        for cols in 8..60 {
            for row in helper.file_menu.lock().render(cols, false) {
                assert!(row.width() < cols, "{cols}: {row}");
            }
        }

        // Ctrl+G 唤起外部编辑器时不会误把 top rule 标为 submitted
        helper.open_editor.arm();
        helper.highlight_char("hi", 2, CmdKind::ForcedRefresh);
        assert!(!helper.submitted.get());

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn trailing_backslash_continuation_and_editor_normalization() {
        assert!(ends_with_continuation("line1 \\"));
        assert!(ends_with_continuation("line1 \\\\\\"));
        assert!(!ends_with_continuation("line1 \\\\"));
        assert!(!ends_with_continuation("line1"));

        let helper = helper(ExitGuard::default(), Menu::default());
        let enter = EnterKey {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
        };
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);

        // 交互式续行通过 Cmd::Complete + LineBuffer::replace 推进光标至换行符之后
        assert_eq!(enter.on_enter("first\\", 6), Some(Cmd::Complete));
        assert_eq!(enter.on_enter("first\\\\", 7), None);
        assert_eq!(enter.on_enter("first\\", 3), None);

        let mut buf = LineBuffer::with_capacity(64);
        let mut listener = NoopListener;
        buf.update("first\\", 6, &mut listener);
        let (start, cands) = helper.complete(buf.as_str(), buf.pos(), &ctx).unwrap();
        assert_eq!((start, cands.as_slice()), (5, &["\n".to_string()][..]));
        helper.apply_update(&mut buf, start, &cands[0], &mut listener);
        assert_eq!((buf.as_str(), buf.pos()), ("first\n", 6));
        for ch in "second".chars() {
            buf.insert(ch, 1, &mut listener);
        }
        assert_eq!((buf.as_str(), buf.pos()), ("first\nsecond", 12));

        // 三个反斜杠续行只消费末尾一个
        buf.update("first\\\\\\", 8, &mut listener);
        let (start, cands) = helper.complete(buf.as_str(), buf.pos(), &ctx).unwrap();
        helper.apply_update(&mut buf, start, &cands[0], &mut listener);
        assert_eq!((buf.as_str(), buf.pos()), ("first\\\\\n", 8));

        assert_eq!(normalize_edited_text("a", "a\nb\n".to_string()), "a\nb");
        assert_eq!(normalize_edited_text("a", "a\r\nb\r\n\r\n".to_string()), "a\nb\n");
        assert_eq!(normalize_edited_text("", "\n".to_string()), "");
    }

    #[test]
    fn cursor_movement_refreshes_at_menu_and_prevents_stale_actions() {
        let dir = make_temp_dir("cursor_move");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/agent.rs"), "").unwrap();
        fs::write(dir.join("src/agents.rs"), "").unwrap();

        let mut helper = helper(ExitGuard::default(), menu_with(10));
        helper.file_index = SharedFileIndex::from_index(FileIndex::new(&dir));
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);

        let enter = EnterKey {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
        };
        let tab = ModeToggle {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            mode: helper.mode.clone(),
            exit_guard: helper.exit_guard.clone(),
            allow_menu_complete: true,
        };
        let move_left = CursorMoveKey {
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            kind: CursorMove::Backward,
        };

        // 输入「检查 @ag 」后左移到 g 后方：菜单未渲染前不会静默劫持，经 refresh_line(hint) 后立即弹出并可补全
        let mut buf = LineBuffer::with_capacity(64);
        let mut listener = NoopListener;
        let line = "检查 @ag ";
        buf.update(line, line.len(), &mut listener);
        let _ = helper.hint(buf.as_str(), buf.pos(), &ctx);
        assert!(!helper.file_menu.lock().is_open());

        assert_eq!(move_left.on_move(buf.as_str(), buf.pos(), 1, true), Some(Cmd::Complete));
        let (start, cands) = helper.complete(buf.as_str(), buf.pos(), &ctx).unwrap();
        helper.apply_update(&mut buf, start, &cands[0], &mut listener);
        assert_eq!(buf.pos(), 10);
        // 菜单尚未渲染到屏幕时 Enter/Tab 不会对不可见菜单误触发补全
        assert_eq!(enter.on_enter(buf.as_str(), buf.pos()), None);
        // complete_line 紧接着调用 refresh_line() -> hint() 展示菜单，随后 Tab/Enter 均按可见菜单补全
        assert!(helper.hint(buf.as_str(), buf.pos(), &ctx).unwrap().0.contains("❯ @src/agent.rs"));
        assert_eq!(tab.on_toggle(buf.as_str(), buf.pos()), None);
        assert_eq!(helper.mode.get(), AgentMode::Build);
        assert_eq!(enter.on_enter(buf.as_str(), buf.pos()), Some(Cmd::Complete));

        // 未经 hint() 直接移出 @ 词元到行首，残留菜单不会误拦截 Tab 或 Enter
        assert_eq!(tab.on_toggle(buf.as_str(), 0), Some(Cmd::Repaint));
        assert_eq!(helper.mode.get(), AgentMode::Plan);
        assert_eq!(enter.on_enter(buf.as_str(), 0), None);
        let _ = helper.hint(buf.as_str(), 0, &ctx);
        assert!(!helper.file_menu.lock().is_open());

        // 无 @ 且菜单关闭时不介入默认光标移动
        assert_eq!(move_left.on_move("plain text", 1, 1, true), None);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn direct_reader_consumes_continuations_and_preserves_eof_line() {
        let mut out = Vec::new();
        let mut cur = io::Cursor::new(b"first\\\nsecond\n".as_slice());
        assert_eq!(
            read_direct_with_continuations(&mut cur, &mut out, Some("> ")).unwrap(),
            "first\nsecond"
        );
        assert_eq!(out, b"> ");

        let mut cur = io::Cursor::new(b"a\\\r\nb\\\nc\n".as_slice());
        assert_eq!(
            read_direct_with_continuations(&mut cur, io::sink(), None).unwrap(),
            "a\nb\nc"
        );

        let mut cur = io::Cursor::new(b"first\\\\\n".as_slice());
        assert_eq!(
            read_direct_with_continuations(&mut cur, io::sink(), None).unwrap(),
            "first\\\\"
        );

        // 末行以反斜杠结尾且立即 EOF 时不丢弃内容
        let mut cur = io::Cursor::new(b"first\\".as_slice());
        assert_eq!(
            read_direct_with_continuations(&mut cur, io::sink(), None).unwrap(),
            "first\\"
        );

        let mut cur = io::Cursor::new(b"first\\\n".as_slice());
        assert_eq!(
            read_direct_with_continuations(&mut cur, io::sink(), None).unwrap(),
            "first\\"
        );

        let mut cur = io::Cursor::new(b"".as_slice());
        assert!(matches!(
            read_direct_with_continuations(&mut cur, io::sink(), None),
            Err(ReadlineError::Eof)
        ));

        let mut cur = io::Cursor::new(b"\n".as_slice());
        assert_eq!(
            read_direct_with_continuations(&mut cur, io::sink(), None).unwrap(),
            ""
        );
    }

    #[test]
    fn temp_file_guard_cleans_up_on_write_error() {
        let dir = make_temp_dir("temp_cleanup");
        let path = dir.join("draft.md");
        fs::write(&path, "partial").unwrap();
        let res = init_temp_file(path.clone(), || Err(io::Error::other("disk full")));
        assert!(res.is_err());
        assert!(!path.exists(), "写入失败后临时文件应被清理");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn newline_shortcut_does_not_mark_input_as_submitted() {
        let helper = helper(ExitGuard::default(), Menu::default());
        let newline = NewlineKey {
            inserting_newline: helper.inserting_newline.clone(),
            search_exit_move: helper.search_exit_move.clone(),
        };

        // 模拟 Ctrl+J / Alt+Enter -> command::execute(ForcedRefresh) -> edit_insert(Other)
        assert_eq!(newline.on_newline(), Some(Cmd::Newline));
        helper.highlight_char("line1", 5, CmdKind::ForcedRefresh);
        assert!(!helper.submitted.get());
        assert_eq!(helper.highlight_prompt("──\n❯ ", true), "──\n❯ ");
        helper.highlight_char("line1\n", 6, CmdKind::Other);
        assert!(!helper.submitted.get());

        // 即使跳过 ForcedRefresh，后续 CmdKind::Other 也会清零标记，避免吞掉真实提交
        assert_eq!(newline.on_newline(), Some(Cmd::Newline));
        helper.highlight_char("line1\nline2", 11, CmdKind::Other);
        helper.highlight_char("line1\nline2", 11, CmdKind::ForcedRefresh);
        assert!(helper.submitted.get());
        assert_eq!(helper.highlight_prompt("──\n❯ ", true), "\n❯ ");
    }

    #[test]
    fn reverse_search_keeps_native_keys_and_never_poisons_pending_move() {
        let dir = make_temp_dir("reverse_search");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/agent.rs"), "").unwrap();

        let mut helper = helper(ExitGuard::default(), menu_with(10));
        helper.file_index = SharedFileIndex::from_index(FileIndex::new(&dir));
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);

        let move_end = CursorMoveKey {
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            kind: CursorMove::End,
        };
        let move_right = CursorMoveKey {
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            kind: CursorMove::Forward,
        };
        let enter = EnterKey {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
        };
        let tab = ModeToggle {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            mode: helper.mode.clone(),
            exit_guard: helper.exit_guard.clone(),
            allow_menu_complete: true,
        };
        let down = MenuKey {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            down: true,
        };
        let newline = NewlineKey {
            inserting_newline: helper.inserting_newline.clone(),
            search_exit_move: helper.search_exit_move.clone(),
        };

        // Ctrl+R 搜索期间 highlight_prompt 传入 default=false
        let _ = helper.highlight_prompt("(reverse-i-search)`g': ", false);
        assert!(helper.non_default_prompt.load(Ordering::Relaxed));
        let recalled = "检查 @ag 并解释";

        // 1) Tab / ↓ 返回 Repaint 退出搜索并恢复默认提示符，避免卡在 reverse-i-search
        assert_eq!(tab.on_toggle(recalled, 9), Some(Cmd::Repaint));
        assert_eq!(down.on_step(recalled, 9, 1), Some(Cmd::Repaint));
        assert_eq!(enter.on_enter(recalled, 9), None);
        // 行尾按 → 也返回 Repaint，避免命中 Cmd::CompleteHint 滞留搜索提示
        assert_eq!(move_right.on_move("检查 @ag", 10, 1, true), Some(Cmd::Repaint));

        // 2) 搜索期间按 Ctrl+J / Alt+Enter 直接返回 Cmd::Newline 并置位防误提交标记
        assert_eq!(newline.on_newline(), Some(Cmd::Newline));
        helper.highlight_char(recalled, 9, CmdKind::ForcedRefresh);
        assert!(!helper.submitted.get());
        let _ = helper.highlight_prompt("──\n❯ ", true);
        assert!(!helper.non_default_prompt.load(Ordering::Relaxed));
        helper.highlight_char("检查 @ag\n 并解释", 10, CmdKind::Other);

        // 3) 搜索 `g`（光标在 g 前 pos=9）后按 → 退出：hint() 按移动后位置 pos=10 渲染菜单，随后 Enter 补全所见项
        let _ = helper.highlight_prompt("(reverse-i-search)`g': ", false);
        assert_eq!(move_right.on_move(recalled, 9, 1, true), None);
        assert!(!helper.pending_move.prepare_complete());
        let shown = helper.hint(recalled, 9, &ctx).unwrap().0;
        let _ = helper.highlight_prompt("──\n❯ ", true);
        assert!(shown.contains("❯ @src/agent.rs"), "{shown}");
        assert_eq!(enter.on_enter(recalled, 10), Some(Cmd::Complete));
        let (start, items) = helper.complete(recalled, 10, &ctx).unwrap();
        assert_eq!(start, 7);
        assert_eq!(items, ["@src/agent.rs "]);

        // 4) 搜索含 @token 记录后按 End 移到行尾退出：菜单与 Enter/Tab 严格一致
        let short = "检查 @ag";
        let _ = helper.highlight_prompt("(reverse-i-search)`ag': ", false);
        assert_eq!(move_end.on_move(short, 0, 1, true), None);
        let shown = helper.hint(short, 0, &ctx).unwrap().0;
        let _ = helper.highlight_prompt("──\n❯ ", true);
        assert!(shown.contains("❯ @src/agent.rs"), "{shown}");
        assert_eq!(enter.on_enter(short, short.len()), Some(Cmd::Complete));
        assert_eq!(tab.on_toggle(short, short.len()), None);

        // 5) 防御性清零残留 pending_move
        helper.pending_move.queue(CursorMove::End, 1);
        assert_eq!(enter.on_enter(short, short.len()), Some(Cmd::Complete));
        let (start, items) = helper.complete(short, short.len(), &ctx).unwrap();
        assert_eq!(start, 7);
        assert_eq!(items, ["@src/agent.rs "]);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn recalled_history_keeps_menu_open_after_search_exit_step_and_enter() {
        let dir = make_temp_dir("recalled_search_exit");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/agent.rs"), "").unwrap();
        fs::write(dir.join("src/agents.rs"), "").unwrap();

        let mut helper = helper(ExitGuard::default(), menu_with(10));
        helper.file_index = SharedFileIndex::from_index(FileIndex::new(&dir));
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);

        let move_end = CursorMoveKey {
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            kind: CursorMove::End,
        };
        let down = MenuKey {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            down: true,
        };
        let enter = EnterKey {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
        };

        let line = "检查 @src/agent.rs";
        // 1) 普通 ↑ 翻阅历史（菜单关闭）仍抑制 @path 弹窗
        helper
            .file_menu
            .lock()
            .update(line, line.len(), true, &helper.file_index);
        assert!(!helper.file_menu.lock().is_open());

        // 2) 在同一历史行上 Ctrl+R 搜 `agent` 后按 End 退出，菜单展开
        let _ = helper.highlight_prompt("(reverse-i-search)`agent': ", false);
        assert_eq!(move_end.on_move(line, 11, 1, true), None);
        let shown = helper.hint(line, 11, &ctx).unwrap().0;
        let _ = helper.highlight_prompt("──\n❯ ", true);
        assert!(shown.contains("❯ @src/agent.rs"), "{shown}");
        assert!(shown.contains("@src/agents.rs"), "{shown}");

        // 3) 按 ↓ 选中第二项，随后即使重绘时 recalled=true（模拟 ctx.history_index 仍指向该条），菜单仍保持打开
        assert_eq!(down.on_step(line, line.len(), 1), Some(Cmd::Repaint));
        helper
            .file_menu
            .lock()
            .update(line, line.len(), true, &helper.file_index);
        assert!(helper.file_menu.lock().is_open());
        let rows = helper.file_menu.lock().render(80, false);
        assert!(rows.iter().any(|r| r.contains("❯ @src/agents.rs")), "{rows:?}");

        // 4) 按 Enter 插入刚刚选中的第二个候选，而非提交原始历史文本
        assert_eq!(enter.on_enter(line, line.len()), Some(Cmd::Complete));
        let (start, items) = helper.complete(line, line.len(), &ctx).unwrap();
        assert_eq!(start, 7);
        assert_eq!(items, ["@src/agents.rs "]);

        // 5) 切换到其他历史行（不同 line）时仍正常抑制弹窗
        let other = "另一条 @src/agent.rs";
        helper
            .file_menu
            .lock()
            .update(other, other.len(), true, &helper.file_index);
        assert!(!helper.file_menu.lock().is_open());

        // 6) `/` 命令菜单与 `@path` 共享同一 recalled 语义：搜索退出展开后重绘不误关，切换他行仍抑制
        let slash = "/mo";
        helper.menu.lock().update(slash, true);
        assert!(helper.menu.lock().current(slash).is_none());
        let _ = helper.highlight_prompt("(reverse-i-search)`mo': ", false);
        assert_eq!(move_end.on_move(slash, 0, 1, true), None);
        let slash_shown = helper.hint(slash, 0, &ctx).unwrap().0;
        let _ = helper.highlight_prompt("──\n❯ ", true);
        assert!(slash_shown.contains("❯ /model"), "{slash_shown}");
        assert!(slash_shown.contains("/mode"), "{slash_shown}");
        assert_eq!(down.on_step(slash, slash.len(), 1), Some(Cmd::Repaint));
        helper.menu.lock().update(slash, true);
        assert_eq!(
            helper.menu.lock().current(slash).map(|i| i.command.as_str()),
            Some("/mode")
        );
        helper.menu.lock().update("/help", true);
        assert!(helper.menu.lock().current("/help").is_none());

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unsupported_terminals_route_to_direct_reader() {
        for term in ["dumb", "DUMB", "cons25", "emacs"] {
            assert!(is_unsupported_term_name(term), "{term}");
            assert!(should_use_direct_reader(true, Some((80, 24)), Some(term)));
        }
        assert!(!is_unsupported_term_name("xterm-256color"));
        assert!(!should_use_direct_reader(
            true,
            Some((80, 24)),
            Some("xterm-256color")
        ));
        assert!(should_use_direct_reader(
            false,
            Some((80, 24)),
            Some("xterm-256color")
        ));
        assert!(should_use_direct_reader(true, None, Some("xterm-256color")));
    }

    #[test]
    fn multiline_vertical_navigation_refreshes_at_menu_and_keeps_history_at_edges() {
        let dir = make_temp_dir("multiline_nav");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/agent.rs"), "").unwrap();
        fs::write(dir.join("src/agents.rs"), "").unwrap();

        let mut helper = helper(ExitGuard::default(), menu_with(10));
        helper.file_index = SharedFileIndex::from_index(FileIndex::new(&dir));
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);

        let up = MenuKey {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            down: false,
        };
        let down = MenuKey {
            menu: helper.menu.clone(),
            file_menu: helper.file_menu.clone(),
            search_exit_move: helper.search_exit_move.clone(),
            pending_move: helper.pending_move.clone(),
            non_default_prompt: helper.non_default_prompt.clone(),
            down: true,
        };

        let mut buf = LineBuffer::with_capacity(128);
        let mut listener = NoopListener;
        let text = "请检查 @ag\n第二行很长呀";
        buf.update(text, text.len(), &mut listener);
        assert!(!helper.hint(buf.as_str(), buf.pos(), &ctx).unwrap().0.contains("@src/agent.rs"));

        // 从第二行按 ↑ 跨行移到第一行 `@ag` 后方，触发 Cmd::Complete + refresh_line 展示菜单
        assert_eq!(up.on_step(buf.as_str(), buf.pos(), 1), Some(Cmd::Complete));
        let (start, cands) = helper.complete(buf.as_str(), buf.pos(), &ctx).unwrap();
        helper.apply_update(&mut buf, start, &cands[0], &mut listener);
        assert_eq!(&buf.as_str()[..buf.pos()], "请检查 @ag");
        assert!(helper.hint(buf.as_str(), buf.pos(), &ctx).unwrap().0.contains("❯ @src/agent.rs"));

        // 此时第一行按 ↑ 是在 @path 菜单内循环，而无 @ 菜单时首行 ↑ 与末行 ↓ 仍保留历史翻阅
        assert_eq!(up.on_step(buf.as_str(), buf.pos(), 1), Some(Cmd::Repaint));
        assert_eq!(up.on_step("第一行\n第二行", 0, 1), None);
        assert_eq!(down.on_step("第一行\n第二行", "第一行\n第二行".len(), 1), None);
        assert_eq!(up.on_step("第一行 @ag\n第二行", 0, 1), None);
        assert_eq!(down.on_step("第一行 @ag\n第二行", "第一行 @ag\n第二行".len(), 1), None);

        // 从第一行移入第二行末尾 `@ag`
        let text2 = "第一行很长呀\n@ag";
        buf.update(text2, text2.len() - 4, &mut listener);
        assert_eq!(down.on_step(buf.as_str(), buf.pos(), 1), Some(Cmd::Complete));
        let (start, cands) = helper.complete(buf.as_str(), buf.pos(), &ctx).unwrap();
        helper.apply_update(&mut buf, start, &cands[0], &mut listener);
        assert_eq!(buf.pos(), buf.as_str().len());
        assert!(helper.hint(buf.as_str(), buf.pos(), &ctx).unwrap().0.contains("❯ @src/agent.rs"));

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn supports_interactive_selector_checks_tty_and_term() {
        use std::ffi::OsStr;

        assert!(supports_interactive_selector_for(true, true, None));
        assert!(supports_interactive_selector_for(
            true,
            true,
            Some(OsStr::new("xterm-256color"))
        ));
        assert!(!supports_interactive_selector_for(
            true,
            true,
            Some(OsStr::new("dumb"))
        ));
        assert!(!supports_interactive_selector_for(
            false,
            true,
            Some(OsStr::new("xterm-256color"))
        ));
        assert!(!supports_interactive_selector_for(
            true,
            false,
            Some(OsStr::new("xterm-256color"))
        ));
        #[cfg(not(unix))]
        assert!(!supports_interactive_selector());
    }

    #[test]
    fn selector_navigation_and_rendering_bounds() {
        assert_eq!(apply_selector_key(SelectorKey::Up, 0, 0), SelectorAction::Cancel);
        assert_eq!(apply_selector_key(SelectorKey::Down, 0, 1), SelectorAction::Move(0));
        assert_eq!(apply_selector_key(SelectorKey::Up, 0, 3), SelectorAction::Move(2));
        assert_eq!(apply_selector_key(SelectorKey::Down, 2, 3), SelectorAction::Move(0));
        assert_eq!(apply_selector_key(SelectorKey::Confirm, 1, 3), SelectorAction::Confirm(1));
        assert_eq!(apply_selector_key(SelectorKey::Cancel, 1, 3), SelectorAction::Cancel);
        assert_eq!(apply_selector_key(SelectorKey::Other, 1, 3), SelectorAction::Ignore);

        let items: Vec<(String, String)> = (0..15)
            .map(|i| (format!("session-{i}"), format!("说明内容第 {i} 条")))
            .collect();
        for cols in 10..80 {
            for row in render_selector_rows("选择会话", &items, 12, cols, 10, false) {
                assert!(row.width() < cols, "{cols}: {row}");
            }
        }
        let overflow_rows = render_selector_rows("选择会话", &items, 12, 80, 10, false);
        assert!(overflow_rows.iter().any(|row| row.contains("❯ session-12")));
        assert!(overflow_rows.last().unwrap().contains("13/15"));

        let short_rows = render_selector_rows("选择会话", &items[..2], 1, 80, 10, false);
        assert!(short_rows.iter().any(|row| row.contains("❯ session-1")));
        assert!(short_rows.last().unwrap().starts_with("  ↑↓/j/k"));

        // 空列表或非交互环境安全回退为 Ok(None)
        assert_eq!(select_interactive("空列表", &[], false).unwrap(), None);
        if !supports_interactive_selector() {
            assert_eq!(select_interactive("选择会话", &items, false).unwrap(), None);
        }
    }

    #[test]
    fn settings_panel_switches_values_in_place() {
        let mut settings = vec![
            SettingRow {
                label: "运行时输入",
                options: vec![("立刻发出", "马上看到"), ("排队", "稍后处理")],
                selected: 0,
            },
            SettingRow {
                label: "记忆召回",
                options: vec![("自动", "语义筛选"), ("本地", "只按词匹配"), ("关闭", "不注入")],
                selected: 2,
            },
        ];
        let render = |settings: &[SettingRow], focus, cols| {
            render_settings("设置", settings, focus, None, cols, false)
        };
        assert_eq!(
            render(&settings, 0, 80),
            [
                "  设置",
                "❯ 运行时输入  < 立刻发出 >",
                "  记忆召回    < 关闭 >",
                "  马上看到",
                "  ↑↓ 选择 · ←→/空格/回车 切换 · Esc 关闭",
            ]
        );

        // 只改选中的那一项，首尾相接
        settings[1].switch(true);
        assert_eq!((settings[0].selected, settings[1].selected), (0, 0));
        settings[1].switch(false);
        assert_eq!(settings[1].selected, 2);
        settings[0].switch(false);
        assert_eq!(settings[0].selected, 1);
        // 尖括号不动，只换里面的文字
        assert_eq!(render(&settings, 0, 80)[1], "❯ 运行时输入  <   排队   >");
        assert_eq!(render(&settings, 0, 80)[3], "  稍后处理");
        let warned = render_settings("设置", &settings, 0, Some("仅本次有效"), 80, false);
        assert_eq!(warned[3], "  ! 仅本次有效");

        // 任何宽度都不折行
        for cols in 10..80 {
            for row in render(&settings, 1, cols) {
                assert!(row.width() < cols, "{cols}: {row}");
            }
        }

        // 普通选择器不响应左右键
        for key in [SelectorKey::Prev, SelectorKey::Next] {
            assert_eq!(apply_selector_key(key, 1, 3), SelectorAction::Ignore);
        }
    }

    #[cfg(unix)]
    #[test]
    fn selector_reads_switch_keys() {
        let mut pending = b"\x1b[C\x1b[D\x1bOC lh\r".to_vec();
        let mut keys = Vec::new();
        while !pending.is_empty() {
            keys.push(read_selector_key(&mut pending).unwrap());
        }
        use SelectorKey::{Confirm, Next, Prev};
        assert_eq!(keys, [Next, Prev, Next, Next, Next, Prev, Confirm]);
    }
}
