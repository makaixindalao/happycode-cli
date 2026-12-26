//! 交互层：运行期间常驻底部的实时区域。
//!
//! 正文照常逐字写出并进入终端回滚历史，底栏始终重绘在正文下方。不变量：两次写出之间，终端光标
//! 停在底栏的输入行（输入法候选窗才会出现在正确位置），`Parked` 记录它到正文末尾的距离；每次写出都
//! 先回到正文末尾，清除其后内容并续写正文，再重绘底栏。

use std::io::{self, Write};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::composer::{Composer, Draft};
use crate::inbox::Inbox;
use crate::menu::{MENU_MAX_ROWS, SharedMenu};
use crate::status::{StatusInfo, render_status, rule};
use crate::style::{
    ACCENT, ACCENT_STRONG, MUTED, PROMPT, RESET, WARNING, fit, format_elapsed, paint, strip_control,
};

/// 底栏转圈与耗时的刷新间隔
pub const TICK: Duration = Duration::from_millis(100);
/// 读取按键的间隔，短到感觉不出延迟
pub const KEY_POLL: Duration = Duration::from_millis(20);

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
/// 底栏自上而下：动作行、上边线、输入行、下边线、状态栏；`/` 命令菜单打开时夹在后两者之间。
/// 另给正文留出最小可视空间
const FOOTER_ROWS: usize = 5;
/// 动作行上方最多显示几行待处理的消息
const MAX_PENDING_ROWS: usize = 3;
const MIN_ROWS: usize = FOOTER_ROWS + 4;
const MIN_COLS: usize = 20;

/// 同步输出（DEC 2026）：支持的终端会整帧呈现，不支持的终端会忽略
const SYNC_BEGIN: &str = "\x1b[?2026h";
const SYNC_END: &str = "\x1b[?2026l";
const HIDE_CURSOR: &str = "\x1b[?25l";
const SHOW_CURSOR: &str = "\x1b[?25h";
const ERASE_BELOW: &str = "\x1b[J";
const ERASE_LINE_END: &str = "\x1b[K";
/// 括号粘贴（DEC 2004）：粘贴的多行文本作为整体到达，不会被当成多次回车
const PASTE_ON: &str = "\x1b[?2004h";
const PASTE_OFF: &str = "\x1b[?2004l";

/// 可克隆的屏幕句柄；没有底栏时等价于直接写 stdout
#[derive(Clone)]
pub struct Screen {
    inner: Arc<Mutex<Inner>>,
    inbox: Inbox,
    menu: SharedMenu,
    use_color: bool,
}

#[derive(Default)]
struct Inner {
    pending: String,
    cursor: Cursor,
    live: Option<Live>,
    /// 第一次没能写出正文的原因；之后的正文不再写出，以免中间缺一段
    write_error: Option<io::Error>,
}

struct Live {
    status: StatusInfo,
    activity: String,
    stage_progress: Option<String>,
    transient_progress: Option<String>,
    retry_countdown: Option<(u32, u32, Instant)>,
    composer: Composer,
    inbox: Inbox,
    started: Instant,
    frame: usize,
    size: (usize, usize),
    parked: Option<Parked>,
    tty: QuietTty,
}

impl Live {
    fn sync_active_progress(&mut self) -> bool {
        let next = self
            .transient_progress
            .clone()
            .or_else(|| self.stage_progress.clone());
        if self.status.active_progress != next {
            self.status.active_progress = next;
            true
        } else {
            false
        }
    }
}

/// 光标停在输入行时，回到正文末尾所需的信息
#[derive(Debug, PartialEq, Eq)]
struct Parked {
    /// 正文末尾与输入行之间各行的显示宽度
    above: Vec<usize>,
    /// 光标在输入行的列号
    col: usize,
}

impl Screen {
    pub fn new(use_color: bool) -> Self {
        Self {
            inner: Arc::default(),
            inbox: Inbox::default(),
            menu: SharedMenu::default(),
            use_color,
        }
    }

    /// 底栏所展示的收件箱
    pub fn inbox(&self) -> Inbox {
        self.inbox.clone()
    }

    /// 底栏里的 `/` 命令菜单，与空闲时的输入框共用
    pub fn menu(&self) -> SharedMenu {
        self.menu.clone()
    }

    /// 显示底栏，直到返回的守卫结束；终端过小或输出不是终端时不显示。
    /// `draft` 是此前尚未发出的输入
    pub fn begin(&self, status: StatusInfo, activity: &str, draft: Draft) -> LiveGuard {
        let size = terminal_size().filter(|&(cols, rows)| cols >= MIN_COLS && rows >= MIN_ROWS);
        let Some(size) = size else {
            return LiveGuard {
                screen: self.clone(),
                draft,
            };
        };
        let mut inner = self.lock();
        inner.cursor = Cursor::default();
        inner.live = Some(Live {
            status,
            activity: activity.to_string(),
            stage_progress: None,
            transient_progress: None,
            retry_countdown: None,
            composer: Composer::new(draft, self.menu()),
            inbox: self.inbox(),
            started: Instant::now(),
            frame: 0,
            size,
            parked: None,
            tty: QuietTty::new(),
        });
        emit_into(&mut inner, PASTE_ON);
        inner.commit(self.use_color);
        LiveGuard {
            screen: self.clone(),
            draft: Draft::default(),
        }
    }

    /// 正文没能全部写出的原因
    pub fn take_write_error(&self) -> Option<io::Error> {
        self.lock().write_error.take()
    }

    pub fn is_live(&self) -> bool {
        self.lock().live.is_some()
    }

    /// 正文可用列数；输出不是终端时返回足够大的值，不做截断
    pub fn cols(&self) -> usize {
        terminal_size().map_or(1000, |(cols, _)| cols)
    }

    pub fn set_activity(&self, activity: &str) {
        if let Some(live) = &mut self.lock().live {
            live.activity = activity.to_string();
        }
    }

    pub fn update_status(&self, update: impl FnOnce(&mut StatusInfo)) {
        if let Some(live) = &mut self.lock().live {
            update(&mut live.status);
        }
    }

    /// 更新底栏瞬态进度文案（并行工具/波次/重试倒计时）；置 `None` 时自动恢复常驻阶段进度
    pub fn set_progress(&self, progress: Option<String>) {
        let normalized = normalize_progress(progress);
        let mut inner = self.lock();
        if let Some(live) = &mut inner.live {
            live.transient_progress = normalized;
            if live.sync_active_progress() {
                inner.repaint(self.use_color);
            }
        }
    }

    /// 更新底栏常驻工作流阶段进度（不会被瞬态思考/重试/并行清理覆盖）
    pub fn set_stage_progress(&self, progress: Option<String>) {
        let normalized = normalize_progress(progress);
        let mut inner = self.lock();
        if let Some(live) = &mut inner.live {
            live.stage_progress = normalized;
            if live.sync_active_progress() {
                inner.repaint(self.use_color);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn init_live_for_test(&self) {
        self.lock().live = Some(tests::live((80, 24)));
    }

    #[cfg(test)]
    pub(crate) fn active_progress_for_test(&self) -> Option<String> {
        self.lock()
            .live
            .as_ref()
            .and_then(|l| l.status.active_progress.clone())
    }

    /// 设置或清除底栏 `LlmRetry` 退避倒计时（随每次 `tick()` 实时刷新剩余秒数；无变更时不重绘）
    pub fn set_retry_countdown(&self, countdown: Option<(u32, u32, u64)>) {
        let mut inner = self.lock();
        if let Some(live) = &mut inner.live {
            if countdown.is_none() && live.retry_countdown.is_none() {
                return;
            }
            live.retry_countdown = countdown.map(|(attempt, max_attempts, delay_ms)| {
                (attempt, max_attempts, Instant::now() + Duration::from_millis(delay_ms))
            });
            inner.repaint(self.use_color);
        }
    }

    /// 推进转圈动画与耗时
    pub fn tick(&self) {
        let mut inner = self.lock();
        if let Some(live) = &mut inner.live {
            live.frame += 1;
            inner.repaint(self.use_color);
        }
    }

    /// 处理运行期间的按键；每发出一行调用一次 `submit`
    pub fn poll_input(&self, mut submit: impl FnMut(String)) {
        let mut inner = self.lock();
        let Some(live) = &mut inner.live else { return };
        let input = live.tty.read_ready();
        if input.is_empty() {
            live.composer.idle();
            return;
        }
        live.composer.feed(&input, &self.inbox, &mut submit);
        inner.repaint(self.use_color);
    }

    /// 把一段键入内容放进草稿；没有底栏或键盘不可用时返回 `false`
    pub fn keep_typed(&self, text: &str) -> bool {
        match &mut self.lock().live {
            Some(live) if live.tty.is_interactive() => {
                live.composer.insert_text(text.trim_end_matches(['\r', '\n']));
                true
            }
            _ => false,
        }
    }

    /// 在底栏输入行里提问并读取一行回答；`cancelled` 变为真或输入结束时返回 `None`
    pub fn ask(&self, prompt: &str, cancelled: impl Fn() -> bool) -> Option<String> {
        let use_color = self.use_color;
        let mut inner = self.lock();
        inner.commit(use_color);
        let mut frame = inner.return_to_body().0;
        let Inner {
            cursor,
            live,
            write_error,
            ..
        } = &mut *inner;
        let Some(live) = live else {
            if let Err(err) = write_out(prompt)
                && write_error.is_none()
            {
                *write_error = Some(err);
            }
            return read_answer(cancelled);
        };

        let waiting = format!("{} 等待确认", paint(use_color, WARNING, "!"));
        frame.push_str(&live.draw(cursor, &waiting, prompt, strip_control(prompt).width(), &[], use_color));
        if live.parked.is_none() {
            frame.push_str(prompt);
        }
        let seq = format!("{SYNC_BEGIN}{HIDE_CURSOR}{frame}{PASTE_OFF}{SHOW_CURSOR}{SYNC_END}");
        if let Err(err) = write_out(&seq)
            && write_error.is_none()
        {
            *write_error = Some(err);
        }
        live.tty.accept_fresh_input();
        let answer = read_answer(cancelled);
        live.tty.silence();

        // 用户按下回车时终端已回显一次换行，先回到输入行
        let echoed = if answer.is_some() && live.parked.is_some() { "\x1b[1A" } else { "" };
        emit_into(&mut inner, &format!("{echoed}{PASTE_ON}"));
        inner.commit(use_color);
        answer
    }

    /// 擦除底栏并写完剩余正文，返回未发出的草稿
    fn end(&self) -> Option<Draft> {
        let mut inner = self.lock();
        let (back, _) = inner.return_to_body();
        let live = inner.live.take()?;
        let rest = std::mem::take(&mut inner.pending);
        inner.cursor.advance(&rest, live.size.0);
        let newline = if inner.cursor.col > 0 { "\r\n" } else { "" };
        inner.cursor = Cursor::default();
        emit_into(
            &mut inner,
            &format!(
                "{SYNC_BEGIN}{back}{ERASE_BELOW}{rest}{RESET}{newline}{PASTE_OFF}{SHOW_CURSOR}{SYNC_END}"
            ),
        );
        Some(live.composer.into_draft())
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Write for Screen {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.lock().pending.push_str(&String::from_utf8_lossy(buf));
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.lock().commit(self.use_color);
        Ok(())
    }
}

/// 结束或释放时擦除底栏，并恢复光标与终端模式
pub struct LiveGuard {
    screen: Screen,
    draft: Draft,
}

impl LiveGuard {
    /// 结束显示，返回运行期间键入但未发出的草稿
    pub fn finish(mut self) -> Draft {
        self.screen
            .end()
            .unwrap_or_else(|| std::mem::take(&mut self.draft))
    }
}

impl Drop for LiveGuard {
    fn drop(&mut self) {
        self.screen.end();
    }
}

impl Inner {
    fn record_write_error(&mut self, err: io::Error) {
        if self.write_error.is_none() {
            self.write_error = Some(err);
        }
    }

    /// 写出待输出正文，并在其下方重绘底栏
    fn commit(&mut self, use_color: bool) {
        let (back, _) = self.return_to_body();
        let Some(live) = &mut self.live else {
            let chunk = std::mem::take(&mut self.pending);
            if !chunk.is_empty() && self.write_error.is_none() {
                emit_into(self, &chunk);
            }
            return;
        };
        let ready = self.cursor.advance(&self.pending, live.size.0);
        let text: String = self.pending.drain(..ready).collect();
        let footer = live.draw_running(&self.cursor, use_color);
        emit_into(
            self,
            &format!("{SYNC_BEGIN}{HIDE_CURSOR}{back}{ERASE_BELOW}{text}{footer}{SHOW_CURSOR}{SYNC_END}"),
        );
    }

    /// 只重绘底栏；尺寸没变时逐行原地覆盖，不先清屏，避免闪烁
    fn repaint(&mut self, use_color: bool) {
        let (back, resized) = self.return_to_body();
        let Some(live) = &mut self.live else { return };
        let erase = if resized { ERASE_BELOW } else { "" };
        let footer = live.draw_running(&self.cursor, use_color);
        emit_into(
            self,
            &format!("{SYNC_BEGIN}{HIDE_CURSOR}{back}{erase}{footer}{SHOW_CURSOR}{SYNC_END}"),
        );
    }

    /// 生成从输入行回到正文末尾的控制序列，并返回窗口尺寸是否变化。
    /// 宽度变化时终端已把正文与底栏重新折行，按新宽度重新推算位置
    fn return_to_body(&mut self) -> (String, bool) {
        let Some(live) = &mut self.live else {
            return (String::new(), false);
        };
        let size = terminal_size().unwrap_or(live.size);
        let resized = size != live.size;
        if size.0 != live.size.0 {
            // tmux 重排含宽字符的行时，折行位置与实际宽度不符，列号无从推算；
            // 此时从正文下方的空行续写，宁可多一次换行也不覆盖已有文字
            let unpredictable = std::env::var_os("TMUX").is_some() && self.cursor.has_wide_chars();
            match &mut live.parked {
                Some(parked) if unpredictable && self.cursor.col > 0 => {
                    parked.above.remove(0);
                    self.cursor.break_line();
                }
                _ => {
                    let held = self.cursor.reflow(size.0);
                    self.pending.insert_str(0, &held);
                }
            }
        }
        live.size = size;
        let back = live
            .parked
            .take()
            .map_or_else(String::new, |parked| parked.return_to(&self.cursor, size.0));
        (back, resized)
    }
}

impl Parked {
    fn return_to(&self, cursor: &Cursor, cols: usize) -> String {
        let up = 1
            + self.above.iter().map(|width| width.div_ceil(cols).max(1)).sum::<usize>()
            + self.col / cols;
        format!("\r\x1b[{up}A{}{}", move_right(cursor.col), cursor.sgr)
    }
}

/// 从行首右移；参数为 0 时终端会按 1 处理，因此不输出
fn move_right(cols: usize) -> String {
    if cols > 0 { format!("\x1b[{cols}C") } else { String::new() }
}

impl Live {
    fn draw_running(&mut self, cursor: &Cursor, use_color: bool) -> String {
        let prompt = paint(use_color, ACCENT_STRONG, PROMPT);
        // 行尾留 1 列给光标
        let room = self.size.0.saturating_sub(PROMPT.width() + 1);
        let (text, at) = self.composer.draft().view(room);
        let activity = self.activity_row(use_color);
        let input = format!("{prompt}{text}");
        // 菜单只用超出最小高度的部分，保证正文始终可见
        let (cols, rows) = self.size;
        let menu_rows = rows.saturating_sub(MIN_ROWS).min(MENU_MAX_ROWS);
        let menu = self.composer.menu_rows(menu_rows, cols, use_color);
        self.draw(cursor, &activity, &input, PROMPT.width() + at, &menu, use_color)
    }

    fn activity_row(&self, use_color: bool) -> String {
        let spinner = SPINNER[self.frame % SPINNER.len()];
        let elapsed = format_elapsed(self.started.elapsed().as_millis() as u64);
        let hint = format!(" · {elapsed} · Ctrl+C 中断");
        // 转圈与空格占 2 列，行尾再留 1 列避免触发折行
        let room = self.size.0.saturating_sub(3);
        // 空间不足时优先保留当前动作
        let hint = if room >= hint.width() + 12 { hint } else { String::new() };
        let live_activity = match self.retry_countdown {
            Some((attempt, max_attempts, deadline)) => {
                let remain = deadline
                    .saturating_duration_since(Instant::now())
                    .as_secs_f64();
                if remain > 0.0 {
                    format!("重试 {attempt}/{max_attempts} · {remain:.1}s")
                } else {
                    format!("重试 {attempt}/{max_attempts} · 即将发起")
                }
            }
            None => self.activity.clone(),
        };
        let activity = fit(&live_activity, room.saturating_sub(hint.width()));
        format!(
            "{} {activity}{}",
            paint(use_color, ACCENT, spinner),
            paint(use_color, MUTED, &hint)
        )
    }

    /// 已发出但模型还没看到的消息，最多占 `max_rows` 行
    fn pending_rows(&self, max_rows: usize, use_color: bool) -> Vec<String> {
        let items = self.inbox.snapshot();
        let shown = if items.len() <= max_rows {
            items.len()
        } else {
            max_rows.saturating_sub(1)
        };
        let mut rows: Vec<String> = items[..shown]
            .iter()
            .enumerate()
            .map(|(at, item)| {
                let state = if item.prompt.is_some() { "待送达" } else { "排队中" };
                // 空间不足时优先保留消息内容
                let is_last = at + 1 == items.len();
                let recall = if is_last && self.size.0 >= 40 { " · ↑ 撤回" } else { "" };
                let note = format!(" · {state}{recall}");
                let text = fit(&item.text, self.size.0.saturating_sub(5 + note.width()));
                let mark = paint(use_color, MUTED, "↳");
                format!("  {mark} {text}{}", paint(use_color, MUTED, &note))
            })
            .collect();
        if shown < items.len() && max_rows > 0 {
            let more = format!("  ↳ 还有 {} 条", items.len() - shown);
            rows.push(paint(use_color, MUTED, &more));
        }
        rows
    }

    /// 生成重绘底栏的控制序列：执行前光标在正文末尾，执行后停在输入行第 `input_col` 列。
    /// 终端放不下时不绘制，光标留在原处
    fn draw(
        &mut self,
        cursor: &Cursor,
        activity: &str,
        input: &str,
        input_col: usize,
        menu: &[String],
        use_color: bool,
    ) -> String {
        let (cols, rows) = self.size;
        // 正文与底栏之间始终隔一个空行：光标在行首时，光标所在行本身就是空行
        let gap = usize::from(cursor.col > 0);
        let fixed = FOOTER_ROWS + gap;
        self.parked = None;
        if rows <= fixed {
            return String::new();
        }

        // 菜单与状态栏分属两组，空一行隔开
        let menu_block = if menu.is_empty() { 0 } else { menu.len() + 1 };
        let pending_room = rows.saturating_sub(fixed + menu_block + 1);
        let pending = self.pending_rows(pending_room.min(MAX_PENDING_ROWS), use_color);
        let line = rule(cols, use_color);
        let status = render_status(&self.status, cols.saturating_sub(1), use_color);
        let mut above = vec![String::new(); gap];
        above.extend(pending);
        above.extend([activity.to_string(), line.clone()]);

        let mut out = String::new();
        if !cursor.sgr.is_empty() {
            out.push_str(RESET);
        }
        // 先用 IND 在下方腾出空间（必要时滚屏，列号不变），再回到原处逐行绘制
        let below = above.len() + 3 + menu_block;
        out.push_str(&"\x1bD".repeat(below));
        out.push_str(&format!("\x1b[{below}A"));
        for row in &above {
            // 整行边线之后不能再清行尾，否则会擦掉处于「待换行」状态的最后一列
            let erase = if *row == line { "" } else { ERASE_LINE_END };
            out.push_str(&format!("\r\n{row}{erase}"));
        }
        out.push_str(&format!("\r\n{input}{ERASE_LINE_END}\r\n{line}"));
        for row in menu {
            out.push_str(&format!("\r\n{row}{ERASE_LINE_END}"));
        }
        if !menu.is_empty() {
            out.push_str(&format!("\r\n{ERASE_LINE_END}"));
        }
        out.push_str(&format!(
            "\r\n{status}{ERASE_BELOW}\r\x1b[{}A{}",
            2 + menu_block,
            move_right(input_col)
        ));
        self.parked = Some(Parked {
            above: above.iter().map(|row| strip_control(row).width()).collect(),
            col: input_col,
        });
        out
    }
}

/// 正文末尾的列号与尚未关闭的 SGR 样式
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Cursor {
    col: usize,
    /// 当前逻辑行已写出的可见字符，用于窗口宽度变化后重新推算列号
    line: String,
    sgr: String,
}

impl Cursor {
    /// 推进到写完 `text` 之后的位置，返回本次应写出的字节数。
    ///
    /// 若末尾字符恰好填满一行，终端会进入「待换行」状态，移动光标再返回就会丢失该状态，
    /// 使下一个字符覆盖行尾。此时把这个字符留到下次再写，正文里就无需插入硬换行。
    fn advance(&mut self, text: &str, cols: usize) -> usize {
        let mut last_fill = None;
        let mut chars = text.char_indices();
        while let Some((at, ch)) = chars.next() {
            match ch {
                '\x1b' => {
                    let mut seq = String::from(ch);
                    for (_, c) in chars.by_ref() {
                        seq.push(c);
                        if c != '[' && ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                    if seq == RESET {
                        self.sgr.clear();
                    } else if seq.ends_with('m') {
                        self.sgr.push_str(&seq);
                    }
                }
                '\n' | '\r' => self.break_line(),
                '\t' => {
                    self.col = ((self.col / 8 + 1) * 8).min(cols - 1);
                    self.line.push(ch);
                }
                _ => {
                    let width = ch.width().unwrap_or(0);
                    if self.col + width > cols {
                        self.col = 0;
                    }
                    if width > 0 && self.col + width == cols {
                        last_fill = Some((at, self.clone()));
                    }
                    self.col += width;
                    self.line.push(ch);
                }
            }
        }
        if self.col == cols
            && let Some((at, before)) = last_fill
        {
            *self = before;
            return at;
        }
        text.len()
    }

    fn has_wide_chars(&self) -> bool {
        self.line.chars().any(|ch| ch.width() == Some(2))
    }

    /// 移到下一行行首，样式不变
    fn break_line(&mut self) {
        self.col = 0;
        self.line.clear();
    }

    /// 按新宽度重新推算列号，返回因恰好填满一行而需要重写的末尾字符
    fn reflow(&mut self, cols: usize) -> String {
        let line = std::mem::take(&mut self.line);
        let mut fresh = Self::default();
        let kept = fresh.advance(&line, cols);
        fresh.sgr = std::mem::take(&mut self.sgr);
        *self = fresh;
        line[kept..].to_string()
    }
}

fn normalize_progress(progress: Option<String>) -> Option<String> {
    progress.and_then(|text| {
        let trimmed = text.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    })
}

fn emit_into(inner: &mut Inner, text: &str) {
    if let Err(err) = write_out(text) {
        inner.record_write_error(err);
    }
}

/// 写出全部内容。输出是非阻塞管道且一时写满时，等对方读走再继续
fn write_out(text: &str) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    let mut rest = text.as_bytes();
    loop {
        let step = match rest {
            [] => stdout.flush().map(|()| 0),
            _ => stdout.write(rest),
        };
        match step {
            Ok(0) if rest.is_empty() => return Ok(()),
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => rest = &rest[n..],
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => wait_writable(&stdout),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

#[cfg(unix)]
fn wait_writable(stdout: &io::StdoutLock<'_>) {
    use rustix::event::{PollFd, PollFlags, poll};
    let _ = poll(&mut [PollFd::new(stdout, PollFlags::OUT)], None);
}

#[cfg(not(unix))]
fn wait_writable(_: &io::StdoutLock<'_>) {
    std::thread::sleep(Duration::from_millis(10));
}

fn read_answer(cancelled: impl Fn() -> bool) -> Option<String> {
    while !stdin_ready(100) {
        if cancelled() {
            return None;
        }
    }
    let mut answer = String::new();
    match io::stdin().read_line(&mut answer) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(answer),
    }
}

/// 最多等待 `wait_ms` 毫秒，返回 stdin 是否可读
#[cfg(unix)]
fn stdin_ready(wait_ms: u32) -> bool {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    let stdin = io::stdin();
    let timeout = Timespec {
        tv_sec: 0,
        tv_nsec: i64::from(wait_ms) * 1_000_000,
    };
    match poll(&mut [PollFd::new(&stdin, PollFlags::IN)], Some(&timeout)) {
        Ok(ready) => ready > 0,
        Err(err) => err != rustix::io::Errno::INTR,
    }
}

#[cfg(not(unix))]
fn stdin_ready(_wait_ms: u32) -> bool {
    true
}

/// 终端尺寸（列、行）；输出不是终端或终端不支持光标控制时返回 `None`
#[cfg(unix)]
pub fn terminal_size() -> Option<(usize, usize)> {
    use std::io::IsTerminal;
    let stdout = io::stdout();
    if !stdout.is_terminal() || std::env::var_os("TERM").is_none_or(|term| term == "dumb") {
        return None;
    }
    let size = rustix::termios::tcgetwinsize(&stdout).ok()?;
    (size.ws_col > 0 && size.ws_row > 0).then_some((size.ws_col.into(), size.ws_row.into()))
}

#[cfg(not(unix))]
pub fn terminal_size() -> Option<(usize, usize)> {
    None
}

/// 底栏显示期间关闭终端回显、行缓冲与 ICRNL 转换，由底栏自行区分 Enter 与 Ctrl+J；保留信号键，Ctrl+C 仍可中断
#[cfg(unix)]
struct QuietTty(Option<rustix::termios::Termios>);

#[cfg(unix)]
impl QuietTty {
    fn new() -> Self {
        let tty = Self(rustix::termios::tcgetattr(io::stdin()).ok());
        tty.silence();
        tty
    }

    fn silence(&self) {
        if let Some(original) = &self.0 {
            use rustix::termios::{InputModes, LocalModes, SpecialCodeIndex};
            let mut quiet = original.clone();
            quiet.input_modes.remove(InputModes::ICRNL);
            quiet
                .local_modes
                .remove(LocalModes::ECHO | LocalModes::ICANON | LocalModes::IEXTEN);
            quiet.special_codes[SpecialCodeIndex::VMIN] = 1;
            quiet.special_codes[SpecialCodeIndex::VTIME] = 0;
            self.apply(&quiet, rustix::termios::OptionalActions::Now);
        }
    }

    fn is_interactive(&self) -> bool {
        self.0.is_some()
    }

    /// 取出已到达的全部按键，不等待；标准输入不是终端时不读取，留给下一次提示符
    fn read_ready(&self) -> Vec<u8> {
        let mut input = Vec::new();
        let mut buf = [0u8; 1024];
        while self.is_interactive() && stdin_ready(0) {
            match rustix::io::read(io::stdin(), &mut buf) {
                Ok(count) if count > 0 => input.extend_from_slice(&buf[..count]),
                _ => break,
            }
        }
        input
    }

    /// 恢复回显并丢弃尚未读取的按键，避免误触审批
    fn accept_fresh_input(&self) {
        if let Some(original) = &self.0 {
            self.apply(original, rustix::termios::OptionalActions::Flush);
        }
    }

    fn apply(&self, modes: &rustix::termios::Termios, when: rustix::termios::OptionalActions) {
        let _ = rustix::termios::tcsetattr(io::stdin(), when, modes);
    }
}

#[cfg(unix)]
impl Drop for QuietTty {
    fn drop(&mut self) {
        if let Some(original) = &self.0 {
            self.apply(original, rustix::termios::OptionalActions::Now);
        }
    }
}

#[cfg(not(unix))]
struct QuietTty;

#[cfg(not(unix))]
impl QuietTty {
    fn new() -> Self {
        Self
    }
    fn silence(&self) {}
    fn accept_fresh_input(&self) {}
    fn is_interactive(&self) -> bool {
        false
    }
    fn read_ready(&self) -> Vec<u8> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::menu::menu_with;
    use crate::permission::AgentMode;
    use crate::status::sample_status;

    pub(super) fn live(size: (usize, usize)) -> Live {
        Live {
            status: sample_status(AgentMode::Build),
            activity: "正在执行 bash".to_string(),
            stage_progress: None,
            transient_progress: None,
            retry_countdown: None,
            composer: Composer::default(),
            inbox: Inbox::default(),
            started: Instant::now(),
            frame: 0,
            size,
            parked: None,
            #[cfg(unix)]
            tty: QuietTty(None),
            #[cfg(not(unix))]
            tty: QuietTty,
        }
    }

    #[test]
    fn cursor_tracks_column_style_and_wrapping() {
        let mut cursor = Cursor::default();
        assert_eq!(cursor.advance("ab\x1b[2m中", 10), 9);
        assert_eq!((cursor.col, cursor.sgr.as_str()), (4, "\x1b[2m"));
        cursor.advance("\x1b[0m\nx\t", 10);
        assert_eq!((cursor.col, cursor.sgr.as_str()), (8, ""));

        // 宽字符放不下时整体移到下一行
        let mut cursor = Cursor { col: 9, ..Cursor::default() };
        assert_eq!(cursor.advance("中a", 10), 4);
        assert_eq!(cursor.col, 3);
    }

    #[test]
    fn cursor_holds_back_the_character_that_fills_a_row() {
        let mut cursor = Cursor::default();
        assert_eq!(cursor.advance("12345", 5), 4);
        assert_eq!(cursor.col, 4);
        // 续写时先补上被留下的字符，再自然折行
        assert_eq!(cursor.advance("56", 5), 2);
        assert_eq!(cursor.col, 1);
        // 换行紧随其后时无需保留
        let mut cursor = Cursor::default();
        assert_eq!(cursor.advance("12345\n", 5), 6);
        assert_eq!(cursor.col, 0);
    }

    #[test]
    fn reflow_recomputes_the_column_for_a_new_width() {
        let mut cursor = Cursor::default();
        cursor.advance("旧行\n\x1b[2m0123456789中文", 40);
        assert_eq!(cursor.col, 14);
        assert_eq!(cursor.reflow(8), "");
        assert_eq!((cursor.col, cursor.sgr.as_str()), (6, "\x1b[2m"));
        // 恰好填满时，末尾字符交还给调用方重写
        assert_eq!(cursor.reflow(14), "文");
        assert_eq!(cursor.col, 12);
    }

    #[test]
    fn footer_parks_the_cursor_in_the_input_row_and_can_return() {
        let mut live = live((60, 24));
        let at_line_start = live.draw(&Cursor::default(), "动作", "❯ 输入", 6, &[], false);
        let ind = "\x1bD".repeat(FOOTER_ROWS);
        assert!(at_line_start.starts_with(&format!("{ind}\x1b[5A\r\n动作")));
        // 动作在上边线之上，输入行夹在两条边线之间
        let rows: Vec<&str> = at_line_start.split("\r\n").skip(1).collect();
        assert_eq!(rows.len(), FOOTER_ROWS);
        assert!(rows[1].starts_with('─') && rows[3].starts_with('─'));
        assert!(rows[2].starts_with("❯ 输入"));
        assert!(rows[4].contains("deepseek-v4-pro"));
        assert!(at_line_start.ends_with("\r\x1b[2A\x1b[6C"));
        let parked = live.parked.take().unwrap();
        assert_eq!(parked.return_to(&Cursor::default(), 60), "\r\x1b[3A");
        // 窗口缩窄一半后，上边线折成两行
        assert_eq!(parked.return_to(&Cursor::default(), 30), "\r\x1b[4A");

        let mid_line = Cursor {
            col: 3,
            sgr: "\x1b[2m".to_string(),
            ..Cursor::default()
        };
        let footer = live.draw(&mid_line, "动作", "❯ ", 2, &[], false);
        assert!(footer.starts_with(&format!("\x1b[0m{ind}\x1bD\x1b[6A\r\n\x1b[K\r\n动作")));
        let parked = live.parked.take().unwrap();
        assert_eq!(parked.return_to(&mid_line, 60), "\r\x1b[4A\x1b[3C\x1b[2m");
    }

    #[test]
    fn pending_messages_are_listed_above_the_activity_row() {
        let mut live = live((60, 24));
        live.inbox.push("顺便更新 README".into(), Some("顺便更新 README".into()));
        live.inbox.push("/compact".into(), None);
        assert_eq!(
            live.pending_rows(3, false),
            ["  ↳ 顺便更新 README · 待送达", "  ↳ /compact · 排队中 · ↑ 撤回"]
        );
        live.draw(&Cursor::default(), "动作", "❯ ", 2, &[], false);
        assert_eq!(live.parked.as_ref().unwrap().above.len(), 4);

        live.inbox.push("三".into(), None);
        live.inbox.push("四".into(), None);
        assert_eq!(live.pending_rows(3, false)[2], "  ↳ 还有 2 条");
        assert!(live.pending_rows(0, false).is_empty());
    }

    #[test]
    fn footer_rows_never_wrap() {
        for cols in MIN_COLS..120 {
            let live = live((cols, 24));
            live.inbox.push("很长的消息".repeat(20), None);
            assert!(live.activity_row(false).width() < cols, "{cols}");
            assert!(live.pending_rows(3, false)[0].width() < cols, "{cols}");
        }
        let mut tiny = live((80, 5));
        assert!(tiny.draw(&Cursor::default(), "", "", 0, &[], false).is_empty());
        assert_eq!(tiny.parked, None);
    }

    #[test]
    fn slash_menu_opens_below_the_input_and_always_fits() {
        for rows in MIN_ROWS..30 {
            for col in [0, 3] {
                let mut live = live((60, rows));
                live.composer = Composer::new(Draft::from("/".to_string()), SharedMenu::new(menu_with(0)));
                for text in ["一", "二", "三", "四"] {
                    live.inbox.push(text.into(), None);
                }
                let cursor = Cursor { col, ..Cursor::default() };
                let out = live.draw_running(&cursor, false);
                let shown: Vec<&str> = out.split("\r\n").skip(1).collect();
                // 整个底栏加上正文末行不超过一屏，否则光标回不到正文末尾
                assert!(shown.len() < rows, "{rows}: {}", shown.len());

                let input = shown.iter().position(|row| row.starts_with("❯ /\x1b[K")).unwrap();
                let below = shown.len() - 1 - input;
                assert!(out.ends_with(&format!("\r\x1b[{below}A\x1b[3C")), "{rows}");
                assert_eq!(live.parked.as_ref().unwrap().above.len(), input);

                let menu_rows = (rows - MIN_ROWS).min(5);
                let menu_block = if menu_rows == 0 { 0 } else { menu_rows + 1 };
                assert_eq!(below, 2 + menu_block, "{rows}");
                if menu_rows > 0 {
                    assert!(shown[input + 2].starts_with("❯ /help"), "{rows}");
                    assert_eq!(shown[shown.len() - 2], ERASE_LINE_END);
                }
            }
        }
    }

    #[test]
    fn set_progress_updates_status_and_normalizes_blank_values() {
        let screen = Screen::new(false);
        // 未进入 live 状态时安全忽略
        screen.set_progress(Some("工作流 build".into()));

        screen.lock().live = Some(live((80, 24)));
        screen.set_progress(Some("  子代理 2/4 · 波次 1  ".into()));
        assert_eq!(
            screen
                .lock()
                .live
                .as_ref()
                .unwrap()
                .status
                .active_progress
                .as_deref(),
            Some("子代理 2/4 · 波次 1")
        );
        screen.set_progress(Some("   ".into()));
        assert_eq!(
            screen.lock().live.as_ref().unwrap().status.active_progress,
            None
        );

        // 带进度和缓存命中率时窄屏状态行同样不折行
        for cols in MIN_COLS..120 {
            let mut l = live((cols, 24));
            l.status.cache_hit_pct = Some(85);
            l.status.active_progress = Some("重试 2/5 (1.5s) · 子代理 3/4".into());
            let out = l.draw(&Cursor::default(), "动作", "❯ ", 2, &[], false);
            let rows: Vec<&str> = out.split("\r\n").skip(1).collect();
            let status_row = rows[4]
                .split('\r')
                .next()
                .unwrap()
                .trim_end_matches(ERASE_BELOW);
            assert!(status_row.width() < cols, "{cols}: {status_row}");
        }
    }

    #[test]
    fn stage_progress_survives_transient_progress_clears() {
        let screen = Screen::new(false);
        screen.lock().live = Some(live((80, 24)));
        screen.set_stage_progress(Some("工作流 1/3 · implement".into()));
        assert_eq!(
            screen.lock().live.as_ref().unwrap().status.active_progress.as_deref(),
            Some("工作流 1/3 · implement")
        );
        // 瞬态重试进度覆盖显示，清除后自动恢复常驻阶段进度
        screen.set_progress(Some("重试 1/3 · 1.5s".into()));
        assert_eq!(
            screen.lock().live.as_ref().unwrap().status.active_progress.as_deref(),
            Some("重试 1/3 · 1.5s")
        );
        screen.set_progress(None);
        assert_eq!(
            screen.lock().live.as_ref().unwrap().status.active_progress.as_deref(),
            Some("工作流 1/3 · implement")
        );
        screen.set_stage_progress(None);
        assert_eq!(
            screen.lock().live.as_ref().unwrap().status.active_progress,
            None
        );
        // 无变更的 retry_countdown(None) 直接短路不触发异常
        screen.set_retry_countdown(None);
        assert!(screen.lock().live.as_ref().unwrap().retry_countdown.is_none());
    }
}
