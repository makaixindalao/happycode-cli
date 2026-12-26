//! 交互层：模型运行期间的单行编辑器。空闲时的输入由 rustyline 负责；运行期间终端要同时输出正文，
//! 因此由底栏自行解析按键，未发出的草稿在两者之间原样交接。

use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::inbox::Inbox;
use crate::menu::{Menu, SharedMenu};

/// 尚未发出的输入与光标位置（字节偏移，始终落在字符边界上）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Draft {
    text: String,
    at: usize,
    /// 已经提交过、又放回来等待确认的内容：没有改动时直接回车应当原样发出
    resubmit: bool,
}

impl From<String> for Draft {
    fn from(text: String) -> Self {
        Self {
            at: text.len(),
            text,
            resubmit: false,
        }
    }
}

impl Draft {
    /// 把提交过的内容放回来
    pub fn returned(text: String) -> Self {
        Self {
            resubmit: true,
            ..Self::from(text)
        }
    }

    pub fn is_resubmit(&self) -> bool {
        self.resubmit
    }
}

impl Draft {
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// 光标左右两侧的内容
    pub fn split(&self) -> (&str, &str) {
        self.text.split_at(self.at)
    }

    pub fn into_text(self) -> String {
        self.text
    }

    /// 在 `room` 列内显示光标附近的内容，返回可见文本与光标所在列
    pub fn view(&self, room: usize) -> (String, usize) {
        let (left, right) = self.split();
        let clipped = left.chars().map(columns).sum::<usize>() > room;
        let budget = room.saturating_sub(usize::from(clipped));

        let mut used = 0;
        let mut start = left.len();
        for (at, ch) in left.char_indices().rev() {
            if used + columns(ch) > budget {
                break;
            }
            used += columns(ch);
            start = at;
        }
        let mut out = String::from(if clipped { "…" } else { "" });
        used += out.width();
        let cursor = used;
        out.extend(left[start..].chars().map(visible));
        for ch in right.chars() {
            used += columns(ch);
            if used > room {
                break;
            }
            out.push(visible(ch));
        }
        (out, cursor)
    }

    fn insert(&mut self, ch: char) {
        self.text.insert(self.at, ch);
        self.at += ch.len_utf8();
        self.resubmit = false;
    }

    /// 左侧相邻字符的起点；组合符号等零宽字符与其基字符视为一体
    fn prev(&self) -> usize {
        let left = &self.text[..self.at];
        left.char_indices()
            .rev()
            .find(|&(_, ch)| columns(ch) > 0)
            .map_or(0, |(at, _)| at)
    }

    fn next(&self) -> usize {
        self.text[self.at..]
            .char_indices()
            .skip(1)
            .find(|&(_, ch)| columns(ch) > 0)
            .map_or(self.text.len(), |(at, _)| self.at + at)
    }

    fn word_left(&self) -> usize {
        let left = self.text[..self.at].trim_end();
        left.char_indices()
            .rev()
            .find(|(_, ch)| ch.is_whitespace())
            .map_or(0, |(at, ch)| at + ch.len_utf8())
    }

    fn word_right(&self) -> usize {
        let right = &self.text[self.at..];
        let skipped = right.len() - right.trim_start().len();
        right[skipped..]
            .find(char::is_whitespace)
            .map_or(self.text.len(), |at| self.at + skipped + at)
    }

    fn remove(&mut self, from: usize, to: usize) {
        self.text.replace_range(from..to, "");
        self.at = from;
        self.resubmit &= from == to;
    }
}

/// 换行与制表符在单行里各占一列
fn visible(ch: char) -> char {
    match ch {
        '\n' => '⏎',
        '\t' => ' ',
        _ => ch,
    }
}

fn columns(ch: char) -> usize {
    visible(ch).width().unwrap_or(0)
}

/// 按键解析与编辑状态
#[derive(Default)]
pub struct Composer {
    draft: Draft,
    /// 尚未凑成完整按键的字节
    partial: Vec<u8>,
    pasting: bool,
    menu: SharedMenu,
}

impl Composer {
    pub fn new(draft: Draft, menu: SharedMenu) -> Self {
        Self {
            draft,
            menu,
            ..Self::default()
        }
    }

    pub fn draft(&self) -> &Draft {
        &self.draft
    }

    pub fn into_draft(self) -> Draft {
        self.draft
    }

    pub fn insert_text(&mut self, text: &str) {
        for ch in text.chars() {
            self.draft.insert(ch);
        }
    }

    /// 按屏幕能给出的行数刷新 `/` 命令菜单，返回要画的各行；没有打开时为空
    pub fn menu_rows(&self, max_rows: usize, cols: usize, use_color: bool) -> Vec<String> {
        let mut menu = self.menu.lock();
        menu.max_rows = max_rows;
        sync_menu(&mut menu, &self.draft);
        menu.render(cols, use_color)
    }

    /// 菜单打开时，↑↓ 选择、Tab 补全、回车发出选中的命令；返回按键是否已由菜单处理
    fn menu_key(&mut self, key: Key, submit: &mut impl FnMut(String)) -> bool {
        if !matches!(key, Key::Up | Key::Down | Key::Tab | Key::Enter) {
            return false;
        }
        let mut menu = self.menu.lock();
        // 一次读到多个按键时，前面的按键可能刚改过草稿
        sync_menu(&mut menu, &self.draft);
        let Some(command) = menu.current(&self.draft.text).map(|item| item.command.clone()) else {
            return false;
        };
        match key {
            Key::Up | Key::Down => menu.step(key == Key::Down),
            Key::Enter => {
                drop(menu);
                self.draft = Draft::default();
                submit(command);
            }
            _ if self.draft.at == self.draft.text.len() => {
                self.draft = Draft::from(format!("{command} "));
            }
            _ => {}
        }
        true
    }

    /// 处理一批按键；回车时把整行交给 `submit`，空行按 ↑ 时从收件箱撤回最近一条
    pub fn feed(&mut self, input: &[u8], inbox: &Inbox, submit: &mut impl FnMut(String)) {
        self.partial.extend_from_slice(input);
        let mut used = 0;
        while let Some((key, len)) = decode(&self.partial[used..]) {
            used += len;
            if self.pasting {
                match key {
                    Key::PasteEnd => self.pasting = false,
                    Key::Char(ch) => self.draft.insert(ch),
                    Key::Enter | Key::Newline => self.draft.insert('\n'),
                    _ => {}
                }
                continue;
            }
            if self.menu_key(key, submit) {
                continue;
            }
            let draft = &mut self.draft;
            let (at, end) = (draft.at, draft.text.len());
            match key {
                Key::Char(ch) => draft.insert(ch),
                Key::Newline => draft.insert('\n'),
                Key::Enter => {
                    if !draft.text.trim().is_empty() {
                        submit(std::mem::take(draft).text.trim().to_string());
                    }
                }
                Key::Up if draft.is_empty() => {
                    if let Some(text) = inbox.pop_back() {
                        *draft = Draft::returned(text);
                    }
                }
                Key::Left => draft.at = draft.prev(),
                Key::Right => draft.at = draft.next(),
                Key::WordLeft => draft.at = draft.word_left(),
                Key::WordRight => draft.at = draft.word_right(),
                Key::Home => draft.at = 0,
                Key::End => draft.at = end,
                Key::Backspace => draft.remove(draft.prev(), at),
                Key::Delete => draft.remove(at, draft.next()),
                Key::KillWord => draft.remove(draft.word_left(), at),
                Key::KillToStart => draft.remove(0, at),
                Key::KillToEnd => draft.remove(at, end),
                Key::PasteStart => self.pasting = true,
                Key::PasteEnd | Key::Up | Key::Down | Key::Tab | Key::Other => {}
            }
        }
        self.partial.drain(..used);
    }

    /// 一段时间没有新按键：单独按下的 Esc 不会再有后续字节，丢弃以免吞掉下一个按键
    pub fn idle(&mut self) {
        if !self.pasting {
            self.partial.clear();
        }
    }
}

fn sync_menu(menu: &mut Menu, draft: &Draft) {
    menu.resubmit = draft.resubmit.then(|| draft.text.clone());
    menu.update(&draft.text, false);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Key {
    Char(char),
    Enter,
    Newline,
    Tab,
    Up,
    Down,
    Left,
    Right,
    WordLeft,
    WordRight,
    Home,
    End,
    Backspace,
    Delete,
    KillWord,
    KillToStart,
    KillToEnd,
    PasteStart,
    PasteEnd,
    Other,
}

/// 解析开头的一个按键及其字节数；字节不完整时返回 `None`
fn decode(bytes: &[u8]) -> Option<(Key, usize)> {
    let key = match *bytes.first()? {
        0x1b => return decode_escape(bytes),
        b'\r' => Key::Enter,
        b'\n' => Key::Newline,
        b'\t' => Key::Tab,
        0x7f | 0x08 => Key::Backspace,
        0x01 => Key::Home,
        0x02 => Key::Left,
        0x04 => Key::Delete,
        0x05 => Key::End,
        0x06 => Key::Right,
        0x0b => Key::KillToEnd,
        0x15 => Key::KillToStart,
        0x17 => Key::KillWord,
        0x00..0x20 => Key::Other,
        lead => {
            let len = match lead {
                0xf0.. => 4,
                0xe0.. => 3,
                0xc0.. => 2,
                _ => 1,
            };
            // U+0085 也是换行
            if bytes.get(..len)? == [0xc2, 0x85] {
                return Some((Key::Enter, len));
            }
            let ch = std::str::from_utf8(bytes.get(..len)?)
                .ok()
                .and_then(|s| s.chars().next())
                .filter(|ch| !ch.is_control());
            return Some(ch.map_or((Key::Other, 1), |ch| (Key::Char(ch), len)));
        }
    };
    Some((key, 1))
}

fn decode_escape(bytes: &[u8]) -> Option<(Key, usize)> {
    match *bytes.get(1)? {
        b'[' => {
            let end = 2 + bytes[2..].iter().position(|b| (0x40..=0x7e).contains(b))?;
            let params = &bytes[2..end];
            let modified = params.contains(&b';');
            let key = match (bytes[end], params) {
                (b'A', _) => Key::Up,
                (b'B', _) => Key::Down,
                (b'C', _) if modified => Key::WordRight,
                (b'D', _) if modified => Key::WordLeft,
                (b'C', _) => Key::Right,
                (b'D', _) => Key::Left,
                (b'H', _) | (b'~', b"1" | b"7") => Key::Home,
                (b'F', _) | (b'~', b"4" | b"8") => Key::End,
                (b'~', b"3") => Key::Delete,
                (b'~', b"200") => Key::PasteStart,
                (b'~', b"201") => Key::PasteEnd,
                (b'u', params) if is_modified_enter_csi_u(params) => Key::Newline,
                (b'~', params) if is_modified_enter_xterm(params) => Key::Newline,
                _ => Key::Other,
            };
            Some((key, end + 1))
        }
        b'O' => {
            let key = match *bytes.get(2)? {
                b'A' => Key::Up,
                b'B' => Key::Down,
                b'C' => Key::Right,
                b'D' => Key::Left,
                b'H' => Key::Home,
                b'F' => Key::End,
                _ => Key::Other,
            };
            Some((key, 3))
        }
        b'b' => Some((Key::WordLeft, 2)),
        b'f' => Some((Key::WordRight, 2)),
        b'\r' | b'\n' => Some((Key::Newline, 2)),
        0x7f => Some((Key::KillWord, 2)),
        // 其余情况只丢弃 Esc 本身，后面的内容照常处理
        _ => Some((Key::Other, 1)),
    }
}

/// 识别 CSI-u 修饰回车（如 Shift+Enter `13;2u`、Alt+Enter `13;3u`），忽略释放事件 `:3`
fn is_modified_enter_csi_u(params: &[u8]) -> bool {
    let mut parts = params.split(|&b| b == b';');
    let (Some(b"13"), Some(rest), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let (modifier, event) = match rest.iter().position(|&b| b == b':') {
        Some(pos) => (&rest[..pos], Some(&rest[pos + 1..])),
        None => (rest, None),
    };
    let has_mod = std::str::from_utf8(modifier)
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .is_some_and(|m| m >= 2);
    has_mod && !matches!(event, Some(b"3"))
}

/// 识别 xterm modifyOtherKeys 修饰回车（如 Shift+Enter `27;2;13~`）
fn is_modified_enter_xterm(params: &[u8]) -> bool {
    let mut parts = params.split(|&b| b == b';');
    let (Some(b"27"), Some(modifier), Some(b"13"), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    std::str::from_utf8(modifier)
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .is_some_and(|m| m >= 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::menu::menu_with;

    fn typed(chunks: &[&[u8]]) -> (Draft, Vec<String>) {
        let mut composer = Composer::default();
        let mut sent = Vec::new();
        for chunk in chunks {
            composer.feed(chunk, &Inbox::default(), &mut |line| sent.push(line));
        }
        (composer.into_draft(), sent)
    }

    #[test]
    fn typing_edits_and_submits_lines() {
        let (draft, sent) = typed(&["  先跑测试 \r再看".as_bytes()]);
        assert_eq!(sent, ["先跑测试"]);
        assert_eq!(draft.split(), ("再看", ""));

        // 空行不发出；中文按整字删除与移动
        let (draft, sent) = typed(&[b"  \r", "\x15检查一下\x7f\x1b[D\x1b[D完整".as_bytes()]);
        assert!(sent.is_empty());
        assert_eq!(draft.split(), ("检完整", "查一"));

        let (draft, _) = typed(&[b"one two three\x17\x1bb\x0bX\x01Y\x1b[3~\x05Z"]);
        assert_eq!(draft.split(), ("Yne XZ", ""));
    }

    #[test]
    fn keys_split_across_reads_are_reassembled() {
        let text = "中".as_bytes();
        let (draft, _) = typed(&[&text[..1], &text[1..], b"a\x1b", b"[D", b"b"]);
        assert_eq!(draft.split(), ("中b", "a"));

        // 单独的 Esc 不影响后续输入
        let mut composer = Composer::default();
        composer.feed(b"\x1b", &Inbox::default(), &mut |_| {});
        composer.idle();
        composer.feed(b"[ok", &Inbox::default(), &mut |_| {});
        assert_eq!(composer.draft().split(), ("[ok", ""));
    }

    #[test]
    fn pasted_newlines_do_not_submit() {
        let (draft, sent) = typed(&[b"\x1b[200~a\nb\rc\x1b[201~", b"\r"]);
        assert_eq!(sent, ["a\nb\nc"]);
        assert!(draft.is_empty());
    }

    #[test]
    fn up_on_an_empty_line_recalls_the_latest_pending_message() {
        let inbox = Inbox::default();
        inbox.push("第一条".into(), None);
        inbox.push("第二条".into(), None);
        let mut composer = Composer::default();
        composer.feed(b"\x1b[A!\x1b[A", &inbox, &mut |_| {});
        assert_eq!(composer.draft().split(), ("第二条!", ""));
        assert_eq!(inbox.drain(), ["第一条"]);
    }

    #[test]
    fn view_keeps_the_cursor_visible_within_the_row() {
        let mut draft = Draft::from("检查 abc 错误处理\n第二行".to_string());
        assert_eq!(draft.view(40), ("检查 abc 错误处理⏎第二行".to_string(), 24));
        for room in 4..40 {
            for at in 0..=draft.text.len() {
                if !draft.text.is_char_boundary(at) {
                    continue;
                }
                draft.at = at;
                let (text, cursor) = draft.view(room);
                assert!(text.width() <= room && cursor <= room, "{room} {at} {text}");
            }
        }
    }
    #[test]
    fn shift_enter_and_alt_enter_insert_newline_without_submitting() {
        // Shift+Enter (CSI-u)、Shift+Enter (xterm modifyOtherKeys)、Alt+Enter (ESC CR / ESC LF)
        let (draft, sent) = typed(&[
            b"line1",
            b"\x1b[13;2u",
            b"line2",
            b"\x1b[27;2;13~",
            b"line3",
            b"\x1b\r",
            b"line4",
            b"\x1b\n",
            b"line5",
        ]);
        assert!(sent.is_empty());
        assert_eq!(draft.split(), ("line1\nline2\nline3\nline4\nline5", ""));

        // 分片到达时仍能正确拼装并忽略释放事件 `:3`
        let (draft, sent) = typed(&[b"a\x1b[13;", b"2u\x1b[13;2:3u\x1b", b"\rb\r"]);
        assert_eq!(sent, ["a\n\nb"]);
        assert!(draft.is_empty());
    }

    #[test]
    fn ctrl_j_inserts_newline_and_enter_submits_multiline() {
        let mut composer = Composer::default();
        let mut sent = Vec::new();
        let inbox = Inbox::default();

        // 运行期发送 Ctrl+J（0x0A, '\n'）仅插入换行，不触发提交
        composer.feed(b"first\nsecond", &inbox, &mut |line| sent.push(line));
        assert!(sent.is_empty());
        assert_eq!(composer.draft().split(), ("first\nsecond", ""));

        // 随后发送 Enter（0x0D, '\r'）才整体提交多行内容
        composer.feed(b"\r", &inbox, &mut |line| sent.push(line));
        assert_eq!(sent, ["first\nsecond"]);
        assert!(composer.draft().is_empty());
    }

    /// 菜单已按 `max_rows` 行画在屏幕上时的编辑器
    fn with_menu(max_rows: usize) -> Composer {
        Composer::new(Draft::default(), SharedMenu::new(menu_with(max_rows)))
    }

    fn feed(composer: &mut Composer, keys: &[u8]) -> Vec<String> {
        let mut sent = Vec::new();
        composer.feed(keys, &Inbox::default(), &mut |line| sent.push(line));
        sent
    }

    #[test]
    fn slash_menu_selects_completes_and_submits() {
        let mut composer = with_menu(10);
        assert!(feed(&mut composer, b"/").is_empty());
        let rows = composer.menu_rows(10, 60, false);
        assert_eq!(rows.len(), 5);
        assert!(rows[0].starts_with("❯ /help"), "{rows:?}");

        // ↑↓ 循环选择（两种方向键编码），草稿不变；回车发出选中的命令而不是键入的前缀
        assert!(feed(&mut composer, b"\x1b[B\x1bOB\x1b[A").is_empty());
        assert_eq!(composer.draft().split(), ("/", ""));
        assert!(composer.menu_rows(10, 60, false)[1].starts_with("❯ /model"));
        assert_eq!(feed(&mut composer, b"\r"), ["/model"]);
        assert!(composer.draft().is_empty());
        assert!(composer.menu_rows(10, 60, false).is_empty());

        // 按键在一次读取里全部到达时结果相同
        assert_eq!(feed(&mut composer, b"/c\x1b[B\r"), ["/clear"]);

        // Tab 补全后可以继续写参数，此时菜单关闭，回车原样发出
        assert_eq!(feed(&mut composer, b"/com\tabc\r"), ["/compact abc"]);
        // 没有打开菜单时 Tab 与 ↓ 不改动草稿
        assert_eq!(feed(&mut composer, b"hi\t\x1b[B\r"), ["hi"]);
        // 不匹配任何命令的内容照常发出
        assert_eq!(feed(&mut composer, b"/usr/bin\r"), ["/usr/bin"]);
    }

    #[test]
    fn hidden_menu_never_rewrites_the_submitted_line() {
        // 终端太矮、菜单画不出来时，回车只发出键入的内容
        let mut composer = with_menu(0);
        assert_eq!(feed(&mut composer, b"/c\r"), ["/c"]);

        // 粘贴中的回车不会选中命令
        let mut composer = with_menu(10);
        assert!(feed(&mut composer, b"\x1b[200~/c\r\x1b[201~").is_empty());
        assert_eq!(composer.draft().split(), ("/c\n", ""));
    }

    #[test]
    fn recalled_message_is_resent_as_is_until_edited() {
        let inbox = Inbox::default();
        inbox.push("/c".into(), None);
        let mut composer = with_menu(10);
        let mut sent = Vec::new();
        composer.feed(b"\x1b[A", &inbox, &mut |line| sent.push(line));
        assert!(composer.menu_rows(10, 60, false).is_empty());
        assert!(composer.draft().is_resubmit());
        composer.feed(b"\x1b[D\x1b[C\r", &inbox, &mut |line| sent.push(line));
        assert_eq!(sent, ["/c"]);

        // 改动之后就是普通草稿，菜单照常弹出
        inbox.push("/c".into(), None);
        composer.feed(b"\x1b[Al", &inbox, &mut |line| sent.push(line));
        assert!(!composer.draft().is_resubmit());
        assert!(composer.menu_rows(10, 60, false)[0].starts_with("❯ /clear"));
    }
}
