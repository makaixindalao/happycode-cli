//! 基础设施层：把 Bash 命令行解析成「会运行哪些命令」，供权限裁决使用。
//!
//! 不求完整实现 Bash 语法，但要如实说明把握有多大。只有明确认识的写法才算看懂，
//! 不认识的选项、容易与 Bash 理解不一致的引用等一律算作没有把握：
//! - 能找到的命令全部列出，包括子 Shell、命令替换、`sudo` 与 `sh -c` 里面的；
//! - 出现简单命令以外的写法时 `plain` 为假，允许规则不能据此放行；
//! - 有命令的名字无法从字面确定时 `resolved` 为假，禁止规则不能据此认为没有命中。
//!   参数的内容不确定（如 `echo ${X:-1}`）不影响它。

use std::cell::Cell;

/// 嵌套层数上限，超出时按无法确定处理
const MAX_DEPTH: usize = 32;
/// 一条命令行里最多展开多少段嵌套内容，避免刻意构造的输入耗尽时间
const MAX_NESTED: usize = 500;
/// 会运行其参数所指命令的程序。只列出确知含义的选项，遇到别的选项就无法确定命令从哪里开始
struct Wrapper {
    name: &'static str,
    /// 不带值的单字母选项
    flags: &'static str,
    /// 带值的单字母选项；值也可以连写，如 `-n1`
    valued: &'static str,
    /// 不带值的其他选项
    flag_words: &'static [&'static str],
    /// 带值的其他选项；也可以写成 `--名字=值`
    valued_words: &'static [&'static str],
    /// 命令之前可以有 `NAME=value`
    assigns: bool,
    /// 命令之前有几个固定参数
    fixed: usize,
}

const fn wrapper(
    name: &'static str,
    flags: &'static str,
    valued: &'static str,
    flag_words: &'static [&'static str],
    valued_words: &'static [&'static str],
) -> Wrapper {
    Wrapper {
        name,
        flags,
        valued,
        flag_words,
        valued_words,
        assigns: false,
        fixed: 0,
    }
}

const WRAPPERS: [Wrapper; 18] = [
    Wrapper {
        assigns: true,
        ..wrapper(
            "sudo",
            "AbEHkNnPS",
            "CDghpRrtTuU",
            &["--non-interactive", "--preserve-env", "--set-home"],
            &["--chdir", "--group", "--host", "--prompt", "--user"],
        )
    },
    wrapper("doas", "n", "Cu", &[], &[]),
    Wrapper {
        assigns: true,
        ..wrapper(
            "env",
            "i0v",
            "CPu",
            &["--ignore-environment"],
            &["--chdir", "--unset"],
        )
    },
    wrapper("command", "p", "", &[], &[]),
    wrapper("builtin", "", "", &[], &[]),
    wrapper("exec", "cl", "a", &[], &[]),
    wrapper("nohup", "", "", &[], &[]),
    wrapper("nice", "0123456789", "n", &[], &["--adjustment"]),
    wrapper("ionice", "t", "cn", &[], &["--class", "--classdata"]),
    Wrapper {
        assigns: true,
        ..wrapper(
            "time",
            "ahlpv",
            "fo",
            &["--verbose"],
            &["--format", "--output"],
        )
    },
    Wrapper {
        fixed: 1,
        ..wrapper(
            "timeout",
            "fpv",
            "ks",
            &["--foreground", "--preserve-status", "--verbose"],
            &["--kill-after", "--signal"],
        )
    },
    wrapper(
        "stdbuf",
        "",
        "eio",
        &[],
        &["--error", "--input", "--output"],
    ),
    wrapper("setsid", "cfw", "", &["--ctty", "--fork", "--wait"], &[]),
    wrapper("caffeinate", "dimsu", "tw", &[], &[]),
    wrapper(
        "xargs",
        "0oprtx",
        "adEIJLnPRsS",
        &["--no-run-if-empty", "--null", "--verbose"],
        &["--arg-file", "--delimiter", "--max-args", "--max-procs"],
    ),
    wrapper(
        "watch",
        "bcdegtwx",
        "n",
        &["--color", "--no-title"],
        &["--interval"],
    ),
    wrapper(
        "arch",
        "",
        "de",
        &["-arm64", "-arm64e", "-x86_64"],
        &["-arch"],
    ),
    Wrapper {
        fixed: 1,
        ..wrapper(
            "flock",
            "eFnosux",
            "Ew",
            &["--exclusive", "--nonblock", "--shared"],
            &["--timeout", "--wait"],
        )
    },
];
/// 会运行别的命令或改变命令名的含义，但不细究怎样运行
const OPAQUE: [&str; 12] = [
    "alias", "busybox", "chroot", "coproc", "enable", "expect", "hash", "ltrace", "parallel",
    "script", "strace", "unshare",
];
/// 命令写在这些选项之后的程序
const FIND_FLAGS: [&str; 4] = ["-exec", "-execdir", "-ok", "-okdir"];
const FD_FLAGS: [&str; 4] = ["-x", "-X", "--exec", "--exec-batch"];
const SHELLS: [&str; 6] = ["sh", "bash", "dash", "ksh", "zsh", "fish"];
/// 语法或选项与 Bash 不同的 shell：尽量找出其中的命令，但不能确定没有遗漏
const FOREIGN_SHELLS: [&str; 3] = ["ksh", "zsh", "fish"];
/// 出现在命令位置、后面跟着另一条命令的保留字
const LEADING_WORDS: [&str; 13] = [
    "{", "}", "!", "if", "then", "else", "elif", "fi", "while", "until", "do", "done", "esac",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Script {
    /// 逐条写出的命令
    pub commands: Vec<Invocation>,
    /// 由 `sudo`、`xargs`、`find -exec` 等代为运行的命令
    pub delegated: Vec<Invocation>,
    /// 只由简单命令和 `&&`、`||`、`;`、`|`、`&`、换行组成：没有写文件的重定向、命令替换、
    /// 变量赋值与流程控制
    pub plain: bool,
    /// 每条命令的名字都能从字面确定
    pub resolved: bool,
}

/// 一条简单命令
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invocation {
    source: Option<String>,
    /// 去掉引号与转义后的各个词，开头可能是变量赋值
    words: Vec<String>,
    assignments: usize,
}

impl Script {
    pub fn parse(command: &str) -> Self {
        Self::parse_nested(command, 0, &Cell::new(MAX_NESTED))
    }

    fn empty() -> Self {
        Self {
            commands: Vec::new(),
            delegated: Vec::new(),
            plain: true,
            resolved: true,
        }
    }

    fn parse_nested(command: &str, depth: usize, budget: &Cell<usize>) -> Self {
        let chars: Vec<char> = command.chars().collect();
        let mut parser = Parser {
            chars: &chars,
            at: 0,
            depth,
            budget,
            heredocs: Vec::new(),
            out: Self::empty(),
        };
        parser.list(None);
        parser.out
    }

    fn give_up(&mut self) {
        self.plain = false;
        self.resolved = false;
    }

    fn absorb(&mut self, nested: Self) {
        self.commands.extend(nested.commands);
        self.delegated.extend(nested.delegated);
        self.plain &= nested.plain;
        self.resolved &= nested.resolved;
    }
}

impl Invocation {
    fn delegated(words: &[Word]) -> Self {
        // 没有写出内容的词是运行时才接上的
        let written = words
            .iter()
            .filter(|word| !word.text.is_empty() || word.quoted);
        Self {
            source: None,
            words: written.map(|word| word.text.clone()).collect(),
            assignments: 0,
        }
    }

    /// 命令名与参数，不含变量赋值
    pub fn words(&self) -> &[String] {
        &self.words[self.assignments..]
    }

    /// 命令本身的写法：原文，以及去掉多余引号与空白的规范写法
    pub fn spellings(&self) -> Vec<String> {
        let mut all: Vec<_> = self.source.iter().cloned().collect();
        all.push(join(&self.words));
        all.dedup();
        all
    }

    /// 同一个程序的通用写法：不计变量赋值与所在目录；
    /// macOS 与 Windows 的文件名默认不区分大小写，因此也列出小写
    pub fn generic_spellings(&self) -> Vec<String> {
        let mut words = self.words().to_vec();
        let Some(name) = words.first().map(|name| program(name)) else {
            return Vec::new();
        };
        let mut all = Vec::new();
        for name in [name.to_ascii_lowercase(), name] {
            words[0] = name;
            all.push(join(&words));
        }
        all.dedup();
        all
    }
}

fn program(name: &str) -> String {
    name.rsplit('/').next().unwrap_or(name).to_string()
}

impl Wrapper {
    fn find(name: &str) -> Option<&'static Self> {
        WRAPPERS.iter().find(|wrapper| wrapper.name == name)
    }

    /// 命令从第几个参数开始；有不认识的选项时为 `None`
    fn command_start(&self, args: &[Word]) -> Option<usize> {
        let mut at = 0;
        let mut in_options = true;
        while let Some(word) = args.get(at) {
            let text = word.text.as_str();
            if in_options && text == "--" {
                in_options = false;
                at += 1;
            } else if in_options && text.starts_with('-') {
                if word.dynamic {
                    return None;
                }
                at += 1 + usize::from(self.takes_next_word(text)?);
            } else if self.assigns && text.contains('=') {
                // 加了引号也是赋值
                at += 1;
            } else {
                break;
            }
        }
        Some(at + self.fixed)
    }

    /// 选项的值是不是下一个词；不认识的选项为 `None`
    fn takes_next_word(&self, option: &str) -> Option<bool> {
        let (name, has_value) = match option.split_once('=') {
            Some((name, _)) => (name, true),
            None => (option, false),
        };
        if self.valued_words.contains(&name) {
            return Some(!has_value);
        }
        if self.flag_words.contains(&name) {
            return Some(false);
        }
        if option.starts_with("--") {
            return None;
        }
        // 连写的单字母选项里，带值的那个之后都是它的值
        let mut letters = option.chars().skip(1);
        while let Some(letter) = letters.next() {
            if self.valued.contains(letter) {
                return Some(letters.next().is_none());
            }
            if !self.flags.contains(letter) {
                return None;
            }
        }
        Some(false)
    }
}

/// 单字母选项的值：静态字面值，或运行时才确定的动态值
enum OptionValue<'a> {
    Literal(&'a str),
    Dynamic,
}

impl Wrapper {
    /// 按本程序的选项表扫描，返回某单字母选项最后一次出现时的值，不把别的选项的值误当选项字母
    fn option_value<'a>(&self, options: &'a [Word], target: char) -> Option<OptionValue<'a>> {
        let mut found = None;
        let mut at = 0;
        while let Some(word) = options.get(at) {
            let text = word.text.as_str();
            if text == "--" || !text.starts_with('-') {
                break;
            }
            if text.starts_with("--") {
                at += 1 + usize::from(self.takes_next_word(text).unwrap_or(false));
                continue;
            }
            let mut took_next = false;
            for (offset, ch) in text[1..].char_indices() {
                if !self.valued.contains(ch) {
                    continue;
                }
                let attached = &text[1 + offset + ch.len_utf8()..];
                took_next = attached.is_empty();
                if ch == target {
                    found = Some(match options.get(at + 1) {
                        Some(next) if took_next && next.dynamic => OptionValue::Dynamic,
                        Some(next) if took_next => OptionValue::Literal(next.text.as_str()),
                        _ if word.dynamic => OptionValue::Dynamic,
                        _ => OptionValue::Literal(attached),
                    });
                }
                break;
            }
            at += 1 + usize::from(took_next);
        }
        found
    }
}

/// 含有占位符的词，运行时才知道内容
fn with_placeholder(words: &[Word], placeholder: &str) -> Vec<Word> {
    let mark = |word: &Word| Word {
        dynamic: word.dynamic || word.text.contains(placeholder),
        ..word.clone()
    };
    words.iter().map(mark).collect()
}

/// 交给 shell 运行的脚本在哪里
enum ShellScript<'a> {
    /// `-c` 之后的参数
    Inline(&'a [Word]),
    /// 脚本文件与它的参数
    File(&'a [Word]),
    Input,
    /// 只显示帮助或版本
    Nothing,
}

impl<'a> ShellScript<'a> {
    /// 从 shell 的参数中找出脚本；有不认识的选项时为 `None`
    fn find(args: &'a [Word]) -> Option<Self> {
        let (mut inline, mut from_input) = (false, false);
        let mut at = 0;
        while let Some(word) = args.get(at) {
            let text = word.text.as_str();
            if !text.starts_with(['-', '+']) {
                break;
            }
            if word.dynamic {
                return None;
            }
            at += 1;
            match text {
                "-" | "--" => break,
                "--help" | "--version" => return Some(Self::Nothing),
                "--login" | "--noprofile" | "--norc" | "--posix" => continue,
                _ if text.starts_with("--") => return None,
                _ => {}
            }
            let letters = &text[1..];
            if letters.contains(|ch| !"abcefhiklmnopstuvxBCEHOPT".contains(ch)) {
                return None;
            }
            inline |= text.starts_with('-') && letters.contains('c');
            from_input |= text.starts_with('-') && letters.contains('s');
            // `-o pipefail`、`-O extglob`，每个都另带一个词
            at += letters.matches(['o', 'O']).count();
        }
        let operands = args.get(at..).unwrap_or_default();
        Some(match operands.first() {
            None if inline => return None,
            Some(_) if inline => Self::Inline(&operands[..1]),
            Some(_) if !from_input => Self::File(operands),
            _ => Self::Input,
        })
    }
}

/// 用单个空格连接；含空白的词加引号，避免与多个词混淆
fn join(words: &[String]) -> String {
    let quoted: Vec<_> = words
        .iter()
        .map(|word| {
            if word.is_empty() || word.contains(char::is_whitespace) {
                format!("'{}'", word.replace('\'', r"'\''"))
            } else {
                word.clone()
            }
        })
        .collect();
    quoted.join(" ")
}

#[derive(Default, Clone)]
struct Word {
    text: String,
    quoted: bool,
    /// 含有变量、命令替换等，运行时才知道内容
    dynamic: bool,
    /// 含有未加引号的 `*`、`?`、`[`、`{`
    pattern: bool,
    /// 形如 `NAME=` 开头
    assignment: bool,
}

#[derive(Default)]
struct Current {
    words: Vec<Word>,
    word: Option<Word>,
    /// 下一个词是这个重定向的目标，而不是参数
    redirect: Option<Redirect>,
    input: Input,
    start: Option<usize>,
    end: Option<usize>,
}

struct Redirect {
    operator: &'static str,
    /// 读取类的重定向，改变的是不是标准输入
    to_stdin: bool,
}

/// 命令的标准输入来自哪里；写了多个重定向时以最后一个为准
#[derive(Default)]
enum Input {
    /// 文件、管道或外层的输入，看不到内容
    #[default]
    Unseen,
    /// 第几个待读取的 heredoc
    Heredoc(usize),
    HereString(Word),
}

impl Current {
    fn word(&mut self) -> &mut Word {
        self.word.get_or_insert_default()
    }

    fn push(&mut self, ch: char) {
        let word = self.word();
        if ch == '=' && !word.quoted && !word.assignment {
            word.assignment = is_variable(word.text.strip_suffix('+').unwrap_or(&word.text));
        }
        word.pattern |= matches!(ch, '*' | '?' | '[' | '{');
        word.text.push(ch);
    }

    /// 接下来的词是否处在命令位置
    fn at_command(&self) -> bool {
        let leading = |word: &Word| !word.quoted && LEADING_WORDS.contains(&word.text.as_str());
        self.word.is_none() && self.redirect.is_none() && self.words.iter().all(leading)
    }

    fn push_quoted(&mut self, ch: char) {
        let word = self.word();
        word.quoted = true;
        word.text.push(ch);
    }
}

fn is_variable(name: &str) -> bool {
    let name = name.split('[').next().unwrap_or(name);
    name.starts_with(|ch: char| ch.is_ascii_alphabetic() || ch == '_')
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

struct Heredoc {
    delimiter: Word,
    strip_tabs: bool,
    /// 正文是交给 shell 运行的脚本
    script: bool,
}

struct Parser<'a> {
    chars: &'a [char],
    at: usize,
    depth: usize,
    budget: &'a Cell<usize>,
    heredocs: Vec<Heredoc>,
    out: Script,
}

impl Parser<'_> {
    fn peek(&self, ahead: usize) -> Option<char> {
        self.chars.get(self.at + ahead).copied()
    }

    /// 跳过反斜杠与它后面的字符；反斜杠可能是最后一个字符
    fn skip_escape(&mut self) {
        self.at = (self.at + 2).min(self.chars.len());
    }

    fn rest_starts_with(&self, text: &str) -> bool {
        text.chars()
            .enumerate()
            .all(|(ahead, ch)| self.peek(ahead) == Some(ch))
    }

    /// 解析嵌套的一段脚本
    fn nested(&mut self, script: &str) {
        self.out.plain = false;
        let Some(left) = self.budget.get().checked_sub(1) else {
            self.out.give_up();
            return;
        };
        self.budget.set(left);
        let nested = Script::parse_nested(script, self.depth, self.budget);
        self.out.absorb(nested);
    }

    /// 解析一串命令，直到 `closer` 或结尾
    fn list(&mut self, closer: Option<char>) {
        if self.depth > MAX_DEPTH {
            self.out.give_up();
            self.at = self.chars.len();
            return;
        }
        self.depth += 1;
        let mut cur = Current::default();
        let outer_heredocs = self.heredocs.len();
        let mut closed = closer.is_none();
        while let Some(ch) = self.peek(0) {
            if Some(ch) == closer {
                self.finish(&mut cur);
                self.at += 1;
                closed = true;
                break;
            }
            if !ch.is_whitespace() && cur.start.is_none() {
                cur.start = Some(self.at);
            }
            let next = self.peek(1);
            match ch {
                '\\' => {
                    if let Some(next) = next.filter(|next| *next != '\n') {
                        cur.push_quoted(next);
                    }
                    self.skip_escape();
                }
                '\'' => self.single_quoted(&mut cur),
                '"' => self.double_quoted(&mut cur),
                '`' => self.backticks(&mut cur, false),
                '$' => self.dollar(&mut cur, false),
                '#' if cur.word.is_none() => {
                    if closer.is_some() {
                        // 旧版 Bash 不认替换里的注释，其中的括号与引号照样起作用
                        self.out.give_up();
                    }
                    cur.end.get_or_insert(self.at);
                    while self.peek(0).is_some_and(|ch| ch != '\n') {
                        self.at += 1;
                    }
                }
                ' ' | '\t' => {
                    self.end_word(&mut cur);
                    self.at += 1;
                }
                '\n' => {
                    self.finish(&mut cur);
                    self.at += 1;
                    self.heredoc_bodies(outer_heredocs);
                }
                ';' => {
                    self.finish(&mut cur);
                    self.at += 1;
                }
                '|' => {
                    self.finish(&mut cur);
                    self.at += if matches!(next, Some('|' | '&')) {
                        2
                    } else {
                        1
                    };
                }
                '&' if next != Some('>') => {
                    self.finish(&mut cur);
                    self.at += if next == Some('&') { 2 } else { 1 };
                }
                '<' | '>' if next == Some('(') => {
                    self.at += 2;
                    self.substitution(&mut cur);
                }
                '<' | '>' | '&' => self.redirect(&mut cur),
                '[' if next == Some('[') && cur.at_command() => {
                    self.out.plain = false;
                    self.at += 2;
                    self.data_until("]]");
                }
                '(' if next == Some('(') && cur.at_command() && self.arithmetic() => {
                    self.out.plain = false;
                }
                '(' if cur.word.as_ref().is_some_and(|word| word.assignment) => {
                    self.at += 1;
                    self.data_until(")");
                }
                '(' => {
                    // 子 Shell 或函数定义
                    self.finish(&mut cur);
                    self.at += 1;
                    self.out.plain = false;
                    self.list(Some(')'));
                }
                ')' => {
                    self.finish(&mut cur);
                    self.at += 1;
                    self.out.plain = false;
                }
                _ => {
                    cur.push(ch);
                    self.at += 1;
                }
            }
        }
        self.finish(&mut cur);
        if !closed || self.heredocs.len() > outer_heredocs {
            self.out.give_up();
        }
        self.depth -= 1;
    }

    fn single_quoted(&mut self, cur: &mut Current) {
        cur.word().quoted = true;
        self.at += 1;
        while let Some(ch) = self.peek(0) {
            self.at += 1;
            if ch == '\'' {
                return;
            }
            cur.push_quoted(ch);
        }
        self.out.give_up();
    }

    fn double_quoted(&mut self, cur: &mut Current) {
        cur.word().quoted = true;
        self.at += 1;
        self.expandable(cur, true);
    }

    /// 只有展开与转义起作用的文本。在双引号里时读到右引号，否则读到结尾，引号只是普通字符
    fn expandable(&mut self, cur: &mut Current, in_quotes: bool) {
        while let Some(ch) = self.peek(0) {
            match ch {
                '"' if in_quotes => {
                    self.at += 1;
                    return;
                }
                '\\' => {
                    match self.peek(1) {
                        Some('\n') => {}
                        Some(next @ ('$' | '`' | '"' | '\\')) => cur.push_quoted(next),
                        Some(next) => {
                            cur.push_quoted('\\');
                            cur.push_quoted(next);
                        }
                        None => {}
                    }
                    self.skip_escape();
                }
                '`' => self.backticks(cur, in_quotes),
                '$' => self.dollar(cur, true),
                _ => {
                    cur.push_quoted(ch);
                    self.at += 1;
                }
            }
        }
        if in_quotes {
            self.out.give_up();
        }
    }

    fn backticks(&mut self, cur: &mut Current, in_quotes: bool) {
        self.at += 1;
        let mut inner = String::new();
        loop {
            match (self.peek(0), self.peek(1)) {
                (Some('`'), _) => {
                    self.at += 1;
                    break;
                }
                (Some('\\'), Some(next)) => {
                    // 反斜杠要去掉几层，各版本与各种上下文不一致
                    self.out.give_up();
                    if !matches!(next, '`' | '\\' | '$') && !(in_quotes && next == '"') {
                        inner.push('\\');
                    }
                    inner.push(next);
                    self.at += 2;
                }
                (Some(ch), _) => {
                    inner.push(ch);
                    self.at += 1;
                }
                (None, _) => {
                    self.out.give_up();
                    break;
                }
            }
        }
        self.nested(&inner);
        cur.word().dynamic = true;
    }

    /// 已读过开头的 `$(`、`<(` 或 `>(`
    fn substitution(&mut self, cur: &mut Current) {
        self.out.plain = false;
        self.list(Some(')'));
        cur.word().dynamic = true;
    }

    fn dollar(&mut self, cur: &mut Current, in_quotes: bool) {
        match self.peek(1) {
            Some('(') => {
                self.at += 1;
                if self.peek(1) == Some('(') && self.arithmetic() {
                    cur.word().dynamic = true;
                    return;
                }
                self.at += 1;
                self.substitution(cur);
            }
            Some('\'') if !in_quotes => self.ansi_quoted(cur),
            Some('"') if !in_quotes => self.at += 1,
            Some('{') => self.braced(cur, in_quotes),
            Some(next) => {
                if next == '[' {
                    // 旧式的 `$[ … ]` 算术
                    self.out.give_up();
                }
                cur.word().dynamic |= next.is_ascii_alphanumeric()
                    || matches!(next, '_' | '@' | '*' | '#' | '?' | '$' | '!' | '-' | '[');
                cur.push_quoted('$');
                self.at += 1;
            }
            None => {
                cur.push_quoted('$');
                self.at += 1;
            }
        }
    }

    /// `${…}`：内容不影响运行哪条命令，除非里面还有命令替换
    fn braced(&mut self, cur: &mut Current, in_quotes: bool) {
        let start = self.at;
        self.at += 2;
        if self
            .peek(0)
            .is_some_and(|ch| ch.is_whitespace() || ch == '|')
        {
            // 新版 Bash 的 `${ 命令; }`
            self.out.give_up();
        }
        let mut inner = Current::default();
        loop {
            match self.peek(0) {
                None => {
                    self.out.give_up();
                    break;
                }
                Some('}') => {
                    // `${x@P}` 把变量内容当作提示符展开，可以运行命令
                    if self.chars[..self.at].ends_with(&['@', 'P']) {
                        self.out.give_up();
                    }
                    self.at += 1;
                    break;
                }
                Some(ch) => {
                    if matches!(ch, '\'' | '"' | '\\') {
                        // 这里的引号是否起作用，取决于外层引号、运算符与 Bash 版本
                        self.out.give_up();
                    }
                    match ch {
                        '\'' if in_quotes => self.at += 1,
                        _ => self.datum(&mut inner, in_quotes),
                    }
                }
            }
        }
        cur.word().dynamic = true;
        for &ch in &self.chars[start..self.at] {
            cur.push_quoted(ch);
        }
    }

    /// 读过一段数据中的一个字符或一处引用，只处理其中的展开
    fn datum(&mut self, scratch: &mut Current, in_quotes: bool) {
        match self.peek(0) {
            Some('\\') => self.skip_escape(),
            Some('\'') => self.single_quoted(scratch),
            Some('"') => self.double_quoted(scratch),
            Some('`') => self.backticks(scratch, in_quotes),
            Some('$') => self.dollar(scratch, in_quotes),
            Some('<' | '>') if !in_quotes && self.peek(1) == Some('(') => {
                self.at += 2;
                self.substitution(scratch);
            }
            _ => self.at += 1,
        }
    }

    /// 跳过 `[[ … ]]` 与数组里的数据，直到 `end` 之后。`]]` 须是单独的词
    fn data_until(&mut self, end: &str) {
        let mut scratch = Current::default();
        let ends_word = |ch: char| ch.is_whitespace() || "();&|<>".contains(ch);
        loop {
            let starts_word = self.chars[..self.at].last().is_none_or(|ch| ends_word(*ch));
            let after = self.peek(end.chars().count());
            if self.rest_starts_with(end)
                && (end != "]]" || (starts_word && after.is_none_or(ends_word)))
            {
                self.at += end.chars().count();
                return;
            }
            match self.peek(0) {
                None => {
                    self.out.give_up();
                    return;
                }
                // 其中的注释
                Some('#') if starts_word => self.out.give_up(),
                Some(_) => {}
            }
            self.datum(&mut scratch, false);
        }
    }

    /// 当前位置是 `((`。确实是算术时读到 `))` 之后；否则是嵌套的子 Shell，原地不动
    fn arithmetic(&mut self) -> bool {
        let mut open = 0usize;
        let mut end = self.at;
        loop {
            match self.chars.get(end) {
                Some('(') => open += 1,
                Some(')') if open == 2 && self.chars.get(end + 1) != Some(&')') => return false,
                Some(')') if open == 1 => break,
                Some(')') => open -= 1,
                Some(_) => {}
                None => return false,
            }
            end += 1;
        }
        let text: String = self.chars[self.at..=end].iter().collect();
        self.at = end + 1;
        if text.contains(['\'', '"', '\\', '`']) || text.contains(" #") || text.contains("\n#") {
            // 上面数括号时没有考虑引用与注释
            self.out.give_up();
        }
        self.expansions(&text);
        true
    }

    /// `$'…'`：其中 `\'` 不结束引号，其余转义不还原，视为运行时才确定
    fn ansi_quoted(&mut self, cur: &mut Current) {
        cur.word().quoted = true;
        self.out.plain = false;
        self.at += 2;
        while let Some(ch) = self.peek(0) {
            self.at += 1;
            match ch {
                '\'' => return,
                '\\' => {
                    cur.word().dynamic = true;
                    if let Some(next) = self.peek(0) {
                        cur.push_quoted(next);
                        self.at += 1;
                    }
                }
                _ => cur.push_quoted(ch),
            }
        }
        self.out.give_up();
    }

    fn redirect(&mut self, cur: &mut Current) {
        // `2>` 里的数字是文件描述符，不是参数
        let descriptor = cur.word.take_if(|word| {
            !word.quoted && !word.text.is_empty() && word.text.bytes().all(|b| b.is_ascii_digit())
        });
        self.end_word(cur);
        let rest: String = self.chars[self.at..].iter().take(3).collect();
        let operators = [
            "&>>", "<<<", "<<-", "&>", ">>", ">|", ">&", "<&", "<>", "<<", ">", "<",
        ];
        let operator = operators
            .into_iter()
            .find(|operator| rest.starts_with(operator));
        // 仅在 `<`、`>` 或 `&>` 处调用，总能找到
        let operator = operator.unwrap_or(">");
        self.at += operator.len();
        cur.redirect = Some(Redirect {
            operator,
            to_stdin: descriptor.is_none_or(|word| word.text.trim_matches('0').is_empty()),
        });
    }

    fn end_word(&mut self, cur: &mut Current) {
        let Some(word) = cur.word.take() else {
            return;
        };
        let Some(Redirect { operator, to_stdin }) = cur.redirect.take() else {
            cur.words.push(word);
            return;
        };
        let input = match operator {
            "<<" | "<<-" => Input::Heredoc(self.heredocs.len()),
            "<<<" => Input::HereString(word.clone()),
            _ => Input::Unseen,
        };
        if operator.starts_with('<') && to_stdin {
            cur.input = input;
        }
        match operator {
            "<<" | "<<-" => {
                self.out.plain = false;
                self.heredocs.push(Heredoc {
                    delimiter: word,
                    strip_tabs: operator == "<<-",
                    script: false,
                });
            }
            "<" | "<<<" => {}
            ">&" | "<&"
                if !word.text.is_empty()
                    && word.text.bytes().all(|b| b.is_ascii_digit() || b == b'-') => {}
            _ if word.text == "/dev/null" => {}
            // 写入文件
            _ => self.out.plain = false,
        }
    }

    /// 一条命令结束：去掉保留字，找出它要运行的其他命令
    fn finish(&mut self, cur: &mut Current) {
        self.end_word(cur);
        let done = std::mem::take(cur);
        let mut words = done.words.as_slice();
        while let Some((first, rest)) = words.split_first()
            && !first.quoted
        {
            words = match first.text.as_str() {
                // `function 名字 { …`
                "function" => rest.get(1..).unwrap_or_default(),
                word if LEADING_WORDS.contains(&word) => rest,
                _ => break,
            };
            self.out.plain = false;
        }
        let assignments = words.iter().take_while(|word| word.assignment).count();
        self.out.plain &= assignments == 0;
        let Some(name) = words.get(assignments) else {
            return;
        };
        self.check_name(name);
        if !name.quoted {
            match name.text.as_str() {
                // 分支的 `)` 会打乱括号配对
                "case" => self.out.give_up(),
                "for" | "select" => {
                    self.out.plain = false;
                    // 省略了 `in …`，循环体的第一条命令还在这些词里
                    if words.iter().any(|word| !word.quoted && word.text == "do") {
                        self.out.give_up();
                    }
                }
                _ => {}
            }
        }
        self.launched_by(&words[assignments..], &done.input);

        let source: Option<String> = done.start.map(|start| {
            self.chars[start..done.end.unwrap_or(self.at)]
                .iter()
                .collect()
        });
        self.out.commands.push(Invocation {
            source: source.map(|source| source.trim().to_string()),
            words: words.iter().map(|word| word.text.clone()).collect(),
            assignments,
        });
    }

    fn check_name(&mut self, name: &Word) {
        if name.dynamic || (name.pattern && name.text != "[") {
            self.out.give_up();
        }
    }

    /// 找出一条命令通过参数或标准输入运行的其他命令
    fn launched_by(&mut self, words: &[Word], input: &Input) {
        let Some((name, args)) = words.split_first() else {
            return;
        };
        let name = program(&name.text).to_ascii_lowercase();
        // GNU 工具在 macOS 上带 `g` 前缀；Debian 上 `fd` 叫 `fdfind`
        let is_gnu =
            |name: &str| name == "find" || Wrapper::find(name).is_some() || OPAQUE.contains(&name);
        let name = match name.strip_prefix('g') {
            Some(short) if is_gnu(short) => short,
            _ if name == "fdfind" => "fd",
            _ => &name,
        };
        let after_dashes = match args.split_first() {
            Some((first, rest)) if first.text == "--" => rest,
            _ => args,
        };
        let first_is = |text: &[&str]| args.first().is_some_and(|word| text.contains(&&*word.text));
        // 解析 `-c <脚本>`、`-c<脚本>`、`--command <脚本>`、`--command=<脚本>`；
        // `combined` 允许其他短选项连写在 `c` 前面（如 `su -lc`）
        let script_flag = |word: &Word, next: Option<&Word>, combined: bool| -> Option<Vec<Word>> {
            let rest = word.text.strip_prefix('-')?;
            if let Some(long) = rest.strip_prefix('-') {
                if long == "command" {
                    return Some(next.cloned().into_iter().collect());
                }
                if let Some(value) = long.strip_prefix("command=") {
                    return Some(vec![Word {
                        text: value.to_string(),
                        dynamic: word.dynamic,
                        quoted: true,
                        ..Word::default()
                    }]);
                }
                return None;
            }
            if let Some(value) = rest.strip_prefix('c') {
                return Some(if value.is_empty() {
                    next.cloned().into_iter().collect()
                } else {
                    vec![Word {
                        text: value.to_string(),
                        dynamic: word.dynamic,
                        quoted: true,
                        ..Word::default()
                    }]
                });
            }
            if combined && rest.ends_with('c') {
                return Some(next.cloned().into_iter().collect());
            }
            None
        };

        match name {
            "eval" => self.script(after_dashes),
            "trap" => self.script(after_dashes.get(..1).unwrap_or_default()),
            "." | "source" => self.script_file(after_dashes, input),
            "su" => match args
                .iter()
                .enumerate()
                .find_map(|(at, word)| script_flag(word, args.get(at + 1), true))
            {
                Some(script) => self.script(&script),
                // 打开一个新的 shell
                None => self.out.give_up(),
            },
            "find" | "fd" => {
                let flags = if name == "fd" { FD_FLAGS } else { FIND_FLAGS };
                let mut launched = false;
                for (at, word) in args.iter().enumerate() {
                    let text = word.text.as_str();
                    if flags.contains(&text) {
                        launched = true;
                        // 找到的文件名会代入命令中
                        let placeholder = if name == "fd" { "{" } else { "{}" };
                        self.delegate(&with_placeholder(&args[at + 1..], placeholder), input);
                    } else if name == "fd"
                        && !launched
                        && (text.starts_with("--exec")
                            || text.starts_with('-')
                                && !text.starts_with("--")
                                && text.contains(['x', 'X']))
                    {
                        // 与别的选项或命令连写
                        self.out.give_up();
                    }
                }
            }
            // 只查询，不运行
            "command" if first_is(&["-v", "-V"]) => {}
            _ if SHELLS.contains(&name) => {
                if FOREIGN_SHELLS.contains(&name) {
                    self.out.give_up();
                }
                match ShellScript::find(args) {
                    Some(ShellScript::Inline(script)) => self.script(script),
                    Some(ShellScript::File(words)) => self.script_file(words, input),
                    Some(ShellScript::Input) => self.script_from_input(input),
                    Some(ShellScript::Nothing) => {}
                    None => self.out.give_up(),
                }
            }
            _ if OPAQUE.contains(&name) => self.out.give_up(),
            _ => {
                let Some(wrapper) = Wrapper::find(name) else {
                    return;
                };
                let Some(start) = wrapper.command_start(args) else {
                    self.out.give_up();
                    return;
                };
                let mut command = args.get(start..).unwrap_or_default().to_vec();
                if name == "watch" {
                    // 参数连起来交给 shell
                    self.script(&command);
                } else if name == "flock"
                    && let Some(script) = command
                        .first()
                        .and_then(|word| script_flag(word, command.get(1), false))
                {
                    self.script(&script);
                } else if !command.is_empty() {
                    if name == "xargs" {
                        // `-I{}`、`-J %`：读到的参数代入这个位置；此外还会接在后面
                        for letter in ['I', 'J'] {
                            match wrapper.option_value(&args[..start], letter) {
                                Some(OptionValue::Literal(placeholder)) => {
                                    command = with_placeholder(&command, placeholder);
                                }
                                Some(OptionValue::Dynamic) => self.out.give_up(),
                                None => {}
                            }
                        }
                        command.push(Word {
                            dynamic: true,
                            ..Word::default()
                        });
                    }
                    self.delegate(&command, input);
                }
            }
        }
    }

    /// `words` 是由别的程序代为运行的命令
    fn delegate(&mut self, mut words: &[Word], input: &Input) {
        while let Some((first, rest)) = words.split_first()
            && LEADING_WORDS.contains(&first.text.as_str())
        {
            words = rest;
        }
        let Some(name) = words.first() else {
            return;
        };
        let Some(left) = self.budget.get().checked_sub(1) else {
            self.out.give_up();
            return;
        };
        self.budget.set(left);
        self.check_name(name);
        self.out.delegated.push(Invocation::delegated(words));
        self.launched_by(words, input);
    }

    /// 参数连起来是一段脚本
    fn script(&mut self, words: &[Word]) {
        if words.iter().any(|word| word.dynamic) {
            self.out.give_up();
        }
        let text: Vec<_> = words.iter().map(|word| word.text.as_str()).collect();
        if !text.is_empty() {
            self.nested(&text.join(" "));
        }
    }

    /// shell 从标准输入读取脚本
    fn script_from_input(&mut self, input: &Input) {
        match input {
            Input::Heredoc(at) => self.heredocs[*at].script = true,
            Input::HereString(word) => self.script(std::slice::from_ref(word)),
            Input::Unseen => self.out.give_up(),
        }
    }

    /// 运行一个脚本文件与直接运行它一样，不看其中的内容；但须是文件，而不是输入或替换的结果
    fn script_file(&mut self, words: &[Word], input: &Input) {
        let from_system = |word: &Word| {
            ["/dev/", "/proc/"]
                .iter()
                .any(|dir| word.text.starts_with(dir))
        };
        if words.first().is_some_and(from_system) {
            self.out.give_up();
        }
        self.delegate(words, input);
    }

    /// 换行之后是各个 heredoc 的正文；没有加引号时，正文里的命令替换也会运行。
    /// 前 `outer` 个属于外层的命令，正文不在这里
    fn heredoc_bodies(&mut self, outer: usize) {
        if outer > 0 {
            self.out.give_up();
        }
        for heredoc in self.heredocs.split_off(outer) {
            let literal = heredoc.delimiter.quoted && !heredoc.delimiter.dynamic;
            let mut body = String::new();
            loop {
                if self.at >= self.chars.len() {
                    self.out.give_up();
                    return;
                }
                let rest = &self.chars[self.at..];
                let line: String = rest.iter().take_while(|ch| **ch != '\n').collect();
                self.at = (self.at + line.chars().count() + 1).min(self.chars.len());
                let shown = if heredoc.strip_tabs {
                    line.trim_start_matches('\t')
                } else {
                    &line
                };
                if shown == heredoc.delimiter.text {
                    break;
                }
                body.push_str(&line);
                body.push('\n');
            }
            // 分隔符里的 `$` 是否算加了引号；行尾的反斜杠会接上下一行，影响在哪里结束
            if heredoc.delimiter.dynamic || (!literal && body.contains("\\\n")) {
                self.out.give_up();
            }
            if !literal {
                self.expansions(&body);
            }
            if heredoc.script {
                if !literal && body.contains(['$', '`', '\\']) {
                    // shell 收到的是展开之后的内容
                    self.out.give_up();
                }
                self.nested(&body);
            }
        }
    }

    /// 只看文本中的展开，引号没有特殊含义
    fn expansions(&mut self, text: &str) {
        let chars: Vec<char> = text.chars().collect();
        let mut parser = Parser {
            chars: &chars,
            at: 0,
            depth: self.depth,
            budget: self.budget,
            heredocs: Vec::new(),
            out: Script::empty(),
        };
        parser.expandable(&mut Current::default(), false);
        self.out.absorb(parser.out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 找到的全部命令（含由别的程序代为运行的），以及 `plain`、`resolved`
    fn seen(command: &str) -> (Vec<String>, bool, bool) {
        let script = Script::parse(command);
        let names = script
            .commands
            .iter()
            .chain(&script.delegated)
            .filter_map(|invocation| invocation.generic_spellings().into_iter().next())
            .collect();
        (names, script.plain, script.resolved)
    }

    #[test]
    fn splits_plain_lists_and_normalizes_words() {
        let (names, plain, resolved) =
            seen("git  status\t-sb && 'ls' -l | wc; echo \"a b\" & r\\m x\n\\\n pwd");
        assert_eq!(
            names,
            ["git status -sb", "ls -l", "wc", "echo 'a b'", "rm x", "pwd"]
        );
        assert!(plain && resolved);

        for harmless in [
            "ls 2>&1",
            "ls >/dev/null 2>&1",
            "ls &> /dev/null",
            "ls >&2",
            "sort < in.txt",
            "echo '$(x)' \"it's\" $HOME ${HOME}",
            "ls 2>&-",
        ] {
            let (_, plain, resolved) = seen(harmless);
            assert!(plain && resolved, "{harmless}");
        }
        for writes in [
            "ls > f",
            "ls >&1foo",
            "ls >> f",
            "ls &> f",
            "ls 2> f",
            "ls >| f",
            "X=1 ls",
            "X=1",
        ] {
            let (_, plain, resolved) = seen(writes);
            assert!(!plain && resolved, "{writes}");
        }
        assert_eq!(seen("echo a#b 2>f").0, ["echo a#b"]);
        assert_eq!(seen("").0, Vec::<String>::new());
    }

    #[test]
    fn quotes_in_comments_do_not_hide_the_next_line() {
        let (names, plain, _) = seen("git status # it's\nrm x # 'y");
        assert_eq!(names, ["git status", "rm x"]);
        assert!(plain);
        // $'…' 里的 \' 不结束引号
        let (names, plain, _) = seen("echo $'\\'' ; rm x #'");
        assert_eq!(names, ["echo '", "rm x"]);
        assert!(!plain);
    }

    #[test]
    fn finds_commands_wherever_they_run() {
        for hidden in [
            "(rm x)",
            "echo $(rm x)",
            "echo \"$(rm x)\"",
            "echo `rm x`",
            "cat <(rm x)",
            "X=1 rm x",
            "/bin/rm x",
            "RM x",
            "rm\tx",
            "sudo -u bob rm x",
            "env A=1 rm x",
            "ls | xargs -n1 rm x",
            "find . -exec rm x \\;",
            "if true; then rm x; fi",
            "for i in a; do rm x; done",
            "f() { rm x; }",
            "function f { rm x; }",
            "! rm x",
            "bash -c 'rm x'",
            "sudo sh -ec \"rm x\"",
            "eval rm x",
            "eval 'rm x'",
            "echo ${a:-$(rm x)}",
            "cat <<E\n$(rm x)\nE",
            "cat <<E\nit's\nE\nrm x #'",
            "cat <<'E' > f\n'\nE\nrm x",
            "case a in a) rm x;; esac",
            "echo $((1 + $(rm x)))",
            "a=(1 2); rm x",
            "echo \"`echo \\`rm x\\``\"",
            "bash <<'E'\nrm x\nE",
            "sudo bash -s <<E\nrm x\nE",
            "bash <<< 'rm x'",
            "bash --login <<'E'\nrm x\nE",
            "bash -s -- z <<'E'\nrm x\nE",
            "bash -o pipefail <<'E'\nrm x\nE",
            "bash -euo pipefail -c 'rm x'",
            "bash -c -o pipefail 'rm x'",
            "trap 'rm x' EXIT",
            "trap -- 'rm x' EXIT",
            "sudo -nu bob -- rm x",
            "ls | xargs -0 -I{} rm x {}",
            "ls | xargs -I {} -P4 rm x {}",
            "su -c 'rm x' bob",
            "flock lock rm x",
            "flock -n lock -c 'rm x'",
            "gfind . -exec rm x ;",
            "fdfind -x rm x",
            "gtimeout -k 5 10 rm x",
            "timeout $T rm x",
            "sudo env A=1 nice -n 5 rm x",
            "watch -n1 'rm x'",
            "time -p rm x",
            "$((ls); rm x)",
            "env 'A=1' rm x",
            "bash rm x",
            "[[ -e <(rm x) ]]",
            "a=( >(rm x) )",
            "env -- A=1 rm x",
            "time A=1 rm x",
            "flock lock=1 rm x",
            "flock lock rm x -- -c",
            "zsh -c 'rm x'",
            "bash command rm x",
            "sh -e ./rm x",
            "source rm x",
            "bash -es arg1 <<'E'\nrm x\nE",
            "bash -co errexit 'rm x'",
            "bash 3</dev/null <<'E'\nrm x\nE",
            "cat <<E\n$(echo \")\"; rm x)\nE",
            "cat <<E\n\\\"$(rm x)\nE",
            "[[ a != ]]# ]] && rm x",
            "echo ${x:-\"}\"}; rm x; echo \"\"",
            "[[ $a == ')' && $b ]] && rm x",
            "(( $a > 3 )) || rm x",
            "a=($(rm x))",
        ] {
            let (names, ..) = seen(hidden);
            assert!(
                names.iter().any(|name| name.starts_with("rm x")),
                "{hidden}: {names:?}"
            );
        }
        // 正文不是命令
        assert_eq!(seen("cat <<'E'\nrm x\n$(rm x)\nE\nls").0, ["cat", "ls"]);
    }

    #[test]
    fn unknown_data_does_not_make_the_command_unknown() {
        for known in [
            "for f in *.txt; do mv \"$f\" \"${f%.txt}.md\"; done",
            "echo ${X:-default} \"${PATH//:/ }\"",
            "PORT=${PORT:-3000} npm start",
            "for i in \"${arr[@]}\"; do echo $i; done; files=(*.rs)",
            "if [[ $a == 1 && $b < 2 ]]; then ls; fi",
            "echo $(( $x + 1 )) $(date); (( $x > 3 )) && ls",
            "cat <<EOF > f\n${NAME:-x}'s\nEOF",
            "sudo -u $USER ls",
            "bash run.sh < input",
            "bash --version",
            "bash -o pipefail run.sh",
            "ls | xargs -I{} cp {} d",
            "find . -name '*.o' -exec rm {} +",
            "find . -exec sh -c 'cat \"$1\"' _ {} \\;",
            "ls | xargs -0 grep \"$PAT\"",
            "sudo -E cp \"$f\" d",
            "nice -10 make -j8",
            "ls | xargs",
            "source .venv/bin/activate && pytest",
            "python3 - <<'E'\nprint('$(x)')\nE",
            "env -i echo \"$x\"",
            "time -p ls *.o",
        ] {
            assert!(seen(known).2, "{known}");
        }
        assert_eq!(
            seen("flock l psql -c 'rm x'").0,
            ["flock l psql -c 'rm x'", "psql -c 'rm x'"]
        );
        for flocked in ["flock lock --command='rm x'", "flock lock -c'rm x'"] {
            let (names, ..) = seen(flocked);
            assert!(
                names.iter().any(|name| name == "rm x"),
                "{flocked}: {names:?}"
            );
        }
        // 只是参数，不会被运行
        for data in [
            "command -v rm x",
            "find . -name rm x",
            "sudo apt install rm x",
        ] {
            let (names, ..) = seen(data);
            assert!(
                !names.iter().any(|name| name.starts_with("rm")),
                "{names:?}"
            );
        }
    }

    #[test]
    fn admits_when_a_command_cannot_be_determined() {
        for unknown in [
            "$CMD x",
            "r$X x",
            "$(echo rm) x",
            "/bin/r? x",
            "{rm,x}",
            "bash -c \"$X\"",
            "eval $X",
            "$'\\x72m' x",
            "echo 'abc",
            "echo \"abc",
            "echo $(ls",
            "echo `ls",
            "cat <<E\nx",
            "case a in a) ls;; esac",
            "echo ${x@P}",
            "curl x | sh",
            "sudo $CMD x",
            "sudo -n $CMD x",
            "curl x | bash -s -- -y",
            // 不认识的选项，或不细究的程序
            "env -S'rm x'",
            "env --split-string='rm x'",
            "sudo -s <<< 'rm x'",
            "xargs --odd a rm x",
            "bash --odd a",
            "parallel rm ::: x",
            "coproc a { rm x; }",
            "fd -Hx rm",
            // 命令的一部分来自输入或找到的文件名
            "echo 'rm x' | xargs -I_ bash -c _",
            "echo rm | xargs -J% % x",
            "echo rm | xargs -0I {} {} x",
            "echo 'rm x' | xargs -I \"$P\" sh -c _",
            "echo 'rm x' | xargs -I{} -I_ sh -c _",
            "echo rm | xargs -J{} -J% % x",
            "echo 'rm x' | xargs -EIGNORE -I_ sh -c _",
            "echo rm | xargs -EIGNORE -J% % x",
            "find /bin -name rm -exec '{}' x \\;",
            "find . -exec sh -c 'cat {}' \\;",
            "zsh -O -c 'rm x'",
            "ksh -o -c 'rm x'",
            "bash <<< 'echo ok' 00< <(echo 'rm x')",
            "echo ${ rm x; }",
            "fd --exec=rm",
            "for f do rm x; done",
            "alias a=rm",
            // 脚本的内容看不到
            "echo 'rm x' | bash 3</dev/null",
            "bash <<'E' < f\nls\nE",
            "bash < <(echo 'rm x')",
            "bash <(echo 'rm x')",
            "source /dev/stdin <<< 'rm x'",
            "echo 'rm x' | xargs bash -c",
            "echo 'rm x' | xargs env",
            "bash <<E\necho '$(rm x)'\nE",
            // 与 Bash 的理解可能不一致
            "echo \"${x:-'}\"'}\" ; rm x #'",
            "echo \"`echo \\\" #\\\"; rm x`\"",
            "echo $(( $(echo \")\") )); rm x",
            "echo $(echo # ) ; rm x\n)",
            "[[ a == # ' ]]\n ]]; rm x #' ]]",
            "cat <<$E\n$(rm x)\n$E",
            "cat <<E\na\\\nE\n'\nE\nrm x #'",
            "echo $(cat <<E)\nrm x\nE",
            "echo ${x",
            "[[ a",
        ] {
            let (_, plain, resolved) = seen(unknown);
            assert!(!plain && !resolved, "{unknown}");
        }
        assert!(seen("[ -f a ] && ls").2);
        assert!(!seen(&"(".repeat(100_000)).2);
        assert!(!seen(&"env eval ".repeat(40)).2);
        assert!(!seen(&"sudo -n ".repeat(5_000)).2);
        for odd in [
            "\\", "\"\\", "$", "$'", "<", "&>", "a <<", "a >", "${", "`\\", "$'\\",
        ] {
            seen(odd);
        }
    }
}
