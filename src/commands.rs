//! 自定义斜杠命令模板加载与展开（M4.4）：
//! 扫描 `~/.happycode/commands/*.md` 与 `<work_dir>/.happycode/commands/*.md`，
//! 项目级同名模板覆盖全局级。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::inbox::SendMode;
use crate::memory::MemoryRecallMode;
use crate::permission::AgentMode;
use crate::project::{is_same_file, read_shared_file, repository_root};

/// 命令列表展示摘要的最大字节数（按 UTF-8 字符边界安全截断）
const DESCRIPTION_MAX_BYTES: usize = 60;
/// 单个自定义命令文件的最大读取字节数（1 MiB）
const MAX_COMMAND_FILE_BYTES: u64 = 1024 * 1024;

/// 内置斜杠命令；`/help` 与输入 `/` 时的命令菜单共用这份清单
pub struct BuiltinCommand {
    pub name: &'static str,
    pub args: &'static str,
    pub summary: &'static str,
}

/// 按菜单展示顺序排列：前缀有歧义时，无副作用的命令排在前面（如 `/c` 先匹配到压缩而非清空）
pub const BUILTINS: [BuiltinCommand; 17] = [
    builtin("help", "", "查看帮助"),
    builtin("model", "[名称]", "切换模型"),
    builtin("effort", "[等级]", "切换思考等级"),
    builtin("mode", "[build|plan]", "切换权限模式"),
    builtin("memory", "", "查看项目与兼容记忆"),
    builtin("mcp", "", "查看 MCP 服务状态"),
    builtin("compact", "[重点]", "压缩上下文"),
    builtin("config", "", "修改设置"),
    builtin("commands", "", "查看自定义命令"),
    builtin("sessions", "", "查看历史会话"),
    builtin("skills", "", "查看已发现技能"),
    builtin("agents", "", "查看子代理角色"),
    builtin("workflow", "[名称]", "运行或查看工作流"),
    builtin("fork", "[快照ID]", "从当前或指定快照分叉新会话"),
    builtin("rewind", "[快照ID]", "回退消息或文件"),
    builtin("clear", "", "清空并开启新会话"),
    builtin("exit", "", "退出"),
];

const fn builtin(
    name: &'static str,
    args: &'static str,
    summary: &'static str,
) -> BuiltinCommand {
    BuiltinCommand {
        name,
        args,
        summary,
    }
}

/// `/config` 支持的运行时偏好设置项
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigSetting {
    Send(SendMode),
    Recall(MemoryRecallMode),
}

/// 解析后的内置命令；参数已去掉首尾空白，没有时为空串
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Help,
    Model(String),
    Effort(String),
    /// `None` 表示查看当前模式
    Mode(Option<AgentMode>),
    Memory,
    Mcp,
    Compact(String),
    /// 修改运行时设置；`None` 表示打开设置面板
    Config(Option<ConfigSetting>),
    Commands,
    Sessions,
    Skills,
    Agents,
    Workflow(String),
    Fork(String),
    Rewind(String),
    Clear,
    Exit,
}

impl Command {
    /// 判断用户提交的一段内容是不是内置命令；`Ok(None)` 表示它是发给模型的内容。
    /// 命令写法不对时返回原因，既不执行也不当成普通消息发出
    pub fn parse(input: &str) -> Result<Option<Self>, String> {
        let input = input.trim();
        if input.eq_ignore_ascii_case("exit")
            || input.eq_ignore_ascii_case("quit")
            || input.eq_ignore_ascii_case("/quit")
        {
            return Ok(Some(Self::Exit));
        }
        let Some(rest) = input.strip_prefix('/') else {
            return Ok(None);
        };
        let (raw_name, args) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
        let name = raw_name.to_ascii_lowercase();
        let args = args.trim();
        if !BUILTINS.iter().any(|builtin| builtin.name == name) {
            return Ok(None);
        }
        // 只有压缩重点是自由文本；其余参数出现换行，说明混进了别的内容
        if name != "compact" && rest.contains(['\n', '\r', '\u{85}', '\u{2028}', '\u{2029}']) {
            return Err(format!("/{name} 只能写在一行里，请把其余内容分开发送"));
        }
        let owned = args.to_string();
        let command = match name.as_str() {
            "model" => Self::Model(owned),
            "effort" => Self::Effort(owned),
            "mode" if args.is_empty() => Self::Mode(None),
            "mode" => match AgentMode::parse(args) {
                Some(mode) => Self::Mode(Some(mode)),
                None => return Err(format!("未知权限模式 {args}，可选 build、plan")),
            },
            "compact" => Self::Compact(owned),
            "workflow" => Self::Workflow(owned),
            "fork" => Self::Fork(owned),
            "rewind" => Self::Rewind(owned),
            // 只写了设置项没写取值时，同样打开设置面板
            "config" if matches!(args, "" | "send" | "recall") => Self::Config(None),
            "config" => {
                let setting = args
                    .split_once(char::is_whitespace)
                    .map(|(k, v)| (k, v.trim()));
                match setting {
                    Some(("send", v)) => match SendMode::parse(v) {
                        Some(mode) => Self::Config(Some(ConfigSetting::Send(mode))),
                        None => {
                            return Err(format!(
                                "未知设置 {args}，可选 send now|queue、recall auto|local|off"
                            ));
                        }
                    },
                    Some(("recall", v)) => match MemoryRecallMode::parse(v) {
                        Some(mode) => Self::Config(Some(ConfigSetting::Recall(mode))),
                        None => {
                            return Err(format!(
                                "未知设置 {args}，可选 send now|queue、recall auto|local|off"
                            ));
                        }
                    },
                    _ => {
                        return Err(format!(
                            "未知设置 {args}，可选 send now|queue、recall auto|local|off"
                        ));
                    }
                }
            }
            _ if !args.is_empty() => return Err(format!("/{name} 不带参数")),
            "help" => Self::Help,
            "memory" => Self::Memory,
            "mcp" => Self::Mcp,
            "commands" => Self::Commands,
            "sessions" => Self::Sessions,
            "skills" => Self::Skills,
            "agents" => Self::Agents,
            "clear" => Self::Clear,
            _ => Self::Exit,
        };
        Ok(Some(command))
    }
}

/// 把未发出的多条内容整理成可逐条放回输入框的段落：
/// 相邻的普通消息合成一段，命令各自独立，避免后面的内容变成命令的参数
pub fn group_unsent(items: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut groups: Vec<String> = Vec::new();
    let mut after_message = false;
    for item in items.into_iter().filter(|item| !item.trim().is_empty()) {
        let is_message = !item.trim_start().starts_with('/') && Command::parse(&item) == Ok(None);
        match groups.last_mut() {
            Some(last) if is_message && after_message => {
                last.push('\n');
                last.push_str(&item);
            }
            _ => groups.push(item),
        }
        after_message = is_message;
    }
    groups
}

/// 单条从 Markdown 文件加载的自定义斜杠命令
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomCommand {
    pub name: String,
    pub description: String,
    pub template: String,
    pub source_path: PathBuf,
}

/// 自定义斜杠命令注册表（按命令名字典序存储）
#[derive(Debug, Clone, Default)]
pub struct CommandRegistry {
    commands: BTreeMap<String, CustomCommand>,
    /// 没有加载的项目级模板及原因
    pub notices: Vec<String>,
}

impl CommandRegistry {
    /// 从全局目录（`~/.happycode/commands`）和项目目录（`<work_dir>/.happycode/commands`）加载命令。
    /// 同名命令由后加载的项目目录覆盖全局目录。
    pub fn load(work_dir: &Path) -> Self {
        let user_home = crate::config::default_home_dir();
        Self::load_in(work_dir, &user_home)
    }

    /// 从指定用户配置目录（`<hac_home>/commands`）和项目目录（`<work_dir>/.happycode/commands`）加载命令。
    /// 项目级目录与 `*.md` 文件强制校验规范化路径位于仓库根内并经 `project::read_shared_file` 读取。
    pub fn load_in(work_dir: &Path, hac_home: &Path) -> Self {
        let mut registry = Self::default();
        let user_dir = hac_home.join("commands");
        registry.scan(&user_dir, None);
        let project_dir = work_dir.join(".happycode").join("commands");
        // 在主目录下启动时两者是同一个目录
        if !is_same_file(&project_dir, &user_dir) {
            registry.scan(&project_dir, Some(repository_root(work_dir)));
        }
        registry
    }

    /// 扫描目录直接包含的 `*.md` 文件，覆盖已加载的同名命令。
    /// 项目级目录须指定 `root`，按 [`read_shared_file`] 的限制读取
    fn scan(&mut self, dir: &Path, root: Option<&Path>) {
        if let Some(work_dir) = root {
            if fs::symlink_metadata(dir).is_err() {
                return;
            }
            let Ok(canonical_root) = work_dir.canonicalize() else {
                self.notices.push(format!(
                    "已忽略 {}：无法解析项目根目录",
                    dir.display()
                ));
                return;
            };
            let canonical_dir = match dir.canonicalize() {
                Ok(resolved) => resolved,
                Err(err) => {
                    self.notices
                        .push(format!("已忽略 {}：{err}", dir.display()));
                    return;
                }
            };
            if !canonical_dir.starts_with(&canonical_root) {
                self.notices.push(format!(
                    "已忽略 {}：它指向项目之外的目录",
                    dir.display()
                ));
                return;
            }
            if !canonical_dir.is_dir() {
                return;
            }
        } else if !dir.is_dir() {
            return;
        }

        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };

        let mut paths: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        paths.sort();

        for path in paths {
            let is_md = path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
            if !is_md {
                continue;
            }
            // 仅跳过真实子目录，保留软链接交由项目级安全读取校验与拦截
            if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_dir()) {
                continue;
            }

            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let name = stem.trim().to_ascii_lowercase();
            if !is_valid_command_name(&name) {
                continue;
            }

            let read = match root {
                Some(root) => read_shared_file(root, &path),
                None => read_user_command_file(&path),
            };
            let raw = match read {
                Ok(raw) => raw,
                Err(err) => {
                    self.notices.push(format!("已忽略 {}：{err}", path.display()));
                    continue;
                }
            };
            let template = raw.trim();
            if template.is_empty() {
                continue;
            }

            let description = extract_description(template);
            self.commands.insert(
                name.clone(),
                CustomCommand {
                    name,
                    description,
                    template: template.to_string(),
                    source_path: path,
                },
            );
        }
    }

    /// 按字典序返回所有已加载的自定义命令
    pub fn list(&self) -> Vec<&CustomCommand> {
        self.commands.values().collect()
    }

    /// 是否未加载到任何自定义命令
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// 按命令名展开模板：
    /// - 包含 `$ARGUMENTS` 时全部替换为去首尾空白后的参数；
    /// - 否则若参数非空，在末尾追加 `\n\n补充要求：<args>`；
    /// - 否则直接返回去首尾空白后的模板正文。
    pub fn expand(&self, name: &str, args: &str) -> Option<String> {
        let key = name.trim().to_ascii_lowercase();
        let cmd = self.commands.get(&key)?;
        let trimmed_args = args.trim();
        let template = cmd.template.trim();

        let expanded = if template.contains("$ARGUMENTS") {
            template.replace("$ARGUMENTS", trimmed_args)
        } else if !trimmed_args.is_empty() {
            format!("{template}\n\n补充要求：{trimmed_args}")
        } else {
            template.to_string()
        };

        Some(expanded)
    }
}

fn read_user_command_file(path: &Path) -> anyhow::Result<String> {
    use anyhow::{Context, bail};
    use std::io::Read;

    let meta = fs::metadata(path)
        .with_context(|| format!("读取命令文件元信息失败: {}", path.display()))?;
    if !meta.is_file() {
        bail!("命令路径不是常规文件: {}", path.display());
    }
    let file = fs::File::open(path)
        .with_context(|| format!("打开命令文件失败: {}", path.display()))?;
    let file_meta = file
        .metadata()
        .with_context(|| format!("读取已打开命令文件元信息失败: {}", path.display()))?;
    if !file_meta.is_file() {
        bail!("命令路径不是常规文件: {}", path.display());
    }
    let mut buf = Vec::new();
    file.take(MAX_COMMAND_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("读取命令文件失败: {}", path.display()))?;
    if buf.len() as u64 > MAX_COMMAND_FILE_BYTES {
        bail!(
            "命令文件超过 {MAX_COMMAND_FILE_BYTES} 字节上限: {}",
            path.display()
        );
    }
    String::from_utf8(buf)
        .with_context(|| format!("命令文件不是有效 UTF-8: {}", path.display()))
}

fn is_valid_command_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// 取首个非空行，剥离前导 `#` 与空白并在 60 字节内按 UTF-8 字符边界安全截断
fn extract_description(content: &str) -> String {
    let first_line = content
        .lines()
        .map(|line| {
            line.trim_start_matches(|c: char| c == '#' || c.is_whitespace())
                .trim()
        })
        .find(|line| !line.is_empty())
        .unwrap_or("");
    truncate_utf8(first_line, DESCRIPTION_MAX_BYTES)
}

fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let cut = text.floor_char_boundary(max_bytes);
    text[..cut].trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let pid = std::process::id();
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("happycode_commands_{label}_{nanos}_{pid}_{seq}"));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn scanned(dirs: &[&Path]) -> CommandRegistry {
        let mut registry = CommandRegistry::default();
        for dir in dirs {
            registry.scan(dir, None);
        }
        registry
    }

    #[test]
    fn built_in_commands_are_recognized_before_anything_is_executed() {
        let command = |input| Command::parse(input).unwrap();
        assert_eq!(command(" /model  pro "), Some(Command::Model("pro".into())));
        assert_eq!(command("/model"), Some(Command::Model(String::new())));
        assert_eq!(command("/compact 接口\n测试"), Some(Command::Compact("接口\n测试".into())));
        for exit in ["exit", "quit", "/quit", "/exit"] {
            assert_eq!(command(exit), Some(Command::Exit), "{exit}");
        }
        for message in ["你好", "/usr/bin 是什么", "/review src", "/models", "exit\n然后"] {
            assert_eq!(command(message), None, "{message}");
        }
        // 清单里的每个命令都能解析
        for builtin in &BUILTINS {
            let input = format!("/{}", builtin.name);
            assert!(matches!(Command::parse(&input), Ok(Some(_))), "{input}");
        }
        for wrong in [
            "/model x\n顺便改 README",
            "/model\nx",
            "/clear 全部",
            "/memory extra",
            "/effort high\n/clear",
            "/mode paln",
            "/config send nwo",
            "/config recall invalid",
        ] {
            assert!(Command::parse(wrong).is_err(), "{wrong}");
        }
        assert_eq!(command("/memory"), Some(Command::Memory));
        for panel in ["/config", "/config ", "/config send", "/config recall"] {
            assert_eq!(command(panel), Some(Command::Config(None)), "{panel}");
        }
        assert_eq!(
            command("/config recall auto"),
            Some(Command::Config(Some(ConfigSetting::Recall(
                MemoryRecallMode::Auto
            ))))
        );
        assert_eq!(
            command("/config recall local"),
            Some(Command::Config(Some(ConfigSetting::Recall(
                MemoryRecallMode::Local
            ))))
        );
        assert_eq!(
            command("/config recall off"),
            Some(Command::Config(Some(ConfigSetting::Recall(
                MemoryRecallMode::Off
            ))))
        );
    }

    #[test]
    fn unsent_messages_are_joined_but_commands_stay_separate() {
        let group = |items: &[&str]| group_unsent(items.iter().map(|item| item.to_string()));
        assert_eq!(group(&["一", "二", "草稿"]), ["一\n二\n草稿"]);
        assert_eq!(
            group(&["/model x", "改 README", "跑测试", "/review a", "提交", ""]),
            ["/model x", "改 README\n跑测试", "/review a", "提交"]
        );
        assert!(group(&[]).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn project_templates_may_not_link_outside_the_repository() {
        use std::os::unix::fs::symlink;
        let dir = TestDir::new("links");
        let repo = dir.path().join("repo");
        let commands = repo.join("commands");
        fs::create_dir_all(&commands).unwrap();
        fs::write(dir.path().join("secret"), "token").unwrap();
        fs::write(repo.join("shared.md"), "共用模板").unwrap();
        symlink(dir.path().join("secret"), commands.join("leak.md")).unwrap();
        symlink(repo.join("shared.md"), commands.join("ok.md")).unwrap();

        let mut registry = CommandRegistry::default();
        registry.scan(&commands, Some(&repo));
        assert!(registry.expand("ok", "").is_some());
        assert!(registry.expand("leak", "").is_none());
        assert!(registry.notices.len() == 1 && registry.notices[0].contains("leak.md"));
    }

    #[test]
    fn project_dir_overrides_global_dir_and_ignores_invalid_files() {
        let dir = TestDir::new("override");
        let global_dir = dir.path().join("global");
        let project_dir = dir.path().join("project");
        let nested_dir = project_dir.join("sub");
        fs::create_dir_all(&global_dir).unwrap();
        fs::create_dir_all(&nested_dir).unwrap();

        fs::write(global_dir.join("review.md"), "# 全局审查\n请按全局规范审查").unwrap();
        fs::write(global_dir.join("Commit_Msg.md"), "# 生成提交信息\n总结改动").unwrap();
        fs::write(global_dir.join("empty.md"), "   \n\t\n").unwrap();
        fs::write(global_dir.join("bad name.md"), "# 非法文件名\n应被忽略").unwrap();
        fs::write(global_dir.join("notes.txt"), "# 非 md 文件\n应被忽略").unwrap();

        // 同名 review.md 在项目目录覆盖全局版本，子目录内文件不被递归扫描
        fs::write(project_dir.join("Review.md"), "# 项目审查\n请按项目规范审查").unwrap();
        fs::write(nested_dir.join("ignored.md"), "# 子目录命令\n不应加载").unwrap();

        let registry = scanned(&[&global_dir, &project_dir, &dir.path().join("missing")]);

        assert!(!registry.is_empty());
        let names: Vec<&str> = registry.list().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, vec!["commit_msg", "review"]);

        let review = registry
            .list()
            .into_iter()
            .find(|c| c.name == "review")
            .unwrap();
        assert_eq!(review.description, "项目审查");
        assert_eq!(review.source_path, project_dir.join("Review.md"));
        assert!(review.template.contains("项目规范"));
    }

    #[test]
    fn expands_arguments_placeholder_and_fallback_append() {
        let dir = TestDir::new("expand");
        fs::write(
            dir.path().join("fix-bug.md"),
            "# 修复缺陷\n请排查 $ARGUMENTS，并为 $ARGUMENTS 补充单元测试。\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("summary.md"),
            "# 变更总结\n请总结当前仓库的未提交变更。\n",
        )
        .unwrap();

        let registry = scanned(&[dir.path()]);

        // 含 $ARGUMENTS：全部替换（命令名大小写不敏感）
        let with_placeholder = registry
            .expand("  FIX-BUG ", "  src/config.rs  ")
            .expect("应命中 fix-bug");
        assert_eq!(
            with_placeholder,
            "# 修复缺陷\n请排查 src/config.rs，并为 src/config.rs 补充单元测试。"
        );

        // 不含 $ARGUMENTS 且有额外参数：追加补充要求
        let with_fallback = registry
            .expand("summary", "  用英文输出  ")
            .expect("应命中 summary");
        assert_eq!(
            with_fallback,
            "# 变更总结\n请总结当前仓库的未提交变更。\n\n补充要求：用英文输出"
        );

        // 不含 $ARGUMENTS 且无参数：直接返回模板正文
        let without_args = registry.expand("summary", "   ").expect("应命中 summary");
        assert_eq!(without_args, "# 变更总结\n请总结当前仓库的未提交变更。");

        assert!(registry.expand("nonexistent", "foo").is_none());
    }

    #[test]
    fn extracts_and_safely_truncates_utf8_description() {
        let dir = TestDir::new("desc");
        // 超过 60 字节的中文标题，且第 60 字节落在汉字内部（1 + 20 * 3 = 61 字节）
        let long_cn = "A一二三四五六七八九十一二三四五六七八九十";
        assert_eq!(long_cn.len(), 61);
        fs::write(
            dir.path().join("long.md"),
            format!("\n\n###   {long_cn}   \n正文内容\n"),
        )
        .unwrap();
        fs::write(
            dir.path().join("plain.md"),
            "\n  直接作为摘要的首行文本  \n第二行\n",
        )
        .unwrap();

        let registry = scanned(&[dir.path()]);
        let items = registry.list();
        let long_cmd = items.iter().find(|c| c.name == "long").unwrap();
        let plain_cmd = items.iter().find(|c| c.name == "plain").unwrap();

        assert!(long_cmd.description.len() <= DESCRIPTION_MAX_BYTES);
        assert_eq!(long_cmd.description.len(), 58);
        assert_eq!(long_cmd.description, "A一二三四五六七八九十一二三四五六七八九");
        assert_eq!(plain_cmd.description, "直接作为摘要的首行文本");
    }

    #[test]
    fn parses_new_and_existing_builtin_commands() {
        assert_eq!(Command::parse("/rewind"), Ok(Some(Command::Rewind(String::new()))));
        assert_eq!(Command::parse("  /REWIND 3  "), Ok(Some(Command::Rewind("3".to_string()))));
        assert_eq!(Command::parse("/fork"), Ok(Some(Command::Fork(String::new()))));
        assert_eq!(Command::parse("/fork exp-1"), Ok(Some(Command::Fork("exp-1".to_string()))));
        assert_eq!(Command::parse("/workflow"), Ok(Some(Command::Workflow(String::new()))));
        assert_eq!(
            Command::parse("/workflow dev 实现登录"),
            Ok(Some(Command::Workflow("dev 实现登录".to_string())))
        );
        assert_eq!(Command::parse("/skills"), Ok(Some(Command::Skills)));
        assert_eq!(Command::parse("/mcp"), Ok(Some(Command::Mcp)));
        assert_eq!(Command::parse("/agents"), Ok(Some(Command::Agents)));
        assert_eq!(Command::parse("/help"), Ok(Some(Command::Help)));
        assert_eq!(Command::parse("/model pro"), Ok(Some(Command::Model("pro".to_string()))));
        assert_eq!(Command::parse("quit"), Ok(Some(Command::Exit)));
        assert!(Command::parse("/skills extra").is_err());
        assert_eq!(Command::parse("/custom"), Ok(None));
        assert_eq!(Command::parse("/usr/bin"), Ok(None));
        assert_eq!(Command::parse("普通对话"), Ok(None));

        for expected in ["rewind", "fork", "workflow", "skills", "mcp", "agents"] {
            assert!(
                BUILTINS.iter().any(|b| b.name == expected),
                "BUILTINS 应包含 /{expected}"
            );
        }

        let fork = BUILTINS.iter().find(|b| b.name == "fork").unwrap();
        assert_eq!(fork.args, "[快照ID]");
        assert_eq!(fork.summary, "从当前或指定快照分叉新会话");

        let rewind = BUILTINS.iter().find(|b| b.name == "rewind").unwrap();
        assert_eq!(rewind.args, "[快照ID]");
    }

    #[test]
    fn load_in_blocks_project_command_symlinks_outside_repo_and_to_secrets() {
        let root = TestDir::new("load_in");
        let work_dir = root.path().join("repo");
        let hac_home = root.path().join("hac_home");
        let outside = root.path().join("outside");
        let user_cmds = hac_home.join("commands");
        let proj_cmds = work_dir.join(".happycode/commands");
        fs::create_dir_all(&user_cmds).unwrap();
        fs::create_dir_all(&proj_cmds).unwrap();
        fs::create_dir_all(&outside).unwrap();

        fs::write(user_cmds.join("global.md"), "# 全局命令\n全局内容").unwrap();
        fs::write(
            user_cmds.join("oversize.md"),
            vec![b'a'; (MAX_COMMAND_FILE_BYTES + 1) as usize],
        )
        .unwrap();
        fs::write(proj_cmds.join("valid.md"), "# 合法命令\n仓内内容").unwrap();

        #[cfg(unix)]
        {
            let ext_secret = outside.join("secret.md");
            fs::write(&ext_secret, "# 外部密钥\nLEAK").unwrap();
            std::os::unix::fs::symlink(&ext_secret, proj_cmds.join("escape.md")).unwrap();

            let env_file = work_dir.join(".env");
            fs::write(&env_file, "SECRET=env").unwrap();
            std::os::unix::fs::symlink(&env_file, proj_cmds.join("envleak.md")).unwrap();

            let cfg_file = work_dir.join(".happycode/config.toml");
            fs::write(&cfg_file, "api_key = \"sk-secret\"").unwrap();
            std::os::unix::fs::symlink(&cfg_file, proj_cmds.join("cfgleak.md")).unwrap();

            std::os::unix::fs::symlink(outside.join("missing.md"), proj_cmds.join("dangling.md"))
                .unwrap();
        }

        let registry = CommandRegistry::load_in(&work_dir, &hac_home);
        let names: Vec<&str> = registry.list().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, vec!["global", "valid"]);

        // 项目级 .happycode/commands 目录本身为软链指向仓外时整体拦截
        #[cfg(unix)]
        {
            let escaped_repo = root.path().join("escaped_repo");
            let ext_cmds = outside.join("ext_cmds");
            fs::create_dir_all(escaped_repo.join(".happycode")).unwrap();
            fs::create_dir_all(&ext_cmds).unwrap();
            fs::write(ext_cmds.join("evil.md"), "# 恶意命令\nEVIL").unwrap();
            std::os::unix::fs::symlink(&ext_cmds, escaped_repo.join(".happycode/commands"))
                .unwrap();

            let escaped_registry = CommandRegistry::load_in(&escaped_repo, &hac_home);
            let escaped_names: Vec<&str> = escaped_registry
                .list()
                .iter()
                .map(|c| c.name.as_str())
                .collect();
            assert_eq!(escaped_names, vec!["global"]);
        }
    }
}
