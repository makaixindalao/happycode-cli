//! 自定义斜杠命令模板加载与展开（M4.4）：
//! 扫描 `~/.happycode/commands/*.md` 与 `<work_dir>/.happycode/commands/*.md`，
//! 项目级同名模板覆盖全局级。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// 命令列表展示摘要的最大字节数（按 UTF-8 字符边界安全截断）
const DESCRIPTION_MAX_BYTES: usize = 60;

/// 内置斜杠命令；`/help` 与输入 `/` 时的命令菜单共用这份清单
pub struct BuiltinCommand {
    pub name: &'static str,
    pub args: &'static str,
    pub summary: &'static str,
}

/// 按菜单展示顺序排列：前缀有歧义时，无副作用的命令排在前面（如 `/c` 先匹配到压缩而非清空）
pub const BUILTINS: [BuiltinCommand; 16] = [
    builtin("help", "", "查看帮助"),
    builtin("model", "[名称]", "切换模型"),
    builtin("effort", "[等级]", "切换思考等级"),
    builtin("mode", "[build|plan]", "切换权限模式"),
    builtin("mcp", "", "查看 MCP 服务状态"),
    builtin("compact", "[重点]", "压缩上下文"),
    builtin("config", "", "修改设置"),
    builtin("commands", "", "查看自定义命令"),
    builtin("sessions", "", "查看历史会话"),
    builtin("skills", "", "查看已发现技能"),
    builtin("agents", "", "查看子代理角色"),
    builtin("workflow", "[名称]", "运行或查看工作流"),
    builtin("fork", "[名称]", "分叉当前会话"),
    builtin("rewind", "[序号]", "回退消息或文件"),
    builtin("clear", "", "清空并开启新会话"),
    builtin("exit", "", "退出"),
];

/// 内置斜杠命令解析结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Help,
    Model(String),
    Effort(String),
    Mode(String),
    Mcp,
    Compact(String),
    Config(String),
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
    /// 解析内置斜杠命令；非内置命令或普通输入返回 `None`
    pub fn parse(input: &str) -> Option<Self> {
        let trimmed = input.trim();
        if matches!(trimmed, "exit" | "quit" | "/quit") {
            return Some(Self::Exit);
        }
        let without_slash = trimmed.strip_prefix('/')?;
        let mut parts = without_slash.splitn(2, char::is_whitespace);
        let name = parts.next()?.trim().to_ascii_lowercase();
        let arg = parts.next().unwrap_or("").trim().to_string();

        match name.as_str() {
            "help" if arg.is_empty() => Some(Self::Help),
            "model" => Some(Self::Model(arg)),
            "effort" => Some(Self::Effort(arg)),
            "mode" => Some(Self::Mode(arg)),
            "mcp" if arg.is_empty() => Some(Self::Mcp),
            "compact" => Some(Self::Compact(arg)),
            "config" => Some(Self::Config(arg)),
            "commands" if arg.is_empty() => Some(Self::Commands),
            "sessions" if arg.is_empty() => Some(Self::Sessions),
            "skills" if arg.is_empty() => Some(Self::Skills),
            "agents" if arg.is_empty() => Some(Self::Agents),
            "workflow" => Some(Self::Workflow(arg)),
            "fork" => Some(Self::Fork(arg)),
            "rewind" => Some(Self::Rewind(arg)),
            "clear" if arg.is_empty() => Some(Self::Clear),
            "exit" if arg.is_empty() => Some(Self::Exit),
            _ => None,
        }
    }
}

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
}

impl CommandRegistry {
    /// 从全局目录（`~/.happycode/commands`）和项目目录（`<work_dir>/.happycode/commands`）加载命令。
    /// 同名命令由后加载的项目目录覆盖全局目录。
    pub fn load(work_dir: &Path) -> Self {
        let dirs = [
            crate::config::default_home_dir().join("commands"),
            work_dir.join(".happycode").join("commands"),
        ];
        Self::load_from_dirs(&dirs)
    }

    /// 依次扫描给定目录直接包含的 `*.md` 文件；靠后的目录覆盖靠前目录的同名命令
    pub fn load_from_dirs(dirs: &[PathBuf]) -> Self {
        let mut commands = BTreeMap::new();

        for dir in dirs {
            if !dir.is_dir() {
                continue;
            }
            let Ok(entries) = fs::read_dir(dir) else {
                continue;
            };

            let mut paths: Vec<PathBuf> = entries
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .collect();
            paths.sort();

            for path in paths {
                if !path.is_file() {
                    continue;
                }
                let is_md = path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
                if !is_md {
                    continue;
                }

                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let name = stem.trim().to_ascii_lowercase();
                if !is_valid_command_name(&name) {
                    continue;
                }

                let Ok(raw) = fs::read_to_string(&path) else {
                    continue;
                };
                let template = raw.trim();
                if template.is_empty() {
                    continue;
                }

                let description = extract_description(template);
                commands.insert(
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

        Self { commands }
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

        let registry = CommandRegistry::load_from_dirs(&[
            global_dir.clone(),
            project_dir.clone(),
            dir.path().join("missing"),
        ]);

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

        let registry = CommandRegistry::load_from_dirs(&[dir.path().to_path_buf()]);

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

        let registry = CommandRegistry::load_from_dirs(&[dir.path().to_path_buf()]);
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
        assert_eq!(Command::parse("/rewind"), Some(Command::Rewind(String::new())));
        assert_eq!(Command::parse("  /REWIND 3  "), Some(Command::Rewind("3".to_string())));
        assert_eq!(Command::parse("/fork"), Some(Command::Fork(String::new())));
        assert_eq!(Command::parse("/fork exp-1"), Some(Command::Fork("exp-1".to_string())));
        assert_eq!(Command::parse("/workflow"), Some(Command::Workflow(String::new())));
        assert_eq!(
            Command::parse("/workflow dev 实现登录"),
            Some(Command::Workflow("dev 实现登录".to_string()))
        );
        assert_eq!(Command::parse("/skills"), Some(Command::Skills));
        assert_eq!(Command::parse("/mcp"), Some(Command::Mcp));
        assert_eq!(Command::parse("/agents"), Some(Command::Agents));
        assert_eq!(Command::parse("/help"), Some(Command::Help));
        assert_eq!(Command::parse("/model pro"), Some(Command::Model("pro".to_string())));
        assert_eq!(Command::parse("quit"), Some(Command::Exit));
        assert_eq!(Command::parse("/skills extra"), None);
        assert_eq!(Command::parse("/custom"), None);
        assert_eq!(Command::parse("/usr/bin"), None);
        assert_eq!(Command::parse("普通对话"), None);

        for expected in ["rewind", "fork", "workflow", "skills", "mcp", "agents"] {
            assert!(
                BUILTINS.iter().any(|b| b.name == expected),
                "BUILTINS 应包含 /{expected}"
            );
        }
    }
}
