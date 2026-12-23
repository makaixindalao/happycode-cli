mod bash;
mod bg;
mod fs;
mod search;

use anyhow::{Context, Result, bail};
use bg::BgManager;
use serde_json::json;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

use crate::llm::ToolDefinition;

/// 防止大文件或海量命令输出直接撑爆模型上下文
const MAX_OUTPUT_BYTES: usize = 8 * 1024;

/// Agent 运行模式：控制工具暴露范围与变更前确认策略
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentMode {
    Auto,
    Plan,
    Ask,
}

impl AgentMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Plan => "plan",
            Self::Ask => "ask",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "plan" => Some(Self::Plan),
            "ask" => Some(Self::Ask),
            _ => None,
        }
    }
}

/// 工具读写分类：区分只读查询与可能改变磁盘/执行命令的工具
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolKind {
    ReadOnly,
    Mutating,
}

/// 【能力层】本地工具箱（10 工具：list_dir / read_file / find_files / grep / bg_status / write_file / edit_file / bash / bash_bg / bg_kill）
#[derive(Clone)]
pub struct ToolBox {
    root: PathBuf,
    extra_read_dir: Option<PathBuf>,
    bg: Arc<BgManager>,
}

impl ToolBox {
    pub fn new(root: PathBuf) -> Result<Self> {
        let canonical = root
            .canonicalize()
            .with_context(|| format!("无法解析工作目录: {}", root.display()))?;
        Ok(Self {
            root: canonical,
            extra_read_dir: None,
            bg: Arc::new(BgManager::new()),
        })
    }

    /// 设置额外的只读目录（例如归档长粘贴内容的目录）；若目录尚未创建则按原路径保存并在访问时规范化
    pub fn set_extra_read_dir(&mut self, dir: Option<PathBuf>) {
        self.extra_read_dir = dir.map(|d| d.canonicalize().unwrap_or(d));
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// 按工具名返回只读 / 变更分类
    pub fn tool_kind(name: &str) -> ToolKind {
        match name {
            "list_dir" | "read_file" | "find_files" | "grep" | "bg_status" => ToolKind::ReadOnly,
            _ => ToolKind::Mutating,
        }
    }

    /// 按运行模式返回暴露给模型的工具清单：Plan 模式仅暴露 5 个只读工具，Auto/Ask 暴露全部 10 个工具
    pub fn definitions_for_mode(&self, mode: AgentMode) -> Vec<ToolDefinition> {
        let mut defs = vec![
            ToolDefinition::function(
                "list_dir",
                "列出指定目录下的文件和子目录（仅列出一层，默认列出当前工作目录）。",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的路径，默认为 \".\""
                        }
                    }
                }),
            ),
            ToolDefinition::function(
                "read_file",
                "按行号读取工作目录内的文本文件，返回带行号的内容。支持通过 start_line 和 end_line 分段读取大文件。",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的文件路径，例如 \"src/main.rs\""
                        },
                        "start_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "起始行号（从 1 开始，包含该行），可选"
                        },
                        "end_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "结束行号（包含该行），可选"
                        }
                    },
                    "required": ["path"]
                }),
            ),
            ToolDefinition::function(
                "find_files",
                "按 glob 模式在工作目录内搜索文件（自动忽略 `.gitignore` 与 `.git` 目录），快速定位项目文件。",
                json!({
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "glob 匹配模式，例如 \"*.rs\"、\"**/*.toml\"、\"*agent*\""
                        },
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的搜索子目录，默认为 \".\""
                        }
                    },
                    "required": ["pattern"]
                }),
            ),
            ToolDefinition::function(
                "grep",
                "在工作目录内按正则表达式或关键词搜索文本内容（自动忽略 `.gitignore`、二进制文件与密钥配置文件），返回 `路径:行号: 内容`。",
                json!({
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "要搜索的正则表达式或关键词"
                        },
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的文件或子目录路径，默认为 \".\""
                        },
                        "glob": {
                            "type": "string",
                            "description": "可选的文件名或路径过滤 glob，例如 \"*.rs\""
                        },
                        "case_insensitive": {
                            "type": "boolean",
                            "description": "是否忽略大小写，默认 false"
                        }
                    },
                    "required": ["pattern"]
                }),
            ),
            ToolDefinition::function(
                "bg_status",
                "查询后台任务列表或指定任务的运行状态与最新输出。不传 task_id（或传 \"all\"）时列出所有后台任务；传入具体 task_id（如 \"bg_1\"）时返回该任务的状态、PID、耗时与尾部日志。",
                json!({
                    "type": "object",
                    "properties": {
                        "task_id": {
                            "type": "string",
                            "description": "后台任务 ID（如 \"bg_1\"）；省略或传 \"all\" 时列出全部任务"
                        },
                        "tail_lines": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 200,
                            "description": "查询单个任务时返回的最新输出行数，默认 50，范围 1..=200"
                        }
                    }
                }),
            ),
        ];

        if mode == AgentMode::Plan {
            return defs;
        }

        defs.extend([
            ToolDefinition::function(
                "write_file",
                "在工作目录内新建文件或覆盖写入整个文件内容（若父目录不存在会自动创建）。修改已有文件局部代码时请优先用 edit_file。",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的目标文件路径，例如 \"src/utils.rs\""
                        },
                        "content": {
                            "type": "string",
                            "description": "要写入的完整文本内容"
                        }
                    },
                    "required": ["path", "content"]
                }),
            ),
            ToolDefinition::function(
                "edit_file",
                "精准修改已有文件的局部内容：要求 old_string 在文件中唯一匹配，然后替换为 new_string。使用前请先用 read_file 核对准确代码和缩进。",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的目标文件路径"
                        },
                        "old_string": {
                            "type": "string",
                            "description": "要被替换的原始文本片段（必须在文件中唯一出现）"
                        },
                        "new_string": {
                            "type": "string",
                            "description": "替换后的新文本片段"
                        }
                    },
                    "required": ["path", "old_string", "new_string"]
                }),
            ),
            ToolDefinition::function(
                "bash",
                "在当前工作目录执行 Shell 命令（如 cargo check、cargo test、git status 等），返回退出码与输出。自带超时控制和输出截断。",
                json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "要执行的命令行字符串"
                        },
                        "timeout_secs": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 120,
                            "description": "超时时间（秒），默认 30，最大 120"
                        }
                    },
                    "required": ["command"]
                }),
            ),
            ToolDefinition::function(
                "bash_bg",
                "在后台启动长时间运行的 Shell 命令（如 dev server、日志监听、耗时构建），立即返回任务 ID（如 bg_1）而不阻塞。配合 bg_status 查看状态与日志，用 bg_kill 停止。",
                json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "要在后台执行的命令行字符串"
                        }
                    },
                    "required": ["command"]
                }),
            ),
            ToolDefinition::function(
                "bg_kill",
                "立即终止指定的后台任务及其子进程树，并返回最后少量输出。",
                json!({
                    "type": "object",
                    "properties": {
                        "task_id": {
                            "type": "string",
                            "description": "要终止的后台任务 ID（如 \"bg_1\"）"
                        }
                    },
                    "required": ["task_id"]
                }),
            ),
        ]);

        defs
    }

    /// 在 Ask 模式下于真实执行前生成只读变更预览（不落盘、不修改任何文件）
    pub fn preview_action(&self, name: &str, arguments_json: &str) -> Option<String> {
        match name {
            "edit_file" => self.preview_edit_file(arguments_json),
            "write_file" => self.preview_write_file(arguments_json),
            "bash" => bash::preview_bash(arguments_json),
            "bash_bg" => bg::preview_bash_bg(arguments_json),
            "bg_kill" => bg::preview_bg_kill(arguments_json),
            _ => None,
        }
    }

    /// 执行工具。失败时返回可读的 "Error: ..." 字符串给模型，让模型自我纠错，而不直接崩溃。
    pub async fn execute(
        &self,
        name: &str,
        arguments_json: &str,
        cancel: &CancellationToken,
    ) -> String {
        let result = match name {
            "list_dir" => self.exec_list_dir(arguments_json),
            "read_file" => self.exec_read_file(arguments_json),
            "find_files" => self.exec_find_files(arguments_json, cancel),
            "grep" => self.exec_grep(arguments_json, cancel),
            "bg_status" => self.exec_bg_status(arguments_json),
            "write_file" => self.exec_write_file(arguments_json),
            "edit_file" => self.exec_edit_file(arguments_json),
            "bash" => self.exec_bash(arguments_json, cancel).await,
            "bash_bg" => self.exec_bash_bg(arguments_json).await,
            "bg_kill" => self.exec_bg_kill(arguments_json).await,
            _ => Err(anyhow::anyhow!("未知工具: {name}")),
        };

        match result {
            Ok(output) => output,
            Err(err) => format!("Error: {err}"),
        }
    }

    /// 按运行模式执行工具：Plan 模式下拦截所有写入与命令工具，其余情况委托给 `execute`
    pub async fn execute_with_mode(
        &self,
        name: &str,
        arguments_json: &str,
        mode: AgentMode,
        cancel: &CancellationToken,
    ) -> String {
        if mode == AgentMode::Plan && Self::tool_kind(name) == ToolKind::Mutating {
            return "Error: 当前处于 Plan 只读规划模式，禁止执行写入或命令工具。请先只读分析并给出方案，待用户切回 auto/ask 模式后再修改。".to_string();
        }

        self.execute(name, arguments_json, cancel).await
    }

    fn resolve_canonical_candidate(&self, raw_path: &str) -> Result<PathBuf> {
        let trimmed = raw_path.trim();
        let candidate = if trimmed.is_empty() || trimmed == "." {
            self.root.clone()
        } else {
            let input = Path::new(trimmed);
            if input.is_absolute() {
                input.to_path_buf()
            } else {
                self.root.join(input)
            }
        };

        candidate
            .canonicalize()
            .with_context(|| format!("路径不存在或无法访问: {raw_path}"))
    }

    fn is_in_extra_read_dir(&self, canonical: &Path) -> bool {
        let Some(extra) = self.extra_read_dir.as_deref() else {
            return false;
        };
        let Ok(canonical_extra) = extra.canonicalize() else {
            return false;
        };
        canonical.starts_with(&canonical_extra)
    }

    /// 工作目录内已存在路径的安全校验：严格位于 self.root 内（防 ../ 与符号链接越界）
    fn resolve_safe_path(&self, raw_path: &str) -> Result<PathBuf> {
        let canonical = self.resolve_canonical_candidate(raw_path)?;

        if !canonical.starts_with(&self.root) {
            bail!("安全限制：禁止访问工作目录之外的路径: {raw_path}");
        }

        Ok(canonical)
    }

    /// 只读路径的安全校验：允许访问 self.root 或只读的 extra_read_dir，仍禁止敏感密钥文件
    fn resolve_safe_read_path(&self, raw_path: &str) -> Result<PathBuf> {
        let canonical = self.resolve_canonical_candidate(raw_path)?;

        if !canonical.starts_with(&self.root) && !self.is_in_extra_read_dir(&canonical) {
            bail!("安全限制：禁止访问工作目录之外的路径: {raw_path}");
        }

        if canonical.is_file() && is_sensitive_secret_file(&canonical) {
            bail!("安全限制：禁止读取可能包含密钥的本地配置文件: {raw_path}");
        }

        Ok(canonical)
    }

    /// 写入路径的安全校验：支持文件或父目录尚未存在的情况，同样防 ../ 与符号链接越界
    fn resolve_safe_write_path(&self, raw_path: &str) -> Result<PathBuf> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed == "." {
            bail!("文件路径不能为空或指向目录本身");
        }

        let input = Path::new(trimmed);
        let joined = if input.is_absolute() {
            input.to_path_buf()
        } else {
            self.root.join(input)
        };

        // 如果目标本身已存在（含悬空符号链接），必须能规范化并落在工作目录内
        if joined.symlink_metadata().is_ok() {
            return self.resolve_safe_path(trimmed);
        }

        let normalized = lexical_normalize(&joined);

        // 向上找到最近一个真实存在的祖先目录并 canonicalize，防止经由已有符号链接逃逸
        let mut cursor = normalized.as_path();
        let mut missing_segments = Vec::new();
        while !cursor.exists() {
            let segment = cursor
                .file_name()
                .with_context(|| format!("无效路径: {raw_path}"))?;
            missing_segments.push(segment.to_os_string());
            cursor = cursor
                .parent()
                .with_context(|| format!("无效路径: {raw_path}"))?;
        }

        let mut safe_path = cursor
            .canonicalize()
            .with_context(|| format!("无法解析父目录: {raw_path}"))?;

        if !safe_path.starts_with(&self.root) {
            bail!("安全限制：禁止写入工作目录之外的路径: {raw_path}");
        }

        for segment in missing_segments.into_iter().rev() {
            safe_path.push(segment);
        }

        Ok(safe_path)
    }

    fn display_relative(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap_or(path)
            .display()
            .to_string()
    }
}

/// 返回子代理派发工具（`spawn_subagent`）的 Schema，按当前运行模式调整说明
pub fn subagent_tool_definition(mode: AgentMode) -> ToolDefinition {
    let (description, role_desc) = match mode {
        AgentMode::Plan => (
            "派发独立子代理执行调研任务（拥有独立上下文，避免污染主对话）。当前处于 Plan 只读规划模式，仅允许使用 role=\"research\"（只读调研，同轮多个会自动并行执行），禁止写入文件或运行命令。",
            "子代理角色：当前 Plan 模式仅允许 \"research\"（只读调研，默认）",
        ),
        AgentMode::Auto | AgentMode::Ask => (
            "派发独立子代理执行任务（拥有独立上下文，避免污染主对话）。支持两种角色：\"research\"（只读调研，同轮多个会自动并行执行）与 \"worker\"（独立子任务读写执行，拥有独立上下文避免污染主对话）。",
            "子代理角色：\"research\"（只读调研，同轮多个会自动并行执行，默认）或 \"worker\"（独立子任务读写执行，拥有独立上下文避免污染主对话）",
        ),
    };

    ToolDefinition::function(
        "spawn_subagent",
        description,
        json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "交给子代理的完整任务说明（需自包含背景、目标路径与期望产出）"
                },
                "role": {
                    "type": "string",
                    "enum": ["research", "worker"],
                    "default": "research",
                    "description": role_desc
                },
                "max_steps": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 30,
                    "default": 20,
                    "description": "子代理最大工具调用步数（1..=30，默认 20）"
                }
            },
            "required": ["prompt"]
        }),
    )
}

/// 词法归一化路径中的 `.` 与 `..`（仅用于尚未存在的目标路径预处理）
fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn ensure_writable_target(path: &Path, display_path: &str) -> Result<()> {
    if is_sensitive_secret_file(path) {
        bail!("安全限制：禁止修改包含密钥的本地配置文件: {display_path}");
    }
    if path.components().any(|c| c.as_os_str() == ".git") {
        bail!("安全限制：禁止直接修改 .git 内部文件: {display_path}");
    }
    Ok(())
}

fn is_inside_git_dir(path: &Path, base: &Path) -> bool {
    path.strip_prefix(base)
        .unwrap_or(path)
        .components()
        .any(|c| c.as_os_str() == ".git")
}

/// 防止模型把包含真实 API Key 的本地配置文件读进对话或误覆盖
fn is_sensitive_secret_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    name == "config.toml"
        || name == ".env"
        || (name.starts_with(".env.") && !name.ends_with(".example"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("happycode_test_{label}_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn list_dir_and_read_file_work() {
        let dir = make_temp_dir("basic");
        std::fs::create_dir(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/hello.txt"), "line1\nline2\nline3\n").unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        assert_eq!(tools.definitions_for_mode(AgentMode::Auto).len(), 10);

        let listing = tools.execute("list_dir", r#"{"path":"."}"#, &cancel).await;
        assert!(listing.contains("[dir]  src/"));

        let file = tools
            .execute(
                "read_file",
                r#"{"path":"src/hello.txt","start_line":2,"end_line":3}"#,
                &cancel,
            )
            .await;
        assert!(file.contains("   2 | line2"));
        assert!(file.contains("   3 | line3"));
        assert!(!file.contains("line1"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn blocks_path_traversal_outside_workspace() {
        let dir = make_temp_dir("sandbox");
        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let read_out = tools
            .execute("read_file", r#"{"path":"../etc/passwd"}"#, &cancel)
            .await;
        assert!(read_out.starts_with("Error:"));

        let write_out = tools
            .execute(
                "write_file",
                r#"{"path":"../escape_happycode.txt","content":"bad"}"#,
                &cancel,
            )
            .await;
        assert!(write_out.starts_with("Error:"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn blocks_reading_and_writing_secret_config_file() {
        let dir = make_temp_dir("secret");
        std::fs::write(dir.join("config.toml"), "api_key = \"sk-secret\"\n").unwrap();
        std::fs::write(dir.join("config.example.toml"), "api_key = \"\"\n").unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let blocked_read = tools
            .execute("read_file", r#"{"path":"config.toml"}"#, &cancel)
            .await;
        assert!(blocked_read.starts_with("Error:"));

        let blocked_write = tools
            .execute(
                "write_file",
                r#"{"path":"config.toml","content":"hacked"}"#,
                &cancel,
            )
            .await;
        assert!(blocked_write.starts_with("Error:"));

        let allowed = tools
            .execute("read_file", r#"{"path":"config.example.toml"}"#, &cancel)
            .await;
        assert!(allowed.contains("api_key"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn write_file_creates_parents_and_edit_file_enforces_unique_match() {
        let dir = make_temp_dir("write_edit");
        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let write_res = tools
            .execute(
                "write_file",
                r#"{"path":"nested/demo.rs","content":"fn main() {\n    let x = 1;\n    let y = 1;\n}\n"}"#,
                &cancel,
            )
            .await;
        assert!(write_res.contains("已新建 nested/demo.rs"));

        // 重复出现两次的片段应被拒绝，防止误改
        let dup_res = tools
            .execute(
                "edit_file",
                r#"{"path":"nested/demo.rs","old_string":"= 1;","new_string":"= 2;"}"#,
                &cancel,
            )
            .await;
        assert!(dup_res.starts_with("Error:"));
        assert!(dup_res.contains("匹配到 2 处"));

        // 带上下文唯一匹配应精准替换成功，并输出 Unified Diff 预览
        let ok_res = tools
            .execute(
                "edit_file",
                r#"{"path":"nested/demo.rs","old_string":"let x = 1;","new_string":"let x = 42;"}"#,
                &cancel,
            )
            .await;
        assert!(ok_res.contains("已修改 nested/demo.rs"));
        assert!(ok_res.contains("--- nested/demo.rs"));
        assert!(ok_res.contains("+++ nested/demo.rs"));
        assert!(ok_res.contains("@@"));
        assert!(ok_res.contains("-    let x = 1;"));
        assert!(ok_res.contains("+    let x = 42;"));

        let final_text = std::fs::read_to_string(dir.join("nested/demo.rs")).unwrap();
        assert!(final_text.contains("let x = 42;"));
        assert!(final_text.contains("let y = 1;"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn edit_file_preserves_crlf_line_endings() {
        let dir = make_temp_dir("crlf");
        std::fs::write(dir.join("win.txt"), "a\r\nb\r\nc\r\n").unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();
        let res = tools
            .execute(
                "edit_file",
                r#"{"path":"win.txt","old_string":"a\nb","new_string":"a\nB"}"#,
                &cancel,
            )
            .await;
        assert!(res.contains("已修改 win.txt"));
        assert_eq!(
            std::fs::read_to_string(dir.join("win.txt")).unwrap(),
            "a\r\nB\r\nc\r\n"
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn bash_executes_command_and_enforces_timeout() {
        let dir = make_temp_dir("bash");
        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let ok = tools
            .execute("bash", r#"{"command":"echo hello_happycode"}"#, &cancel)
            .await;
        assert!(ok.contains("exit_code: 0"));
        assert!(ok.contains("hello_happycode"));

        let timed_out = tools
            .execute("bash", r#"{"command":"sleep 5","timeout_secs":1}"#, &cancel)
            .await;
        assert!(timed_out.starts_with("Error:"));
        assert!(timed_out.contains("超过 1 秒"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn bash_cancellation_terminates_command_promptly() {
        let dir = make_temp_dir("bash_cancel");
        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            trigger.cancel();
        });

        let started = Instant::now();
        let res = tools
            .execute(
                "bash",
                r#"{"command":"sleep 10","timeout_secs":30}"#,
                &cancel,
            )
            .await;
        let elapsed = started.elapsed();

        assert!(res.starts_with("Error:"));
        assert!(res.contains("命令已被用户中断"));
        assert!(
            elapsed < Duration::from_secs(3),
            "命令中断耗时过长: {elapsed:?}"
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn truncates_large_files_with_pagination_hint() {
        let dir = make_temp_dir("truncate");
        let big = (1..=350)
            .map(|i| format!("row {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(dir.join("big.txt"), big).unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();
        let out = tools
            .execute("read_file", r#"{"path":"big.txt"}"#, &cancel)
            .await;

        assert!(out.contains("   1 | row 1"));
        assert!(out.contains(" 200 | row 200"));
        assert!(!out.contains(" 201 | row 201"));
        assert!(out.contains("start_line=201"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn find_files_matches_recursively_respects_gitignore_and_excludes_secrets() {
        let dir = make_temp_dir("find_files");
        std::fs::write(dir.join(".gitignore"), "ignored_dir/\n*.log\n").unwrap();
        std::fs::write(dir.join("main.rs"), "fn main() {}\n").unwrap();
        std::fs::create_dir_all(dir.join("src/nested")).unwrap();
        std::fs::write(dir.join("src/agent.rs"), "pub fn run() {}\n").unwrap();
        std::fs::write(dir.join("src/nested/helper.rs"), "pub fn help() {}\n").unwrap();
        std::fs::create_dir_all(dir.join("ignored_dir")).unwrap();
        std::fs::write(dir.join("ignored_dir/skip.rs"), "fn skip() {}\n").unwrap();
        std::fs::write(dir.join("debug.log"), "log\n").unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
        std::fs::write(dir.join("config.toml"), "api_key = \"sk-secret\"\n").unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let rs_files = tools
            .execute("find_files", r#"{"pattern":"*.rs"}"#, &cancel)
            .await;
        assert!(rs_files.contains("main.rs"));
        assert!(rs_files.contains("src/agent.rs"));
        assert!(rs_files.contains("src/nested/helper.rs"));
        assert!(!rs_files.contains("ignored_dir/skip.rs"));
        assert!(!rs_files.contains("Cargo.toml"));

        let toml_files = tools
            .execute("find_files", r#"{"pattern":"*.toml"}"#, &cancel)
            .await;
        assert!(toml_files.contains("Cargo.toml"));
        assert!(!toml_files.contains("config.toml"));

        let log_files = tools
            .execute("find_files", r#"{"pattern":"*.log"}"#, &cancel)
            .await;
        assert!(!log_files.contains("debug.log"));

        let sub_files = tools
            .execute(
                "find_files",
                r#"{"pattern":"*agent*","path":"src"}"#,
                &cancel,
            )
            .await;
        assert!(sub_files.contains("src/agent.rs"));
        assert!(!sub_files.contains("main.rs"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn grep_supports_regex_case_insensitive_glob_and_skips_ignored_secret_and_binary() {
        let dir = make_temp_dir("grep");
        std::fs::write(dir.join(".gitignore"), "ignored.rs\n").unwrap();
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("src/lib.rs"),
            "pub fn HelloWorld() {\n    let token = 42;\n}\n",
        )
        .unwrap();
        std::fs::write(dir.join("src/notes.md"), "hello world docs\n").unwrap();
        std::fs::write(dir.join("ignored.rs"), "fn HelloWorld() {}\n").unwrap();
        std::fs::write(
            dir.join("config.toml"),
            "api_key = \"HelloWorld_secret\"\n",
        )
        .unwrap();
        std::fs::write(dir.join("blob.bin"), b"HelloWorld\x00\xff\xfe").unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        // 正则匹配
        let regex_res = tools
            .execute("grep", r#"{"pattern":"token\\s*=\\s*\\d+"}"#, &cancel)
            .await;
        assert!(regex_res.contains("src/lib.rs:2: let token = 42;"));

        // 区分大小写 vs 忽略大小写，同时确保忽略 .gitignore / config.toml / 二进制文件
        let sensitive = tools
            .execute("grep", r#"{"pattern":"helloworld"}"#, &cancel)
            .await;
        assert!(!sensitive.contains("src/lib.rs"));

        let insensitive = tools
            .execute(
                "grep",
                r#"{"pattern":"helloworld","case_insensitive":true}"#,
                &cancel,
            )
            .await;
        assert!(insensitive.contains("src/lib.rs:1: pub fn HelloWorld() {"));
        assert!(!insensitive.contains("ignored.rs"));
        assert!(!insensitive.contains("config.toml"));
        assert!(!insensitive.contains("blob.bin"));

        // glob 过滤
        let glob_filtered = tools
            .execute(
                "grep",
                r#"{"pattern":"hello","case_insensitive":true,"glob":"*.md"}"#,
                &cancel,
            )
            .await;
        assert!(glob_filtered.contains("src/notes.md:1: hello world docs"));
        assert!(!glob_filtered.contains("src/lib.rs"));

        // 单文件搜索
        let single_file = tools
            .execute(
                "grep",
                r#"{"pattern":"HelloWorld","path":"src/lib.rs"}"#,
                &cancel,
            )
            .await;
        assert!(single_file.contains("src/lib.rs:1: pub fn HelloWorld() {"));

        // 禁止直接搜索敏感配置文件
        let secret_grep = tools
            .execute(
                "grep",
                r#"{"pattern":"HelloWorld","path":"config.toml"}"#,
                &cancel,
            )
            .await;
        assert!(secret_grep.starts_with("Error:"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn extra_read_dir_allows_read_only_access_and_blocks_writes() {
        let workspace = make_temp_dir("extra_ws");
        let extra_parent = make_temp_dir("extra_pastes_parent");
        let paste_dir = extra_parent.join("lazy_pastes");

        let mut tools = ToolBox::new(workspace.clone()).unwrap();
        // 先设置尚未创建的目录，验证懒创建后再访问也能正确规范化放行
        tools.set_extra_read_dir(Some(paste_dir.clone()));

        std::fs::create_dir_all(&paste_dir).unwrap();
        let paste_file = paste_dir.join("paste_001.txt");
        std::fs::write(&paste_file, "first line\nsecond line\n").unwrap();
        let paste_secret = paste_dir.join("config.toml");
        std::fs::write(&paste_secret, "api_key = \"sk-secret\"\n").unwrap();

        let cancel = CancellationToken::new();

        let read_args = json!({ "path": paste_file.to_string_lossy() }).to_string();
        let read_res = tools.execute("read_file", &read_args, &cancel).await;
        assert!(read_res.contains("   1 | first line"));
        assert!(read_res.contains("   2 | second line"));

        let grep_args = json!({
            "pattern": "second",
            "path": paste_file.to_string_lossy()
        })
        .to_string();
        let grep_res = tools.execute("grep", &grep_args, &cancel).await;
        assert!(grep_res.contains(":2: second line"));

        // 即使在 extra_read_dir 中也禁止读取密钥配置文件
        let secret_args = json!({ "path": paste_secret.to_string_lossy() }).to_string();
        let secret_res = tools.execute("read_file", &secret_args, &cancel).await;
        assert!(secret_res.starts_with("Error:"));

        // 禁止向 extra_read_dir 写入或编辑（无论是已有文件还是新建文件）
        let overwrite_args = json!({
            "path": paste_file.to_string_lossy(),
            "content": "tampered"
        })
        .to_string();
        let overwrite_res = tools.execute("write_file", &overwrite_args, &cancel).await;
        assert!(overwrite_res.starts_with("Error:"));

        let new_file_args = json!({
            "path": paste_dir.join("new.txt").to_string_lossy(),
            "content": "tampered"
        })
        .to_string();
        let new_file_res = tools.execute("write_file", &new_file_args, &cancel).await;
        assert!(new_file_res.starts_with("Error:"));

        let edit_args = json!({
            "path": paste_file.to_string_lossy(),
            "old_string": "first line",
            "new_string": "hacked"
        })
        .to_string();
        let edit_res = tools.execute("edit_file", &edit_args, &cancel).await;
        assert!(edit_res.starts_with("Error:"));

        assert_eq!(
            std::fs::read_to_string(&paste_file).unwrap(),
            "first line\nsecond line\n"
        );

        std::fs::remove_dir_all(workspace).unwrap();
        std::fs::remove_dir_all(extra_parent).unwrap();
    }

    #[tokio::test]
    async fn plan_mode_exposes_only_read_only_tools_and_blocks_mutations() {
        let dir = make_temp_dir("plan_mode");
        std::fs::write(dir.join("hello.txt"), "initial\n").unwrap();

        assert_eq!(AgentMode::parse("auto"), Some(AgentMode::Auto));
        assert_eq!(AgentMode::parse(" PLAN "), Some(AgentMode::Plan));
        assert_eq!(AgentMode::parse("Ask"), Some(AgentMode::Ask));
        assert_eq!(AgentMode::parse("unknown"), None);
        assert_eq!(AgentMode::Plan.as_str(), "plan");

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let plan_defs = tools.definitions_for_mode(AgentMode::Plan);
        let plan_names: Vec<&str> = plan_defs
            .iter()
            .map(|d| d.function.name.as_str())
            .collect();
        assert_eq!(
            plan_names,
            ["list_dir", "read_file", "find_files", "grep", "bg_status"]
        );
        assert_eq!(tools.definitions_for_mode(AgentMode::Auto).len(), 10);
        assert_eq!(tools.definitions_for_mode(AgentMode::Ask).len(), 10);

        for name in ["list_dir", "read_file", "find_files", "grep", "bg_status"] {
            assert_eq!(ToolBox::tool_kind(name), ToolKind::ReadOnly);
        }
        for name in [
            "write_file",
            "edit_file",
            "bash",
            "bash_bg",
            "bg_kill",
            "unknown",
        ] {
            assert_eq!(ToolBox::tool_kind(name), ToolKind::Mutating);
        }

        // Plan 模式允许只读读取与后台状态查询
        let read_res = tools
            .execute_with_mode(
                "read_file",
                r#"{"path":"hello.txt"}"#,
                AgentMode::Plan,
                &cancel,
            )
            .await;
        assert!(read_res.contains("   1 | initial"));

        let bg_status_res = tools
            .execute_with_mode("bg_status", r#"{}"#, AgentMode::Plan, &cancel)
            .await;
        assert_eq!(bg_status_res, "(暂无后台任务)");

        // Plan 模式拦截 write_file / edit_file / bash / bash_bg / bg_kill 且绝不落盘
        let write_res = tools
            .execute_with_mode(
                "write_file",
                r#"{"path":"blocked.txt","content":"nope"}"#,
                AgentMode::Plan,
                &cancel,
            )
            .await;
        assert!(write_res.starts_with("Error: 当前处于 Plan 只读规划模式"));
        assert!(!dir.join("blocked.txt").exists());

        let edit_res = tools
            .execute_with_mode(
                "edit_file",
                r#"{"path":"hello.txt","old_string":"initial","new_string":"changed"}"#,
                AgentMode::Plan,
                &cancel,
            )
            .await;
        assert!(edit_res.starts_with("Error: 当前处于 Plan 只读规划模式"));
        assert_eq!(
            std::fs::read_to_string(dir.join("hello.txt")).unwrap(),
            "initial\n"
        );

        let bash_res = tools
            .execute_with_mode(
                "bash",
                r#"{"command":"echo should_not_run"}"#,
                AgentMode::Plan,
                &cancel,
            )
            .await;
        assert!(bash_res.starts_with("Error: 当前处于 Plan 只读规划模式"));

        let bash_bg_res = tools
            .execute_with_mode(
                "bash_bg",
                r#"{"command":"echo should_not_run"}"#,
                AgentMode::Plan,
                &cancel,
            )
            .await;
        assert!(bash_bg_res.starts_with("Error: 当前处于 Plan 只读规划模式"));

        let bg_kill_res = tools
            .execute_with_mode(
                "bg_kill",
                r#"{"task_id":"bg_1"}"#,
                AgentMode::Plan,
                &cancel,
            )
            .await;
        assert!(bg_kill_res.starts_with("Error: 当前处于 Plan 只读规划模式"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn preview_action_returns_unified_diff_and_bash_summary_without_touching_disk() {
        let dir = make_temp_dir("preview_action");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let original = "fn main() {\n    let v = 1;\n}\n";
        std::fs::write(dir.join("src/demo.rs"), original).unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();

        // edit_file 预览返回 Unified Diff 且不改磁盘
        let edit_preview = tools
            .preview_action(
                "edit_file",
                r#"{"path":"src/demo.rs","old_string":"let v = 1;","new_string":"let v = 2;"}"#,
            )
            .expect("edit_file 应返回预览");
        assert!(edit_preview.contains("--- src/demo.rs"));
        assert!(edit_preview.contains("+++ src/demo.rs"));
        assert!(edit_preview.contains("@@"));
        assert!(edit_preview.contains("-    let v = 1;"));
        assert!(edit_preview.contains("+    let v = 2;"));
        assert_eq!(
            std::fs::read_to_string(dir.join("src/demo.rs")).unwrap(),
            original
        );

        // write_file 覆盖已有 UTF-8 文件返回 Unified Diff 且不改磁盘
        let overwrite_preview = tools
            .preview_action(
                "write_file",
                r#"{"path":"src/demo.rs","content":"fn main() {\n    let v = 99;\n}\n"}"#,
            )
            .expect("write_file 覆盖已有文件应返回 Unified Diff 预览");
        assert!(overwrite_preview.contains("--- src/demo.rs"));
        assert!(overwrite_preview.contains("+++ src/demo.rs"));
        assert!(overwrite_preview.contains("@@"));
        assert!(overwrite_preview.contains("-    let v = 1;"));
        assert!(overwrite_preview.contains("+    let v = 99;"));
        assert_eq!(
            std::fs::read_to_string(dir.join("src/demo.rs")).unwrap(),
            original
        );

        // write_file 新建文件返回新建文件头与 + 行预览，且不创建目录或文件
        let new_file_preview = tools
            .preview_action(
                "write_file",
                r#"{"path":"nested/new.txt","content":"alpha\nbeta\n"}"#,
            )
            .expect("write_file 新建文件应返回预览");
        assert!(new_file_preview.contains("+++ nested/new.txt (新建文件，共 2 行)"));
        assert!(new_file_preview.contains("+ alpha"));
        assert!(new_file_preview.contains("+ beta"));
        assert!(!dir.join("nested").exists());

        // write_file 超过 25 行的新建文件应按上限截断预览
        let long_content = (1..=30)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let long_args = json!({
            "path": "nested/long.txt",
            "content": long_content
        })
        .to_string();
        let long_preview = tools
            .preview_action("write_file", &long_args)
            .expect("超过 25 行的新建文件应返回截断预览");
        assert!(long_preview.contains("+++ nested/long.txt (新建文件，共 30 行)"));
        assert!(long_preview.contains("+ line 25"));
        assert!(!long_preview.contains("+ line 26"));
        assert!(long_preview.contains("... (其余 5 行已省略)"));
        assert!(!dir.join("nested").exists());

        // bash 预览返回命令与超时摘要
        let bash_default = tools
            .preview_action("bash", r#"{"command":"git status"}"#)
            .expect("bash 应返回命令预览");
        assert_eq!(bash_default, "执行命令：git status（超时 30 秒）");

        let bash_custom = tools
            .preview_action("bash", r#"{"command":"cargo test","timeout_secs":45}"#)
            .expect("bash 应返回带自定义超时的预览");
        assert_eq!(bash_custom, "执行命令：cargo test（超时 45 秒）");

        let bash_bg_preview = tools
            .preview_action("bash_bg", r#"{"command":"npm run dev"}"#)
            .expect("bash_bg 应返回后台启动预览");
        assert_eq!(bash_bg_preview, "后台启动命令：npm run dev");

        let bg_kill_preview = tools
            .preview_action("bg_kill", r#"{"task_id":"bg_1"}"#)
            .expect("bg_kill 应返回终止任务预览");
        assert_eq!(bg_kill_preview, "终止后台任务：bg_1");

        // 只读工具与非法路径/参数返回 None
        assert!(tools.preview_action("read_file", r#"{"path":"src/demo.rs"}"#).is_none());
        assert!(tools.preview_action("list_dir", r#"{"path":"."}"#).is_none());
        assert!(tools.preview_action("bg_status", r#"{}"#).is_none());
        assert!(
            tools
                .preview_action(
                    "write_file",
                    r#"{"path":"../escape.txt","content":"bad"}"#,
                )
                .is_none()
        );
        assert!(
            tools
                .preview_action("write_file", r#"{"path":"config.toml","content":"bad"}"#)
                .is_none()
        );
        assert!(tools.preview_action("bash", r#"{"command":"   "}"#).is_none());
        assert!(tools.preview_action("bash_bg", r#"{"command":"   "}"#).is_none());
        assert!(tools.preview_action("bg_kill", r#"{"task_id":"   "}"#).is_none());

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn bash_bg_captures_short_command_output_and_exit_code() {
        let dir = make_temp_dir("bg_short");
        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let started = tools
            .execute("bash_bg", r#"{"command":"echo bg_hello"}"#, &cancel)
            .await;
        assert!(started.contains("已启动后台任务 bg_1"), "got: {started}");
        assert!(started.contains("PID"), "got: {started}");

        // 轮询等待短命令自然退出并排空输出
        let mut status = String::new();
        for _ in 0..60 {
            status = tools
                .execute("bg_status", r#"{"task_id":"bg_1"}"#, &cancel)
                .await;
            if status.contains("exit_code: 0") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        assert!(status.contains("exit_code: 0"), "got: {status}");
        assert!(status.contains("bg_hello"), "got: {status}");

        let list = tools.execute("bg_status", r#"{}"#, &cancel).await;
        assert!(list.contains("bg_1"), "got: {list}");
        assert!(list.contains("echo bg_hello"), "got: {list}");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn bash_bg_runs_long_command_and_bg_kill_terminates_promptly() {
        let dir = make_temp_dir("bg_kill");
        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let started = tools
            .execute("bash_bg", r#"{"command":"sleep 30"}"#, &cancel)
            .await;
        assert!(started.contains("已启动后台任务 bg_1"), "got: {started}");

        // Clone 后的 ToolBox 共享同一套 BgManager 状态
        let cloned = tools.clone();
        let running = cloned
            .execute("bg_status", r#"{"task_id":"bg_1"}"#, &cancel)
            .await;
        assert!(running.contains("running"), "got: {running}");
        drop(cloned);

        let t0 = Instant::now();
        let kill_res = tools
            .execute("bg_kill", r#"{"task_id":"bg_1"}"#, &cancel)
            .await;
        let elapsed = t0.elapsed();

        assert!(kill_res.contains("已终止后台任务 bg_1"), "got: {kill_res}");
        assert!(
            elapsed < Duration::from_secs(3),
            "终止后台任务耗时过长: {elapsed:?}"
        );

        let after = tools
            .execute("bg_status", r#"{"task_id":"bg_1"}"#, &cancel)
            .await;
        assert!(after.contains("killed"), "got: {after}");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn subagent_tool_definition_matches_mode_contract() {
        let plan_def = subagent_tool_definition(AgentMode::Plan);
        assert_eq!(plan_def.function.name, "spawn_subagent");
        assert!(plan_def.function.description.contains("research"));
        assert!(plan_def.function.description.contains("Plan"));
        assert_eq!(plan_def.function.parameters["required"], json!(["prompt"]));
        assert_eq!(
            plan_def.function.parameters["properties"]["role"]["enum"],
            json!(["research", "worker"])
        );
        assert_eq!(
            plan_def.function.parameters["properties"]["role"]["default"],
            json!("research")
        );
        assert_eq!(
            plan_def.function.parameters["properties"]["max_steps"]["minimum"],
            json!(1)
        );
        assert_eq!(
            plan_def.function.parameters["properties"]["max_steps"]["maximum"],
            json!(30)
        );
        assert_eq!(
            plan_def.function.parameters["properties"]["max_steps"]["default"],
            json!(20)
        );

        let auto_def = subagent_tool_definition(AgentMode::Auto);
        assert_eq!(auto_def.function.name, "spawn_subagent");
        assert!(auto_def.function.description.contains("research"));
        assert!(auto_def.function.description.contains("worker"));

        let ask_def = subagent_tool_definition(AgentMode::Ask);
        assert_eq!(ask_def.function.name, "spawn_subagent");
        assert!(ask_def.function.description.contains("worker"));
    }
}
