use anyhow::{Context, Result, bail};
use globset::{GlobBuilder, GlobMatcher};
use ignore::WalkBuilder;
use regex::{Regex, RegexBuilder};
use serde::Deserialize;
use serde_json::json;
use std::ffi::OsStr;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::llm::ToolDefinition;

/// 防止大文件或海量命令输出直接撑爆模型上下文
const MAX_READ_LINES: usize = 200;
const MAX_OUTPUT_BYTES: usize = 8 * 1024;
const MAX_DIR_ENTRIES: usize = 200;
const MAX_DIFF_PREVIEW_LINES: usize = 24;
const MAX_FIND_RESULTS: usize = 200;
const MAX_GREP_MATCHES: usize = 100;
const MAX_GREP_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_GREP_LINE_BYTES: usize = 240;

/// 命令执行超时与内存采集上限
const DEFAULT_BASH_TIMEOUT_SECS: u64 = 30;
const MAX_BASH_TIMEOUT_SECS: u64 = 120;
const MAX_STREAM_CAPTURE_BYTES: usize = 64 * 1024;

/// 【能力层】本地工具箱（7 工具：list_dir / read_file / find_files / grep / write_file / edit_file / bash）
pub struct ToolBox {
    root: PathBuf,
    extra_read_dir: Option<PathBuf>,
}

#[derive(Deserialize)]
struct ListDirArgs {
    #[serde(default)]
    path: Option<String>,
}

#[derive(Deserialize)]
struct ReadFileArgs {
    path: String,
    #[serde(default)]
    start_line: Option<usize>,
    #[serde(default)]
    end_line: Option<usize>,
}

#[derive(Deserialize)]
struct FindFilesArgs {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
}

#[derive(Deserialize)]
struct GrepArgs {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    glob: Option<String>,
    #[serde(default)]
    case_insensitive: Option<bool>,
}

#[derive(Deserialize)]
struct WriteFileArgs {
    path: String,
    content: String,
}

#[derive(Deserialize)]
struct EditFileArgs {
    path: String,
    old_string: String,
    new_string: String,
}

#[derive(Deserialize)]
struct BashArgs {
    command: String,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

struct GrepState {
    out: String,
    match_count: usize,
    truncated_by_matches: bool,
    truncated_by_bytes: bool,
}

impl GrepState {
    fn new() -> Self {
        Self {
            out: String::new(),
            match_count: 0,
            truncated_by_matches: false,
            truncated_by_bytes: false,
        }
    }

    fn is_truncated(&self) -> bool {
        self.truncated_by_matches || self.truncated_by_bytes
    }
}

impl ToolBox {
    pub fn new(root: PathBuf) -> Result<Self> {
        let canonical = root
            .canonicalize()
            .with_context(|| format!("无法解析工作目录: {}", root.display()))?;
        Ok(Self {
            root: canonical,
            extra_read_dir: None,
        })
    }

    /// 设置额外的只读目录（例如归档长粘贴内容的目录）；若目录尚未创建则按原路径保存并在访问时规范化
    pub fn set_extra_read_dir(&mut self, dir: Option<PathBuf>) {
        self.extra_read_dir = dir.map(|d| d.canonicalize().unwrap_or(d));
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// 手写 JSON Schema，最简直观，可直接对照 OpenAI Function Calling 协议学习
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        vec![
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
        ]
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
            "write_file" => self.exec_write_file(arguments_json),
            "edit_file" => self.exec_edit_file(arguments_json),
            "bash" => self.exec_bash(arguments_json, cancel).await,
            _ => Err(anyhow::anyhow!("未知工具: {name}")),
        };

        match result {
            Ok(output) => output,
            Err(err) => format!("Error: {err}"),
        }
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

    fn exec_list_dir(&self, arguments_json: &str) -> Result<String> {
        let args: ListDirArgs = if arguments_json.trim().is_empty() {
            ListDirArgs { path: None }
        } else {
            serde_json::from_str(arguments_json).context("list_dir 参数 JSON 格式无效")?
        };

        let raw_path = args.path.as_deref().unwrap_or(".");
        let dir_path = self.resolve_safe_path(raw_path)?;

        if !dir_path.is_dir() {
            bail!("目标路径不是目录: {raw_path}");
        }

        let mut entries = Vec::new();
        for item in fs::read_dir(&dir_path).with_context(|| format!("无法读取目录: {raw_path}"))? {
            let entry = item?;
            let name = entry.file_name().to_string_lossy().to_string();
            let metadata = entry.metadata()?;
            let is_dir = metadata.is_dir();
            let size = metadata.len();
            entries.push((is_dir, name, size));
        }

        // 目录排在前面，同类型按名称排序，输出稳定易读
        entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        if entries.is_empty() {
            return Ok("(空目录)".to_string());
        }

        let total = entries.len();
        let mut lines = Vec::new();
        for (is_dir, name, size) in entries.into_iter().take(MAX_DIR_ENTRIES) {
            if is_dir {
                lines.push(format!("[dir]  {name}/"));
            } else {
                lines.push(format!("[file] {name} ({size} B)"));
            }
        }

        if total > MAX_DIR_ENTRIES {
            lines.push(format!(
                "... (目录共 {total} 项，已截断仅显示前 {MAX_DIR_ENTRIES} 项)"
            ));
        }

        Ok(lines.join("\n"))
    }

    fn exec_read_file(&self, arguments_json: &str) -> Result<String> {
        let args: ReadFileArgs =
            serde_json::from_str(arguments_json).context("read_file 参数 JSON 格式无效")?;

        let file_path = self.resolve_safe_read_path(&args.path)?;
        if !file_path.is_file() {
            bail!("目标路径不是文件: {}", args.path);
        }

        let bytes = fs::read(&file_path).with_context(|| format!("读取文件失败: {}", args.path))?;
        let content = String::from_utf8(bytes)
            .map_err(|_| anyhow::anyhow!("无法读取文件（可能是二进制文件或非 UTF-8 编码）"))?;

        let all_lines: Vec<&str> = content.lines().collect();
        let total_lines = all_lines.len();
        if total_lines == 0 {
            return Ok("(空文件)".to_string());
        }

        let start = args.start_line.unwrap_or(1).max(1);
        if start > total_lines {
            bail!("文件共 {total_lines} 行，请求的 start_line={start} 超出范围");
        }

        let requested_end = args.end_line.unwrap_or(total_lines).min(total_lines);
        if requested_end < start {
            bail!("end_line ({requested_end}) 不能小于 start_line ({start})");
        }

        let max_end = (start + MAX_READ_LINES - 1).min(requested_end);
        let mut out = String::new();
        let mut last_rendered_line = start - 1;
        let mut truncated_by_bytes = false;

        for line_no in start..=max_end {
            let formatted = format!("{line_no:>4} | {}\n", all_lines[line_no - 1]);
            if out.len() + formatted.len() > MAX_OUTPUT_BYTES {
                if out.is_empty() {
                    let cut = formatted.floor_char_boundary(MAX_OUTPUT_BYTES);
                    out.push_str(&formatted[..cut]);
                    out.push('\n');
                    last_rendered_line = line_no;
                }
                truncated_by_bytes = true;
                break;
            }
            out.push_str(&formatted);
            last_rendered_line = line_no;
        }

        let truncated_by_lines = max_end < requested_end || last_rendered_line < total_lines;
        if truncated_by_bytes || truncated_by_lines {
            let next_start = last_rendered_line + 1;
            if next_start <= total_lines {
                out.push_str(&format!(
                    "... (已显示第 {start}-{last_rendered_line} 行，文件共 {total_lines} 行；如需继续请调用 read_file 并设置 start_line={next_start})"
                ));
            } else {
                out.push_str(&format!(
                    "... (已达到单次 {MAX_OUTPUT_BYTES} 字节上限，文件共 {total_lines} 行)"
                ));
            }
        }

        Ok(out)
    }

    fn exec_find_files(&self, arguments_json: &str, cancel: &CancellationToken) -> Result<String> {
        let args: FindFilesArgs =
            serde_json::from_str(arguments_json).context("find_files 参数 JSON 格式无效")?;

        let pattern = args.pattern.trim();
        if pattern.is_empty() {
            bail!("pattern 不能为空");
        }

        let matcher = GlobBuilder::new(pattern)
            .literal_separator(false)
            .build()
            .with_context(|| format!("无效的 glob 模式: {pattern}"))?
            .compile_matcher();

        let raw_path = args.path.as_deref().unwrap_or(".");
        let search_root = self.resolve_safe_path(raw_path)?;
        if !search_root.is_dir() {
            bail!("目标路径不是目录: {raw_path}");
        }

        let mut walker = WalkBuilder::new(&search_root);
        walker
            .hidden(true)
            .git_ignore(true)
            .require_git(false)
            .follow_links(false)
            .sort_by_file_path(Path::cmp);

        let mut out = String::new();
        let mut count = 0usize;
        let mut truncated = false;

        for entry in walker.build() {
            if cancel.is_cancelled() {
                bail!("搜索已被用户中断");
            }
            let Ok(entry) = entry else {
                continue;
            };
            let Some(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }

            let path = entry.path();
            if is_inside_git_dir(path, &self.root) || is_sensitive_secret_file(path) {
                continue;
            }

            let rel_to_search = path.strip_prefix(&search_root).unwrap_or(path);
            let rel_to_root = path.strip_prefix(&self.root).unwrap_or(path);
            if !matches_glob(&matcher, rel_to_search, rel_to_root, path.file_name()) {
                continue;
            }

            let rel_display = self.display_relative(path);
            let extra_len = rel_display.len() + usize::from(!out.is_empty());
            if count >= MAX_FIND_RESULTS
                || (!out.is_empty() && out.len() + extra_len > MAX_OUTPUT_BYTES)
            {
                truncated = true;
                break;
            }

            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&rel_display);
            count += 1;
        }

        if count == 0 {
            return Ok(format!("未找到匹配 \"{pattern}\" 的文件"));
        }

        if truncated {
            out.push_str(&format!(
                "\n... (匹配结果已截断，仅显示前 {count} 个；请使用更具体的 pattern 或 path 缩小范围)"
            ));
        }

        Ok(out)
    }

    fn exec_grep(&self, arguments_json: &str, cancel: &CancellationToken) -> Result<String> {
        let args: GrepArgs =
            serde_json::from_str(arguments_json).context("grep 参数 JSON 格式无效")?;

        if args.pattern.is_empty() {
            bail!("pattern 不能为空");
        }

        let ci = args.case_insensitive.unwrap_or(false);
        let regex = RegexBuilder::new(&args.pattern)
            .case_insensitive(ci)
            .build()
            .with_context(|| format!("无效的正则表达式: {}", args.pattern))?;

        let glob_matcher = match args
            .glob
            .as_deref()
            .map(str::trim)
            .filter(|g| !g.is_empty())
        {
            Some(g) => Some(
                GlobBuilder::new(g)
                    .literal_separator(false)
                    .build()
                    .with_context(|| format!("无效的 glob 模式: {g}"))?
                    .compile_matcher(),
            ),
            None => None,
        };

        let raw_path = args.path.as_deref().unwrap_or(".");
        let search_target = self.resolve_safe_read_path(raw_path)?;

        let mut state = GrepState::new();

        if search_target.is_file() {
            let rel_to_root = search_target
                .strip_prefix(&self.root)
                .unwrap_or(&search_target);
            let allowed_by_glob = glob_matcher.as_ref().is_none_or(|m| {
                matches_glob(m, Path::new(""), rel_to_root, search_target.file_name())
            });
            if allowed_by_glob {
                self.grep_file(&search_target, &regex, &mut state);
            }
        } else if search_target.is_dir() {
            let mut walker = WalkBuilder::new(&search_target);
            walker
                .hidden(true)
                .git_ignore(true)
                .require_git(false)
                .follow_links(false)
                .sort_by_file_path(Path::cmp);

            for entry in walker.build() {
                if cancel.is_cancelled() {
                    bail!("搜索已被用户中断");
                }
                if state.is_truncated() {
                    break;
                }
                let Ok(entry) = entry else {
                    continue;
                };
                let Some(ft) = entry.file_type() else {
                    continue;
                };
                if !ft.is_file() {
                    continue;
                }

                let path = entry.path();
                if is_inside_git_dir(path, &self.root) || is_sensitive_secret_file(path) {
                    continue;
                }

                if let Some(matcher) = &glob_matcher {
                    let rel_to_search = path.strip_prefix(&search_target).unwrap_or(path);
                    let rel_to_root = path.strip_prefix(&self.root).unwrap_or(path);
                    if !matches_glob(matcher, rel_to_search, rel_to_root, path.file_name()) {
                        continue;
                    }
                }

                self.grep_file(path, &regex, &mut state);
            }
        } else {
            bail!("目标路径既不是文件也不是目录: {raw_path}");
        }

        if state.match_count == 0 {
            return Ok(format!("未找到匹配 \"{}\" 的内容", args.pattern));
        }

        if state.truncated_by_matches {
            state.out.push_str(&format!(
                "\n... (匹配数超过 {MAX_GREP_MATCHES} 条，已截断；请使用更精确的 pattern、path 或 glob)"
            ));
        } else if state.truncated_by_bytes {
            state.out.push_str(&format!(
                "\n... (输出已达到 {MAX_OUTPUT_BYTES} 字节上限，已显示 {} 条匹配；请缩小搜索范围)",
                state.match_count
            ));
        }

        Ok(state.out)
    }

    fn grep_file(&self, path: &Path, regex: &Regex, state: &mut GrepState) {
        let Ok(meta) = fs::metadata(path) else {
            return;
        };
        if meta.len() > MAX_GREP_FILE_BYTES {
            return;
        }

        let Ok(bytes) = fs::read(path) else {
            return;
        };
        // 跳过含 NUL 字节或非 UTF-8 编码的二进制文件
        if bytes.contains(&0) {
            return;
        }
        let Ok(content) = String::from_utf8(bytes) else {
            return;
        };

        let rel_path = self.display_relative(path);

        for (idx, line) in content.lines().enumerate() {
            if !regex.is_match(line) {
                continue;
            }
            if state.match_count >= MAX_GREP_MATCHES {
                state.truncated_by_matches = true;
                return;
            }

            let line_no = idx + 1;
            let trimmed = line.trim();
            let display_line = if trimmed.len() > MAX_GREP_LINE_BYTES {
                let cut = trimmed.floor_char_boundary(MAX_GREP_LINE_BYTES);
                format!("{}...", &trimmed[..cut])
            } else {
                trimmed.to_string()
            };

            let formatted = format!("{rel_path}:{line_no}: {display_line}");
            let extra_len = formatted.len() + usize::from(!state.out.is_empty());
            if state.out.len() + extra_len > MAX_OUTPUT_BYTES {
                if state.out.is_empty() {
                    let cut = formatted.floor_char_boundary(MAX_OUTPUT_BYTES);
                    state.out.push_str(&formatted[..cut]);
                    state.match_count += 1;
                }
                state.truncated_by_bytes = true;
                return;
            }

            if !state.out.is_empty() {
                state.out.push('\n');
            }
            state.out.push_str(&formatted);
            state.match_count += 1;
        }
    }

    fn exec_write_file(&self, arguments_json: &str) -> Result<String> {
        let args: WriteFileArgs =
            serde_json::from_str(arguments_json).context("write_file 参数 JSON 格式无效")?;

        let file_path = self.resolve_safe_write_path(&args.path)?;
        ensure_writable_target(&file_path, &args.path)?;

        let existed = file_path.exists();
        if existed && file_path.is_dir() {
            bail!("目标路径是目录，无法写入文件: {}", args.path);
        }

        if let Some(parent) = file_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建父目录失败: {}", parent.display()))?;
        }

        fs::write(&file_path, &args.content)
            .with_context(|| format!("写入文件失败: {}", args.path))?;

        let action = if existed { "覆盖写入" } else { "新建" };
        let line_count = args.content.lines().count();
        let byte_count = args.content.len();
        Ok(format!(
            "已{action} {}（{line_count} 行，{byte_count} 字节）",
            self.display_relative(&file_path)
        ))
    }

    fn exec_edit_file(&self, arguments_json: &str) -> Result<String> {
        let args: EditFileArgs =
            serde_json::from_str(arguments_json).context("edit_file 参数 JSON 格式无效")?;

        if args.old_string.is_empty() {
            bail!("old_string 不能为空；如需新建或整体覆写文件请使用 write_file");
        }
        if args.old_string == args.new_string {
            return Ok(format!(
                "未做修改：{} 的 old_string 与 new_string 完全一致。",
                args.path
            ));
        }

        let file_path = self.resolve_safe_path(&args.path)?;
        if !file_path.is_file() {
            bail!("目标路径不是文件: {}", args.path);
        }
        ensure_writable_target(&file_path, &args.path)?;

        let bytes = fs::read(&file_path).with_context(|| format!("读取文件失败: {}", args.path))?;
        let content = String::from_utf8(bytes)
            .map_err(|_| anyhow::anyhow!("无法编辑非 UTF-8 文件: {}", args.path))?;

        // 跨平台换行符兼容：若原文件是 CRLF 而模型传了 LF，自动按原文件换行风格匹配并保留
        let (needle, replacement) = if content.contains(&args.old_string) {
            (args.old_string.clone(), args.new_string.clone())
        } else if content.contains("\r\n") && !args.old_string.contains("\r\n") {
            (
                args.old_string.replace('\n', "\r\n"),
                args.new_string.replace('\n', "\r\n"),
            )
        } else {
            (args.old_string.clone(), args.new_string.clone())
        };

        let matches: Vec<(usize, &str)> = content.match_indices(&needle).collect();
        match matches.len() {
            0 => bail!(
                "在 {} 中未找到匹配的 old_string，请先用 read_file 核对准确代码、空行与缩进后再重试。",
                args.path
            ),
            1 => {}
            n => bail!(
                "old_string 在 {} 中匹配到 {n} 处，无法确定要修改哪一处；请补充更多前后上下文行使其唯一匹配。",
                args.path
            ),
        }

        let pos = matches[0].0;
        let mut updated = String::with_capacity(content.len() - needle.len() + replacement.len());
        updated.push_str(&content[..pos]);
        updated.push_str(&replacement);
        updated.push_str(&content[pos + needle.len()..]);

        fs::write(&file_path, &updated).with_context(|| format!("写入文件失败: {}", args.path))?;

        let start_line = content[..pos].matches('\n').count() + 1;
        let preview = build_edit_preview(&needle, &replacement);
        Ok(format!(
            "已修改 {}（从第 {start_line} 行起）：\n{preview}",
            self.display_relative(&file_path)
        ))
    }

    async fn exec_bash(&self, arguments_json: &str, cancel: &CancellationToken) -> Result<String> {
        let args: BashArgs =
            serde_json::from_str(arguments_json).context("bash 参数 JSON 格式无效")?;

        let command = args.command.trim();
        if command.is_empty() {
            bail!("command 不能为空");
        }
        if cancel.is_cancelled() {
            bail!("命令已被用户中断");
        }

        let timeout_secs = args
            .timeout_secs
            .unwrap_or(DEFAULT_BASH_TIMEOUT_SECS)
            .clamp(1, MAX_BASH_TIMEOUT_SECS);

        let mut cmd = build_shell_command(command);
        cmd.current_dir(&self.root)
            // 子命令不接终端：否则交互式命令会抢走主程序的键盘输入，
            // 或把终端属性改坏（表现为后续退格删字异常）
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        // Unix 下将子进程放进独立进程组，超时或中断时可一并清理整个进程树（防孤儿进程残留）
        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("启动 Shell 命令失败: {command}"))?;

        let pid = child.id();
        let stdout_pipe = child.stdout.take().context("无法捕获 stdout")?;
        let stderr_pipe = child.stderr.take().context("无法捕获 stderr")?;

        let stdout_task = tokio::spawn(read_stream_capped(stdout_pipe, MAX_STREAM_CAPTURE_BYTES));
        let stderr_task = tokio::spawn(read_stream_capped(stderr_pipe, MAX_STREAM_CAPTURE_BYTES));

        let status = tokio::select! {
            wait_res = child.wait() => {
                match wait_res {
                    Ok(status) => status,
                    Err(err) => {
                        stdout_task.abort();
                        stderr_task.abort();
                        return Err(err).context("等待命令结束失败");
                    }
                }
            }
            _ = tokio::time::sleep(Duration::from_secs(timeout_secs)) => {
                terminate_process_tree(pid, &mut child).await;
                stdout_task.abort();
                stderr_task.abort();
                bail!("命令执行超过 {timeout_secs} 秒已强制终止：{command}");
            }
            _ = cancel.cancelled() => {
                terminate_process_tree(pid, &mut child).await;
                stdout_task.abort();
                stderr_task.abort();
                bail!("命令已被用户中断");
            }
        };

        // 进程已退出，给管道读取任务短暂收尾时间（防止后台孤儿进程一直占着 fd）
        let (stdout_bytes, stdout_capped) =
            match tokio::time::timeout(Duration::from_secs(1), stdout_task).await {
                Ok(Ok(res)) => res,
                _ => (Vec::new(), false),
            };
        let (stderr_bytes, stderr_capped) =
            match tokio::time::timeout(Duration::from_secs(1), stderr_task).await {
                Ok(Ok(res)) => res,
                _ => (Vec::new(), false),
            };

        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);

        let exit_desc = match status.code() {
            Some(code) => format!("exit_code: {code}"),
            None => "exit_code: (被信号终止)".to_string(),
        };

        let mut combined = String::new();
        combined.push_str(&exit_desc);
        combined.push('\n');

        if stdout.trim().is_empty() && stderr.trim().is_empty() {
            combined.push_str("(无输出)");
        } else {
            if !stdout.trim().is_empty() {
                combined.push_str(&stdout);
                if !stdout.ends_with('\n') {
                    combined.push('\n');
                }
                if stdout_capped {
                    combined.push_str("... (stdout 超过内存采集上限已截断)\n");
                }
            }
            if !stderr.trim().is_empty() {
                combined.push_str("[stderr]\n");
                combined.push_str(&stderr);
                if !stderr.ends_with('\n') {
                    combined.push('\n');
                }
                if stderr_capped {
                    combined.push_str("... (stderr 超过内存采集上限已截断)\n");
                }
            }
        }

        Ok(truncate_utf8(combined.trim_end(), MAX_OUTPUT_BYTES))
    }

    fn display_relative(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap_or(path)
            .display()
            .to_string()
    }
}

#[cfg(unix)]
fn build_shell_command(command: &str) -> Command {
    let mut cmd = Command::new("/bin/bash");
    cmd.arg("-c").arg(command);
    cmd
}

#[cfg(windows)]
fn build_shell_command(command: &str) -> Command {
    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-Command", command]);
    cmd
}

async fn terminate_process_tree(pid: Option<u32>, child: &mut tokio::process::Child) {
    if let Some(pid) = pid {
        #[cfg(unix)]
        {
            let _ = Command::new("kill")
                .args(["-9", &format!("-{pid}")])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
        #[cfg(windows)]
        {
            let _ = Command::new("taskkill")
                .args(["/T", "/F", "/PID", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

/// 边读边限制内存占用，避免 `yes` 或大日志命令把 Agent 进程撑爆 OOM
async fn read_stream_capped<R: AsyncRead + Unpin>(mut reader: R, limit: usize) -> (Vec<u8>, bool) {
    let mut captured = Vec::new();
    let mut truncated = false;
    let mut buf = [0u8; 4096];

    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if captured.len() < limit {
                    let remaining = limit - captured.len();
                    let take = n.min(remaining);
                    captured.extend_from_slice(&buf[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
        }
    }

    (captured, truncated)
}

fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let cut = text.floor_char_boundary(max_bytes);
    let omitted = text.len() - cut;
    format!(
        "{}\n... (输出已截断，省略约 {omitted} 字节；请缩小命令输出范围)",
        &text[..cut]
    )
}

fn build_edit_preview(old_str: &str, new_str: &str) -> String {
    let mut lines = Vec::new();
    for line in old_str.lines() {
        lines.push(format!("- {line}"));
    }
    for line in new_str.lines() {
        lines.push(format!("+ {line}"));
    }

    if lines.len() <= MAX_DIFF_PREVIEW_LINES {
        lines.join("\n")
    } else {
        let omitted = lines.len() - MAX_DIFF_PREVIEW_LINES;
        let mut head = lines[..MAX_DIFF_PREVIEW_LINES].join("\n");
        head.push_str(&format!("\n... (其余 {omitted} 行变更已省略)"));
        head
    }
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

fn matches_glob(
    matcher: &GlobMatcher,
    rel_to_search: &Path,
    rel_to_root: &Path,
    file_name: Option<&OsStr>,
) -> bool {
    (!rel_to_search.as_os_str().is_empty() && matcher.is_match(rel_to_search))
        || matcher.is_match(rel_to_root)
        || file_name.is_some_and(|name| matcher.is_match(Path::new(name)))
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
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("happycode_test_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn list_dir_and_read_file_work() {
        let dir = make_temp_dir("basic");
        fs::create_dir(dir.join("src")).unwrap();
        fs::write(dir.join("src/hello.txt"), "line1\nline2\nline3\n").unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        assert_eq!(tools.definitions().len(), 7);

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

        fs::remove_dir_all(dir).unwrap();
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

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn blocks_reading_and_writing_secret_config_file() {
        let dir = make_temp_dir("secret");
        fs::write(dir.join("config.toml"), "api_key = \"sk-secret\"\n").unwrap();
        fs::write(dir.join("config.example.toml"), "api_key = \"\"\n").unwrap();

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

        fs::remove_dir_all(dir).unwrap();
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

        // 带上下文唯一匹配应精准替换成功
        let ok_res = tools
            .execute(
                "edit_file",
                r#"{"path":"nested/demo.rs","old_string":"let x = 1;","new_string":"let x = 42;"}"#,
                &cancel,
            )
            .await;
        assert!(ok_res.contains("已修改 nested/demo.rs"));
        assert!(ok_res.contains("- let x = 1;"));
        assert!(ok_res.contains("+ let x = 42;"));

        let final_text = fs::read_to_string(dir.join("nested/demo.rs")).unwrap();
        assert!(final_text.contains("let x = 42;"));
        assert!(final_text.contains("let y = 1;"));

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn edit_file_preserves_crlf_line_endings() {
        let dir = make_temp_dir("crlf");
        fs::write(dir.join("win.txt"), "a\r\nb\r\nc\r\n").unwrap();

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
            fs::read_to_string(dir.join("win.txt")).unwrap(),
            "a\r\nB\r\nc\r\n"
        );

        fs::remove_dir_all(dir).unwrap();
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

        fs::remove_dir_all(dir).unwrap();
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

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn truncates_large_files_with_pagination_hint() {
        let dir = make_temp_dir("truncate");
        let big = (1..=350)
            .map(|i| format!("row {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(dir.join("big.txt"), big).unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();
        let out = tools
            .execute("read_file", r#"{"path":"big.txt"}"#, &cancel)
            .await;

        assert!(out.contains("   1 | row 1"));
        assert!(out.contains(" 200 | row 200"));
        assert!(!out.contains(" 201 | row 201"));
        assert!(out.contains("start_line=201"));

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn find_files_matches_recursively_respects_gitignore_and_excludes_secrets() {
        let dir = make_temp_dir("find_files");
        fs::write(dir.join(".gitignore"), "ignored_dir/\n*.log\n").unwrap();
        fs::write(dir.join("main.rs"), "fn main() {}\n").unwrap();
        fs::create_dir_all(dir.join("src/nested")).unwrap();
        fs::write(dir.join("src/agent.rs"), "pub fn run() {}\n").unwrap();
        fs::write(dir.join("src/nested/helper.rs"), "pub fn help() {}\n").unwrap();
        fs::create_dir_all(dir.join("ignored_dir")).unwrap();
        fs::write(dir.join("ignored_dir/skip.rs"), "fn skip() {}\n").unwrap();
        fs::write(dir.join("debug.log"), "log\n").unwrap();
        fs::write(dir.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
        fs::write(dir.join("config.toml"), "api_key = \"sk-secret\"\n").unwrap();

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

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn grep_supports_regex_case_insensitive_glob_and_skips_ignored_secret_and_binary() {
        let dir = make_temp_dir("grep");
        fs::write(dir.join(".gitignore"), "ignored.rs\n").unwrap();
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("src/lib.rs"),
            "pub fn HelloWorld() {\n    let token = 42;\n}\n",
        )
        .unwrap();
        fs::write(dir.join("src/notes.md"), "hello world docs\n").unwrap();
        fs::write(dir.join("ignored.rs"), "fn HelloWorld() {}\n").unwrap();
        fs::write(
            dir.join("config.toml"),
            "api_key = \"HelloWorld_secret\"\n",
        )
        .unwrap();
        fs::write(dir.join("blob.bin"), b"HelloWorld\x00\xff\xfe").unwrap();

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

        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn extra_read_dir_allows_read_only_access_and_blocks_writes() {
        let workspace = make_temp_dir("extra_ws");
        let extra_parent = make_temp_dir("extra_pastes_parent");
        let paste_dir = extra_parent.join("lazy_pastes");

        let mut tools = ToolBox::new(workspace.clone()).unwrap();
        // 先设置尚未创建的目录，验证懒创建后再访问也能正确规范化放行
        tools.set_extra_read_dir(Some(paste_dir.clone()));

        fs::create_dir_all(&paste_dir).unwrap();
        let paste_file = paste_dir.join("paste_001.txt");
        fs::write(&paste_file, "first line\nsecond line\n").unwrap();
        let paste_secret = paste_dir.join("config.toml");
        fs::write(&paste_secret, "api_key = \"sk-secret\"\n").unwrap();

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
            fs::read_to_string(&paste_file).unwrap(),
            "first line\nsecond line\n"
        );

        fs::remove_dir_all(workspace).unwrap();
        fs::remove_dir_all(extra_parent).unwrap();
    }
}
