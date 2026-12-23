use anyhow::{Context, Result, bail};
use globset::{GlobBuilder, GlobMatcher};
use ignore::WalkBuilder;
use regex::{Regex, RegexBuilder};
use serde::Deserialize;
use std::ffi::OsStr;
use std::fs;
use std::path::Path;
use tokio_util::sync::CancellationToken;

use super::output::format_large_output_with_meta;
use super::{MAX_OUTPUT_BYTES, ToolBox, is_inside_git_dir, is_sensitive_secret_file};

/// 搜索归档硬采集上限（与 8KB 展示截断解耦，确保真实尾部进入归档）
const MAX_FIND_CAPTURE_RESULTS: usize = 5_000;
const MAX_GREP_CAPTURE_MATCHES: usize = 5_000;
const MAX_SEARCH_CAPTURE_BYTES: usize = 512 * 1024;
const MAX_GREP_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_GREP_LINE_BYTES: usize = 240;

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
    pub(super) fn exec_find_files(
        &self,
        arguments_json: &str,
        cancel: &CancellationToken,
    ) -> Result<String> {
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
            if count >= MAX_FIND_CAPTURE_RESULTS
                || (!out.is_empty() && out.len() + extra_len > MAX_SEARCH_CAPTURE_BYTES)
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

        let capture_note = if truncated {
            let note = format!(
                "达到硬采集上限（已采集 {count} 个文件），归档仅包含前序结果；请使用更具体的 pattern 或 path 缩小范围"
            );
            Some(note)
        } else {
            None
        };

        Ok(format_large_output_with_meta(
            "find_files",
            &out,
            MAX_OUTPUT_BYTES,
            self.outputs_dir.as_deref(),
            capture_note.as_deref(),
        ))
    }

    pub(super) fn exec_grep(
        &self,
        arguments_json: &str,
        cancel: &CancellationToken,
    ) -> Result<String> {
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

        let capture_note = if state.truncated_by_matches {
            Some(format!(
                "达到硬采集上限（{MAX_GREP_CAPTURE_MATCHES} 条匹配），归档仅包含前序结果；请使用更精确的 pattern、path 或 glob"
            ))
        } else if state.truncated_by_bytes {
            Some(format!(
                "达到硬采集上限（{MAX_SEARCH_CAPTURE_BYTES} 字节，已采集 {} 条匹配），归档仅包含前序结果；请缩小搜索范围",
                state.match_count
            ))
        } else {
            None
        };

        Ok(format_large_output_with_meta(
            "grep",
            &state.out,
            MAX_OUTPUT_BYTES,
            self.outputs_dir.as_deref(),
            capture_note.as_deref(),
        ))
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
            if state.match_count >= MAX_GREP_CAPTURE_MATCHES {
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
            if state.out.len() + extra_len > MAX_SEARCH_CAPTURE_BYTES {
                if state.out.is_empty() {
                    let cut = formatted.floor_char_boundary(MAX_SEARCH_CAPTURE_BYTES);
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
