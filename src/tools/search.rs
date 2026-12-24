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
use super::{MAX_OUTPUT_BYTES, ToolBox, is_inside_git_dir};
use crate::project::is_secret_file;

/// 搜索归档硬采集上限（与 8KB 展示截断解耦，确保真实尾部进入归档）
const MAX_FIND_CAPTURE_RESULTS: usize = 5_000;
const MAX_GREP_CAPTURE_MATCHES: usize = 5_000;
const MAX_SEARCH_CAPTURE_BYTES: usize = 512 * 1024;
const MAX_GREP_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_GREP_LINE_BYTES: usize = 240;

#[derive(Clone, Copy)]
struct SearchLimits {
    max_items: usize,
    max_capture_bytes: usize,
}

impl SearchLimits {
    const FIND_DEFAULT: Self = Self {
        max_items: MAX_FIND_CAPTURE_RESULTS,
        max_capture_bytes: MAX_SEARCH_CAPTURE_BYTES,
    };

    const GREP_DEFAULT: Self = Self {
        max_items: MAX_GREP_CAPTURE_MATCHES,
        max_capture_bytes: MAX_SEARCH_CAPTURE_BYTES,
    };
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
        may_include: &(dyn Fn(&str) -> bool + Sync),
        cancel: &CancellationToken,
    ) -> Result<String> {
        self.exec_find_files_with_limits(
            arguments_json,
            may_include,
            cancel,
            SearchLimits::FIND_DEFAULT,
        )
    }

    fn exec_find_files_with_limits(
        &self,
        arguments_json: &str,
        may_include: &(dyn Fn(&str) -> bool + Sync),
        cancel: &CancellationToken,
        limits: SearchLimits,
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
        let search_root = self.resolve_safe_read_path(raw_path)?;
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
        let mut skipped = 0usize;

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
            if is_inside_git_dir(path, &self.root) || is_secret_file(path) {
                continue;
            }

            let rel_to_search = path.strip_prefix(&search_root).unwrap_or(path);
            let rel_to_root = path.strip_prefix(&self.root).unwrap_or(path);
            if !matches_glob(&matcher, rel_to_search, rel_to_root, path.file_name()) {
                continue;
            }

            let rel_display = self.display_relative(path);
            let perm_target = self.permission_target_for_path(path);
            if !may_include(&perm_target) {
                skipped += 1;
                continue;
            }
            let extra_len = rel_display.len() + usize::from(!out.is_empty());
            if count >= limits.max_items
                || (!out.is_empty() && out.len() + extra_len > limits.max_capture_bytes)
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
            return Ok(format!("未找到匹配 \"{pattern}\" 的文件{}", skipped_note(skipped)));
        }

        let capture_note = if truncated {
            Some(format!(
                "达到硬采集上限（已采集 {count} 个文件），归档仅包含前序结果；请使用更具体的 pattern 或 path 缩小范围"
            ))
        } else {
            None
        };

        let mut rendered = format_large_output_with_meta(
            "find_files",
            &out,
            MAX_OUTPUT_BYTES,
            self.outputs_dir.as_deref(),
            capture_note.as_deref(),
        );
        rendered.push_str(&skipped_note(skipped));
        Ok(rendered)
    }

    pub(super) fn exec_grep(
        &self,
        arguments_json: &str,
        may_include: &(dyn Fn(&str) -> bool + Sync),
        cancel: &CancellationToken,
    ) -> Result<String> {
        self.exec_grep_with_limits(
            arguments_json,
            may_include,
            cancel,
            SearchLimits::GREP_DEFAULT,
        )
    }

    fn exec_grep_with_limits(
        &self,
        arguments_json: &str,
        may_include: &(dyn Fn(&str) -> bool + Sync),
        cancel: &CancellationToken,
        limits: SearchLimits,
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
        let mut skipped = 0usize;

        if search_target.is_file() {
            let rel_to_root = search_target
                .strip_prefix(&self.root)
                .unwrap_or(&search_target);
            let allowed_by_glob = glob_matcher.as_ref().is_none_or(|m| {
                matches_glob(m, Path::new(""), rel_to_root, search_target.file_name())
            });
            if !may_include(&self.permission_target_for_path(&search_target)) {
                skipped += 1;
            } else if allowed_by_glob {
                self.grep_file(&search_target, &regex, limits, &mut state);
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
                if is_inside_git_dir(path, &self.root) || is_secret_file(path) {
                    continue;
                }

                if let Some(matcher) = &glob_matcher {
                    let rel_to_search = path.strip_prefix(&search_target).unwrap_or(path);
                    let rel_to_root = path.strip_prefix(&self.root).unwrap_or(path);
                    if !matches_glob(matcher, rel_to_search, rel_to_root, path.file_name()) {
                        continue;
                    }
                }

                if !may_include(&self.permission_target_for_path(path)) {
                    skipped += 1;
                    continue;
                }
                self.grep_file(path, &regex, limits, &mut state);
            }
        } else {
            bail!("目标路径既不是文件也不是目录: {raw_path}");
        }

        if state.match_count == 0 {
            return Ok(format!("未找到匹配 \"{}\" 的内容{}", args.pattern, skipped_note(skipped)));
        }

        let capture_note = if state.truncated_by_matches {
            Some(format!(
                "达到硬采集上限（{} 条匹配），归档仅包含前序结果；请使用更精确的 pattern、path 或 glob",
                limits.max_items
            ))
        } else if state.truncated_by_bytes {
            Some(format!(
                "达到硬采集上限（{} 字节，已采集 {} 条匹配），归档仅包含前序结果；请缩小搜索范围",
                limits.max_capture_bytes, state.match_count
            ))
        } else {
            None
        };

        let mut rendered = format_large_output_with_meta(
            "grep",
            &state.out,
            MAX_OUTPUT_BYTES,
            self.outputs_dir.as_deref(),
            capture_note.as_deref(),
        );
        rendered.push_str(&skipped_note(skipped));
        Ok(rendered)
    }

    fn grep_file(&self, path: &Path, regex: &Regex, limits: SearchLimits, state: &mut GrepState) {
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
            if state.match_count >= limits.max_items {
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
            if state.out.len() + extra_len > limits.max_capture_bytes {
                if state.out.is_empty() {
                    let cut = formatted.floor_char_boundary(limits.max_capture_bytes);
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

/// 说明结果不完整，避免模型把「没搜到」当成「不存在」
fn skipped_note(skipped: usize) -> String {
    match skipped {
        0 => String::new(),
        _ => format!("\n... (有 {skipped} 个文件因权限规则未包含在内)"),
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("hac_search_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn short_results_past_legacy_200_and_100_caps_return_completely() {
        let dir = make_temp_dir("short_many");
        let outputs_dir = make_temp_dir("short_many_out");
        for i in 1..=250 {
            fs::write(dir.join(format!("f{i:03}.rs")), "").unwrap();
        }
        let content = (1..=150)
            .map(|i| format!("HIT_{i:03}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(dir.join("hits.txt"), content).unwrap();

        let mut tools = ToolBox::new(dir.clone()).unwrap();
        tools.set_outputs_dir(Some(outputs_dir.clone()));
        let cancel = CancellationToken::new();

        let found = tools
            .exec_find_files(r#"{"pattern":"*.rs"}"#, &|_| true, &cancel)
            .unwrap();
        assert!(found.contains("f001.rs"), "{found}");
        assert!(found.contains("f250.rs"), "{found}");
        assert!(!found.contains("达到硬采集上限"), "{found}");
        assert!(!found.contains("已省略中间"), "{found}");

        let matched = tools
            .exec_grep(r#"{"pattern":"HIT_","path":"hits.txt"}"#, &|_| true, &cancel)
            .unwrap();
        assert!(matched.contains("HIT_001"), "{matched}");
        assert!(matched.contains("HIT_150"), "{matched}");
        assert!(!matched.contains("达到硬采集上限"), "{matched}");
        assert!(!matched.contains("已省略中间"), "{matched}");

        fs::remove_dir_all(dir).unwrap();
        fs::remove_dir_all(outputs_dir).unwrap();
    }

    #[test]
    fn hard_capture_limits_mark_search_archives_partial() {
        let dir = make_temp_dir("hard_cap");
        let outputs_dir = make_temp_dir("hard_cap_out");
        let sub = dir.join("nested_long_dir_for_archive_testing");
        fs::create_dir_all(&sub).unwrap();
        for i in 1..=300 {
            fs::write(
                sub.join(format!("long_file_entry_name_for_limit_check_{i:03}.rs")),
                "",
            )
            .unwrap();
        }
        let grep_body = (1..=300)
            .map(|i| format!("CAP_NEEDLE_{i:03} {}", "token_pad_".repeat(8)))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(dir.join("many.txt"), grep_body).unwrap();

        let mut tools = ToolBox::new(dir.clone()).unwrap();
        tools.set_outputs_dir(Some(outputs_dir.clone()));
        let cancel = CancellationToken::new();

        // 1) find_files 触及条数硬上限（220 > 旧 200，同时 < 总数 300）
        let find_capped = tools
            .exec_find_files_with_limits(
                r#"{"pattern":"*.rs"}"#,
                &|_| true,
                &cancel,
                SearchLimits {
                    max_items: 220,
                    max_capture_bytes: MAX_SEARCH_CAPTURE_BYTES,
                },
            )
            .unwrap();
        assert!(find_capped.contains("部分采集输出"), "{find_capped}");
        assert!(
            find_capped.contains("达到硬采集上限（已采集 220 个文件）"),
            "{find_capped}"
        );
        assert!(!find_capped.contains("完整输出已保存至"), "{find_capped}");

        // 2) grep 触及匹配数硬上限（120 > 旧 100，同时 < 总数 300）
        let grep_count_capped = tools
            .exec_grep_with_limits(
                r#"{"pattern":"CAP_NEEDLE_","path":"many.txt"}"#,
                &|_| true,
                &cancel,
                SearchLimits {
                    max_items: 120,
                    max_capture_bytes: MAX_SEARCH_CAPTURE_BYTES,
                },
            )
            .unwrap();
        assert!(
            grep_count_capped.contains("部分采集输出"),
            "{grep_count_capped}"
        );
        assert!(
            grep_count_capped.contains("达到硬采集上限（120 条匹配）"),
            "{grep_count_capped}"
        );
        assert!(
            !grep_count_capped.contains("完整输出已保存至"),
            "{grep_count_capped}"
        );

        // 3) grep 触及字节硬上限（12 KiB > 8 KiB 展示上限，触发落盘且标记部分采集）
        let grep_bytes_capped = tools
            .exec_grep_with_limits(
                r#"{"pattern":"CAP_NEEDLE_","path":"many.txt"}"#,
                &|_| true,
                &cancel,
                SearchLimits {
                    max_items: 5_000,
                    max_capture_bytes: 12 * 1024,
                },
            )
            .unwrap();
        assert!(
            grep_bytes_capped.contains("部分采集输出"),
            "{grep_bytes_capped}"
        );
        assert!(
            grep_bytes_capped.contains("达到硬采集上限（12288 字节"),
            "{grep_bytes_capped}"
        );
        assert!(
            !grep_bytes_capped.contains("完整输出已保存至"),
            "{grep_bytes_capped}"
        );

        fs::remove_dir_all(dir).unwrap();
        fs::remove_dir_all(outputs_dir).unwrap();
    }
}
