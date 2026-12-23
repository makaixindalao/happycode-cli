pub mod bash;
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
use crate::memory::MemorySourceKind;
use crate::permission::{
    AgentMode, MEMORY_EXT_TARGET_PREFIX, MEMORY_TARGET_PREFIX, PLAN_GLOB_PATTERN, PermissionAction,
    PermissionEngine, is_memory_target, normalize_rel_path,
};
use crate::project::is_secret_file;

/// 防止大文件或海量命令输出直接撑爆模型上下文
const MAX_OUTPUT_BYTES: usize = 8 * 1024;

/// 权限预检前的目标提取结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetResolution {
    /// 成功提取用于权限匹配的目标（规整相对路径 / 命令文本 / 任务 ID）
    Target(String),
    /// 工具未知或参数/安全沙箱校验已直接失败（无需进入审批，直接返回错误给模型）
    ImmediateError(String),
}

/// 【能力层】本地工具箱（10 工具：list_dir / read_file / find_files / grep / bg_status / write_file / edit_file / bash / bash_bg / bg_kill）
#[derive(Clone)]
pub struct ToolBox {
    root: PathBuf,
    extra_read_dir: Option<PathBuf>,
    memory_write_dir: Option<PathBuf>,
    memory_read_sources: Vec<(MemorySourceKind, PathBuf, bool)>,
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
            memory_write_dir: None,
            memory_read_sources: Vec::new(),
            bg: Arc::new(BgManager::new()),
        })
    }

    /// 设置额外的只读目录（例如归档长粘贴内容的目录）；若目录尚未创建则按原路径保存并在访问时规范化
    pub fn set_extra_read_dir(&mut self, dir: Option<PathBuf>) {
        self.extra_read_dir = dir.map(|d| d.canonicalize().unwrap_or(d));
    }

    /// 配置记忆目录访问白名单：主项目记忆目录允许读写 `.md`，外部兼容来源严格只读
    pub fn set_memory_access(
        &mut self,
        write_dir: PathBuf,
        read_sources: Vec<(MemorySourceKind, PathBuf, bool)>,
    ) {
        self.memory_write_dir = Some(
            canonicalize_with_missing_tail(&lexical_normalize(&write_dir)).unwrap_or(write_dir),
        );
        self.memory_read_sources = read_sources
            .into_iter()
            .filter_map(|(kind, path, is_dir)| {
                let canon = path.canonicalize().ok()?;
                Some((kind, canon, is_dir))
            })
            .collect();
    }

    /// 停止全部后台命令。正常退出时会自动停止，只有直接结束进程前才需要调用
    pub fn stop_background(&self) {
        self.bg.stop_all();
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// 判断工具是否属于纯只读工具（用于 research 子代理硬护栏）
    pub fn is_read_only_tool(name: &str) -> bool {
        matches!(
            name,
            "list_dir" | "read_file" | "find_files" | "grep" | "bg_status"
        )
    }

    /// 按权限模式与规则引擎返回暴露给模型的工具清单（自动过滤掉被彻底禁用的工具）
    pub fn definitions_for_policy(
        &self,
        mode: AgentMode,
        permissions: &PermissionEngine,
    ) -> Vec<ToolDefinition> {
        self.all_definitions(mode)
            .into_iter()
            .filter(|def| !permissions.is_tool_totally_denied(mode, &def.function.name))
            .collect()
    }

    /// 返回严格只读的工具清单（供 `research` 子代理使用，绝不暴露写入或命令工具）
    pub fn read_only_definitions(&self, mode: AgentMode, permissions: &PermissionEngine) -> Vec<ToolDefinition> {
        self.read_only_tool_defs()
            .into_iter()
            .filter(|def| !permissions.is_tool_totally_denied(mode, &def.function.name))
            .collect()
    }

    fn read_only_tool_defs(&self) -> Vec<ToolDefinition> {
        vec![
            ToolDefinition::function(
                "list_dir",
                "列出指定目录下的文件和子目录（仅列出一层，默认列出当前工作目录；也支持传入记忆目录绝对路径查阅记忆文件）。",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的路径或记忆目录绝对路径，默认为 \".\""
                        }
                    }
                }),
            ),
            ToolDefinition::function(
                "read_file",
                "按行号读取工作目录或记忆目录内的文本文件，返回带行号的内容。支持通过 start_line 和 end_line 分段读取大文件。",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的文件路径，或记忆文件的绝对路径，例如 \"src/main.rs\""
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
        ]
    }

    fn all_definitions(&self, mode: AgentMode) -> Vec<ToolDefinition> {
        let mut defs = self.read_only_tool_defs();

        let (write_desc, edit_desc, bash_desc) = match mode {
            AgentMode::Build => (
                "在工作目录或项目记忆目录内新建/覆写文本文件（父目录不存在会自动创建）。修改已有文件局部代码优先用 edit_file；除非要求，不主动创建多余说明文档。",
                "精准修改已有文件（或项目记忆 `.md`）的局部内容：要求 old_string 在文件中唯一匹配，再替换为 new_string。使用前请先用 read_file 核对准确代码和缩进。",
                "在当前工作目录执行 Shell 命令（如 cargo check、cargo test、git status 等），返回退出码与输出。禁止使用交互式参数（如 git rebase -i / git add -i）；未经用户明确要求不执行 git commit 或 git push，严禁提交 .env 或密钥文件；不要用 bash 执行 cat/head/tail/sed 读文件，优先使用内置文件与搜索工具。",
            ),
            AgentMode::Plan => (
                "创建或更新规划文档（.happycode/plans/*.md）或项目记忆文件（记忆目录内的 *.md）；当前处于 Plan 规划模式，严禁修改任何项目源码或配置文件。",
                "局部编辑已有规划文档（.happycode/plans/*.md）或项目记忆文件（记忆目录内的 *.md）；当前处于 Plan 规划模式，严禁修改任何项目源码或配置文件。",
                "在当前工作目录执行 Shell 命令（当前处于 Plan 规划模式，仅建议执行只读查询或诊断命令，执行前将触发用户审批；禁止交互式参数，严禁修改代码或提交变更）。",
            ),
        };

        defs.extend([
            ToolDefinition::function(
                "write_file",
                write_desc,
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": if mode == AgentMode::Plan {
                                "计划文档相对路径，必须匹配 \".happycode/plans/*.md\""
                            } else {
                                "相对工作目录的目标文件路径，例如 \"src/utils.rs\""
                            }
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
                edit_desc,
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": if mode == AgentMode::Plan {
                                "计划文档相对路径，必须匹配 \".happycode/plans/*.md\""
                            } else {
                                "相对工作目录的目标文件路径"
                            }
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
                bash_desc,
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

    /// 预解析工具调用目标，用于权限规则裁决（写入类路径会先通过沙箱与符号链接规范化校验，杜绝越权绕过）
    pub fn resolve_permission_target(&self, name: &str, arguments_json: &str) -> TargetResolution {
        match name {
            "write_file" | "edit_file" => {
                let val: serde_json::Value = match serde_json::from_str(arguments_json) {
                    Ok(v) => v,
                    Err(err) => {
                        return TargetResolution::ImmediateError(format!(
                            "Error: {name} 参数 JSON 格式无效: {err}"
                        ));
                    }
                };
                let Some(raw_path) = val.get("path").and_then(serde_json::Value::as_str) else {
                    return TargetResolution::ImmediateError(format!(
                        "Error: {name} 缺少必填字段 path"
                    ));
                };
                let safe_path = match self.resolve_safe_write_path(raw_path) {
                    Ok(p) => p,
                    Err(err) => return TargetResolution::ImmediateError(format!("Error: {err}")),
                };
                if let Err(err) = ensure_writable_target(&safe_path, raw_path) {
                    return TargetResolution::ImmediateError(format!("Error: {err}"));
                }
                TargetResolution::Target(self.permission_target_for_path(&safe_path))
            }
            "read_file" => {
                let val: serde_json::Value = match serde_json::from_str(arguments_json) {
                    Ok(v) => v,
                    Err(err) => {
                        return TargetResolution::ImmediateError(format!(
                            "Error: read_file 参数 JSON 格式无效: {err}"
                        ));
                    }
                };
                let Some(raw_path) = val.get("path").and_then(serde_json::Value::as_str) else {
                    return TargetResolution::ImmediateError(
                        "Error: read_file 缺少必填字段 path".to_string(),
                    );
                };
                let target = self
                    .resolve_safe_read_path(raw_path)
                    .map(|p| self.permission_target_for_path(&p))
                    .unwrap_or_else(|_| normalize_rel_path(raw_path));
                TargetResolution::Target(target)
            }
            "list_dir" => {
                let raw_path = serde_json::from_str::<serde_json::Value>(arguments_json)
                    .ok()
                    .and_then(|v| {
                        v.get("path")
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_string)
                    })
                    .unwrap_or_else(|| ".".to_string());
                let target = match self.resolve_safe_list_dir(&raw_path) {
                    Ok(Some(p)) => self.permission_target_for_path(&p),
                    Ok(None) => "@memory".to_string(),
                    Err(_) => normalize_rel_path(&raw_path),
                };
                TargetResolution::Target(target)
            }
            "find_files" | "grep" => {
                let raw_path = serde_json::from_str::<serde_json::Value>(arguments_json)
                    .ok()
                    .and_then(|v| {
                        v.get("path")
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_string)
                    })
                    .unwrap_or_else(|| ".".to_string());
                let target = self
                    .resolve_safe_read_path(&raw_path)
                    .map(|p| self.permission_target_for_path(&p))
                    .unwrap_or_else(|_| normalize_rel_path(&raw_path));
                TargetResolution::Target(target)
            }
            "bg_status" => {
                let task_id = serde_json::from_str::<serde_json::Value>(arguments_json)
                    .ok()
                    .and_then(|v| {
                        v.get("task_id")
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_string)
                    })
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "all".to_string());
                TargetResolution::Target(task_id.trim().to_string())
            }
            "bash" | "bash_bg" => {
                let val: serde_json::Value = match serde_json::from_str(arguments_json) {
                    Ok(v) => v,
                    Err(err) => {
                        return TargetResolution::ImmediateError(format!(
                            "Error: {name} 参数 JSON 格式无效: {err}"
                        ));
                    }
                };
                let Some(cmd) = val
                    .get("command")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    return TargetResolution::ImmediateError("Error: command 不能为空".to_string());
                };
                TargetResolution::Target(cmd.to_string())
            }
            "bg_kill" => {
                let val: serde_json::Value = match serde_json::from_str(arguments_json) {
                    Ok(v) => v,
                    Err(err) => {
                        return TargetResolution::ImmediateError(format!(
                            "Error: bg_kill 参数 JSON 格式无效: {err}"
                        ));
                    }
                };
                let Some(task_id) = val
                    .get("task_id")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    return TargetResolution::ImmediateError("Error: task_id 不能为空".to_string());
                };
                TargetResolution::Target(task_id.to_string())
            }
            _ => TargetResolution::ImmediateError(format!("Error: 未知工具: {name}")),
        }
    }

    /// 构造统一的权限拒绝错误信息，向模型清晰解释当前模式边界与后续指引
    pub fn format_denied_message(mode: AgentMode, name: &str, target: &str) -> String {
        if is_memory_target(target) {
            return format!(
                "Error: 权限规则拒绝在 {} 模式下对记忆目标 `{target}` 执行 `{name}`。",
                mode.as_str()
            );
        }
        if mode == AgentMode::Plan {
            match name {
                "write_file" | "edit_file" => {
                    return format!(
                        "Error: 权限拒绝（plan 模式）— 禁止修改项目文件 `{target}`。当前仅允许写入/编辑 `{PLAN_GLOB_PATTERN}` 计划文件或项目记忆 `.md` 文件；请先完成方案，待用户按 Tab 或 `/mode build` 切换至 build 模式后再修改源码。"
                    );
                }
                "bash_bg" => {
                    return "Error: 权限拒绝（plan 模式）— 当前不允许启动后台命令（bash_bg）。"
                        .to_string();
                }
                _ => {}
            }
        }
        format!(
            "Error: 权限规则拒绝在 {} 模式下执行 `{name}`（目标：`{target}`）。",
            mode.as_str()
        )
    }

    /// 在触发 `ask` 审批时于真实执行前生成只读变更预览（不落盘、不修改任何文件）
    pub fn preview_action(&self, name: &str, arguments_json: &str) -> Option<String> {
        match name {
            "edit_file" => self.preview_edit_file(arguments_json),
            "write_file" => self.preview_write_file(arguments_json),
            "bash" => bash::preview_bash(arguments_json),
            "bash_bg" => bg::preview_bash_bg(arguments_json),
            "bg_kill" => bg::preview_bg_kill(arguments_json),
            "read_file" => self.preview_read_file(arguments_json),
            "list_dir" => self.preview_list_dir(arguments_json),
            "find_files" => preview_find_files(arguments_json),
            "grep" => preview_grep(arguments_json),
            "bg_status" => bg::preview_bg_status(arguments_json),
            _ => None,
        }
    }

    /// 执行工具。失败时返回可读的 "Error: ..." 字符串给模型，让模型自我纠错，而不直接崩溃。
    /// 不加过滤地执行，供测试各工具自身的行为
    #[cfg(test)]
    pub async fn execute(&self, name: &str, arguments_json: &str, cancel: &CancellationToken) -> String {
        self.execute_approved(name, arguments_json, &|_| true, cancel).await
    }

    /// 执行一次已经裁决过的工具调用。`may_include` 判断搜索能否把某个文件（相对路径）交给模型
    pub async fn execute_approved(
        &self,
        name: &str,
        arguments_json: &str,
        may_include: &(dyn Fn(&str) -> bool + Sync),
        cancel: &CancellationToken,
    ) -> String {
        let result = match name {
            "list_dir" => self.exec_list_dir(arguments_json),
            "read_file" => self.exec_read_file(arguments_json),
            "find_files" => self.exec_find_files(arguments_json, may_include, cancel),
            "grep" => self.exec_grep(arguments_json, may_include, cancel),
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

    /// 按权限策略执行非交互工具调用（用于子代理与单元测试）：`Allow` 执行，`Ask` / `Deny` 均拦截
    pub async fn execute_with_policy(
        &self,
        name: &str,
        arguments_json: &str,
        mode: AgentMode,
        permissions: &PermissionEngine,
        cancel: &CancellationToken,
    ) -> String {
        let target = match self.resolve_permission_target(name, arguments_json) {
            TargetResolution::Target(t) => t,
            TargetResolution::ImmediateError(err) => return err,
        };
        match permissions.evaluate(mode, name, &target) {
            PermissionAction::Allow => {
                let may_include =
                    |path: &str| permissions.may_include(mode, name, &target, path);
                self.execute_approved(name, arguments_json, &may_include, cancel).await
            }
            PermissionAction::Ask => format!(
                "Error: 工具 `{name}`（目标：`{target}`）在 {} 模式下需要交互审批，当前上下文无法确认，请交由主代理发起确认。",
                mode.as_str()
            ),
            PermissionAction::Deny => Self::format_denied_message(mode, name, &target),
        }
    }

    fn expand_input_path(&self, raw_path: &str) -> PathBuf {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed == "." {
            return self.root.clone();
        }
        if let Some(rest) = trimmed
            .strip_prefix("~/")
            .or_else(|| trimmed.strip_prefix("~\\"))
            && let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
        {
            return PathBuf::from(home).join(rest);
        }
        let input = Path::new(trimmed);
        if input.is_absolute() {
            input.to_path_buf()
        } else {
            self.root.join(input)
        }
    }

    fn resolve_canonical_candidate(&self, raw_path: &str) -> Result<PathBuf> {
        let candidate = self.expand_input_path(raw_path);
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

    pub(super) fn is_in_memory_write_dir(&self, path: &Path) -> bool {
        self.memory_write_dir
            .as_deref()
            .is_some_and(|dir| path.starts_with(dir))
    }

    fn matches_memory_read_source(&self, canonical: &Path) -> Option<(MemorySourceKind, &Path, bool)> {
        self.memory_read_sources
            .iter()
            .find(|(_, base, is_dir)| {
                if *is_dir {
                    canonical.starts_with(base)
                } else {
                    canonical == base
                }
            })
            .map(|(kind, base, is_dir)| (*kind, base.as_path(), *is_dir))
    }

    /// 为记忆扫描条目构造权限裁决使用的规范目标（`@memory/...` 或 `@memory-ext/<source>/...`）
    pub fn permission_target_for_memory_entry(
        &self,
        source: MemorySourceKind,
        path: &Path,
    ) -> String {
        if let Ok(canon) = path.canonicalize() {
            let mapped = self.permission_target_for_path(&canon);
            if is_memory_target(&mapped) {
                return mapped;
            }
        }
        let file = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("memory.md");
        match source {
            MemorySourceKind::HappyCode => format!("{MEMORY_TARGET_PREFIX}{file}"),
            other => format!("{MEMORY_EXT_TARGET_PREFIX}{}/{file}", other.label()),
        }
    }

    /// 把已校验的磁盘路径映射为权限引擎使用的规范目标（项目内为相对路径，记忆目录为 `@memory/...` / `@memory-ext/...`）
    pub(super) fn permission_target_for_path(&self, resolved: &Path) -> String {
        if let Some(mem_dir) = self.memory_write_dir.as_deref()
            && resolved.starts_with(mem_dir)
        {
            let rel = resolved.strip_prefix(mem_dir).unwrap_or(resolved);
            let rel_str = normalize_rel_path(&rel.display().to_string());
            return if rel_str.is_empty() {
                "@memory".to_string()
            } else {
                format!("{MEMORY_TARGET_PREFIX}{rel_str}")
            };
        }
        if let Some((kind, base, is_dir)) = self.matches_memory_read_source(resolved) {
            if is_dir {
                let rel = resolved.strip_prefix(base).unwrap_or(resolved);
                let rel_str = normalize_rel_path(&rel.display().to_string());
                return if rel_str.is_empty() {
                    format!("{MEMORY_EXT_TARGET_PREFIX}{}", kind.label())
                } else {
                    format!("{MEMORY_EXT_TARGET_PREFIX}{}/{rel_str}", kind.label())
                };
            }
            let file_name = base
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("memory.md");
            return format!("{MEMORY_EXT_TARGET_PREFIX}{}/{file_name}", kind.label());
        }
        normalize_rel_path(&self.display_relative(resolved))
    }

    /// 列目录专用安全解析：支持工作目录、主项目记忆目录（尚不存在时返回 `Ok(None)`）及兼容只读记忆目录
    pub(super) fn resolve_safe_list_dir(&self, raw_path: &str) -> Result<Option<PathBuf>> {
        let joined = self.expand_input_path(raw_path);
        if !joined.exists()
            && let Some(mem_dir) = self.memory_write_dir.as_deref()
            && let Ok(norm) = canonicalize_with_missing_tail(&lexical_normalize(&joined))
            && norm == mem_dir
        {
            return Ok(None);
        }
        self.resolve_safe_read_path(raw_path).map(Some)
    }

    /// 只读路径的安全校验：允许访问 self.root、extra_read_dir、主记忆目录及兼容只读记忆来源，仍禁止敏感密钥文件
    pub(super) fn resolve_safe_read_path(&self, raw_path: &str) -> Result<PathBuf> {
        let canonical = self.resolve_canonical_candidate(raw_path)?;

        let in_root = canonical.starts_with(&self.root);
        let in_allowed = in_root
            || self.is_in_extra_read_dir(&canonical)
            || self.is_in_memory_write_dir(&canonical)
            || self.matches_memory_read_source(&canonical).is_some();
        if !in_allowed {
            bail!("安全限制：禁止访问工作目录之外的路径: {raw_path}");
        }

        if !in_root && canonical.components().any(|c| c.as_os_str() == ".git") {
            bail!("安全限制：禁止访问外部目录中的 .git 内部文件: {raw_path}");
        }

        if canonical.is_file() && is_secret_file(&canonical) {
            bail!("安全限制：禁止读取可能包含密钥的本地配置文件: {raw_path}");
        }

        Ok(canonical)
    }

    /// 写入路径的安全校验：支持工作目录或主项目记忆目录（仅允许 `.md`），防 ../ 与符号链接越界
    pub(super) fn resolve_safe_write_path(&self, raw_path: &str) -> Result<PathBuf> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed == "." {
            bail!("文件路径不能为空或指向目录本身");
        }

        let joined = self.expand_input_path(trimmed);

        let safe_path = if joined.symlink_metadata().is_ok() {
            joined
                .canonicalize()
                .with_context(|| format!("路径不存在或无法访问: {raw_path}"))?
        } else {
            canonicalize_with_missing_tail(&lexical_normalize(&joined))
                .with_context(|| format!("无法解析目标路径: {raw_path}"))?
        };

        if safe_path.starts_with(&self.root) {
            return Ok(safe_path);
        }

        if let Some(mem_dir) = self.memory_write_dir.as_deref()
            && safe_path.starts_with(mem_dir)
        {
            if safe_path == mem_dir {
                bail!("目标路径指向记忆目录本身，请指定具体的 `.md` 文件名: {raw_path}");
            }
            let is_md = safe_path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
            if !is_md {
                bail!("安全限制：项目记忆目录仅允许写入 `.md` 文件: {raw_path}");
            }
            return Ok(safe_path);
        }

        bail!("安全限制：禁止写入工作目录之外的路径: {raw_path}");
    }

    fn display_relative(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap_or(path)
            .display()
            .to_string()
    }
}

/// 返回子代理派发工具（`spawn_subagent`）的 Schema，按当前模式与权限规则动态收敛角色枚举
pub fn subagent_tool_definition(
    mode: AgentMode,
    permissions: &PermissionEngine,
) -> Option<ToolDefinition> {
    let allow_research = permissions.can_use_subagent_role(mode, "research");
    let allow_worker = permissions.can_use_subagent_role(mode, "worker");
    if !allow_research && !allow_worker {
        return None;
    }

    let (roles, default_role, description, role_desc) = match (allow_research, allow_worker) {
        (true, false) => (
            json!(["research"]),
            "research",
            "派发独立子代理执行调研任务（拥有独立上下文，避免污染主对话）。当前处于 Plan 规划模式，仅允许使用 role=\"research\"（只读调研，同轮多个会自动并行执行），禁止写入文件或运行命令。",
            "子代理角色：当前仅允许 \"research\"（只读调研，默认）",
        ),
        (false, true) => (
            json!(["worker"]),
            "worker",
            "派发独立子代理执行子任务（拥有独立上下文，避免污染主对话）。当前权限策略允许 role=\"worker\"。",
            "子代理角色：\"worker\"（独立子任务读写执行）",
        ),
        (true, true) => (
            json!(["research", "worker"]),
            "research",
            "派发独立子代理执行任务（拥有独立上下文，避免污染主对话）。支持两种角色：\"research\"（只读调研，同轮多个会自动并行执行）与 \"worker\"（独立子任务读写执行，拥有独立上下文避免污染主对话）。",
            "子代理角色：\"research\"（只读调研，同轮多个会自动并行执行，默认）或 \"worker\"（独立子任务读写执行，拥有独立上下文避免污染主对话）",
        ),
        (false, false) => unreachable!(),
    };

    Some(ToolDefinition::function(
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
                    "enum": roles,
                    "default": default_role,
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
    ))
}

fn preview_find_files(arguments_json: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(arguments_json).ok()?;
    let pattern = val.get("pattern")?.as_str()?.trim();
    if pattern.is_empty() {
        return None;
    }
    let path = val
        .get("path")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(".");
    Some(format!("搜索文件：{pattern}（目录：{path}）"))
}

fn preview_grep(arguments_json: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(arguments_json).ok()?;
    let pattern = val.get("pattern")?.as_str()?;
    if pattern.is_empty() {
        return None;
    }
    let path = val
        .get("path")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(".");
    Some(format!("搜索内容：\"{pattern}\"（路径：{path}）"))
}

/// 向上找到最近一个真实存在的祖先目录并 `canonicalize`，再拼回尚未创建的尾部路径段（防止符号链接逃逸与 macOS `/var` 前缀不一致）
fn canonicalize_with_missing_tail(normalized: &Path) -> Result<PathBuf> {
    let mut cursor = normalized;
    let mut missing_segments = Vec::new();
    while !cursor.exists() {
        let segment = cursor
            .file_name()
            .with_context(|| format!("无效路径: {}", normalized.display()))?;
        missing_segments.push(segment.to_os_string());
        cursor = cursor
            .parent()
            .with_context(|| format!("无效路径: {}", normalized.display()))?;
    }
    let mut safe_path = cursor
        .canonicalize()
        .with_context(|| format!("无法解析祖先目录: {}", cursor.display()))?;
    for segment in missing_segments.into_iter().rev() {
        safe_path.push(segment);
    }
    Ok(safe_path)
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
    if is_secret_file(path) {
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

        assert_eq!(
            tools
                .definitions_for_policy(AgentMode::Build, &PermissionEngine::default())
                .len(),
            10
        );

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
    async fn searches_leave_out_files_the_rules_forbid_reading() {
        let dir = make_temp_dir("read_rules");
        for name in ["secrets", "src"] {
            std::fs::create_dir(dir.join(name)).unwrap();
            std::fs::write(dir.join(name).join("a.txt"), format!("needle in {name}\n")).unwrap();
        }
        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();
        let rules = "[read]\n\"secrets/**\" = \"deny\"\n";
        let perms = PermissionEngine::new(toml::from_str(rules).unwrap());
        for (tool, args) in [("grep", r#"{"pattern":"needle"}"#), ("find_files", r#"{"pattern":"*.txt"}"#)] {
            let out = tools.execute_with_policy(tool, args, AgentMode::Build, &perms, &cancel).await;
            assert!(out.contains("src/a.txt") && !out.contains("secrets"), "{out}");
            assert!(out.contains("有 1 个文件因权限规则未包含在内"), "{out}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn protects_secret_files_by_content_and_ignores_case() {
        let dir = make_temp_dir("secret_names");
        for name in [".cargo", ".happycode"] {
            std::fs::create_dir(dir.join(name)).unwrap();
        }
        std::fs::write(dir.join(".cargo/config.toml"), "[build]\njobs = 4\n").unwrap();
        std::fs::write(dir.join(".ENV"), "TOKEN=1\n").unwrap();
        std::fs::write(dir.join("Config.toml"), "api_key = \"sk-secret\"\n").unwrap();
        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();
        let read = async |path: &str| {
            let args = json!({ "path": path }).to_string();
            tools.execute("read_file", &args, &cancel).await
        };
        // 其他工具的同名配置照常读取
        assert!(read(".cargo/config.toml").await.contains("jobs = 4"));
        for secret in [".ENV", "Config.toml"] {
            assert!(read(secret).await.starts_with("Error:"), "{secret}");
        }
        // hac 自己的配置位置总是禁止写入
        let args = r#"{"path":".happycode/config.toml","content":"mode = \"build\""}"#;
        assert!(tools.execute("write_file", args, &cancel).await.starts_with("Error:"));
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
        assert_eq!(ok, "exit_code: 0\nhello_happycode");
        // 首行缩进属于内容，之后的 edit_file 要靠它匹配
        let indented = tools.execute("bash", r#"{"command":"echo '  a'"}"#, &cancel).await;
        assert_eq!(indented, "exit_code: 0\n  a");

        let timed_out = tools
            .execute("bash", r#"{"command":"echo 进度; sleep 5","timeout_secs":1}"#, &cancel)
            .await;
        assert!(timed_out.starts_with("Error:"));
        assert!(timed_out.contains("超过 1 秒") && timed_out.contains("此前的输出：\n进度"));

        // 留下后台进程时照样交出已有输出，也不影响后台进程继续写
        let left = r#"{"command":"(sleep 2; echo 之后; touch alive) & echo 之前"}"#;
        let left = tools.execute("bash", left, &cancel).await;
        assert!(left.contains("之前") && left.contains("后台进程仍在运行"), "{left}");
        tokio::time::sleep(Duration::from_millis(1600)).await;
        assert!(dir.join("alive").exists());

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn edits_to_very_long_lines_show_only_the_changed_part() {
        let dir = make_temp_dir("long_line");
        let tools = ToolBox::new(dir.clone()).unwrap();
        let line = format!("{}旧值{}", "a".repeat(400_000), "b".repeat(400_000));
        std::fs::write(dir.join("min.json"), format!("{line}\n第二行")).unwrap();
        let edit = async |arguments: &str| {
            let shown = tools.execute("edit_file", arguments, &CancellationToken::new()).await;
            assert!(shown.len() < 4_000, "回执有 {} 字节", shown.len());
            shown
        };
        let shown = edit(r#"{"path":"min.json","old_string":"旧值","new_string":"新值"}"#).await;
        assert!(shown.contains("-…aaa") && shown.contains("a旧值b"), "{shown}");
        assert!(shown.contains("+…aaa") && shown.contains("a新值b"), "{shown}");
        // 改的是别处时，附近的长行只作为上下文出现
        let shown = edit(r#"{"path":"min.json","old_string":"第二行","new_string":"第 2 行"}"#).await;
        assert!(shown.contains("-第二行") && shown.contains("+第 2 行"), "{shown}");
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
        assert!(res.contains("被用户中断"));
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
    async fn plan_mode_allows_plan_files_asks_bash_and_blocks_source_writes() {
        let dir = make_temp_dir("plan_mode");
        std::fs::write(dir.join("hello.txt"), "initial\n").unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let perms = PermissionEngine::default();
        let cancel = CancellationToken::new();

        let plan_defs = tools.definitions_for_policy(AgentMode::Plan, &perms);
        let plan_names: Vec<&str> = plan_defs
            .iter()
            .map(|d| d.function.name.as_str())
            .collect();
        // Plan 模式默认暴露只读工具 + write_file/edit_file（仅计划文件）+ bash/bg_kill（需审批），隐藏 bash_bg
        assert_eq!(
            plan_names,
            [
                "list_dir",
                "read_file",
                "find_files",
                "grep",
                "bg_status",
                "write_file",
                "edit_file",
                "bash",
                "bg_kill",
            ]
        );
        assert_eq!(
            tools.definitions_for_policy(AgentMode::Build, &perms).len(),
            10
        );
        assert_eq!(tools.read_only_definitions(AgentMode::Plan, &perms).len(), 5);

        // Plan 模式允许只读读取与后台状态查询
        let read_res = tools
            .execute_with_policy(
                "read_file",
                r#"{"path":"hello.txt"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(read_res.contains("   1 | initial"));

        let bg_status_res = tools
            .execute_with_policy("bg_status", r#"{}"#, AgentMode::Plan, &perms, &cancel)
            .await;
        assert_eq!(bg_status_res, "(暂无后台任务)");

        // Plan 模式允许写入和编辑 .happycode/plans/*.md
        let plan_write = tools
            .execute_with_policy(
                "write_file",
                r##"{"path":".happycode/plans/refactor.md","content":"# Plan\n- step 1\n"}"##,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(
            plan_write.contains("已新建 .happycode/plans/refactor.md"),
            "{plan_write}"
        );

        let plan_edit = tools
            .execute_with_policy(
                "edit_file",
                r#"{"path":".happycode/plans/refactor.md","old_string":"step 1","new_string":"step 1 (verified)"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(
            plan_edit.contains("已修改 .happycode/plans/refactor.md"),
            "{plan_edit}"
        );

        // Plan 模式拦截源码写入/编辑、路径穿越逃逸 .happycode/plans 与 bash_bg，且绝不落盘
        let write_res = tools
            .execute_with_policy(
                "write_file",
                r#"{"path":"blocked.txt","content":"nope"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(write_res.contains("权限拒绝（plan 模式）"), "{write_res}");
        assert!(!dir.join("blocked.txt").exists());

        let traversal_res = tools
            .execute_with_policy(
                "write_file",
                r#"{"path":".happycode/plans/../escaped.md","content":"nope"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(
            traversal_res.contains("权限拒绝（plan 模式）"),
            "{traversal_res}"
        );
        assert!(!dir.join(".happycode/escaped.md").exists());

        let edit_res = tools
            .execute_with_policy(
                "edit_file",
                r#"{"path":"hello.txt","old_string":"initial","new_string":"changed"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(edit_res.contains("权限拒绝（plan 模式）"), "{edit_res}");
        assert_eq!(
            std::fs::read_to_string(dir.join("hello.txt")).unwrap(),
            "initial\n"
        );

        // 非交互执行路径下，bash / bg_kill 在 Plan 模式下为 ask，不能静默执行
        let bash_res = tools
            .execute_with_policy(
                "bash",
                r#"{"command":"echo should_not_run"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(bash_res.contains("需要交互审批"), "{bash_res}");

        let bash_bg_res = tools
            .execute_with_policy(
                "bash_bg",
                r#"{"command":"echo should_not_run"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(
            bash_bg_res.contains("权限拒绝（plan 模式）"),
            "{bash_bg_res}"
        );

        let bg_kill_res = tools
            .execute_with_policy(
                "bg_kill",
                r#"{"task_id":"bg_1"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(bg_kill_res.contains("需要交互审批"), "{bg_kill_res}");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn plan_mode_blocks_symlink_escape_under_plans_dir() {
        let dir = make_temp_dir("plan_symlink");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join(".happycode")).unwrap();
        std::os::unix::fs::symlink(dir.join("src"), dir.join(".happycode/plans")).unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let perms = PermissionEngine::default();
        let cancel = CancellationToken::new();

        let res = tools
            .execute_with_policy(
                "write_file",
                r#"{"path":".happycode/plans/hijack.md","content":"bad"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(res.contains("权限拒绝（plan 模式）"), "{res}");
        assert!(!dir.join("src/hijack.md").exists());

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn preview_action_returns_unified_diff_and_bash_summary_without_touching_disk() {
        let dir = make_temp_dir("preview_action");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let original = "fn main() {\n    let v = 1;\n}\n";
        std::fs::write(dir.join("src/demo.rs"), original).unwrap();
        std::fs::write(dir.join("config.toml"), "api_key = \"sk\"\n").unwrap();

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

        // 只读工具同样支持生成审批预览（便于用户配置 read = "ask" 时清晰展示），非法路径/参数返回 None
        assert_eq!(
            tools
                .preview_action("read_file", r#"{"path":"src/demo.rs"}"#)
                .as_deref(),
            Some("读取文件：src/demo.rs")
        );
        assert_eq!(
            tools
                .preview_action("list_dir", r#"{"path":"."}"#)
                .as_deref(),
            Some("列出目录：.")
        );
        assert_eq!(
            tools.preview_action("bg_status", r#"{}"#).as_deref(),
            Some("查询后台任务：all")
        );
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
        let perms = PermissionEngine::default();
        let plan_def = subagent_tool_definition(AgentMode::Plan, &perms)
            .expect("Plan 应暴露 research 子代理");
        assert_eq!(plan_def.function.name, "spawn_subagent");
        assert!(plan_def.function.description.contains("research"));
        assert!(plan_def.function.description.contains("Plan"));
        assert_eq!(plan_def.function.parameters["required"], json!(["prompt"]));
        assert_eq!(
            plan_def.function.parameters["properties"]["role"]["enum"],
            json!(["research"])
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

        let build_def = subagent_tool_definition(AgentMode::Build, &perms)
            .expect("Build 应暴露全部子代理");
        assert_eq!(build_def.function.name, "spawn_subagent");
        assert!(build_def.function.description.contains("research"));
        assert!(build_def.function.description.contains("worker"));
        assert_eq!(
            build_def.function.parameters["properties"]["role"]["enum"],
            json!(["research", "worker"])
        );
    }

    #[tokio::test]
    async fn memory_sandbox_allows_md_in_primary_dir_and_read_only_for_compat() {
        let dir = make_temp_dir("memory_sandbox");
        let work = dir.join("repo");
        let primary_mem = dir.join("hac_home/projects/-repo/memory");
        let claude_mem = dir.join("claude_home/memory");
        let gemini_file = dir.join("gemini_home/GEMINI.md");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&claude_mem).unwrap();
        std::fs::create_dir_all(gemini_file.parent().unwrap()).unwrap();
        std::fs::write(claude_mem.join("rule.md"), "claude rule").unwrap();
        std::fs::write(&gemini_file, "## Gemini Added Memories\n- use rust\n").unwrap();

        let mut tools = ToolBox::new(work.clone()).unwrap();
        tools.set_memory_access(
            primary_mem.clone(),
            vec![
                (MemorySourceKind::Claude, claude_mem.clone(), true),
                (MemorySourceKind::Gemini, gemini_file.clone(), false),
            ],
        );
        let cancel = CancellationToken::new();
        let perms = PermissionEngine::default();

        // 尚未创建的主记忆目录可列目录并返回空提示
        let empty_list = tools
            .execute_with_policy(
                "list_dir",
                &json!({ "path": primary_mem.display().to_string() }).to_string(),
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(empty_list.contains("空目录"), "got: {empty_list}");

        // Plan 模式下允许写/改主记忆目录 `.md`，但仍禁止改项目源码
        let mem_file = primary_mem.join("feedback_test.md");
        let write_mem = tools
            .execute_with_policy(
                "write_file",
                &json!({ "path": mem_file.display().to_string(), "content": "rule v1\n" }).to_string(),
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(!write_mem.starts_with("Error:"), "got: {write_mem}");

        let edit_mem = tools
            .execute_with_policy(
                "edit_file",
                &json!({
                    "path": mem_file.display().to_string(),
                    "old_string": "rule v1",
                    "new_string": "rule v2"
                })
                .to_string(),
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(!edit_mem.starts_with("Error:"), "got: {edit_mem}");
        assert_eq!(std::fs::read_to_string(&mem_file).unwrap(), "rule v2\n");

        let blocked_src = tools
            .execute_with_policy(
                "write_file",
                r#"{"path":"src/app.rs","content":"fn main() {}"}"#,
                AgentMode::Plan,
                &perms,
                &cancel,
            )
            .await;
        assert!(blocked_src.contains("权限拒绝"), "got: {blocked_src}");

        // 主记忆目录禁止写非 .md 文件
        let non_md = primary_mem.join("evil.sh");
        let blocked_non_md = tools
            .execute_with_policy(
                "write_file",
                &json!({ "path": non_md.display().to_string(), "content": "echo hi" }).to_string(),
                AgentMode::Build,
                &perms,
                &cancel,
            )
            .await;
        assert!(blocked_non_md.starts_with("Error:"), "got: {blocked_non_md}");

        // 外部兼容记忆可读不可写
        let read_claude = tools
            .execute_with_policy(
                "read_file",
                &json!({ "path": claude_mem.join("rule.md").display().to_string() }).to_string(),
                AgentMode::Build,
                &perms,
                &cancel,
            )
            .await;
        assert!(read_claude.contains("claude rule"), "got: {read_claude}");

        let read_gemini = tools
            .execute_with_policy(
                "read_file",
                &json!({ "path": gemini_file.display().to_string() }).to_string(),
                AgentMode::Build,
                &perms,
                &cancel,
            )
            .await;
        assert!(read_gemini.contains("use rust"), "got: {read_gemini}");

        let write_claude = tools
            .execute_with_policy(
                "write_file",
                &json!({ "path": claude_mem.join("hack.md").display().to_string(), "content": "x" }).to_string(),
                AgentMode::Build,
                &perms,
                &cancel,
            )
            .await;
        assert!(write_claude.starts_with("Error:"), "got: {write_claude}");

        // 显式配置 memory = "deny" 拦截记忆读写
        let deny_perms = PermissionEngine::new(
            toml::from_str::<crate::permission::PermissionConfig>("memory = \"deny\"\n").unwrap(),
        );
        let denied_read = tools
            .execute_with_policy(
                "read_file",
                &json!({ "path": mem_file.display().to_string() }).to_string(),
                AgentMode::Build,
                &deny_perms,
                &cancel,
            )
            .await;
        assert!(denied_read.contains("权限规则拒绝"), "got: {denied_read}");

        std::fs::remove_dir_all(dir).unwrap();
    }
}
