pub mod bash;
mod bg;
mod fs;
mod output;
mod search;

pub use output::format_large_output;

use anyhow::{Context, Result, bail};
use bg::BgManager;
use fs::FileReadTracker;
use serde_json::json;
use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

use crate::config_file::SandboxMode;
use crate::llm::ToolDefinition;
use crate::memory::MemorySourceKind;
use crate::permission::{
    AgentMode, MEMORY_EXT_TARGET_PREFIX, MEMORY_TARGET_PREFIX, PLAN_GLOB_PATTERN, PermissionAction,
    PermissionEngine, is_memory_target, normalize_rel_path,
};
use crate::project::is_secret_file;
use crate::sandbox::{
    DisabledSandbox, ProcessSandbox, SandboxPolicy, SandboxStatus, create_sandbox,
};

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

/// 复用跨平台进程树终止逻辑（供交互层 `!cmd` 中断清理共享单一实现）
pub(crate) async fn terminate_process_tree(pid: Option<u32>, child: &mut tokio::process::Child) {
    bash::terminate_process_tree(pid, child).await;
}

/// 【能力层】本地工具箱（10 工具：list_dir / read_file / find_files / grep / bg_status / write_file / edit_file / bash / bash_bg / bg_kill）
#[derive(Clone)]
pub struct ToolBox {
    root: PathBuf,
    extra_read_dirs: Vec<PathBuf>,
    outputs_dir: Option<PathBuf>,
    memory_write_dir: Option<PathBuf>,
    memory_read_sources: Vec<(MemorySourceKind, PathBuf, bool)>,
    read_tracker: Arc<FileReadTracker>,
    sandbox: Arc<dyn ProcessSandbox>,
    sandbox_policy: SandboxPolicy,
    bg: Arc<BgManager>,
}

impl ToolBox {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(root: PathBuf) -> Result<Self> {
        let canonical = root
            .canonicalize()
            .with_context(|| format!("无法解析工作目录: {}", root.display()))?;
        let sandbox_policy = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: canonical.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };
        Self::from_canonical_and_policy(canonical, sandbox_policy)
    }

    /// 使用显式沙箱策略创建工具箱（避免在 `Off` / `ReadOnly` 配置下执行多余探测）
    pub fn with_sandbox_policy(root: PathBuf, mut policy: SandboxPolicy) -> Result<Self> {
        let canonical = root
            .canonicalize()
            .with_context(|| format!("无法解析工作目录: {}", root.display()))?;
        policy.work_dir = canonical.clone();
        Self::from_canonical_and_policy(canonical, policy)
    }

    fn from_canonical_and_policy(canonical: PathBuf, sandbox_policy: SandboxPolicy) -> Result<Self> {
        let sandbox = create_sandbox(&sandbox_policy);
        Ok(Self {
            root: canonical,
            extra_read_dirs: Vec::new(),
            outputs_dir: None,
            memory_write_dir: None,
            memory_read_sources: Vec::new(),
            read_tracker: Arc::new(FileReadTracker::new()),
            sandbox,
            sandbox_policy,
            bg: Arc::new(BgManager::new()),
        })
    }

    fn resolve_sandbox_for_policy(&self, policy: &SandboxPolicy) -> Arc<dyn ProcessSandbox> {
        resolve_sandbox_with(
            &self.sandbox,
            &self.sandbox_policy,
            policy,
            cfg!(target_os = "linux"),
            create_sandbox,
        )
    }

    /// 按新策略原地更新沙箱后端与策略（保留自定义非关闭后端，并在升/降级时正确切换）
    pub fn apply_sandbox_policy(&mut self, mut policy: SandboxPolicy) {
        policy.work_dir = self.root.clone();
        let sandbox = self.resolve_sandbox_for_policy(&policy);
        self.sandbox = sandbox;
        self.sandbox_policy = policy;
    }

    /// 追加额外的只读目录（例如归档长粘贴、子代理轨迹目录）；若目录尚未创建则按原路径保存并在访问时规范化
    pub fn add_extra_read_dir(&mut self, dir: PathBuf) {
        let normalized = dir.canonicalize().unwrap_or(dir);
        if !self
            .extra_read_dirs
            .iter()
            .any(|existing| existing == &normalized)
        {
            self.extra_read_dirs.push(normalized);
        }
    }

    /// 快照当前额外的只读目录列表（供工作流 MainTurn 临时扩权后精准恢复）
    pub fn extra_read_dirs(&self) -> Vec<PathBuf> {
        self.extra_read_dirs.clone()
    }

    /// 恢复额外的只读目录列表
    pub fn set_extra_read_dirs(&mut self, dirs: Vec<PathBuf>) {
        self.extra_read_dirs = dirs;
    }

    /// 快照当前仍在运行的后台任务 ID 集合
    pub fn snapshot_running_bg(&self) -> HashSet<String> {
        self.bg.snapshot_running_ids()
    }

    /// 终止 `before` 之后新增的运行中后台任务
    pub async fn kill_bg_since(&self, before: &HashSet<String>) -> usize {
        self.bg.kill_new_since(before).await
    }

    /// 设置单个额外的只读目录（兼容旧调用方；保留已单独配置的 `outputs_dir` 只读权限）
    pub fn set_extra_read_dir(&mut self, dir: Option<PathBuf>) {
        self.extra_read_dirs.clear();
        if let Some(d) = dir {
            self.add_extra_read_dir(d);
        }
    }

    /// 设置超大工具输出落盘目录，并自动放行其只读访问（供模型按需用 `read_file` 分段查阅）
    pub fn set_outputs_dir(&mut self, dir: Option<PathBuf>) {
        self.outputs_dir = dir.map(|d| d.canonicalize().unwrap_or(d));
    }

    /// 返回当前配置的超大输出落盘目录（若已设置）
    pub fn outputs_dir(&self) -> Option<&Path> {
        self.outputs_dir.as_deref()
    }

    /// 清空全部已记录的文件读取摘要（供 `/clear` 或文件回滚后重置跟踪器，避免误报外部修改）
    pub fn clear_read_tracker(&self) {
        self.read_tracker.clear();
    }

    /// 将超长工具/报告文本落盘至当前 `outputs_dir`（若已配置），返回归档绝对路径
    pub fn spill_output(&self, tool_name: &str, content: &str) -> Option<PathBuf> {
        output::spill_archive(tool_name, content, self.outputs_dir.as_deref())
    }

    /// 配置子进程 OS 沙箱后端与策略
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_sandbox(&mut self, sandbox: Arc<dyn ProcessSandbox>, policy: SandboxPolicy) {
        self.sandbox = sandbox;
        self.sandbox_policy = policy;
    }

    /// 返回当前工具箱的沙箱可用状态（策略显式为 `Off` 时返回 `Disabled`）
    pub fn sandbox_status(&self) -> SandboxStatus {
        if self.sandbox_policy.mode == SandboxMode::Off {
            SandboxStatus::Disabled
        } else {
            self.sandbox.status()
        }
    }

    /// 为并行子代理派生隔离副本：独立 `root`、独立 `BgManager`、独立 `FileReadTracker` 与对应沙箱策略，
    /// 同时继承只读归档目录与 `outputs_dir` 以便子代理读取与落盘大输出。
    pub fn with_isolation(&self, work_root: PathBuf, mut policy: SandboxPolicy) -> Result<Self> {
        let canonical = work_root
            .canonicalize()
            .with_context(|| format!("无法解析隔离工作目录: {}", work_root.display()))?;
        policy.work_dir = canonical.clone();

        let sandbox = self.resolve_sandbox_for_policy(&policy);

        Ok(Self {
            root: canonical,
            extra_read_dirs: self.extra_read_dirs.clone(),
            outputs_dir: self.outputs_dir.clone(),
            memory_write_dir: self.memory_write_dir.clone(),
            memory_read_sources: self.memory_read_sources.clone(),
            read_tracker: Arc::new(FileReadTracker::new()),
            sandbox,
            sandbox_policy: policy,
            bg: Arc::new(BgManager::new()),
        })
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

    /// 判断工具是否属于可安全并行执行的只读工具（含只读技能与 MCP 元查询工具）
    pub fn is_parallel_safe_read_tool(name: &str) -> bool {
        matches!(
            name,
            "list_dir"
                | "read_file"
                | "find_files"
                | "grep"
                | "bg_status"
                | "load_skill"
                | "mcp_list_tools"
                | "mcp_tool_schema"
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

    /// 返回主会话期冻结的模式无关工具清单（保证 `Plan ↔ Build` 切换时 `tools` 字节级恒定，零前缀缓存破坏）。
    /// 仅过滤在 Build 与 Plan 两种模式下均被彻底禁用的工具；当前模式的实际权限仍由执行层 `PermissionEngine` 严格裁决。
    pub fn session_definitions(&self, permissions: &PermissionEngine) -> Vec<ToolDefinition> {
        self.session_all_definitions()
            .into_iter()
            .filter(|def| {
                let name = def.function.name.as_str();
                !(permissions.is_tool_totally_denied(AgentMode::Build, name)
                    && permissions.is_tool_totally_denied(AgentMode::Plan, name))
            })
            .collect()
    }

    /// 返回严格只读的工具清单（供 `research` 子代理使用，绝不暴露写入或命令工具）
    #[cfg(test)]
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
                        },
                        "byte_offset": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "当单行超过单次输出上限时，从起始行（start_line）内的指定字节偏移继续读取，可选（按提示值传入）"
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
                "精准修改已有文件（或项目记忆 `.md`）的局部内容：默认要求 old_string 在文件中唯一匹配后替换为 new_string；如需替换全部匹配可设置 replace_all=true。使用前请先用 read_file 核对准确代码和缩进。",
                "在当前工作目录执行 Shell 命令（如 cargo check、cargo test、git status 等），返回退出码与输出。自带超时控制和头尾截断落盘。禁止使用交互式参数（如 git rebase -i / git add -i）；未经用户明确要求不执行 git commit 或 git push，严禁提交 .env 或密钥文件；不要用 bash 执行 cat/head/tail/sed 读文件，优先使用内置文件与搜索工具。",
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
                            "description": "要被替换的原始文本片段（replace_all 为 false 时必须在文件中唯一出现）"
                        },
                        "new_string": {
                            "type": "string",
                            "description": "替换后的新文本片段"
                        },
                        "replace_all": {
                            "type": "boolean",
                            "default": false,
                            "description": "是否替换文件中所有匹配的 old_string（默认 false，保持唯一匹配安全行为）"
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

    fn session_all_definitions(&self) -> Vec<ToolDefinition> {
        let mut defs = self.read_only_tool_defs();
        defs.extend([
            ToolDefinition::function(
                "write_file",
                "在工作目录或项目记忆目录内新建/覆写文本文件（父目录不存在会自动创建）。修改已有文件局部代码优先用 edit_file；除非要求，不主动创建多余说明文档。Plan 规划模式下仅允许写入 `.happycode/plans/*.md` 与项目记忆 `.md`。",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的目标文件路径（Plan 模式下须匹配 \".happycode/plans/*.md\" 或记忆目录 `.md`），例如 \"src/utils.rs\""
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
                "精准修改已有文件（或项目记忆 `.md`）的局部内容：默认要求 old_string 在文件中唯一匹配后替换为 new_string；如需替换全部匹配可设置 replace_all=true。使用前请先用 read_file 核对准确代码和缩进。Plan 规划模式下仅允许编辑 `.happycode/plans/*.md` 与项目记忆 `.md`。",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "相对工作目录的目标文件路径（Plan 模式下须匹配 \".happycode/plans/*.md\" 或记忆目录 `.md`）"
                        },
                        "old_string": {
                            "type": "string",
                            "description": "要被替换的原始文本片段（replace_all 为 false 时必须在文件中唯一出现）"
                        },
                        "new_string": {
                            "type": "string",
                            "description": "替换后的新文本片段"
                        },
                        "replace_all": {
                            "type": "boolean",
                            "default": false,
                            "description": "是否替换文件中所有匹配的 old_string（默认 false，保持唯一匹配安全行为）"
                        }
                    },
                    "required": ["path", "old_string", "new_string"]
                }),
            ),
            ToolDefinition::function(
                "bash",
                "在当前工作目录执行 Shell 命令（如 cargo check、cargo test、git status 等），返回退出码与输出。自带超时控制和头尾截断落盘。禁止使用交互式参数（如 git rebase -i / git add -i）；未经用户明确要求不执行 git commit 或 git push，严禁提交 .env 或密钥文件；不要用 bash 执行 cat/head/tail/sed 读文件，优先使用内置文件与搜索工具。Plan 规划模式下仅用于必要只读诊断命令并需审批。",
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
                "在后台启动长时间运行的 Shell 命令（如 dev server、日志监听、耗时构建），立即返回任务 ID（如 bg_1）而不阻塞。配合 bg_status 查看状态与日志，用 bg_kill 停止（仅 Build 模式可用）。",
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
                match self.resolve_read_permission_target(raw_path) {
                    Ok(target) => TargetResolution::Target(target),
                    Err(err) => TargetResolution::ImmediateError(format!("Error: {err}")),
                }
            }
            "grep" => {
                let raw_path = serde_json::from_str::<serde_json::Value>(arguments_json)
                    .ok()
                    .and_then(|v| {
                        v.get("path")
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_string)
                    })
                    .unwrap_or_else(|| ".".to_string());
                match self.resolve_read_permission_target(raw_path.as_str()) {
                    Ok(target) => TargetResolution::Target(target),
                    Err(err) => TargetResolution::ImmediateError(format!("Error: {err}")),
                }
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
            "find_files" => {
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

    /// 同步执行纯只读无副作用本地工具（供 `tokio::task::spawn_blocking` 并发调用，不阻塞异步运行时）
    pub fn execute_sync_read(
        &self,
        name: &str,
        arguments_json: &str,
        may_include: &(dyn Fn(&str) -> bool + Sync),
        cancel: &CancellationToken,
    ) -> Option<String> {
        let result = match name {
            "list_dir" => self.exec_list_dir(arguments_json),
            "read_file" => self.exec_read_file(arguments_json),
            "find_files" => self.exec_find_files(arguments_json, may_include, cancel),
            "grep" => self.exec_grep(arguments_json, may_include, cancel),
            "bg_status" => self.exec_bg_status(arguments_json),
            _ => return None,
        };
        Some(match result {
            Ok(output) => output,
            Err(err) => format!("Error: {err}"),
        })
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
        if let Some(output) = self.execute_sync_read(name, arguments_json, may_include, cancel) {
            return output;
        }
        let result = match name {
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
    #[cfg_attr(not(test), allow(dead_code))]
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

    fn is_in_extra_read_dirs(&self, canonical: &Path) -> bool {
        self.extra_read_dirs
            .iter()
            .chain(self.outputs_dir.iter())
            .any(|extra| {
                extra
                    .canonicalize()
                    .is_ok_and(|canonical_extra| canonical.starts_with(&canonical_extra))
            })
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

    /// 只读路径的安全校验：允许访问 self.root、extra_read_dirs/outputs_dir、主记忆目录及兼容只读记忆来源，仍禁止敏感密钥文件
    pub(super) fn resolve_safe_read_path(&self, raw_path: &str) -> Result<PathBuf> {
        let canonical = self.resolve_canonical_candidate(raw_path)?;

        let in_root = canonical.starts_with(&self.root);
        let in_allowed = in_root
            || self.is_in_extra_read_dirs(&canonical)
            || self.is_in_memory_write_dir(&canonical)
            || self.matches_memory_read_source(&canonical).is_some();
        if !in_allowed {
            bail!("安全限制：禁止访问工作目录之外的路径: {raw_path}");
        }

        if !in_root && is_inside_git_dir(&canonical, &canonical) {
            bail!("安全限制：禁止访问外部目录中的 .git 内部文件: {raw_path}");
        }

        ensure_readable_target(&canonical, raw_path)?;
        Ok(canonical)
    }

    /// 只读工具（read_file / grep）权限预检：复用敏感文件校验直接拦截凭据访问，
    /// 同时保留合法目录搜索、额外只读目录、记忆目录及非敏感缺失/越界路径回退的既有语义。
    fn resolve_read_permission_target(&self, raw_path: &str) -> Result<String> {
        let raw_is_secret = is_secret_file(Path::new(raw_path.trim()));
        match self.resolve_canonical_candidate(raw_path) {
            Ok(canonical) => {
                ensure_readable_target(&canonical, raw_path)?;
                let in_allowed = canonical.starts_with(&self.root)
                    || self.is_in_extra_read_dirs(&canonical)
                    || self.is_in_memory_write_dir(&canonical)
                    || self.matches_memory_read_source(&canonical).is_some();
                if in_allowed {
                    return Ok(self.permission_target_for_path(&canonical));
                }
                if raw_is_secret {
                    bail!("安全限制：禁止读取可能包含密钥的本地配置文件: {raw_path}");
                }
                Ok(normalize_rel_path(raw_path))
            }
            Err(_) => {
                if raw_is_secret {
                    bail!("安全限制：禁止读取可能包含密钥的本地配置文件: {raw_path}");
                }
                Ok(normalize_rel_path(raw_path))
            }
        }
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
#[cfg_attr(not(test), allow(dead_code))]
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

fn resolve_sandbox_with(
    current_sandbox: &Arc<dyn ProcessSandbox>,
    current_policy: &SandboxPolicy,
    next_policy: &SandboxPolicy,
    reprobe_on_net_change: bool,
    create: impl FnOnce(&SandboxPolicy) -> Arc<dyn ProcessSandbox>,
) -> Arc<dyn ProcessSandbox> {
    let net_isolation_changed =
        current_policy.needs_unshare_net() != next_policy.needs_unshare_net();
    match (current_sandbox.status(), next_policy.mode) {
        (_, SandboxMode::Off) => Arc::new(DisabledSandbox) as Arc<dyn ProcessSandbox>,
        (SandboxStatus::Disabled, _) => create(next_policy),
        _ if reprobe_on_net_change && net_isolation_changed => create(next_policy),
        _ => Arc::clone(current_sandbox),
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

fn ensure_readable_target(canonical: &Path, raw_path: &str) -> Result<()> {
    if canonical.is_file()
        && (is_secret_file(canonical) || is_secret_file(Path::new(raw_path.trim())))
    {
        bail!("安全限制：禁止读取可能包含密钥的本地配置文件: {raw_path}");
    }
    Ok(())
}

fn ensure_writable_target(path: &Path, display_path: &str) -> Result<()> {
    if is_secret_file(path) || is_secret_file(Path::new(display_path.trim())) {
        bail!("安全限制：禁止修改包含密钥的本地配置文件: {display_path}");
    }
    if path.components().any(|c| {
        c.as_os_str()
            .to_str()
            .is_some_and(|s| s.eq_ignore_ascii_case(".git"))
    }) {
        bail!("安全限制：禁止直接修改 .git 内部文件: {display_path}");
    }
    Ok(())
}

fn is_inside_git_dir(path: &Path, base: &Path) -> bool {
    path.strip_prefix(base)
        .unwrap_or(path)
        .components()
        .any(|c| {
            c.as_os_str()
                .to_str()
                .is_some_and(|s| s.eq_ignore_ascii_case(".git"))
        })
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
    }

    #[tokio::test]
    async fn edit_file_replace_all_replaces_every_match_and_reports_count() {
        let dir = make_temp_dir("replace_all");
        let file = dir.join("code.rs");
        std::fs::write(
            &file,
            "fn f() {\n    let a = old_val;\n    let b = old_val;\n    let c = old_val;\n}\n",
        )
        .unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        // 默认 replace_all=false 仍拒绝多处匹配
        let rejected = tools
            .execute(
                "edit_file",
                r#"{"path":"code.rs","old_string":"old_val","new_string":"new_val"}"#,
                &cancel,
            )
            .await;
        assert!(rejected.starts_with("Error:"), "{rejected}");
        assert!(rejected.contains("replace_all=true"), "{rejected}");

        // replace_all=true 替换全部匹配并回报替换次数
        let replaced = tools
            .execute(
                "edit_file",
                r#"{"path":"code.rs","old_string":"old_val","new_string":"new_val","replace_all":true}"#,
                &cancel,
            )
            .await;
        assert!(replaced.contains("替换 3 处"), "{replaced}");
        assert!(replaced.contains("+++ code.rs"), "{replaced}");

        let content = std::fs::read_to_string(&file).unwrap();
        assert!(!content.contains("old_val"));
        assert_eq!(content.matches("new_val").count(), 3);

        // 工具自身刷新了摘要，紧接着二次 edit_file 不会被误拦截
        let second = tools
            .execute(
                "edit_file",
                r#"{"path":"code.rs","old_string":"let a = new_val;","new_string":"let a = final_val;"}"#,
                &cancel,
            )
            .await;
        assert!(second.contains("已修改 code.rs"), "{second}");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn file_read_tracker_blocks_external_modification_until_reread() {
        let dir = make_temp_dir("read_tracker");
        let file = dir.join("tracked.txt");
        std::fs::write(&file, "alpha = 1\nbeta  = 2\n").unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        // 读取文件建立摘要基线
        let first_read = tools
            .execute("read_file", r#"{"path":"tracked.txt"}"#, &cancel)
            .await;
        assert!(first_read.contains("alpha = 1"));

        // 外部进程覆盖为同长度但不同内容（确保 sha256 兜底也能拦截）
        std::fs::write(&file, "alpha = 9\nbeta  = 2\n").unwrap();

        let blocked_edit = tools
            .execute(
                "edit_file",
                r#"{"path":"tracked.txt","old_string":"beta  = 2","new_string":"beta  = 3"}"#,
                &cancel,
            )
            .await;
        assert!(blocked_edit.starts_with("Error:"), "{blocked_edit}");
        assert!(blocked_edit.contains("read_file"), "{blocked_edit}");

        let blocked_write = tools
            .execute(
                "write_file",
                r#"{"path":"tracked.txt","content":"overwrite attempt\n"}"#,
                &cancel,
            )
            .await;
        assert!(blocked_write.starts_with("Error:"), "{blocked_write}");
        assert!(blocked_write.contains("read_file"), "{blocked_write}");
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "alpha = 9\nbeta  = 2\n"
        );

        // 重新 read_file 后允许编辑，且连续二次编辑不误报
        let reread = tools
            .execute("read_file", r#"{"path":"tracked.txt"}"#, &cancel)
            .await;
        assert!(reread.contains("alpha = 9"));

        let edit1 = tools
            .execute(
                "edit_file",
                r#"{"path":"tracked.txt","old_string":"alpha = 9","new_string":"alpha = 10"}"#,
                &cancel,
            )
            .await;
        assert!(edit1.contains("已修改 tracked.txt"), "{edit1}");

        let edit2 = tools
            .execute(
                "edit_file",
                r#"{"path":"tracked.txt","old_string":"beta  = 2","new_string":"beta  = 20"}"#,
                &cancel,
            )
            .await;
        assert!(edit2.contains("已修改 tracked.txt"), "{edit2}");

        // write_file 覆写同样刷新摘要，后续 edit_file 直接放行
        let write_ok = tools
            .execute(
                "write_file",
                r#"{"path":"tracked.txt","content":"fresh = 1\n"}"#,
                &cancel,
            )
            .await;
        assert!(write_ok.contains("已覆盖写入 tracked.txt"), "{write_ok}");

        let edit3 = tools
            .execute(
                "edit_file",
                r#"{"path":"tracked.txt","old_string":"fresh = 1","new_string":"fresh = 2"}"#,
                &cancel,
            )
            .await;
        assert!(edit3.contains("已修改 tracked.txt"), "{edit3}");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn bash_large_output_head_tail_spills_and_is_readable_via_read_file() {
        let dir = make_temp_dir("bash_spill");
        let outputs_dir = make_temp_dir("bash_spill_outputs");
        let mut tools = ToolBox::new(dir.clone()).unwrap();
        tools.set_outputs_dir(Some(outputs_dir.clone()));

        let cancel = CancellationToken::new();
        let cmd = "echo HEADER_MARKER_LINE; i=1; while [ $i -le 450 ]; do echo \"middle_row_$i abcdefghijklmnopqrstuvwxyz\"; i=$((i+1)); done; echo FINAL_ERROR_MARKER >&2";
        let res = tools
            .execute("bash", &json!({ "command": cmd }).to_string(), &cancel)
            .await;

        assert!(res.contains("HEADER_MARKER_LINE"), "{res}");
        assert!(res.contains("FINAL_ERROR_MARKER"), "{res}");
        assert!(!res.contains("middle_row_200 "), "{res}");

        let archive_path = res
            .split("完整输出已保存至 ")
            .nth(1)
            .and_then(|s| s.split('，').next())
            .expect("大输出应包含归档路径")
            .to_string();
        assert!(Path::new(&archive_path).is_absolute());

        // outputs_dir 已自动加入只读放行范围，可直接用 read_file 分段读到被省略的中间行
        let middle = tools
            .execute(
                "read_file",
                &json!({ "path": archive_path, "start_line": 195, "end_line": 210 }).to_string(),
                &cancel,
            )
            .await;
        assert!(middle.contains("middle_row_200 "), "{middle}");

        // outputs_dir 仍然禁止写入
        let blocked_write = tools
            .execute(
                "write_file",
                &json!({ "path": archive_path, "content": "tampered" }).to_string(),
                &cancel,
            )
            .await;
        assert!(blocked_write.starts_with("Error:"), "{blocked_write}");

        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(outputs_dir).unwrap();
    }

    #[tokio::test]
    async fn bash_stream_head_tail_capture_bounds_memory_and_keeps_tail() {
        let mut big = Vec::with_capacity(2 * 1024 * 1024 + 512 * 1024);
        big.extend_from_slice(b"STREAM_HEAD_BEGIN\n");
        let filler = b"0123456789abcdef0123456789abcdef\n";
        while big.len() < 2 * 1024 * 1024 + 400 * 1024 {
            big.extend_from_slice(filler);
        }
        big.extend_from_slice(b"STREAM_TAIL_FATAL_ERROR\n");

        let cursor = std::io::Cursor::new(big);
        let limit = 2 * 1024 * 1024;
        let captured = bash::read_stream_head_tail(cursor, limit).await;
        assert!(captured.dropped_bytes > 0);
        assert!(captured.text.contains("STREAM_HEAD_BEGIN"));
        assert!(captured.text.contains("STREAM_TAIL_FATAL_ERROR"));
        assert!(captured.text.contains("流中间已丢弃约"));
        assert!(
            captured.text.len() <= limit,
            "编码后字节数不得超过单流上限: {} > {}",
            captured.text.len(),
            limit
        );

        // 非法 UTF-8 字节替换膨胀场景也必须严格守住字节上限
        let invalid_utf8 = vec![0xffu8; 4096];
        let small_limit = 512;
        let decoded = bash::read_stream_head_tail(std::io::Cursor::new(invalid_utf8), small_limit).await;
        assert!(
            decoded.text.len() <= small_limit,
            "UTF-8 替换膨胀后仍不得超过上限: {} > {}",
            decoded.text.len(),
            small_limit
        );
        assert!(decoded.dropped_bytes > 0);
    }

    #[tokio::test]
    async fn bash_dual_large_streams_preserve_both_tails_and_mark_partial_above_cap() {
        let dir = make_temp_dir("dual_stream");
        let outputs_dir = make_temp_dir("dual_stream_out");
        let mut tools = ToolBox::new(dir.clone()).unwrap();
        tools.set_outputs_dir(Some(outputs_dir.clone()));
        let cancel = CancellationToken::new();

        // stdout 与 stderr 均超过 8KB，且各自携带独立开头/末尾标记
        let cmd = "i=1; while [ $i -le 320 ]; do echo \"STDOUT_LINE_$i abcdefghijklmnopqrstuvwxyz\"; i=$((i+1)); done; echo STDOUT_FINAL_FAIL_SUMMARY; j=1; while [ $j -le 320 ]; do echo \"STDERR_LINE_$j abcdefghijklmnopqrstuvwxyz\" >&2; j=$((j+1)); done; echo STDERR_FINAL_DIAG >&2";
        let res = tools
            .execute("bash", &json!({ "command": cmd }).to_string(), &cancel)
            .await;

        assert!(res.contains("STDOUT_LINE_1 "), "{res}");
        assert!(res.contains("STDOUT_FINAL_FAIL_SUMMARY"), "{res}");
        assert!(res.contains("STDERR_LINE_1 "), "{res}");
        assert!(res.contains("STDERR_FINAL_DIAG"), "{res}");
        assert!(res.contains("完整输出已保存至"), "{res}");

        // 超过单流 2MB 采集上限时，外层必须标注“部分采集输出”而非“完整输出”
        let over_cap_cmd = "python3 -c 'import sys; sys.stdout.write(\"HEAD_CAP\\n\"); sys.stdout.write(\"x\" * (2 * 1024 * 1024 + 65536)); sys.stdout.write(\"\\nTAIL_CAP\\n\")'";
        let over_cap = tools
            .execute("bash", &json!({ "command": over_cap_cmd }).to_string(), &cancel)
            .await;
        if over_cap.contains("exit_code: 0") {
            assert!(over_cap.contains("HEAD_CAP"), "{over_cap}");
            assert!(over_cap.contains("TAIL_CAP"), "{over_cap}");
            assert!(over_cap.contains("部分采集输出"), "{over_cap}");
            assert!(!over_cap.contains("完整输出已保存至"), "{over_cap}");
        }

        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(outputs_dir).unwrap();
    }

    #[tokio::test]
    async fn bash_pipe_drain_timeout_keeps_captured_output() {
        let dir = make_temp_dir("drain_timeout");
        // 显式使用 DisabledSandbox 验证管道收尾超时与快照回收语义，
        // 避免受 Linux bwrap --unshare-pid/--die-with-parent 清理子进程行为干扰
        let off_policy = SandboxPolicy {
            mode: SandboxMode::Off,
            work_dir: dir.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };
        let tools = ToolBox::with_sandbox_policy(dir.clone(), off_policy).unwrap();
        let cancel = CancellationToken::new();

        // 父 shell 打印后立刻退出，子进程继续占用 stdout 管道触发收尾超时
        let started = Instant::now();
        let res = tools
            .execute(
                "bash",
                r#"{"command":"echo BEFORE_ORPHAN_EXIT; (sleep 5 &) ; exit 0","timeout_secs":5}"#,
                &cancel,
            )
            .await;
        let elapsed = started.elapsed();

        assert!(elapsed < Duration::from_secs(4), "elapsed={elapsed:?}");
        assert!(res.contains("BEFORE_ORPHAN_EXIT"), "{res}");
        assert!(res.contains("后台进程仍在运行"), "{res}");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn read_file_paginates_single_line_over_8kb_via_byte_offset() {
        let dir = make_temp_dir("single_long_line");
        let mut line = String::from("START_TOKEN_");
        for i in 0..600 {
            line.push_str(&format!("段{i:03}_abcdefghijklmnopqrstuvwxyz|"));
        }
        line.push_str("END_TOKEN_FINAL");
        assert!(line.len() > MAX_OUTPUT_BYTES * 2);
        std::fs::write(dir.join("one_line.log"), &line).unwrap();

        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        let mut offset = 0usize;
        let mut recovered = String::new();
        for _ in 0..10 {
            let args = if offset == 0 {
                json!({ "path": "one_line.log", "start_line": 1 }).to_string()
            } else {
                json!({ "path": "one_line.log", "start_line": 1, "byte_offset": offset }).to_string()
            };
            let chunk = tools.execute("read_file", &args, &cancel).await;
            assert!(!chunk.starts_with("Error:"), "{chunk}");

            let first = chunk.lines().next().unwrap();
            let content = if offset == 0 {
                first.strip_prefix("   1 | ").unwrap()
            } else {
                first
                    .split_once(&format!("[offset={offset}] "))
                    .unwrap()
                    .1
            };
            recovered.push_str(content);

            if let Some(rest) = chunk.split("byte_offset=").nth(1) {
                offset = rest
                    .split(|c: char| !c.is_ascii_digit())
                    .next()
                    .unwrap()
                    .parse()
                    .unwrap();
            } else {
                break;
            }
        }

        assert_eq!(recovered, line);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn extra_read_dirs_supports_multiple_dirs_and_outputs_dir() {
        let workspace = make_temp_dir("multi_extra_ws");
        let pastes = make_temp_dir("multi_extra_pastes");
        let subagents = make_temp_dir("multi_extra_subagents");
        let outputs = make_temp_dir("multi_extra_outputs");

        std::fs::write(pastes.join("p.txt"), "paste-content\n").unwrap();
        std::fs::write(subagents.join("t.jsonl"), "{\"ok\":true}\n").unwrap();
        std::fs::write(outputs.join("bash_1.log"), "archived-log\n").unwrap();

        let mut tools = ToolBox::new(workspace.clone()).unwrap();
        tools.set_extra_read_dir(Some(pastes.clone()));
        tools.add_extra_read_dir(subagents.clone());
        tools.set_outputs_dir(Some(outputs.clone()));

        let cancel = CancellationToken::new();
        for (p, expect) in [
            (pastes.join("p.txt"), "paste-content"),
            (subagents.join("t.jsonl"), "{\"ok\":true}"),
            (outputs.join("bash_1.log"), "archived-log"),
        ] {
            let out = tools
                .execute(
                    "read_file",
                    &json!({ "path": p.to_string_lossy() }).to_string(),
                    &cancel,
                )
                .await;
            assert!(out.contains(expect), "{out}");

            let w = tools
                .execute(
                    "write_file",
                    &json!({ "path": p.to_string_lossy(), "content": "x" }).to_string(),
                    &cancel,
                )
                .await;
            assert!(w.starts_with("Error:"), "{w}");
        }

        // 清空 extra_read_dirs 不影响独立设置的 outputs_dir
        tools.set_extra_read_dir(None);
        let p_after = tools
            .execute(
                "read_file",
                &json!({ "path": pastes.join("p.txt").to_string_lossy() }).to_string(),
                &cancel,
            )
            .await;
        assert!(p_after.starts_with("Error:"), "{p_after}");

        let o_after = tools
            .execute(
                "read_file",
                &json!({ "path": outputs.join("bash_1.log").to_string_lossy() }).to_string(),
                &cancel,
            )
            .await;
        assert!(o_after.contains("archived-log"), "{o_after}");

        tools.set_outputs_dir(None);
        let o_revoked = tools
            .execute(
                "read_file",
                &json!({ "path": outputs.join("bash_1.log").to_string_lossy() }).to_string(),
                &cancel,
            )
            .await;
        assert!(o_revoked.starts_with("Error:"), "{o_revoked}");

        std::fs::remove_dir_all(workspace).unwrap();
        std::fs::remove_dir_all(pastes).unwrap();
        std::fs::remove_dir_all(subagents).unwrap();
        std::fs::remove_dir_all(outputs).unwrap();
    }

    #[test]
    fn is_parallel_safe_read_tool_matches_contract() {
        for safe in [
            "list_dir",
            "read_file",
            "find_files",
            "grep",
            "bg_status",
            "load_skill",
            "mcp_list_tools",
            "mcp_tool_schema",
        ] {
            assert!(ToolBox::is_parallel_safe_read_tool(safe), "{safe} 应可并行");
        }
        for unsafe_tool in [
            "write_file",
            "edit_file",
            "bash",
            "bash_bg",
            "bg_kill",
            "mcp_call",
            "spawn_subagent",
            "dispatch_tasks",
        ] {
            assert!(
                !ToolBox::is_parallel_safe_read_tool(unsafe_tool),
                "{unsafe_tool} 不应标为可并行只读"
            );
        }
    }

    #[tokio::test]
    async fn with_isolation_creates_independent_root_bg_and_read_tracker() {
        let ws_a = make_temp_dir("iso_a");
        let ws_b = make_temp_dir("iso_b");
        let outputs = make_temp_dir("iso_outputs");
        std::fs::write(ws_a.join("a.txt"), "from-a\n").unwrap();
        std::fs::write(ws_b.join("b.txt"), "from-b\n").unwrap();
        std::fs::write(outputs.join("shared.log"), "shared-out\n").unwrap();

        let mut parent = ToolBox::new(ws_a.clone()).unwrap();
        parent.set_outputs_dir(Some(outputs.clone()));
        let cancel = CancellationToken::new();

        // 父工具箱启动后台任务并记录读取摘要
        let started = parent
            .execute("bash_bg", r#"{"command":"sleep 30"}"#, &cancel)
            .await;
        assert!(started.contains("bg_1"), "{started}");
        let _ = parent
            .execute("read_file", r#"{"path":"a.txt"}"#, &cancel)
            .await;

        let ro_policy = SandboxPolicy {
            mode: SandboxMode::ReadOnly,
            work_dir: ws_b.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };
        let child = parent.with_isolation(ws_b.clone(), ro_policy).unwrap();

        assert_eq!(child.root(), ws_b.canonicalize().unwrap().as_path());
        assert_eq!(
            child.execute("bg_status", r#"{}"#, &cancel).await,
            "(暂无后台任务)"
        );
        assert!(
            child
                .execute("read_file", r#"{"path":"b.txt"}"#, &cancel)
                .await
                .contains("from-b")
        );
        // 子代理继承 outputs_dir 只读权限
        let shared_read = child
            .execute(
                "read_file",
                &json!({ "path": outputs.join("shared.log").to_string_lossy() }).to_string(),
                &cancel,
            )
            .await;
        assert!(shared_read.contains("shared-out"), "{shared_read}");

        // 子代理独立 FileReadTracker，不共享父工具箱读取记录
        let canonical_a = ws_a.join("a.txt").canonicalize().unwrap();
        assert!(parent.read_tracker.get(&canonical_a).is_some());
        assert!(child.read_tracker.get(&canonical_a).is_none());

        // 若父工具箱关闭沙箱，派生的 ReadOnly 子代理仍应自动升级为真实沙箱
        parent.set_sandbox(
            Arc::new(DisabledSandbox),
            SandboxPolicy {
                mode: SandboxMode::Off,
                work_dir: ws_a.clone(),
                memory_write_dir: None,
                extra_writable: Vec::new(),
                allow_network: true,
            },
        );
        assert_eq!(parent.sandbox_status(), SandboxStatus::Disabled);
        let child2 = parent
            .with_isolation(
                ws_b.clone(),
                SandboxPolicy {
                    mode: SandboxMode::ReadOnly,
                    work_dir: ws_b.clone(),
                    memory_write_dir: None,
                    extra_writable: Vec::new(),
                    allow_network: false,
                },
            )
            .unwrap();
        assert_ne!(child2.sandbox_status(), SandboxStatus::Disabled);

        let _ = parent.execute("bg_kill", r#"{"task_id":"bg_1"}"#, &cancel).await;
        std::fs::remove_dir_all(ws_a).unwrap();
        std::fs::remove_dir_all(ws_b).unwrap();
        std::fs::remove_dir_all(outputs).unwrap();
    }

    #[test]
    fn resolve_sandbox_reprobes_bidirectionally_when_net_isolation_changes() {
        struct StubSandbox(SandboxStatus);
        impl ProcessSandbox for StubSandbox {
            fn status(&self) -> SandboxStatus {
                self.0.clone()
            }
            fn wrap_shell_command(
                &self,
                _command: &str,
                _policy: &SandboxPolicy,
            ) -> Result<tokio::process::Command> {
                unreachable!()
            }
        }

        let work = PathBuf::from("/tmp/stub");
        let build_net = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: work.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: true,
        };
        let plan_ro = SandboxPolicy {
            mode: SandboxMode::ReadOnly,
            work_dir: work,
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };

        let active: Arc<dyn ProcessSandbox> = Arc::new(StubSandbox(SandboxStatus::Active {
            backend: "bubblewrap",
        }));

        // Build(allow_network=true) -> Plan(ReadOnly)：禁网探测失败降级为 Degraded
        let mut probed = Vec::new();
        let after_plan = resolve_sandbox_with(&active, &build_net, &plan_ro, true, |p| {
            probed.push(p.needs_unshare_net());
            Arc::new(StubSandbox(SandboxStatus::Degraded {
                reason: "unshare-net failed".to_string(),
            }))
        });
        assert_eq!(probed, vec![true]);
        assert!(matches!(after_plan.status(), SandboxStatus::Degraded { .. }));

        // Plan(ReadOnly) -> Build(allow_network=true)：必须反向重新探测并恢复 Active
        let mut reprobed = Vec::new();
        let after_build = resolve_sandbox_with(&after_plan, &plan_ro, &build_net, true, |p| {
            reprobed.push(p.needs_unshare_net());
            Arc::new(StubSandbox(SandboxStatus::Active {
                backend: "bubblewrap",
            }))
        });
        assert_eq!(reprobed, vec![false]);
        assert_eq!(
            after_build.status(),
            SandboxStatus::Active {
                backend: "bubblewrap"
            }
        );

        // 网络隔离档位未变时直接复用现有后端，不重复探测
        let mut skipped = false;
        let reused = resolve_sandbox_with(&after_build, &build_net, &build_net, true, |_| {
            skipped = true;
            Arc::new(StubSandbox(SandboxStatus::Disabled))
        });
        assert!(!skipped);
        assert_eq!(
            reused.status(),
            SandboxStatus::Active {
                backend: "bubblewrap"
            }
        );
    }

    #[tokio::test]
    async fn grep_and_find_files_spill_large_output_with_head_tail() {
        let dir = make_temp_dir("search_spill");
        let outputs_dir = make_temp_dir("search_spill_out");
        let mut lines = Vec::new();
        // 超过旧 100 条上限，确保完整采集真实尾部并归档
        for i in 1..=120 {
            lines.push(format!(
                "NEEDLE_ROW_{i:03} {}",
                "padding_token_value_".repeat(6)
            ));
        }
        std::fs::write(dir.join("big.txt"), lines.join("\n")).unwrap();

        let nested_dir = dir.join("very_long_nested_directory_segment_alpha_beta_gamma");
        std::fs::create_dir_all(&nested_dir).unwrap();
        // 超过旧 200 个文件上限，确保完整采集真实尾部并归档
        for i in 1..=220 {
            std::fs::write(
                nested_dir.join(format!("generated_module_source_file_entry_{i:03}.rs")),
                "",
            )
            .unwrap();
        }

        let mut tools = ToolBox::new(dir.clone()).unwrap();
        tools.set_outputs_dir(Some(outputs_dir.clone()));
        let cancel = CancellationToken::new();

        let grep_res = tools
            .execute("grep", r#"{"pattern":"NEEDLE_ROW_"}"#, &cancel)
            .await;
        assert!(grep_res.contains("NEEDLE_ROW_001"), "{grep_res}");
        assert!(grep_res.contains("NEEDLE_ROW_120"), "{grep_res}");
        assert!(grep_res.contains("grep_"), "{grep_res}");
        assert!(grep_res.contains("完整输出已保存至"), "{grep_res}");
        let grep_archive = grep_res
            .split("完整输出已保存至 ")
            .nth(1)
            .and_then(|s| s.split('，').next())
            .unwrap();
        let grep_full = std::fs::read_to_string(grep_archive).unwrap();
        assert!(grep_full.contains("NEEDLE_ROW_060"));
        assert!(grep_full.contains("NEEDLE_ROW_120"));

        let find_res = tools
            .execute("find_files", r#"{"pattern":"*.rs"}"#, &cancel)
            .await;
        assert!(find_res.contains("entry_001.rs"), "{find_res}");
        assert!(find_res.contains("entry_220.rs"), "{find_res}");
        assert!(find_res.contains("find_files_"), "{find_res}");
        assert!(find_res.contains("完整输出已保存至"), "{find_res}");
        let find_archive = find_res
            .split("完整输出已保存至 ")
            .nth(1)
            .and_then(|s| s.split('，').next())
            .unwrap();
        let find_full = std::fs::read_to_string(find_archive).unwrap();
        assert!(find_full.contains("entry_110.rs"));
        assert!(find_full.contains("entry_220.rs"));

        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(outputs_dir).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn bash_bg_enforces_workspace_write_and_readonly_sandbox_policies() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = PathBuf::from("/var/tmp").join(format!("hac_tools_bg_sb_{nanos}"));
        let work = base.join("ws");
        let outside = base.join("outside");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let tools = ToolBox::new(work.clone()).unwrap();
        let cancel = CancellationToken::new();

        // WorkspaceWrite 下后台命令同样禁止写入工作区外
        let outside_target = outside.join("bg_escape.txt");
        let start_outside = tools
            .execute(
                "bash_bg",
                &json!({ "command": format!("echo bad > '{}'", outside_target.display()) })
                    .to_string(),
                &cancel,
            )
            .await;
        assert!(start_outside.contains("bg_1"), "{start_outside}");

        let mut status_outside = String::new();
        for _ in 0..60 {
            status_outside = tools
                .execute("bg_status", r#"{"task_id":"bg_1"}"#, &cancel)
                .await;
            if status_outside.contains("exited") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            status_outside.contains("Operation not permitted"),
            "{status_outside}"
        );
        assert!(!outside_target.exists());

        // ReadOnly 隔离副本的后台命令禁止写入工作区内
        let ro_tools = tools
            .with_isolation(
                work.clone(),
                SandboxPolicy {
                    mode: SandboxMode::ReadOnly,
                    work_dir: work.clone(),
                    memory_write_dir: None,
                    extra_writable: Vec::new(),
                    allow_network: false,
                },
            )
            .unwrap();
        let start_ro = ro_tools
            .execute(
                "bash_bg",
                r#"{"command":"echo nope > bg_ro_blocked.txt"}"#,
                &cancel,
            )
            .await;
        assert!(start_ro.contains("bg_1"), "{start_ro}");

        let mut status_ro = String::new();
        for _ in 0..60 {
            status_ro = ro_tools
                .execute("bg_status", r#"{"task_id":"bg_1"}"#, &cancel)
                .await;
            if status_ro.contains("exited") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(status_ro.contains("Operation not permitted"), "{status_ro}");
        assert!(!work.join("bg_ro_blocked.txt").exists());

        std::fs::remove_dir_all(base).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn bash_sandbox_blocks_outside_write_readonly_write_and_credentials() {
        // 使用 /var/tmp 与 /tmp、/private/tmp、$TMPDIR 分离，真实触发 Seatbelt 工作区边界
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = PathBuf::from("/var/tmp").join(format!("hac_tools_sb_{nanos}"));
        let work = base.join("ws");
        let outside = base.join("outside");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let mut tools = ToolBox::new(work.clone()).unwrap();
        assert_eq!(
            tools.sandbox_status(),
            SandboxStatus::Active {
                backend: "seatbelt"
            }
        );
        let cancel = CancellationToken::new();

        // 1) WorkspaceWrite 允许工作区内写入，拦截工作区外写入
        let ok_inside = tools
            .execute("bash", r#"{"command":"echo ok > inside.txt"}"#, &cancel)
            .await;
        assert!(ok_inside.contains("exit_code: 0"), "{ok_inside}");
        assert!(work.join("inside.txt").exists());

        let outside_target = outside.join("escape.txt");
        let deny_outside_cmd = format!("echo bad > '{}'", outside_target.display());
        let deny_outside = tools
            .execute("bash", &json!({ "command": deny_outside_cmd }).to_string(), &cancel)
            .await;
        assert!(!deny_outside.contains("exit_code: 0"), "{deny_outside}");
        assert!(
            deny_outside.contains("Operation not permitted"),
            "{deny_outside}"
        );
        assert!(!outside_target.exists());

        // 2) WorkspaceWrite 拦截读取真实 $HOME 下敏感凭据目录/文件（存在时必须报 Operation not permitted）
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            let ssh_dir = home.join(".ssh");
            let deny_ssh = tools
                .execute("bash", r#"{"command":"ls \"$HOME/.ssh\""}"#, &cancel)
                .await;
            assert!(!deny_ssh.contains("exit_code: 0"), "{deny_ssh}");
            if ssh_dir.exists() {
                assert!(deny_ssh.contains("Operation not permitted"), "{deny_ssh}");
            }

            let happy_cfg = home.join(".happycode/config.toml");
            let deny_cfg = tools
                .execute(
                    "bash",
                    r#"{"command":"cat \"$HOME/.happycode/config.toml\""}"#,
                    &cancel,
                )
                .await;
            assert!(!deny_cfg.contains("exit_code: 0"), "{deny_cfg}");
            if happy_cfg.exists() {
                assert!(deny_cfg.contains("Operation not permitted"), "{deny_cfg}");
            }
        }

        // 2b) 确定性验证：在隔离 fake_home 下通过真实 sandbox-exec 拦截凭据文件读取（不依赖宿主机目录状态）
        struct FakeHomeSeatbelt {
            fake_home: PathBuf,
        }
        impl ProcessSandbox for FakeHomeSeatbelt {
            fn status(&self) -> SandboxStatus {
                SandboxStatus::Active {
                    backend: "seatbelt",
                }
            }
            fn wrap_shell_command(
                &self,
                command: &str,
                policy: &SandboxPolicy,
            ) -> Result<tokio::process::Command> {
                let profile =
                    crate::sandbox::build_sbpl_profile_for_test(policy, Some(&self.fake_home))?;
                let mut cmd = tokio::process::Command::new("/usr/bin/sandbox-exec");
                cmd.arg("-p")
                    .arg(profile)
                    .arg("/bin/bash")
                    .arg("-c")
                    .arg(command);
                Ok(cmd)
            }
        }
        let fake_home = base.join("fake_home");
        std::fs::create_dir_all(fake_home.join(".ssh")).unwrap();
        std::fs::write(fake_home.join(".ssh/id_test"), "TOP_SECRET_CRED").unwrap();
        std::fs::create_dir_all(fake_home.join(".happycode")).unwrap();
        std::fs::write(
            fake_home.join(".happycode/config.toml"),
            "api_key = \"TOP_SECRET_CRED\"",
        )
        .unwrap();

        let ws_policy = SandboxPolicy {
            mode: SandboxMode::WorkspaceWrite,
            work_dir: work.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };
        tools.set_sandbox(
            Arc::new(FakeHomeSeatbelt {
                fake_home: fake_home.clone(),
            }),
            ws_policy,
        );
        for secret in [
            fake_home.join(".ssh/id_test"),
            fake_home.join(".happycode/config.toml"),
        ] {
            let cmd = format!("cat '{}'", secret.display());
            let blocked = tools
                .execute("bash", &json!({ "command": cmd }).to_string(), &cancel)
                .await;
            assert!(!blocked.contains("exit_code: 0"), "{blocked}");
            assert!(!blocked.contains("TOP_SECRET_CRED"), "{blocked}");
            assert!(
                blocked.contains("Operation not permitted"),
                "{blocked}"
            );
        }

        // 3) ReadOnly 拦截工作区内写入，但仍允许工作区内读取
        let ro_policy = SandboxPolicy {
            mode: SandboxMode::ReadOnly,
            work_dir: work.clone(),
            memory_write_dir: None,
            extra_writable: Vec::new(),
            allow_network: false,
        };
        let ro_sandbox = create_sandbox(&ro_policy);
        tools.set_sandbox(ro_sandbox, ro_policy);

        let ro_read = tools
            .execute("bash", r#"{"command":"cat inside.txt"}"#, &cancel)
            .await;
        assert!(ro_read.contains("exit_code: 0"), "{ro_read}");
        assert!(ro_read.contains("ok"), "{ro_read}");

        let ro_write = tools
            .execute("bash", r#"{"command":"echo nope > ro_blocked.txt"}"#, &cancel)
            .await;
        assert!(!ro_write.contains("exit_code: 0"), "{ro_write}");
        assert!(
            ro_write.contains("Operation not permitted"),
            "{ro_write}"
        );
        assert!(!work.join("ro_blocked.txt").exists());

        std::fs::remove_dir_all(base).unwrap();
    }

    #[tokio::test]
    async fn clear_read_tracker_resets_digests_and_exposes_outputs_dir() {
        let dir = make_temp_dir("clear_tracker");
        let outputs_dir = make_temp_dir("clear_tracker_out");
        let target = dir.join("note.txt");
        std::fs::write(&target, "alpha\nbeta\n").unwrap();

        let mut tools = ToolBox::new(dir.clone()).unwrap();
        assert!(tools.outputs_dir().is_none());
        tools.set_outputs_dir(Some(outputs_dir.clone()));
        assert_eq!(
            tools.outputs_dir(),
            Some(outputs_dir.canonicalize().unwrap().as_path())
        );

        let cancel = CancellationToken::new();
        let read_out = tools
            .execute("read_file", r#"{"path":"note.txt"}"#, &cancel)
            .await;
        assert!(read_out.contains("alpha"), "{read_out}");

        // 模拟外部变更或回滚：未清理时 edit_file 应拦截误覆写
        std::fs::write(&target, "alpha\ngamma\n").unwrap();
        let blocked = tools
            .execute(
                "edit_file",
                r#"{"path":"note.txt","old_string":"gamma","new_string":"delta"}"#,
                &cancel,
            )
            .await;
        assert!(blocked.contains("已被外部修改"), "{blocked}");

        // 清理读取跟踪器后，不再因历史摘要误判，可正常编辑
        tools.clear_read_tracker();
        let canonical = target.canonicalize().unwrap();
        assert!(tools.read_tracker.get(&canonical).is_none());

        let edited = tools
            .execute(
                "edit_file",
                r#"{"path":"note.txt","old_string":"gamma","new_string":"delta"}"#,
                &cancel,
            )
            .await;
        assert!(edited.contains("已修改 note.txt"), "{edited}");
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "alpha\ndelta\n");

        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(outputs_dir).unwrap();
    }

    #[tokio::test]
    async fn blocks_secret_and_git_variants_case_insensitively_across_tools() {
        let dir = make_temp_dir("secret_case");
        let tools = ToolBox::new(dir.clone()).unwrap();
        let cancel = CancellationToken::new();

        // 敏感变体各自放入独立子目录，避免在大小写不敏感文件系统（如 APFS）下发生文件名冲突
        let secret_variants = [
            "Config.toml",
            "CONFIG.TOML",
            ".ENV",
            ".env.Local",
            ".ENV.PRODUCTION",
        ];
        for (idx, name) in secret_variants.iter().enumerate() {
            let sub = dir.join(format!("s{idx}"));
            std::fs::create_dir_all(&sub).unwrap();
            let rel = format!("s{idx}/{name}");

            // 非 config.toml 的敏感文件以及 .happycode/ 下的 config.toml 新建必须在执行与权限预检均被拦截
            let is_plain_config = name.eq_ignore_ascii_case("config.toml");
            if !is_plain_config {
                let full_new_args = json!({ "path": rel, "content": "secret=1\n" }).to_string();
                assert!(
                    matches!(
                        tools.resolve_permission_target("write_file", &full_new_args),
                        TargetResolution::ImmediateError(_)
                    ),
                    "resolve_permission_target 应拦截新建 {rel}"
                );
                let write_create_res = tools.execute("write_file", &full_new_args, &cancel).await;
                assert!(write_create_res.starts_with("Error:"), "write_file 新建应拦截 {rel}: {write_create_res}");
                assert!(!dir.join(&rel).exists());
            } else {
                let hac_dir = sub.join(".happycode");
                std::fs::create_dir_all(&hac_dir).unwrap();
                let hac_rel = format!("s{idx}/.happycode/{name}");
                let hac_args = json!({ "path": hac_rel, "content": "secret=1\n" }).to_string();
                assert!(
                    matches!(
                        tools.resolve_permission_target("write_file", &hac_args),
                        TargetResolution::ImmediateError(_)
                    ),
                    "resolve_permission_target 应拦截新建 {hac_rel}"
                );
            }

            // 预置敏感文件，验证读取、覆盖写入、编辑、grep（单文件与目录遍历）、find_files 与权限预检全部拦截
            std::fs::write(sub.join(name), "SECRET_TOKEN_VALUE=sk-test\n").unwrap();

            let read_args = json!({ "path": rel }).to_string();
            assert!(
                matches!(
                    tools.resolve_permission_target("read_file", &read_args),
                    TargetResolution::ImmediateError(_)
                ),
                "resolve_permission_target(read_file) 应拦截 {rel}"
            );
            let read_res = tools.execute("read_file", &read_args, &cancel).await;
            assert!(read_res.starts_with("Error:"), "read_file 应拦截 {rel}: {read_res}");

            let write_overwrite_args = json!({ "path": rel, "content": "overwritten\n" }).to_string();
            assert!(
                matches!(
                    tools.resolve_permission_target("write_file", &write_overwrite_args),
                    TargetResolution::ImmediateError(_)
                ),
                "resolve_permission_target 应拦截覆盖 {rel}"
            );
            let overwrite_res = tools
                .execute("write_file", &write_overwrite_args, &cancel)
                .await;
            assert!(overwrite_res.starts_with("Error:"), "write_file 覆盖应拦截 {rel}: {overwrite_res}");

            let edit_args = json!({
                "path": rel,
                "old_string": "sk-test",
                "new_string": "sk-evil"
            })
            .to_string();
            assert!(
                matches!(
                    tools.resolve_permission_target("edit_file", &edit_args),
                    TargetResolution::ImmediateError(_)
                ),
                "resolve_permission_target 应拦截编辑 {rel}"
            );
            let edit_res = tools.execute("edit_file", &edit_args, &cancel).await;
            assert!(edit_res.starts_with("Error:"), "edit_file 应拦截 {rel}: {edit_res}");
            assert_eq!(
                std::fs::read_to_string(sub.join(name)).unwrap(),
                "SECRET_TOKEN_VALUE=sk-test\n"
            );

            let grep_single_args = json!({ "pattern": "SECRET_TOKEN_VALUE", "path": rel }).to_string();
            assert!(
                matches!(
                    tools.resolve_permission_target("grep", &grep_single_args),
                    TargetResolution::ImmediateError(_)
                ),
                "resolve_permission_target(grep) 应拦截单文件 {rel}"
            );
            let grep_single = tools.execute("grep", &grep_single_args, &cancel).await;
            assert!(grep_single.starts_with("Error:"), "grep 单文件应拦截 {rel}: {grep_single}");

            let grep_dir_args = json!({
                "pattern": "SECRET_TOKEN_VALUE",
                "path": format!("s{idx}")
            })
            .to_string();
            assert!(
                matches!(
                    tools.resolve_permission_target("grep", &grep_dir_args),
                    TargetResolution::Target(_)
                ),
                "resolve_permission_target(grep) 应放行目录 s{idx}"
            );
            let grep_dir = tools.execute("grep", &grep_dir_args, &cancel).await;
            assert!(
                !grep_dir.contains("sk-test") && !grep_dir.contains(name),
                "grep 目录遍历不应泄露 {rel}: {grep_dir}"
            );

            let find_args = json!({
                "pattern": "*",
                "path": format!("s{idx}")
            })
            .to_string();
            let found = tools.execute("find_files", &find_args, &cancel).await;
            assert!(
                !found.contains(name),
                "find_files 不应列出 {rel}: {found}"
            );
        }

        // .git 大小写变体防护
        for git_dir in [".git", ".GIT", ".Git"] {
            let candidate = dir.join(git_dir).join("config");
            assert!(is_inside_git_dir(&candidate, &dir), "应识别 {git_dir}");
            assert!(
                ensure_writable_target(&candidate, &format!("{git_dir}/config")).is_err(),
                "应阻止写入 {git_dir}/config"
            );
            let write_git_args =
                json!({ "path": format!("{git_dir}/config"), "content": "bad" }).to_string();
            assert!(
                matches!(
                    tools.resolve_permission_target("write_file", &write_git_args),
                    TargetResolution::ImmediateError(_)
                ),
                "resolve_permission_target 应拦截写入 {git_dir}/config"
            );
        }

        // 示例模板文件（.env.example / .env.EXAMPLE / config.example.toml）仍可正常访问
        let allowed_variants = [".env.example", ".env.EXAMPLE", "config.example.toml"];
        for (idx, name) in allowed_variants.iter().enumerate() {
            let sub = dir.join(format!("a{idx}"));
            std::fs::create_dir_all(&sub).unwrap();
            let rel = format!("a{idx}/{name}");
            assert!(!is_secret_file(Path::new(&rel)));

            let write_args = json!({ "path": rel, "content": "SAMPLE_KEY=placeholder\n" }).to_string();
            assert!(matches!(
                tools.resolve_permission_target("write_file", &write_args),
                TargetResolution::Target(_)
            ));
            let written = tools.execute("write_file", &write_args, &cancel).await;
            assert!(written.contains("已新建"), "{rel}: {written}");

            let read_args = json!({ "path": rel }).to_string();
            assert!(
                matches!(
                    tools.resolve_permission_target("read_file", &read_args),
                    TargetResolution::Target(_)
                ),
                "resolve_permission_target(read_file) 应放行示例文件 {rel}"
            );
            let read_out = tools.execute("read_file", &read_args, &cancel).await;
            assert!(read_out.contains("SAMPLE_KEY=placeholder"), "{rel}: {read_out}");

            let edit_args = json!({
                "path": rel,
                "old_string": "placeholder",
                "new_string": "updated"
            })
            .to_string();
            assert!(matches!(
                tools.resolve_permission_target("edit_file", &edit_args),
                TargetResolution::Target(_)
            ));
            let edited = tools.execute("edit_file", &edit_args, &cancel).await;
            assert!(edited.contains("已修改"), "{rel}: {edited}");

            let grep_single_args = json!({ "pattern": "SAMPLE_KEY", "path": rel }).to_string();
            assert!(
                matches!(
                    tools.resolve_permission_target("grep", &grep_single_args),
                    TargetResolution::Target(_)
                ),
                "resolve_permission_target(grep) 应放行示例文件 {rel}"
            );
            let grep_single = tools.execute("grep", &grep_single_args, &cancel).await;
            assert!(grep_single.contains("SAMPLE_KEY=updated"), "{rel}: {grep_single}");

            if *name == "config.example.toml" {
                let find_res = tools
                    .execute(
                        "find_files",
                        &json!({ "pattern": "*.toml", "path": format!("a{idx}") }).to_string(),
                        &cancel,
                    )
                    .await;
                assert!(find_res.contains("config.example.toml"), "{find_res}");

                let grep_dir = tools
                    .execute(
                        "grep",
                        &json!({ "pattern": "SAMPLE_KEY", "path": format!("a{idx}") }).to_string(),
                        &cancel,
                    )
                    .await;
                assert!(grep_dir.contains("SAMPLE_KEY=updated"), "{grep_dir}");
            }
        }

        // 符号链接别名（原始名为敏感名指向普通文件，以及普通名指向敏感文件）均应被拦截
        #[cfg(unix)]
        {
            let normal = dir.join("harmless.txt");
            let real_secret = dir.join("real_cfg");
            std::fs::create_dir_all(&real_secret).unwrap();
            let real_secret_file = real_secret.join("Config.toml");
            std::fs::write(&normal, "plain\n").unwrap();
            std::fs::write(&real_secret_file, "SECRET=1\n").unwrap();

            let alias_sensitive = dir.join(".ENV");
            std::os::unix::fs::symlink(&normal, &alias_sensitive).unwrap();
            assert!(matches!(
                tools.resolve_permission_target("read_file", r#"{"path":".ENV"}"#),
                TargetResolution::ImmediateError(_)
            ));
            assert!(matches!(
                tools.resolve_permission_target(
                    "grep",
                    r#"{"pattern":"plain","path":".ENV"}"#
                ),
                TargetResolution::ImmediateError(_)
            ));
            assert!(
                tools
                    .execute("read_file", r#"{"path":".ENV"}"#, &cancel)
                    .await
                    .starts_with("Error:")
            );
            assert!(matches!(
                tools.resolve_permission_target(
                    "write_file",
                    r#"{"path":".ENV","content":"x"}"#
                ),
                TargetResolution::ImmediateError(_)
            ));

            let alias_to_secret = dir.join("innocent_link.txt");
            std::os::unix::fs::symlink(&real_secret_file, &alias_to_secret).unwrap();
            assert!(matches!(
                tools.resolve_permission_target("read_file", r#"{"path":"innocent_link.txt"}"#),
                TargetResolution::ImmediateError(_)
            ));
            assert!(matches!(
                tools.resolve_permission_target(
                    "grep",
                    r#"{"pattern":"SECRET","path":"innocent_link.txt"}"#
                ),
                TargetResolution::ImmediateError(_)
            ));
            assert!(
                tools
                    .execute("read_file", r#"{"path":"innocent_link.txt"}"#, &cancel)
                    .await
                    .starts_with("Error:")
            );
            assert!(matches!(
                tools.resolve_permission_target(
                    "write_file",
                    r#"{"path":"innocent_link.txt","content":"x"}"#
                ),
                TargetResolution::ImmediateError(_)
            ));

            // 普通名称符号链接指向允许目录外的敏感文件时，read_file / grep 预检同样直接拒绝；
            // 非敏感越界路径保持既有 Target 回退语义
            let outside_dir = make_temp_dir("secret_case_outside");
            let outside_secret = outside_dir.join("Config.toml");
            let outside_public = outside_dir.join("public.txt");
            std::fs::write(&outside_secret, "SECRET=outside\n").unwrap();
            std::fs::write(&outside_public, "public\n").unwrap();
            let link_outside_secret = dir.join("outside_secret_link.txt");
            std::os::unix::fs::symlink(&outside_secret, &link_outside_secret).unwrap();
            let link_outside_public = dir.join("outside_public_link.txt");
            std::os::unix::fs::symlink(&outside_public, &link_outside_public).unwrap();

            assert!(matches!(
                tools.resolve_permission_target(
                    "read_file",
                    r#"{"path":"outside_secret_link.txt"}"#
                ),
                TargetResolution::ImmediateError(_)
            ));
            assert!(matches!(
                tools.resolve_permission_target(
                    "grep",
                    r#"{"pattern":"SECRET","path":"outside_secret_link.txt"}"#
                ),
                TargetResolution::ImmediateError(_)
            ));
            assert!(matches!(
                tools.resolve_permission_target(
                    "read_file",
                    r#"{"path":"outside_public_link.txt"}"#
                ),
                TargetResolution::Target(_)
            ));
            assert!(matches!(
                tools.resolve_permission_target(
                    "grep",
                    r#"{"pattern":"public","path":"outside_public_link.txt"}"#
                ),
                TargetResolution::Target(_)
            ));
            std::fs::remove_dir_all(outside_dir).unwrap();
        }

        // extra_read_dirs 中：普通文件保留 Target 放行，敏感文件在 read_file / grep 预检直接拒绝
        let extra = make_temp_dir("secret_case_extra");
        let extra_ok = extra.join("note.txt");
        let extra_secret = extra.join("Config.toml");
        std::fs::write(&extra_ok, "hello\n").unwrap();
        std::fs::write(&extra_secret, "SECRET=1\n").unwrap();
        let mut extra_tools = ToolBox::new(dir.clone()).unwrap();
        extra_tools.add_extra_read_dir(extra.clone());
        let ok_path = extra_ok.to_string_lossy();
        let sec_path = extra_secret.to_string_lossy();
        assert!(matches!(
            extra_tools.resolve_permission_target("read_file", &json!({ "path": ok_path }).to_string()),
            TargetResolution::Target(_)
        ));
        assert!(matches!(
            extra_tools.resolve_permission_target(
                "grep",
                &json!({ "pattern": "hello", "path": ok_path }).to_string()
            ),
            TargetResolution::Target(_)
        ));
        assert!(matches!(
            extra_tools.resolve_permission_target("read_file", &json!({ "path": sec_path }).to_string()),
            TargetResolution::ImmediateError(_)
        ));
        assert!(matches!(
            extra_tools.resolve_permission_target(
                "grep",
                &json!({ "pattern": "SECRET", "path": sec_path }).to_string()
            ),
            TargetResolution::ImmediateError(_)
        ));
        std::fs::remove_dir_all(extra).unwrap();

        std::fs::remove_dir_all(dir).unwrap();
    }
}
