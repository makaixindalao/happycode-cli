//! 权限模式与规则引擎（参考 OpenCode 的 Build / Plan 双模式与 allow/ask/deny 细粒度策略）。
//!
//! 分层优先级：
//! - Built-in 默认策略：
//!   - `build`：全部内置工具默认 `allow`
//!   - `plan`：只读工具 `allow`；`edit`（`write_file`/`edit_file`）仅允许 `.happycode/plans/*.md`，其余 `deny`；
//!     `bash` / `bg_kill` 默认 `ask`；`bash_bg` 默认 `deny`；`task`（`spawn_subagent`）仅允许 `research`，`worker` 为 `deny`
//! - 全局 `[permission]`：
//!   - 在 `build` 模式下直接覆盖内置默认；
//!   - 在 `plan` 模式下仅做收敛（取更严格结果 `deny > ask > allow`），避免全局 `edit = "allow"` 意外破坏 Plan 模式源码保护
//! - 分模式覆盖 `[permission.build]` / `[permission.plan]`：
//!   - 命中规则时直接覆盖当前模式结果（既可收紧也可按需放宽，如为 Plan 放行只读 `git status *`）
//! - 会话级动态放行（交互审批选 `a`）：
//!   - 仅当静态策略判定为 `ask` 时生效，绝不绕过任何 `deny` 规则
//!
//! 同一层里多条规则命中时，写法越具体的越优先（完整字面量 > 通配符 > `*`）；
//! 但针对具体工具的规则更严格时，不会被类别规则放宽。
//!
//! Shell 命令先由 [`crate::shell`] 解析：允许规则只认命令本身的写法，禁止与询问规则还会对照
//! 实际运行的命令（如 `/bin/rm`、`sudo rm`、`$(rm …)`）。解析不了时，只要配置了具体的禁止规则就询问

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::shell::Script;

/// Plan 模式下默认允许写入/编辑的计划文档匹配模式
pub const PLAN_GLOB_PATTERN: &str = ".happycode/plans/*.md";
/// 主项目记忆目录的规范虚拟目标前缀（用于权限引擎与规则匹配）
pub const MEMORY_TARGET_PREFIX: &str = "@memory/";
/// 外部只读兼容记忆（Claude / Codex / Gemini）的规范虚拟目标前缀
pub const MEMORY_EXT_TARGET_PREFIX: &str = "@memory-ext/";

/// 权限模式：仅保留 OpenCode 风格的 `build`（默认）与 `plan`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentMode {
    #[default]
    Build,
    Plan,
}

impl AgentMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::Plan => "plan",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "build" => Some(Self::Build),
            "plan" => Some(Self::Plan),
            _ => None,
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::Build => Self::Plan,
            Self::Plan => Self::Build,
        }
    }
}

/// 单条规则的判定动作（严格度：`Deny > Ask > Allow`）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PermissionAction {
    Allow,
    Ask,
    Deny,
}

impl PermissionAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Ask => "ask",
            Self::Deny => "deny",
        }
    }

    fn severity(self) -> u8 {
        match self {
            Self::Allow => 0,
            Self::Ask => 1,
            Self::Deny => 2,
        }
    }

    pub fn strictest(self, other: Self) -> Self {
        if self.severity() >= other.severity() {
            self
        } else {
            other
        }
    }
}

/// 交互审批时用户的决策
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    /// 仅允许本次调用
    AllowOnce,
    /// 在当前会话与当前模式下放行同类操作
    AllowAlways,
    /// 拒绝本次调用
    Deny,
}

/// 会话放行的范围
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrantScope {
    /// 只放行完全相同的内容；其中的 `*` 只是普通字符
    Exact(String),
    /// 放行匹配通配符模式的一类操作
    Pattern(String),
}

impl fmt::Display for GrantScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact(text) => write!(f, "仅 {text}"),
            Self::Pattern(pattern) => f.write_str(pattern),
        }
    }
}

/// 会话级动态放行记录（用于 `/mode` 展示与运行时匹配）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionGrant {
    pub mode: AgentMode,
    pub key: &'static str,
    pub scope: GrantScope,
}

/// 使某个目标需要询问的一条规则
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AskingRule<'a> {
    key: &'static str,
    /// 写在这个工具自己的名下，而不是类别或 `*`
    names_tool: bool,
    pattern: &'a str,
}

impl SessionGrant {
    /// 放行相当于把触发询问的规则临时改为允许：这条规则与比它更宽的规则不再询问，
    /// 更具体的，以及管着别的内容的规则（如放行 `git push *` 之后的 `*--force*`）仍然有效
    fn relaxes(&self, rule: &AskingRule<'_>, path_mode: bool) -> bool {
        // 单独为某个工具写的规则，不因放行整个类别而失效；放行记忆目录时与用哪个工具无关
        if rule.names_tool && self.key != rule.key && self.key != "memory" {
            return false;
        }
        match &self.scope {
            GrantScope::Exact(_) => true,
            GrantScope::Pattern(granted) => {
                // 把放行范围当作目标来匹配，判断规则是否更宽。`**` 可跨任意多层或 0 层目录，
                // 单个 `*` 包不住，分别用展开多段与折叠 0 段的样本检验；`?` 只代表一个字符，不能这样判断
                is_catch_all(rule.pattern)
                    || granted == rule.pattern
                    || (!rule.pattern.contains('?')
                        && if path_mode && granted.contains("**") {
                            let segments = rule.pattern.matches('/').count() + 2;
                            let deep = granted.replace("**", &vec!["*"; segments].join("/"));
                            let mut collapsed = granted.clone();
                            while collapsed.contains("/**/") {
                                collapsed = collapsed.replace("/**/", "/");
                            }
                            let shallow = collapsed
                                .strip_prefix("**/")
                                .unwrap_or(&collapsed)
                                .replace("**", "*");
                            matches_any(rule.pattern, &[deep], true)
                                && matches_any(rule.pattern, &[shallow], true)
                        } else {
                            matches_any(rule.pattern, std::slice::from_ref(granted), path_mode)
                        })
            }
        }
    }
}

/// 单层权限规则集：key 为工具类别或具体工具名（或 `*`），value 为 `pattern -> action`
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PermissionRuleset {
    entries: BTreeMap<String, Vec<(String, PermissionAction)>>,
}

impl PermissionRuleset {
    pub fn insert(
        &mut self,
        key: impl Into<String>,
        pattern: impl Into<String>,
        action: PermissionAction,
    ) {
        let key = key.into();
        let pattern = pattern.into();
        let rules = self.entries.entry(key).or_default();
        if let Some(existing) = rules.iter_mut().find(|(p, _)| *p == pattern) {
            existing.1 = action;
        } else {
            rules.push((pattern, action));
        }
    }
}

/// 来自 `config.toml` 的 `[permission]` 配置（含全局规则与 `build` / `plan` 分模式覆盖）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PermissionConfig {
    pub global: PermissionRuleset,
    pub build: PermissionRuleset,
    pub plan: PermissionRuleset,
}

/// 只读工具单一真值源（供权限默认策略、内置只读角色与项目覆写校验共享）
pub const READ_ONLY_TOOL_NAMES: &[&str] = &[
    "list_dir",
    "read_file",
    "find_files",
    "grep",
    "bg_status",
    "load_skill",
    "mcp_list_tools",
    "mcp_tool_schema",
];

/// 判断工具名是否属于内置只读工具集合
pub fn is_read_only_tool_name(name: &str) -> bool {
    READ_ONLY_TOOL_NAMES.contains(&name)
}

/// 运行时权限裁决引擎（不可变配置 + 可变会话级动态放行 + 可选逻辑写隔离 + 动态只读角色集）
#[derive(Debug, Clone)]
pub struct PermissionEngine {
    config: PermissionConfig,
    session_grants: Vec<SessionGrant>,
    /// 非 `None` 时启用逻辑写隔离：仅允许写入匹配规范路径/前缀/glob 的文件
    owned_paths: Option<Vec<String>>,
    /// 当前视为只读的子代理角色集合（Plan 模式默认放行且用于 `is_tool_totally_denied`）
    read_only_roles: BTreeSet<String>,
}

impl Default for PermissionEngine {
    fn default() -> Self {
        Self::new(PermissionConfig::default())
    }
}

impl PermissionEngine {
    pub fn new(config: PermissionConfig) -> Self {
        Self {
            config,
            session_grants: Vec::new(),
            owned_paths: None,
            read_only_roles: default_read_only_roles(),
        }
    }

    /// 派生使用指定只读角色集合的权限引擎（角色名统一规整为 trim + ASCII 小写）
    pub fn with_read_only_roles(&self, roles: impl IntoIterator<Item = String>) -> Self {
        let mut next = self.clone();
        next.set_read_only_roles(roles);
        next
    }

    /// 原地更新只读角色集合（角色名统一规整为 trim + ASCII 小写）
    pub fn set_read_only_roles(&mut self, roles: impl IntoIterator<Item = String>) {
        self.read_only_roles = roles
            .into_iter()
            .map(|r| r.trim().to_ascii_lowercase())
            .filter(|r| !r.is_empty())
            .collect();
    }

    /// 派生带逻辑写隔离的权限引擎：不匹配 `paths` 的 `write_file`/`edit_file`
    /// 一律硬性返回 `PermissionAction::Deny`，不受会话放行或 Build 模式绕过
    pub fn with_owned_paths(&self, paths: Vec<String>) -> Self {
        let mut next = self.clone();
        next.owned_paths = Some(
            paths
                .into_iter()
                .map(|p| normalize_rel_path(&p))
                .filter(|p| !p.is_empty())
                .collect(),
        );
        next
    }

    /// 评估一次工具调用在指定模式下的最终动作（`Allow` / `Ask` / `Deny`）。
    ///
    /// - `tool_name`：内置工具名（如 `write_file`、`bash`、`spawn_subagent`）
    /// - `target`：
    ///   - 文件工具：工作目录相对路径（自动规整为 `/` 分隔）
    ///   - `bash` / `bash_bg`：完整命令字符串
    ///   - `bg_kill`：后台任务 ID
    ///   - `spawn_subagent`：子代理角色（`research` / `worker`）
    pub fn evaluate(&self, mode: AgentMode, tool_name: &str, target: &str) -> PermissionAction {
        let (action, granted) = if is_bash_tool(tool_name) {
            let verdict = self.judge_shell(mode, tool_name, target);
            let granted = || self.grants_cover(mode, tool_name, target, &verdict);
            (
                verdict.action,
                verdict.action == PermissionAction::Ask && granted(),
            )
        } else {
            let target = [normalize_target(tool_name, target)];
            if matches!(tool_name, "write_file" | "edit_file")
                && let Some(owned) = &self.owned_paths
                && !is_owned_write_target(owned, &target[0])
            {
                return PermissionAction::Deny;
            }
            let verdict = self.judge_with_role(mode, tool_name, &target, None);
            let granted = || self.granted(mode, tool_name, &target);
            (
                verdict.action,
                verdict.action == PermissionAction::Ask && granted(),
            )
        };
        if granted {
            PermissionAction::Allow
        } else {
            action
        }
    }

    /// 仅按内置默认与配置文件规则计算静态裁决（不含会话动态放行）
    pub fn evaluate_static(
        &self,
        mode: AgentMode,
        tool_name: &str,
        target: &str,
    ) -> PermissionAction {
        if is_bash_tool(tool_name) {
            return self.judge_shell(mode, tool_name, target).action;
        }
        let target = [normalize_target(tool_name, target)];
        if matches!(tool_name, "write_file" | "edit_file")
            && let Some(owned) = &self.owned_paths
            && !is_owned_write_target(owned, &target[0])
        {
            return PermissionAction::Deny;
        }
        self.judge_with_role(mode, tool_name, &target, None).action
    }

    /// 记录一次会话级放行，键与范围由 `suggest_session_grant` 给出
    pub fn grant_session(&mut self, mode: AgentMode, key: &'static str, scope: GrantScope) {
        let grant = SessionGrant { mode, key, scope };
        if !self.session_grants.contains(&grant) {
            self.session_grants.push(grant);
        }
    }

    /// 已获准执行的读取类工具，能否把其中某个文件交给模型。
    /// 搜索只对 `searched` 整体裁决过一次，单个文件的规则更严格时须跳过
    pub fn may_include(
        &self,
        mode: AgentMode,
        tool_name: &str,
        searched: &str,
        path: &str,
    ) -> bool {
        let searched = [normalize_rel_path(searched)];
        // 规则要求询问而仍在执行，说明用户同意过（这一次，或本会话）
        let approved = self.judge(mode, tool_name, &searched).action == PermissionAction::Ask;
        let searched_asks = if approved {
            self.asking_rules(mode, tool_name, &searched)
        } else {
            Vec::new()
        };
        let path_norm = [normalize_rel_path(path)];
        let allows = |reader: &str| match self.evaluate(mode, reader, path) {
            PermissionAction::Allow => true,
            PermissionAction::Deny => false,
            PermissionAction::Ask => {
                let mut specific = self
                    .asking_rules(mode, reader, &path_norm)
                    .into_iter()
                    .filter(|rule| !is_catch_all(rule.pattern))
                    .peekable();
                if specific.peek().is_some() {
                    // 同意搜索不等于同意读取写明要询问的文件，除非搜索正是因同一批规则而询问的
                    specific.all(|rule| searched_asks.contains(&rule))
                } else {
                    // 笼统的 `read_file = "ask"` 不算：搜索已经按自己的规则裁决过，
                    // 不能因此变得什么都搜不到
                    approved || reader != tool_name
                }
            }
        };
        // 搜索结果带有文件内容，等同于读取
        allows(tool_name) && (tool_name != "grep" || allows("read_file"))
    }

    /// 清空全部会话级动态放行（`/clear` 开启新会话时调用）
    pub fn clear_session_grants(&mut self) {
        self.session_grants.clear();
    }

    /// 返回当前模式下已授予的会话级动态放行列表
    pub fn session_grants_for_mode(&self, mode: AgentMode) -> Vec<&SessionGrant> {
        self.session_grants
            .iter()
            .filter(|g| g.mode == mode)
            .collect()
    }

    /// 审批时选「本会话放行」会放行的范围，返回 `(键, 范围)`。
    /// 从宽到窄尝试，取第一个确实能放行当前这一次的
    pub fn suggest_session_grant(
        &self,
        mode: AgentMode,
        tool_name: &str,
        target: &str,
    ) -> (&'static str, GrantScope) {
        let keys = grant_keys(tool_name, target);
        let everything = || GrantScope::Pattern("*".to_string());
        let this_one = normalize_target(tool_name, target);
        let usual = match keys[0] {
            "bash" | "bash_bg" => suggest_bash_grant(target),
            "memory" if is_writable_memory_target(target) => {
                GrantScope::Pattern(format!("{MEMORY_TARGET_PREFIX}**"))
            }
            "memory" => GrantScope::Pattern(format!("{MEMORY_EXT_TARGET_PREFIX}**")),
            "edit" if is_plan_file_path(target) => {
                GrantScope::Pattern(PLAN_GLOB_PATTERN.to_string())
            }
            "task" => match target.trim().to_ascii_lowercase() {
                role if role.is_empty() => everything(),
                role => GrantScope::Exact(role),
            },
            "mcp" => match target.trim() {
                // MCP 目标名区分大小写，与会话放行匹配规则保持一致
                "" => everything(),
                name => GrantScope::Exact(name.to_string()),
            },
            _ => everything(),
        };
        let mut scopes = vec![usual];
        if !is_bash_tool(tool_name) {
            let rule = self.judge(mode, tool_name, std::slice::from_ref(&this_one));
            scopes.extend(
                rule.pattern
                    .map(|pattern| GrantScope::Pattern(pattern.to_string())),
            );
        }
        scopes.push(GrantScope::Exact(this_one.clone()));
        for scope in scopes {
            for &key in &keys {
                let mut after = self.clone();
                after.grant_session(mode, key, scope.clone());
                if after.evaluate(mode, tool_name, target) == PermissionAction::Allow {
                    return (key, scope);
                }
            }
        }
        (keys[0], GrantScope::Exact(this_one))
    }

    /// 判断某工具在指定模式下是否被彻底禁用（没有任何路径/命令/角色可能被放行或审批）。
    /// 用于决定是否把该工具暴露在模型的 `tools` 定义列表中。
    pub fn is_tool_totally_denied(&self, mode: AgentMode, tool_name: &str) -> bool {
        // 先检查对任意普通目标的默认动作：只要不是 Deny 就一定可用
        let probe = match tool_name {
            "write_file" | "edit_file" => "src/__probe__.rs",
            "bash" | "bash_bg" => "__probe_cmd__",
            "spawn_subagent" => "worker",
            _ => "__probe__",
        };
        if self.evaluate_static(mode, tool_name, probe) != PermissionAction::Deny {
            return false;
        }

        // 检查内置特例（Plan 模式计划文件、项目记忆文件与全部当前只读子代理角色）是否仍非 Deny
        match tool_name {
            "write_file" | "edit_file" => {
                if self.evaluate_static(mode, tool_name, ".happycode/plans/__probe__.md")
                    != PermissionAction::Deny
                    || self.evaluate_static(mode, tool_name, "@memory/__probe__.md")
                        != PermissionAction::Deny
                {
                    return false;
                }
                if let Some(owned) = &self.owned_paths {
                    // 若 owned_paths 与 Plan 计划文件范围存在交集，且未在策略层被整体禁止，则保留工具交由 evaluate 精确裁决
                    let plan_probe = [".happycode/plans/__probe__.md".to_string()];
                    let plan_base_allowed = self
                        .judge_with_role(mode, tool_name, &plan_probe, None)
                        .action
                        != PermissionAction::Deny;
                    if plan_base_allowed
                        && owned.iter().any(|pat| owned_pattern_may_match_plan(pat))
                    {
                        return false;
                    }
                    for pat in owned {
                        for sample in instantiate_path_probes(pat) {
                            if self.evaluate_static(mode, tool_name, &sample)
                                != PermissionAction::Deny
                            {
                                return false;
                            }
                        }
                    }
                }
            }
            "spawn_subagent" => {
                for role in &self.read_only_roles {
                    if self.evaluate_static(mode, tool_name, role) != PermissionAction::Deny {
                        return false;
                    }
                }
            }
            _ => {}
        }

        // 检查用户配置中是否存在针对该工具/类别的非 Deny 细粒度规则，且确实能生效
        let mode_ruleset = self.mode_ruleset(mode);
        let path_mode = is_path_tool(tool_name);
        for ruleset in [mode_ruleset, &self.config.global] {
            for pattern in candidate_non_deny_patterns(ruleset, tool_name) {
                let samples = if path_mode {
                    instantiate_path_probes(&pattern)
                } else {
                    vec![instantiate_pattern_probe(&pattern, false)]
                };
                for sample in samples {
                    if self.evaluate_static(mode, tool_name, &sample) != PermissionAction::Deny {
                        return false;
                    }
                }
            }
        }

        true
    }

    /// 返回当前模式下该工具是否允许特定子代理角色（未彻底拒绝）
    pub fn can_use_subagent_role(&self, mode: AgentMode, role: &str) -> bool {
        self.evaluate_static(mode, "spawn_subagent", role) != PermissionAction::Deny
    }

    /// 按角色真实只读属性评估 `spawn_subagent` 权限：
    /// - 在 `AgentMode::Plan` 下以传入的 `is_read_only` 计算内置默认动作（`true => Allow`，`false => Deny`）；
    /// - 再叠加 `[permission]` / `[permission.<mode>]` / `session_grants` 规则。
    pub fn evaluate_subagent_role(
        &self,
        mode: AgentMode,
        role_name: &str,
        is_read_only: bool,
    ) -> PermissionAction {
        let normalized = [role_name.trim().to_string()];
        let verdict = self.judge_with_role(mode, "spawn_subagent", &normalized, Some(is_read_only));
        if verdict.action == PermissionAction::Ask
            && self.granted(mode, "spawn_subagent", &normalized)
        {
            PermissionAction::Allow
        } else {
            verdict.action
        }
    }

    /// 按角色真实只读属性判断当前模式下是否允许派发该子代理角色（静态裁决非 `Deny`）
    pub fn can_use_subagent_role_def(
        &self,
        mode: AgentMode,
        role_name: &str,
        is_read_only: bool,
    ) -> bool {
        let normalized = [role_name.trim().to_string()];
        self.judge_with_role(mode, "spawn_subagent", &normalized, Some(is_read_only))
            .action
            != PermissionAction::Deny
    }

    /// 为 `/mode` 命令生成简洁可读的权限概要行 `(名称, 说明)`
    pub fn describe_mode(&self, mode: AgentMode) -> Vec<(String, String)> {
        let mut rows = Vec::new();
        let edit_src = self.evaluate(mode, "edit_file", "src/example.rs");
        let edit_plan = self.evaluate(mode, "edit_file", ".happycode/plans/plan.md");
        let edit_desc = if edit_src == edit_plan {
            format!("{}（全部工作区文件）", edit_src.as_str())
        } else {
            format!(
                "源码 {} · {} {}",
                edit_src.as_str(),
                PLAN_GLOB_PATTERN,
                edit_plan.as_str()
            )
        };
        rows.push((
            "read".to_string(),
            self.evaluate(mode, "read_file", "src/main.rs")
                .as_str()
                .to_string(),
        ));
        rows.push(("edit".to_string(), edit_desc));
        let mem_read = self.evaluate(mode, "read_file", "@memory/note.md");
        let mem_write = self.evaluate(mode, "write_file", "@memory/note.md");
        let mem_desc = if mem_read == mem_write {
            mem_write.as_str().to_string()
        } else {
            format!("读 {} · 写 {}", mem_read.as_str(), mem_write.as_str())
        };
        rows.push(("memory".to_string(), mem_desc));
        rows.push((
            "bash".to_string(),
            describe_category_summary(self, mode, "bash", "__other__"),
        ));
        rows.push((
            "bash_bg".to_string(),
            self.evaluate(mode, "bash_bg", "__other__")
                .as_str()
                .to_string(),
        ));
        rows.push((
            "bg_kill".to_string(),
            self.evaluate(mode, "bg_kill", "bg_1").as_str().to_string(),
        ));
        rows.push((
            "mcp".to_string(),
            describe_category_summary(self, mode, "mcp_call", "__other__"),
        ));
        let research = self.evaluate(mode, "spawn_subagent", "research");
        let worker = self.evaluate(mode, "spawn_subagent", "worker");
        rows.push((
            "task".to_string(),
            format!(
                "research {} · worker {}",
                research.as_str(),
                worker.as_str()
            ),
        ));
        rows
    }

    fn mode_ruleset(&self, mode: AgentMode) -> &PermissionRuleset {
        match mode {
            AgentMode::Build => &self.config.build,
            AgentMode::Plan => &self.config.plan,
        }
    }

    /// 按各层规则裁决一个目标；`spellings` 是同一目标的几种写法，规则命中任意一种即可
    fn judge(&self, mode: AgentMode, tool_name: &str, spellings: &[String]) -> Verdict<'_> {
        self.judge_with_role(mode, tool_name, spellings, None)
    }

    fn judge_with_role(
        &self,
        mode: AgentMode,
        tool_name: &str,
        spellings: &[String],
        subagent_read_only: Option<bool>,
    ) -> Verdict<'_> {
        let path_mode = is_path_tool(tool_name);
        let target = spellings.first().map_or("", String::as_str);
        let base = match (mode, tool_name) {
            (AgentMode::Plan, "spawn_subagent") => {
                let is_ro = subagent_read_only.unwrap_or_else(|| {
                    let lower = target.trim().to_ascii_lowercase();
                    self.read_only_roles.contains(&lower)
                });
                if is_ro {
                    PermissionAction::Allow
                } else {
                    PermissionAction::Deny
                }
            }
            _ => builtin_default(mode, tool_name, target),
        };
        let global = eval_ruleset(&self.config.global, tool_name, spellings, path_mode);
        let own = eval_ruleset(self.mode_ruleset(mode), tool_name, spellings, path_mode);
        // Plan 默认禁止后台命令：针对 `bash` 的规则只能收紧它，放宽须写明 `bash_bg`
        let own = own.map(|verdict| match (mode, tool_name) {
            (AgentMode::Plan, "bash_bg") => verdict.tightened(verdict.named.unwrap_or(base)),
            _ => verdict,
        });
        let inherited = || match (mode, global) {
            (_, None) => Verdict::unspecific(base),
            (AgentMode::Build, Some(verdict)) => verdict,
            (AgentMode::Plan, Some(verdict)) => verdict.tightened(base),
        };
        own.unwrap_or_else(inherited)
    }

    /// 裁决一条 Shell 命令行：取其中全部命令的最严格结果（`deny > ask > allow`），
    /// 并记下询问是由哪些命令引起的
    fn judge_shell(&self, mode: AgentMode, tool_name: &str, command: &str) -> ShellVerdict {
        let command = command.trim();
        let script = Script::parse(command);
        let judge = |spellings: &[String]| self.judge(mode, tool_name, spellings);
        let mut verdict = ShellVerdict {
            action: PermissionAction::Allow,
            asks: Vec::new(),
            asks_whole: false,
        };
        let mut used = Vec::new();
        let mut apply = |rule: Verdict<'_>, spellings: Vec<String>| {
            verdict.action = verdict.action.strictest(rule.action);
            if rule.action == PermissionAction::Ask {
                verdict.asks.push(spellings);
            }
        };

        for (invocation, delegated) in (script.commands.iter().map(|command| (command, false)))
            .chain(script.delegated.iter().map(|command| (command, true)))
        {
            // 允许规则只认命令本身的写法；由别的程序代为运行的命令，写出来的那条已经裁决过，
            // 这里只看有没有针对它的禁止或询问
            let written = judge(&invocation.spellings());
            if !delegated || written.rank.is_specific {
                used.extend(written.pattern);
                apply(written, invocation.spellings());
            }
            // 换个目录或大小写仍是同一个程序，除非用户为原写法写了更具体的规则
            let generic = judge(&invocation.generic_spellings());
            if generic.rank.is_specific && generic.rank >= written.rank {
                used.extend(generic.pattern);
                apply(generic, invocation.generic_spellings());
            }
        }

        // 针对整条命令的规则（如 `* | sh`）只用来收紧：放行 `git *` 不等于放行 `git status && rm …`
        let whole = judge(&[command.to_string()]);
        let spans_commands = whole
            .pattern
            .is_some_and(|pattern| !used.contains(&pattern));
        if script.commands.is_empty()
            || whole.action == PermissionAction::Deny
            || (whole.rank.is_specific && spans_commands)
        {
            verdict.ask_whole(whole.action);
        }
        if !script.plain {
            // 重定向、命令替换等可能做命令名之外的事，不能靠某条允许规则放行，按兜底策略处理
            verdict.ask_whole(judge(&["__happycode_unsafe_probe__".to_string()]).action);
        }
        if !script.resolved && self.restricts_specific_commands(mode, tool_name) {
            verdict.ask_whole(PermissionAction::Ask);
        }
        verdict
    }

    /// 是否配置了针对具体命令的禁止或询问规则
    fn restricts_specific_commands(&self, mode: AgentMode, tool_name: &str) -> bool {
        let (exact_key, category_key) = tool_permission_keys(tool_name);
        [&self.config.global, self.mode_ruleset(mode)]
            .into_iter()
            .flat_map(|ruleset| [exact_key, category_key, "*"].map(|key| ruleset.entries.get(key)))
            .flatten()
            .flatten()
            .any(|(pattern, action)| *action != PermissionAction::Allow && !is_catch_all(pattern))
    }

    /// 本会话的放行是否覆盖了一条命令行里每一处需要询问的地方
    fn grants_cover(
        &self,
        mode: AgentMode,
        tool_name: &str,
        command: &str,
        verdict: &ShellVerdict,
    ) -> bool {
        let command = GrantScope::Exact(command.trim().to_string());
        let mut asks = verdict.asks.iter();
        self.grants(mode, tool_name, "")
            .any(|grant| grant.scope == command)
            || (!verdict.asks_whole && asks.all(|asked| self.granted(mode, tool_name, asked)))
    }

    /// 本会话的放行是否覆盖了这个目标，并放宽了要求询问它的每一条规则
    fn granted(&self, mode: AgentMode, tool_name: &str, spellings: &[String]) -> bool {
        let path_mode = is_path_tool(tool_name);
        let covers = |grant: &&SessionGrant| match &grant.scope {
            GrantScope::Exact(text) => spellings.contains(text),
            GrantScope::Pattern(pattern) => matches_any(pattern, spellings, path_mode),
        };
        let grants = self.grants(
            mode,
            tool_name,
            spellings.first().map_or("", String::as_str),
        );
        let grants: Vec<_> = grants.filter(covers).collect();
        let relaxed =
            |rule: &AskingRule<'_>| grants.iter().any(|grant| grant.relaxes(rule, path_mode));
        !grants.is_empty()
            && self
                .asking_rules(mode, tool_name, spellings)
                .iter()
                .all(relaxed)
    }

    /// 命中这个目标的全部生效询问规则，不只是胜出的那条；分模式有规则命中时覆盖全局规则，
    /// 由内置默认要求询问时为空
    fn asking_rules(
        &self,
        mode: AgentMode,
        tool_name: &str,
        spellings: &[String],
    ) -> Vec<AskingRule<'_>> {
        let path_mode = is_path_tool(tool_name);
        // 与 `judge` 一致：分模式规则集有任意规则命中时整体取代全局规则
        let ruleset = match eval_ruleset(self.mode_ruleset(mode), tool_name, spellings, path_mode) {
            Some(_) => self.mode_ruleset(mode),
            None => &self.config.global,
        };
        let (exact_key, category_key) = tool_permission_keys(tool_name);
        let target = spellings.first().map_or("", String::as_str);
        let memory_key = (path_mode && is_memory_target(target)).then_some("memory");
        let keys = [
            Some(exact_key),
            Some(category_key).filter(|key| *key != exact_key),
            Some("*"),
        ];
        let mut found = Vec::new();
        for key in memory_key.into_iter().chain(keys.into_iter().flatten()) {
            let matching: Vec<_> = ruleset
                .entries
                .get(key)
                .into_iter()
                .flatten()
                .filter(|(pattern, _)| matches_any(pattern, spellings, path_mode))
                .collect();
            let best_allow = matching
                .iter()
                .filter(|(_, action)| *action == PermissionAction::Allow)
                .map(|(pattern, _)| pattern_rank(pattern))
                .max();
            for (pattern, action) in matching {
                if *action == PermissionAction::Ask
                    && best_allow.is_none_or(|allow| pattern_rank(pattern) >= allow)
                {
                    found.push(AskingRule {
                        key,
                        names_tool: key == exact_key,
                        pattern,
                    });
                }
            }
        }
        found
    }

    fn grants(
        &self,
        mode: AgentMode,
        tool_name: &str,
        target: &str,
    ) -> impl Iterator<Item = &SessionGrant> {
        let keys = grant_keys(tool_name, target);
        self.session_grants
            .iter()
            .filter(move |grant| grant.mode == mode && keys.contains(&grant.key))
    }
}

/// 一条 Shell 命令行的裁决
struct ShellVerdict {
    action: PermissionAction,
    /// 需要用户同意的各条命令，每条带几种写法；本会话的放行须逐条覆盖
    asks: Vec<Vec<String>>,
    /// 需要询问的是命令行整体，只有放行过完全相同的一条才算数
    asks_whole: bool,
}

impl ShellVerdict {
    fn ask_whole(&mut self, action: PermissionAction) {
        self.action = self.action.strictest(action);
        self.asks_whole |= action == PermissionAction::Ask;
    }
}

fn normalize_target(tool_name: &str, target: &str) -> String {
    match is_path_tool(tool_name) {
        true => normalize_rel_path(target),
        false => target.trim().to_string(),
    }
}

/// 判断规整后的工作区相对路径是否属于 Plan 模式专用计划文档（`.happycode/plans/*.md`）
pub fn is_plan_file_path(rel_path: &str) -> bool {
    let norm = normalize_rel_path(rel_path);
    let Some(rest) = norm.strip_prefix(".happycode/plans/") else {
        return false;
    };
    if rest.is_empty() || rest.contains('/') {
        return false;
    }
    let Some(stem) = rest.strip_suffix(".md") else {
        return false;
    };
    !stem.is_empty() && stem != "." && stem != ".."
}

/// 将路径规整为 `/` 分隔、无前导 `./` 的相对路径字符串
pub fn normalize_rel_path(raw: &str) -> String {
    let replaced = raw.trim().replace('\\', "/");
    let mut trimmed = replaced.as_str();
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }
    trimmed.to_string()
}

/// 判断规整后的虚拟目标是否指向项目记忆或外部兼容记忆
pub fn is_memory_target(target: &str) -> bool {
    let norm = normalize_rel_path(target);
    norm == "@memory"
        || norm.starts_with(MEMORY_TARGET_PREFIX)
        || norm == "@memory-ext"
        || norm.starts_with(MEMORY_EXT_TARGET_PREFIX)
}

/// 判断规整后的虚拟目标是否指向主项目可写记忆文件（`@memory/*.md`）
pub fn is_writable_memory_target(target: &str) -> bool {
    let norm = normalize_rel_path(target);
    let Some(rest) = norm.strip_prefix(MEMORY_TARGET_PREFIX) else {
        return false;
    };
    !rest.is_empty() && rest.ends_with(".md")
}

/// 判断规整后的目标路径是否被允许在逻辑写隔离白名单 `owned_paths` 下写入。
/// 所有工作区写路径（含 `@memory/`）均受 `owned_paths` 严格约束。
fn is_owned_write_target(owned_paths: &[String], normalized_target: &str) -> bool {
    let Some(clean_target) = clean_rel_target(normalized_target) else {
        return false;
    };
    owned_paths.iter().any(|raw_pat| {
        let pat = raw_pat.trim_end_matches('/');
        if pat.is_empty() {
            return false;
        }
        if pat == "." {
            return true;
        }
        clean_target == pat
            || clean_target
                .strip_prefix(pat)
                .is_some_and(|rest| rest.starts_with('/'))
            || wildcard_match_path(pat, &clean_target)
    })
}

/// 规整相对路径用于隔离比对；若为绝对路径或包含 `..` 穿越段则返回 `None`
fn clean_rel_target(raw: &str) -> Option<String> {
    if raw.is_empty() || raw.starts_with('/') {
        return None;
    }
    let mut parts = Vec::new();
    for seg in raw.split('/') {
        match seg {
            "" | "." => continue,
            ".." => return None,
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

/// Plan 模式默认放行的只读子代理角色列表
const DEFAULT_READ_ONLY_ROLES: [&str; 3] = ["research", "architect", "reviewer"];

fn default_read_only_roles() -> BTreeSet<String> {
    DEFAULT_READ_ONLY_ROLES
        .iter()
        .map(|role| (*role).to_string())
        .collect()
}

/// 判断子代理角色是否属于 Plan 模式默认放行的只读角色
pub fn is_read_only_subagent_role(role: &str) -> bool {
    let lower = role.trim().to_ascii_lowercase();
    DEFAULT_READ_ONLY_ROLES.contains(&lower.as_str())
}

/// 返回工具的 `(精确键, 类别键)` 映射
pub fn tool_permission_keys(tool_name: &str) -> (&'static str, &'static str) {
    match tool_name {
        "list_dir" => ("list_dir", "read"),
        "read_file" => ("read_file", "read"),
        "find_files" => ("find_files", "read"),
        "grep" => ("grep", "read"),
        "bg_status" => ("bg_status", "read"),
        "load_skill" => ("load_skill", "read"),
        "mcp_list_tools" => ("mcp_list_tools", "read"),
        "mcp_tool_schema" => ("mcp_tool_schema", "read"),
        "mcp_call" => ("mcp_call", "mcp"),
        "write_file" => ("write_file", "edit"),
        "edit_file" => ("edit_file", "edit"),
        "bash" => ("bash", "bash"),
        "bash_bg" => ("bash_bg", "bash"),
        "bg_kill" => ("bg_kill", "bg_kill"),
        "spawn_subagent" => ("task", "task"),
        "dispatch_tasks" => ("dispatch_tasks", "task"),
        _ => ("unknown", "unknown"),
    }
}

/// 放行可以记在哪些键下，由宽到窄；前台与后台命令分别放行，记忆目录不随其他文件放行
fn grant_keys(tool_name: &str, target: &str) -> Vec<&'static str> {
    let (exact_key, category_key) = tool_permission_keys(tool_name);
    if is_path_tool(tool_name) && is_memory_target(target) {
        return vec!["memory"];
    }
    if is_bash_tool(tool_name) || exact_key == category_key {
        vec![exact_key]
    } else {
        vec![category_key, exact_key]
    }
}

fn is_path_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "list_dir" | "read_file" | "find_files" | "grep" | "write_file" | "edit_file"
    )
}

fn is_bash_tool(tool_name: &str) -> bool {
    matches!(tool_name, "bash" | "bash_bg")
}

/// 内置模式默认策略（不依赖配置文件）
fn builtin_default(mode: AgentMode, tool_name: &str, target: &str) -> PermissionAction {
    match mode {
        AgentMode::Build => PermissionAction::Allow,
        AgentMode::Plan => match tool_name {
            name if is_read_only_tool_name(name) => PermissionAction::Allow,
            "mcp_call" => PermissionAction::Ask,
            "write_file" | "edit_file" => {
                if is_plan_file_path(target) || is_writable_memory_target(target) {
                    PermissionAction::Allow
                } else {
                    PermissionAction::Deny
                }
            }
            "bash" | "bg_kill" => PermissionAction::Ask,
            "bash_bg" | "dispatch_tasks" => PermissionAction::Deny,
            // Plan 模式 spawn_subagent 默认动作由 evaluate_single_static_with_role 按真实只读属性/动态集合裁决
            "spawn_subagent" => PermissionAction::Deny,
            _ => PermissionAction::Deny,
        },
    }
}

/// 一层或几层规则的裁决
#[derive(Debug, Clone, Copy)]
struct Verdict<'a> {
    action: PermissionAction,
    /// 胜出规则的具体程度与写法；由内置默认得出时没有写法
    rank: MatchRank,
    pattern: Option<&'a str>,
    /// 只看写明这个工具名的规则（不看类别与 `*`）会得出的动作
    named: Option<PermissionAction>,
}

impl Verdict<'_> {
    fn unspecific(action: PermissionAction) -> Self {
        Self {
            action,
            rank: pattern_rank("*"),
            pattern: None,
            named: None,
        }
    }

    /// 与另一个动作取更严格的
    fn tightened(self, other: PermissionAction) -> Self {
        Self {
            action: self.action.strictest(other),
            ..self
        }
    }
}

/// 在单层规则集中裁决：写法最具体的规则胜出（同样具体时取更严格的）；
/// 但针对更具体的键（工具名 > 类别 > `*`）的规则若更严格，不会被它放宽
fn eval_ruleset<'a>(
    ruleset: &'a PermissionRuleset,
    tool_name: &str,
    spellings: &[String],
    path_mode: bool,
) -> Option<Verdict<'a>> {
    let target = spellings.first().map_or("", String::as_str);
    let (exact_key, category_key) = tool_permission_keys(tool_name);
    let memory_key = (is_path_tool(tool_name) && is_memory_target(target)).then_some("memory");
    // 由具体到宽泛：记忆目标优先匹配 memory，再回退到具体工具名 > 类别 > `*`
    let keys = [
        memory_key,
        Some(exact_key),
        Some(category_key).filter(|key| *key != exact_key),
        Some("*"),
    ];
    let mut stricter_keys: Option<PermissionAction> = None;
    let mut winner: Option<Verdict<'a>> = None;
    let mut named = None;
    for key in keys.into_iter().flatten() {
        let rules = ruleset.entries.get(key).into_iter().flatten();
        let best = rules
            .filter(|(pattern, _)| matches_any(pattern, spellings, path_mode))
            .map(|(pattern, action)| Verdict {
                action: *action,
                rank: pattern_rank(pattern),
                pattern: Some(pattern.as_str()),
                named: None,
            })
            .max_by_key(|rule| (rule.rank, rule.action.severity()));
        let Some(rule) = best else {
            continue;
        };
        let action = rule.action;
        if key == exact_key {
            named = Some(action);
        }
        // 同样具体时，先看到的键更具体，保持不变
        if winner.is_none_or(|best| rule.rank > best.rank) {
            winner = Some(stricter_keys.map_or(rule, |other| rule.tightened(other)));
        }
        stricter_keys = Some(stricter_keys.map_or(action, |other| other.strictest(action)));
    }
    winner.map(|winner| Verdict { named, ..winner })
}

fn matches_any(pattern: &str, spellings: &[String], path_mode: bool) -> bool {
    spellings.iter().any(|spelling| match path_mode {
        true => wildcard_match_path(pattern, spelling),
        false => wildcard_match_cmd(pattern, spelling),
    })
}

/// 规则写法的具体程度，按字段顺序比较
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MatchRank {
    /// 非通配规则优先于 `"*"` 兜底规则
    is_specific: bool,
    /// 完全字面量（无 `*` / `?`）优先于通配符模式
    is_exact: bool,
    /// 字面量字符数越多越具体（如 `git push --force *` > `git push *` > `git *`）
    literal_chars: usize,
}

fn is_catch_all(pattern: &str) -> bool {
    matches!(pattern.trim(), "*" | "**")
}

fn pattern_rank(pattern: &str) -> MatchRank {
    let pattern = pattern.trim();
    // 开头的 `**/` 只表示任意目录，其中的 `/` 不增加具体程度
    let counted = pattern.strip_prefix("**/").unwrap_or(pattern);
    MatchRank {
        is_specific: !is_catch_all(pattern),
        is_exact: !pattern.contains(['*', '?']),
        literal_chars: counted.chars().filter(|&c| c != '*' && c != '?').count(),
    }
}

fn candidate_non_deny_patterns(ruleset: &PermissionRuleset, tool_name: &str) -> Vec<String> {
    let (exact_key, category_key) = tool_permission_keys(tool_name);
    let mut out = Vec::new();
    let keys: &[&str] = if is_path_tool(tool_name) {
        &[exact_key, category_key, "memory", "*"]
    } else {
        &[exact_key, category_key, "*"]
    };
    for key in keys {
        if let Some(rules) = ruleset.entries.get(*key) {
            for (pattern, action) in rules {
                if *action != PermissionAction::Deny {
                    out.push(pattern.clone());
                }
            }
        }
    }
    out
}

/// 保守判断某条 `owned_paths` 规则是否可能匹配 `PLAN_GLOB_PATTERN`（`.happycode/plans/*.md`）。
/// 宁可返回 `true` 保留工具交由 `evaluate` 精确裁决，也不因探针样本不足而误隐藏工具。
fn owned_pattern_may_match_plan(raw_pat: &str) -> bool {
    let trimmed = raw_pat.trim_end_matches('/');
    if trimmed.is_empty() {
        return false;
    }
    if trimmed == "." || trimmed == "*" || trimmed == "**" {
        return true;
    }
    if is_plan_file_path(trimmed) {
        return true;
    }
    if !trimmed.contains(['*', '?']) {
        let dir_glob = format!("{trimmed}/**");
        return path_globs_may_intersect(&dir_glob, PLAN_GLOB_PATTERN);
    }
    path_globs_may_intersect(trimmed, PLAN_GLOB_PATTERN)
}

/// 判断两个路径通配模式是否存在某个共同匹配的字符串（`path_mode = true`，单 `*`/`?` 不跨 `/`）
fn path_globs_may_intersect(a: &str, b: &str) -> bool {
    let a_vars = expand_path_glob_variants(a);
    let b_vars = expand_path_glob_variants(b);
    a_vars
        .iter()
        .any(|va| b_vars.iter().any(|vb| wildcard_intersect_dp(va, vb)))
}

fn expand_path_glob_variants(pattern: &str) -> Vec<String> {
    let norm = normalize_rel_path(pattern);
    let mut variants = vec![norm.clone()];
    let mut idx = 0;
    while idx < variants.len() && variants.len() < 16 {
        let cur = variants[idx].clone();
        idx += 1;
        if let Some(pos) = cur.find("/**/") {
            let collapsed = format!("{}/{}", &cur[..pos], &cur[pos + 4..]);
            if !variants.contains(&collapsed) {
                variants.push(collapsed);
            }
        }
        if let Some(rest) = cur.strip_prefix("**/") {
            let stripped = rest.to_string();
            if !variants.contains(&stripped) {
                variants.push(stripped);
            }
        }
    }
    variants
}

fn wildcard_intersect_dp(pat_a: &str, pat_b: &str) -> bool {
    #[derive(Clone, Copy)]
    enum Tok {
        Lit(char),
        AnyNonSlash,
        Star,
        DoubleStar,
    }

    fn tokenize(pat: &str) -> Vec<Tok> {
        let chars: Vec<char> = pat.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            match chars[i] {
                '*' => {
                    if i + 1 < chars.len() && chars[i + 1] == '*' {
                        out.push(Tok::DoubleStar);
                        while i < chars.len() && chars[i] == '*' {
                            i += 1;
                        }
                    } else {
                        out.push(Tok::Star);
                        i += 1;
                    }
                }
                '?' => {
                    out.push(Tok::AnyNonSlash);
                    i += 1;
                }
                c => {
                    out.push(Tok::Lit(c));
                    i += 1;
                }
            }
        }
        out
    }

    fn step_tokens(a: Tok, b: Tok) -> bool {
        match (a, b) {
            (Tok::DoubleStar, _) | (_, Tok::DoubleStar) => true,
            (Tok::Lit('/'), Tok::Lit('/')) => true,
            (Tok::Lit('/'), _) | (_, Tok::Lit('/')) => false,
            (Tok::Lit(x), Tok::Lit(y)) => x == y,
            _ => true,
        }
    }

    fn advances_on_consume(t: Tok, idx: usize) -> usize {
        match t {
            Tok::Star | Tok::DoubleStar => idx,
            Tok::Lit(_) | Tok::AnyNonSlash => idx + 1,
        }
    }

    fn is_nullable(t: Tok) -> bool {
        matches!(t, Tok::Star | Tok::DoubleStar)
    }

    let a = tokenize(pat_a);
    let b = tokenize(pat_b);
    let m = a.len();
    let n = b.len();
    let mut visited = vec![false; (m + 1) * (n + 1)];
    let mut stack = vec![(0usize, 0usize)];
    visited[0] = true;

    while let Some((i, j)) = stack.pop() {
        if i == m && j == n {
            return true;
        }
        let mut push = |ni: usize, nj: usize| {
            let key = ni * (n + 1) + nj;
            if !visited[key] {
                visited[key] = true;
                stack.push((ni, nj));
            }
        };
        if i < m && is_nullable(a[i]) {
            push(i + 1, j);
        }
        if j < n && is_nullable(b[j]) {
            push(i, j + 1);
        }
        if i < m && j < n && step_tokens(a[i], b[j]) {
            push(advances_on_consume(a[i], i), advances_on_consume(b[j], j));
        }
    }
    false
}

fn instantiate_path_probes(pattern: &str) -> Vec<String> {
    let mut probes = vec![instantiate_pattern_probe(pattern, true)];
    if pattern.contains("/**/") {
        probes.push(instantiate_pattern_probe(
            &pattern.replace("/**/", "/"),
            true,
        ));
    }
    if !pattern.contains(['*', '?']) {
        let trimmed = pattern.trim_end_matches('/');
        if trimmed == "." {
            probes.push("__probe__.md".to_string());
            probes.push("__probe__.rs".to_string());
        } else if !trimmed.is_empty() {
            probes.push(format!("{trimmed}/__probe__.md"));
            probes.push(format!("{trimmed}/__probe__.rs"));
        }
    }
    probes
}

fn instantiate_pattern_probe(pattern: &str, path_mode: bool) -> String {
    if pattern == "*" {
        return if path_mode {
            "__probe__.txt".to_string()
        } else {
            "__probe__".to_string()
        };
    }
    let mut probe = pattern.replace("**", "dir/sub");
    if let Some(prefix) = probe.strip_suffix(" *") {
        probe = prefix.to_string();
    }
    probe = probe.replace(['*', '?'], "x");
    probe
}

fn describe_category_summary(
    engine: &PermissionEngine,
    mode: AgentMode,
    tool_name: &str,
    probe: &str,
) -> String {
    let default_action = engine.evaluate(mode, tool_name, probe).as_str();
    let mut extras = Vec::new();
    for ruleset in [engine.mode_ruleset(mode), &engine.config.global] {
        if let Some(rules) = ruleset.entries.get(tool_name) {
            for (pat, _) in rules {
                if pat == "*" {
                    continue;
                }
                let actual = engine
                    .evaluate(mode, tool_name, &instantiate_pattern_probe(pat, false))
                    .as_str();
                if actual != default_action {
                    let entry = format!("{pat} → {actual}");
                    if !extras.contains(&entry) {
                        extras.push(entry);
                    }
                }
            }
        }
    }
    if extras.is_empty() {
        default_action.to_string()
    } else {
        format!("{default_action}（{}）", extras.join("，"))
    }
}

/// 命令/角色通配符匹配（`*` 匹配任意字符序列，支持 OpenCode 的尾部 `" *"` 参数可选约定）
pub fn wildcard_match_cmd(pattern: &str, text: &str) -> bool {
    let pat = pattern.trim();
    let txt = text.trim();
    if pat == "*" {
        return true;
    }
    // OpenCode 惯例："git status *" 同时匹配 "git status" 与 "git status -sb"，不匹配 "git statusfoo"
    if let Some(prefix) = pat.strip_suffix(" *")
        && !prefix.is_empty()
    {
        if wildcard_dp(prefix, txt, false) {
            return true;
        }
        let with_space = format!("{prefix} *");
        return wildcard_dp(&with_space, txt, false);
    }
    wildcard_dp(pat, txt, false)
}

/// 路径通配符匹配（统一 `/` 分隔；`*` 不跨 `/`，`**` 跨 `/`，裸 `*` 匹配全部路径）
pub fn wildcard_match_path(pattern: &str, path: &str) -> bool {
    let pat = normalize_rel_path(pattern);
    let txt = normalize_rel_path(path);
    if pat == "*" || pat == "**" {
        return true;
    }
    // 支持 "src/**/*.rs" 同时匹配 "src/main.rs"（0 层子目录）和 "src/a/b.rs"
    if pat.contains("/**/") {
        let collapsed = pat.replace("/**/", "/");
        if wildcard_match_path(&collapsed, &txt) {
            return true;
        }
    }
    if let Some(rest) = pat.strip_prefix("**/")
        && wildcard_match_path(rest, &txt)
    {
        return true;
    }
    wildcard_dp(&pat, &txt, true)
}

/// 线性空间 DP 通配符匹配；`path_mode = true` 时单 `*` 和 `?` 不匹配 `/`
fn wildcard_dp(pattern: &str, text: &str, path_mode: bool) -> bool {
    #[derive(Clone, Copy)]
    enum Token {
        Literal(char),
        AnySingle,
        Star,
        DoubleStar,
    }

    let mut tokens = Vec::new();
    let pchars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i < pchars.len() {
        match pchars[i] {
            '*' => {
                if path_mode && i + 1 < pchars.len() && pchars[i + 1] == '*' {
                    tokens.push(Token::DoubleStar);
                    while i < pchars.len() && pchars[i] == '*' {
                        i += 1;
                    }
                } else {
                    tokens.push(Token::Star);
                    i += 1;
                }
            }
            '?' => {
                tokens.push(Token::AnySingle);
                i += 1;
            }
            c => {
                tokens.push(Token::Literal(c));
                i += 1;
            }
        }
    }

    let tchars: Vec<char> = text.chars().collect();
    let n = tchars.len();
    let mut prev = vec![false; n + 1];
    let mut curr = vec![false; n + 1];
    prev[0] = true;

    for token in tokens {
        curr.fill(false);
        match token {
            Token::DoubleStar => {
                let mut seen = false;
                for j in 0..=n {
                    if prev[j] {
                        seen = true;
                    }
                    curr[j] = seen;
                }
            }
            Token::Star => {
                for j in 0..=n {
                    if prev[j] || (j > 0 && curr[j - 1] && (!path_mode || tchars[j - 1] != '/')) {
                        curr[j] = true;
                    }
                }
            }
            Token::AnySingle => {
                for j in 1..=n {
                    if prev[j - 1] && (!path_mode || tchars[j - 1] != '/') {
                        curr[j] = true;
                    }
                }
            }
            Token::Literal(c) => {
                for j in 1..=n {
                    if prev[j - 1] && tchars[j - 1] == c {
                        curr[j] = true;
                    }
                }
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[n]
}

/// 子命令决定要做什么的命令行工具：按「命令 + 子命令」放行
const SUBCOMMAND_TOOLS: [&str; 17] = [
    "git",
    "cargo",
    "rustup",
    "npm",
    "pnpm",
    "yarn",
    "bun",
    "go",
    "docker",
    "kubectl",
    "gh",
    "pip",
    "pip3",
    "uv",
    "brew",
    "systemctl",
    "mise",
];
/// 只说明对象、不说明动作的子命令：再加一个词才能判断后果，如 `git stash list`
const SUBCOMMAND_GROUPS: [&str; 14] = [
    "stash",
    "remote",
    "worktree",
    "submodule",
    "compose",
    "container",
    "image",
    "pr",
    "issue",
    "repo",
    "release",
    "workflow",
    "pip",
    "services",
];
/// 做什么完全取决于后面参数的子命令：只放行原样的一条
const OPEN_ENDED_SUBCOMMANDS: [&str; 13] = [
    "foreach",
    "run",
    "exec",
    "x",
    "dlx",
    "config",
    "api",
    "bisect",
    "rebase",
    "filter-branch",
    "tool",
    "alias",
    "extension",
];
/// 参数不会让它写文件或运行别的程序的命令：可以按命令名放行
const HARMLESS_TOOLS: [&str; 14] = [
    "ls", "cat", "head", "tail", "wc", "echo", "printf", "pwd", "stat", "file", "which", "du",
    "df", "grep",
];

/// 简单命令开头的几个词足以判断后果；`None` 表示只能看整条命令
fn telling_words(words: &[String]) -> Option<usize> {
    let word = |at: usize| words.get(at).map(String::as_str);
    let is_name = |word: &str| {
        word.starts_with(|ch: char| ch.is_ascii_alphanumeric())
            && word
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | ':'))
    };
    let tool = word(0)?;
    if HARMLESS_TOOLS.contains(&tool) {
        return Some(1);
    }
    let action = word(1).filter(|word| SUBCOMMAND_TOOLS.contains(&tool) && is_name(word))?;
    let count = match (tool, action) {
        // 运行的是项目自己的程序或脚本
        ("cargo", "run") => 2,
        ("npm" | "pnpm" | "yarn" | "bun", "run") => 3,
        _ if OPEN_ENDED_SUBCOMMANDS.contains(&action) => return None,
        _ if word(2).is_some_and(|word| OPEN_ENDED_SUBCOMMANDS.contains(&word)) => return None,
        _ if SUBCOMMAND_GROUPS.contains(&action) => 3,
        _ => 2,
    };
    words[..count.min(words.len())]
        .iter()
        .all(|word| is_name(word))
        .then_some(count)
        .filter(|count| *count <= words.len())
}

/// 审批时「本会话放行」的范围。只有能从命令名判断后果的简单命令才放行一类，其余仅放行这一条：
/// `find` 可以带 `-delete`，解释器与带路径的程序可以做任何事
fn suggest_bash_grant(command: &str) -> GrantScope {
    let command = command.trim();
    let exact = || GrantScope::Exact(command.to_string());
    let script = Script::parse(command);
    let [invocation] = script.commands.as_slice() else {
        return exact();
    };
    match telling_words(invocation.words()) {
        Some(count) if script.plain => {
            GrantScope::Pattern(format!("{} *", invocation.words()[..count].join(" ")))
        }
        _ => exact(),
    }
}

/// 校验并归一化 `[permission]` 中允许的工具/类别键名
fn normalize_rule_key(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "*" => Some("*"),
        "read" => Some("read"),
        "list_dir" => Some("list_dir"),
        "read_file" => Some("read_file"),
        "find_files" => Some("find_files"),
        "grep" => Some("grep"),
        "bg_status" => Some("bg_status"),
        "load_skill" => Some("load_skill"),
        "mcp_list_tools" => Some("mcp_list_tools"),
        "mcp_tool_schema" => Some("mcp_tool_schema"),
        "mcp" => Some("mcp"),
        "mcp_call" => Some("mcp_call"),
        "edit" => Some("edit"),
        "write_file" => Some("write_file"),
        "edit_file" => Some("edit_file"),
        "memory" => Some("memory"),
        "bash" => Some("bash"),
        "bash_bg" => Some("bash_bg"),
        "bg_kill" => Some("bg_kill"),
        "task" | "subagent" | "spawn_subagent" => Some("task"),
        "dispatch_tasks" => Some("dispatch_tasks"),
        _ => None,
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawRuleSpec {
    Action(PermissionAction),
    Patterns(BTreeMap<String, PermissionAction>),
}

impl RawRuleSpec {
    fn insert_into(self, key: &str, ruleset: &mut PermissionRuleset) -> Result<(), String> {
        match self {
            Self::Action(action) => {
                ruleset.insert(key.to_string(), "*".to_string(), action);
            }
            Self::Patterns(map) => {
                if map.is_empty() {
                    return Err(format!("权限规则 `{key}` 不能为空表"));
                }
                for (pattern, action) in map {
                    let trimmed = pattern.trim();
                    if trimmed.is_empty() {
                        return Err(format!("权限规则 `{key}` 包含空匹配模式"));
                    }
                    ruleset.insert(key.to_string(), trimmed.to_string(), action);
                }
            }
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for PermissionRuleset {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RulesetVisitor;

        impl<'de> Visitor<'de> for RulesetVisitor {
            type Value = PermissionRuleset;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "权限规则映射表（键为工具类别或工具名，值为 allow/ask/deny 或模式映射表）",
                )
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut ruleset = PermissionRuleset::default();
                while let Some(raw_key) = map.next_key::<String>()? {
                    let Some(key) = normalize_rule_key(&raw_key) else {
                        return Err(de::Error::custom(format!(
                            "未知的权限键 `{raw_key}`，可选：*、read、edit、bash、bash_bg、bg_kill、mcp、task（或具体工具名）"
                        )));
                    };
                    let spec: RawRuleSpec = map.next_value()?;
                    spec.insert_into(key, &mut ruleset)
                        .map_err(de::Error::custom)?;
                }
                Ok(ruleset)
            }
        }

        deserializer.deserialize_map(RulesetVisitor)
    }
}

impl<'de> Deserialize<'de> for PermissionConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ConfigVisitor;

        impl<'de> Visitor<'de> for ConfigVisitor {
            type Value = PermissionConfig;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("[permission] 配置表（可含工具规则以及 build / plan 分模式子表）")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut cfg = PermissionConfig::default();
                while let Some(raw_key) = map.next_key::<String>()? {
                    match raw_key.trim().to_ascii_lowercase().as_str() {
                        "build" => {
                            let ruleset: PermissionRuleset = map.next_value()?;
                            for (k, list) in ruleset.entries {
                                for (pat, act) in list {
                                    cfg.build.insert(k.clone(), pat, act);
                                }
                            }
                        }
                        "plan" => {
                            let ruleset: PermissionRuleset = map.next_value()?;
                            for (k, list) in ruleset.entries {
                                for (pat, act) in list {
                                    cfg.plan.insert(k.clone(), pat, act);
                                }
                            }
                        }
                        _ => {
                            let Some(key) = normalize_rule_key(&raw_key) else {
                                return Err(de::Error::custom(format!(
                                    "未知的权限键 `{raw_key}`，可选：*、read、edit、bash、bash_bg、bg_kill、mcp、task、build、plan（或具体工具名）"
                                )));
                            };
                            let spec: RawRuleSpec = map.next_value()?;
                            spec.insert_into(key, &mut cfg.global)
                                .map_err(de::Error::custom)?;
                        }
                    }
                }
                Ok(cfg)
            }
        }

        deserializer.deserialize_map(ConfigVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct Wrapper {
        #[serde(default)]
        permission: PermissionConfig,
    }

    #[test]
    fn agent_mode_parses_only_build_and_plan_and_toggles() {
        assert_eq!(AgentMode::parse("build"), Some(AgentMode::Build));
        assert_eq!(AgentMode::parse(" PLAN "), Some(AgentMode::Plan));
        assert_eq!(AgentMode::parse("auto"), None);
        assert_eq!(AgentMode::parse("ask"), None);
        assert_eq!(AgentMode::Build.as_str(), "build");
        assert_eq!(AgentMode::Plan.as_str(), "plan");
        assert_eq!(AgentMode::Build.toggle(), AgentMode::Plan);
        assert_eq!(AgentMode::Plan.toggle(), AgentMode::Build);
    }

    #[test]
    fn default_build_and_plan_policies_match_opencode_contract() {
        let engine = PermissionEngine::default();

        // Build 模式默认全部放行
        assert_eq!(
            engine.evaluate(AgentMode::Build, "write_file", "src/main.rs"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "cargo test && cargo clippy"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash_bg", "cargo watch"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "spawn_subagent", "worker"),
            PermissionAction::Allow
        );

        // Plan 模式：只读放行、仅允许写 .happycode/plans/*.md、bash 审批、bash_bg 禁止、仅 research 子代理
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "read_file", "src/main.rs"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "write_file", ".happycode/plans/auth.md"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "edit_file", "./.happycode/plans/auth.md"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(
                AgentMode::Plan,
                "write_file",
                ".happycode/plans/sub/auth.md"
            ),
            PermissionAction::Deny
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "write_file", ".happycode/plans/notes.txt"),
            PermissionAction::Deny
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "write_file", "src/main.rs"),
            PermissionAction::Deny
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bash", "git status"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bash_bg", "npm run dev"),
            PermissionAction::Deny
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bg_kill", "bg_1"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "spawn_subagent", "research"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "spawn_subagent", "worker"),
            PermissionAction::Deny
        );

        assert!(!engine.is_tool_totally_denied(AgentMode::Plan, "write_file"));
        assert!(!engine.is_tool_totally_denied(AgentMode::Plan, "bash"));
        assert!(engine.is_tool_totally_denied(AgentMode::Plan, "bash_bg"));
    }

    #[test]
    fn toml_rules_support_wildcards_precedence_and_mode_overrides() {
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission]
            edit = "allow"

            [permission.bash]
            "*" = "ask"
            "git status *" = "allow"
            "git diff *" = "allow"
            "rm *" = "deny"

            [permission.plan.bash]
            "git status *" = "allow"

            [permission.build]
            edit = "ask"
            "#,
        )
        .unwrap();

        let engine = PermissionEngine::new(parsed.permission);

        // Build 模式：全局 + build 覆盖
        assert_eq!(
            engine.evaluate(AgentMode::Build, "edit_file", "src/main.rs"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status -sb"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git statusfoo"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "cargo build"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "rm -rf target"),
            PermissionAction::Deny
        );
        // bash_bg 同样受 bash 类别的 deny 约束
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash_bg", "rm -rf target"),
            PermissionAction::Deny
        );

        // Plan 模式：全局 edit = "allow" 不可破坏源码保护；全局 rm * = "deny" 仍严格生效；
        // [permission.plan.bash] 放行 git status *，但未列出的 git diff 仍维持 ask
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "edit_file", "src/main.rs"),
            PermissionAction::Deny
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "edit_file", ".happycode/plans/design.md"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bash", "git status -s"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bash", "git diff"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bash", "rm -rf tmp"),
            PermissionAction::Deny
        );
    }

    #[test]
    fn compound_bash_commands_and_redirects_cannot_bypass_allowlist() {
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission.bash]
            "*" = "ask"
            "git status *" = "allow"
            "git diff *" = "allow"
            "rm *" = "deny"
            "#,
        )
        .unwrap();
        let engine = PermissionEngine::new(parsed.permission);

        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status && git diff --stat"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status 2>&1"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status && cargo build"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status && rm -rf src"),
            PermissionAction::Deny
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status > src/main.rs"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status $(whoami)"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status \"$(whoami)\""),
            PermissionAction::Ask
        );
    }

    #[test]
    fn session_grants_allow_matching_asks_without_bypassing_deny() {
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission.bash]
            "*" = "ask"
            "cargo publish *" = "deny"
            "#,
        )
        .unwrap();
        let mut engine = PermissionEngine::new(parsed.permission);

        assert_eq!(
            engine.suggest_session_grant(AgentMode::Build, "bash", "cargo test --lib"),
            ("bash", GrantScope::Pattern("cargo test *".to_string()))
        );
        // 高危命令与复合命令仅建议精确模式
        assert_eq!(
            engine.suggest_session_grant(AgentMode::Build, "bash", "rm -f tmp.txt"),
            ("bash", GrantScope::Exact("rm -f tmp.txt".to_string()))
        );
        assert_eq!(
            engine.suggest_session_grant(AgentMode::Build, "bash", "git status && ls"),
            ("bash", GrantScope::Exact("git status && ls".to_string()))
        );

        engine.grant_session(
            AgentMode::Build,
            "bash",
            GrantScope::Pattern("cargo *".into()),
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "cargo test --lib"),
            PermissionAction::Allow
        );
        // 会话放行不可绕过静态 deny，也不跨模式泄漏到 plan
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "cargo publish --dry-run"),
            PermissionAction::Deny
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bash", "cargo test --lib"),
            PermissionAction::Ask
        );

        engine.clear_session_grants();
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "cargo test --lib"),
            PermissionAction::Ask
        );
    }

    fn engine(rules: &str) -> PermissionEngine {
        PermissionEngine::new(toml::from_str(rules).unwrap())
    }

    #[test]
    fn a_denied_command_is_caught_however_it_is_run() {
        let engine = engine("[bash]\n\"rm *\" = \"deny\"\n");
        let check = |command| engine.evaluate(AgentMode::Build, "bash", command);
        for run in [
            "rm x",
            "(rm x)",
            "X=1 rm x",
            "/bin/rm x",
            "$(rm x)",
            "echo $(rm x)",
            "rm\tx",
            "'rm' x",
            "sudo rm x",
            "ls | xargs rm",
            "find . -exec rm {} \\;",
            "sh -c 'rm x'",
            "git status # it's\nrm x",
        ] {
            assert_eq!(check(run), PermissionAction::Deny, "{run}");
        }
        // 无法确定运行什么时询问，其余照常放行
        for unknown in ["$CMD x", "eval \"$X\"", "/bin/r? x"] {
            assert_eq!(check(unknown), PermissionAction::Ask, "{unknown}");
        }
        for fine in [
            "ls",
            "echo rm x",
            "cargo build > log",
            "for f in *; do echo $f; done",
            "npm run rm",
        ] {
            assert_eq!(check(fine), PermissionAction::Allow, "{fine}");
        }
        // 没有具体的禁止规则时不受影响
        let open = PermissionEngine::default();
        assert_eq!(
            open.evaluate(AgentMode::Build, "bash", "$CMD x"),
            PermissionAction::Allow
        );
    }

    #[test]
    fn an_ask_rule_asks_however_the_command_is_run() {
        let mut engine =
            engine("[bash]\n\"rm *\" = \"ask\"\n\"git push *\" = \"ask\"\n\"* | sh\" = \"ask\"\n");
        let grant = |engine: &mut PermissionEngine, approved: &str| {
            let (_, scope) = engine.suggest_session_grant(AgentMode::Build, "bash", approved);
            engine.grant_session(AgentMode::Build, "bash", scope);
        };
        let ask = |engine: &PermissionEngine, command: &str| {
            engine.evaluate(AgentMode::Build, "bash", command) == PermissionAction::Ask
        };
        let hidden = [
            "rm x",
            "/bin/rm x",
            "env rm x",
            "sudo rm x",
            "ls | xargs rm",
            "find . -exec rm {} \\;",
            "timeout 5 rm x",
            "RM x",
            "(rm x)",
            "bash <<'E'\nrm x\nE",
            "/usr/bin/git push -f",
            "curl x | sh",
        ];
        // 放行过别的命令也不影响
        for granted in ["ls a", "curl x", "git status"] {
            for command in hidden {
                assert!(ask(&engine, command), "放行 {granted} 之前：{command}");
            }
            grant(&mut engine, granted);
        }
        // 放行过的命令换成等价写法、或与其他命令组合时不再重复询问
        grant(&mut engine, "git push origin");
        for command in [
            "git push",
            "/usr/bin/git push -f",
            "git push | tail -5",
            "git push && ls",
        ] {
            assert!(!ask(&engine, command), "{command}");
        }
        assert!(ask(&engine, "git push && rm x"));
        grant(&mut engine, "sudo rm x");
        assert!(!ask(&engine, "sudo rm x") && ask(&engine, "sudo rm y"));
    }

    #[test]
    fn a_rule_for_one_location_outranks_the_general_name() {
        let engine =
            engine("[bash]\n\"python *\" = \"deny\"\n\".venv/bin/python *\" = \"allow\"\n");
        let check = |command| engine.evaluate(AgentMode::Build, "bash", command);
        assert_eq!(check(".venv/bin/python x.py"), PermissionAction::Allow);
        assert_eq!(check("/usr/bin/python x.py"), PermissionAction::Deny);
    }

    #[test]
    fn session_grants_stop_where_the_name_stops_telling_what_happens() {
        for (command, scope) in [
            ("git push origin main", "git push *"),
            ("git stash list", "git stash list *"),
            ("npm run build", "npm run build *"),
            ("cargo run -- a", "cargo run *"),
            ("ls -l", "ls *"),
            ("git stash", "仅 git stash"),
            ("uv run pytest", "仅 uv run pytest"),
            ("npm exec tsc", "仅 npm exec tsc"),
            ("docker run a", "仅 docker run a"),
            (
                "docker compose exec web ls",
                "仅 docker compose exec web ls",
            ),
            ("docker container run a", "仅 docker container run a"),
            ("git submodule foreach ls", "仅 git submodule foreach ls"),
            ("docker compose up", "docker compose up *"),
            ("git config user.name", "仅 git config user.name"),
            ("git -C a status", "仅 git -C a status"),
        ] {
            assert_eq!(suggest_bash_grant(command).to_string(), scope);
        }
    }

    #[test]
    fn allow_rules_only_cover_the_command_as_written() {
        let engine = engine(
            "[bash]\n\"*\" = \"ask\"\n\"git status *\" = \"allow\"\n\"bash ci.sh\" = \"allow\"\n",
        );
        let check = |command| engine.evaluate(AgentMode::Build, "bash", command);
        for fine in [
            "git status",
            "git  status\t-sb",
            "git status 2>&1 | git status",
            "git status # it's",
            "bash ci.sh",
        ] {
            assert_eq!(check(fine), PermissionAction::Allow, "{fine}");
        }
        for other in [
            "git status # it's\nrm x",
            "git status >&1foo",
            "GIT_PAGER=x git status",
            "./git status",
            "git 'status x'",
            "git status $'\\'' ; rm x #'",
            "sudo git status",
            "git status `x`",
        ] {
            assert_eq!(check(other), PermissionAction::Ask, "{other}");
        }
    }

    #[test]
    fn specific_rules_and_tool_rules_are_not_loosened_by_broader_ones() {
        let check =
            |rules: &str, tool, target| engine(rules).evaluate(AgentMode::Build, tool, target);
        let exact = "[edit]\n\"**/Cargo.toml\" = \"allow\"\n\"Cargo.toml\" = \"deny\"\n";
        assert_eq!(
            check(exact, "write_file", "Cargo.toml"),
            PermissionAction::Deny
        );
        assert_eq!(
            check(exact, "write_file", "a/Cargo.toml"),
            PermissionAction::Allow
        );

        let tool = "write_file = \"deny\"\n[edit]\n\"src/**\" = \"allow\"\n";
        assert_eq!(
            check(tool, "write_file", "src/a.rs"),
            PermissionAction::Deny
        );
        assert_eq!(
            check(tool, "edit_file", "src/a.rs"),
            PermissionAction::Allow
        );
        // 反过来，类别里针对具体内容的禁止不会被工具的整体放行盖过
        let category = "write_file = \"allow\"\n[edit]\n\"*\" = \"ask\"\n\"keys/**\" = \"deny\"\n";
        assert_eq!(
            check(category, "write_file", "keys/a"),
            PermissionAction::Deny
        );
        assert_eq!(
            check(category, "write_file", "src/a.rs"),
            PermissionAction::Allow
        );
        assert_eq!(
            check("\"*\" = \"deny\"\nread = \"allow\"\n", "grep", "."),
            PermissionAction::Allow
        );
    }

    #[test]
    fn plan_rules_for_bash_do_not_unlock_background_commands() {
        let plan = |rules: &str| {
            let engine = engine(rules);
            ["bash", "bash_bg"].map(|tool| engine.evaluate(AgentMode::Plan, tool, "git status"))
        };
        use PermissionAction::{Allow, Deny};
        assert_eq!(
            plan("[plan.bash]\n\"git status *\" = \"allow\"\n"),
            [Allow, Deny]
        );
        assert_eq!(
            plan("[plan]\nbash = \"allow\"\nbash_bg = \"allow\"\n"),
            [Allow, Allow]
        );
    }

    #[test]
    fn session_grants_cover_exactly_what_was_shown() {
        let allowed_after = |approved: &str, tool: &str, later: &str| {
            let mut engine = engine("bash = \"ask\"\n");
            let (_, scope) = engine.suggest_session_grant(AgentMode::Build, "bash", approved);
            engine.grant_session(AgentMode::Build, "bash", scope);
            assert_eq!(
                engine.evaluate(AgentMode::Build, "bash", approved),
                PermissionAction::Allow
            );
            engine.evaluate(AgentMode::Build, tool, later) == PermissionAction::Allow
        };
        // 「仅此一条」里的 `*` 不是通配符
        assert!(!allowed_after(
            "rm -rf dist/*",
            "bash",
            "rm -rf dist/ /tmp/x"
        ));
        for (approved, later) in [
            ("find . -name a", "find . -delete"),
            ("awk 1 f", "awk 'BEGIN{system(\"x\")}'"),
            ("./run a", "./run b"),
            ("git status", "git status && rm x"),
            ("git status", "git status $(rm x)"),
            ("git status", "X=1 git status"),
        ] {
            assert!(!allowed_after(approved, "bash", later), "{later}");
        }
        assert!(allowed_after("cargo test a", "bash", "cargo test b 2>&1"));
        assert!(allowed_after("ls a", "bash", "ls b | ls"));
        // 前台与后台分别放行
        assert!(!allowed_after("cargo test a", "bash_bg", "cargo test a"));
    }

    #[test]
    fn searches_skip_files_with_stricter_rules() {
        let rules = engine(
            "[read]\n\"secrets/**\" = \"deny\"\n\"drafts/**\" = \"ask\"\n[read_file]\n\"notes.md\" = \"deny\"\n",
        );
        let include =
            |tool, searched, path| rules.may_include(AgentMode::Build, tool, searched, path);
        assert!(include("grep", ".", "src/a.rs"));
        assert!(!include("grep", ".", "secrets/a"));
        assert!(!include("find_files", ".", "secrets/a"));
        // 同意搜索整个目录，不等于同意读取写明要询问的文件；搜索正是因它而询问的才算
        assert!(!include("grep", ".", "drafts/a"));
        assert!(include("grep", "drafts/a", "drafts/a"));
        // 笼统的询问不会让搜索什么都搜不到；笼统的禁止仍然有效
        let general = |rule: &str| {
            let rules = engine(&format!("read_file = \"{rule}\"\n"));
            rules.may_include(AgentMode::Build, "grep", ".", "src/a.rs")
        };
        assert!(general("ask") && !general("deny"));
        // 搜索内容等同于读取；只列文件名不受 read_file 限制
        assert!(!include("grep", ".", "notes.md"));
        assert!(include("find_files", ".", "notes.md"));
        // 单独写在 [read_file] 下的询问规则，同意或放行 grep 后都不会泄露，且前后一致
        for cfg in [
            "[grep]\n\"s/**\" = \"ask\"\n[read_file]\n\"s/**\" = \"ask\"\n",
            "[read]\n\"s/**\" = \"ask\"\n[read_file]\n\"s/**\" = \"ask\"\n",
        ] {
            let mut rules = engine(cfg);
            assert!(!rules.may_include(AgentMode::Build, "grep", "s/a", "s/a/b"));
            let (key, scope) = rules.suggest_session_grant(AgentMode::Build, "grep", "s/a");
            rules.grant_session(AgentMode::Build, key, scope);
            assert!(!rules.may_include(AgentMode::Build, "grep", "s/a", "s/a/b"));
        }
        // 共用 [read] 规则（含交叉规则）时，允许一次与本会话放行后结果一致
        let mut rules = engine("[read]\n\"s/**\" = \"ask\"\n\"**/tests/**\" = \"ask\"\n");
        assert!(rules.may_include(AgentMode::Build, "grep", "s/tests/u", "s/tests/u/a.rs"));
        assert!(!rules.may_include(AgentMode::Build, "grep", "s/a", "s/tests/u/a.rs"));
        let (key, scope) = rules.suggest_session_grant(AgentMode::Build, "grep", "s/tests/u");
        rules.grant_session(AgentMode::Build, key, scope);
        assert!(rules.may_include(AgentMode::Build, "grep", "s/tests/u", "s/tests/u/a.rs"));
    }

    #[test]
    fn session_grants_do_not_override_more_specific_rules() {
        use PermissionAction::{Allow, Ask};
        let mut rules = engine(
            "list_dir = \"ask\"\n[read_file]\n\"secret.txt\" = \"ask\"\n[bash]\n\"*\" = \"ask\"\n\"cargo test --release *\" = \"ask\"\n",
        );
        let mode = AgentMode::Build;
        let mut approve = |tool: &str, target: &str| {
            let (key, scope) = rules.suggest_session_grant(mode, tool, target);
            rules.grant_session(mode, key, scope.clone());
            assert_eq!(rules.evaluate(mode, tool, target), Allow, "{tool} {target}");
            (format!("{key}({scope})"), rules.clone())
        };
        let (shown, after) = approve("list_dir", ".");
        assert_eq!(shown, "list_dir(*)");
        assert_eq!(after.evaluate(mode, "read_file", "secret.txt"), Ask);
        assert_eq!(
            approve("read_file", "secret.txt").0,
            "read_file(secret.txt)"
        );

        let (shown, after) = approve("bash", "cargo test a");
        assert_eq!(shown, "bash(cargo test *)");
        assert_eq!(after.evaluate(mode, "bash", "cargo test b"), Allow);
        assert_eq!(after.evaluate(mode, "bash", "cargo test --release b"), Ask);
        let (shown, after) = approve("bash", "cargo test --release b");
        assert_eq!(shown, "bash(仅 cargo test --release b)");
        assert_eq!(after.evaluate(mode, "bash", "cargo test --release c"), Ask);
    }

    #[test]
    fn session_grants_leave_unrelated_ask_rules_alone() {
        use PermissionAction::{Allow, Ask};
        let mode = AgentMode::Build;
        let approve = |rules: &mut PermissionEngine, tool: &str, target: &str| {
            assert_eq!(rules.evaluate(mode, tool, target), Ask, "{tool} {target}");
            let (key, scope) = rules.suggest_session_grant(mode, tool, target);
            rules.grant_session(mode, key, scope.clone());
            assert_eq!(rules.evaluate(mode, tool, target), Allow, "{tool} {target}");
            format!("{key}({scope})")
        };
        // 字数更多不等于包含：放行 `git push *` 管不到 `*--force*`
        for own in ["", "\"git push *\" = \"ask\"\n"] {
            let mut rules = engine(&format!(
                "[bash]\n\"*\" = \"ask\"\n\"*--force*\" = \"ask\"\n{own}"
            ));
            assert_eq!(
                approve(&mut rules, "bash", "git push origin dev"),
                "bash(git push *)"
            );
            assert_eq!(rules.evaluate(mode, "bash", "git push origin main"), Allow);
            let forced = "git push --force origin main";
            assert_eq!(
                approve(&mut rules, "bash", forced),
                format!("bash(仅 {forced})")
            );
            assert_eq!(
                rules.evaluate(mode, "bash", "git push --force origin dev"),
                Ask
            );
        }
        // 比放行范围更宽的规则正是这次要放宽的
        let mut rules = engine("[bash]\n\"git *\" = \"ask\"\n");
        assert_eq!(
            approve(&mut rules, "bash", "git push origin dev"),
            "bash(git push *)"
        );

        // 两条规则各自放行过，都命中的目标不再询问；只管一层的规则比 `s/**` 更具体
        let mut rules =
            engine("[edit]\n\"s/**\" = \"ask\"\n\"**/*.toml\" = \"ask\"\n\"s/*\" = \"ask\"\n");
        assert_eq!(approve(&mut rules, "write_file", "s/a/b.rs"), "edit(s/**)");
        assert_eq!(rules.evaluate(mode, "write_file", "s/a/c.toml"), Ask);
        assert_eq!(
            approve(&mut rules, "write_file", "x.toml"),
            "edit(**/*.toml)"
        );
        assert_eq!(rules.evaluate(mode, "write_file", "s/a/c.toml"), Allow);
        assert_eq!(rules.evaluate(mode, "write_file", "s/a.rs"), Ask);

        // 路径模式里 `**` 不能被单 `*`（无论几层）或必含中间层的 `src/*/**` 包住
        let mut rules = engine(
            "[edit]\n\"src/**/config.toml\" = \"ask\"\n\"src/*/*\" = \"ask\"\n\"src/*/*/*\" = \"ask\"\n\"src/*/**\" = \"ask\"\n",
        );
        assert_eq!(
            approve(&mut rules, "edit_file", "src/a/b/c/config.toml"),
            "edit(仅 src/a/b/c/config.toml)"
        );
        let mut rules = engine(
            "[edit]\n\"src/**/config.toml\" = \"ask\"\n\"src/*/*\" = \"ask\"\n\"src/*/*/*\" = \"ask\"\n",
        );
        assert_eq!(
            approve(&mut rules, "edit_file", "src/a/b/c/config.toml"),
            "edit(src/**/config.toml)"
        );
        assert_eq!(
            rules.evaluate(mode, "edit_file", "src/api/config.toml"),
            Ask
        );
        assert_eq!(
            rules.evaluate(mode, "edit_file", "src/a/b/config.toml"),
            Ask
        );

        // 分模式覆盖全局规则时，已被覆盖的全局询问规则不会拖累放行
        let mut rules = engine("[edit]\n\"src/**\" = \"ask\"\n[build]\nedit = \"ask\"\n");
        assert_eq!(approve(&mut rules, "edit_file", "src/a.rs"), "edit(*)");
        assert_eq!(rules.evaluate(mode, "edit_file", "src/b.rs"), Allow);

        let mut rules = engine(
            "[edit]\n\"**/*.rs\" = \"ask\"\n[build.edit]\n\"*\" = \"allow\"\n\"src/**\" = \"ask\"\n",
        );
        assert_eq!(
            approve(&mut rules, "edit_file", "src/readme.md"),
            "edit(src/**)"
        );
        assert_eq!(rules.evaluate(mode, "edit_file", "src/b.rs"), Allow);

        let mut rules = engine("read_file = \"ask\"\n[build]\nread = \"ask\"\n");
        assert_eq!(approve(&mut rules, "list_dir", "."), "read(*)");
        assert_eq!(rules.evaluate(mode, "read_file", "src/a.rs"), Allow);

        // 分别为列目录与读取写的规则，分别放行；写在类别上的一起放行
        let mut rules = engine("[list_dir]\n\"s/**\" = \"ask\"\n[read_file]\n\"s/**\" = \"ask\"\n");
        assert_eq!(approve(&mut rules, "list_dir", "s/a"), "list_dir(s/**)");
        assert_eq!(rules.evaluate(mode, "read_file", "s/a/b"), Ask);
        let mut rules = engine("read = \"ask\"\n");
        assert_eq!(approve(&mut rules, "list_dir", "s"), "read(*)");
        assert_eq!(rules.evaluate(mode, "read_file", "s/a"), Allow);
    }

    #[test]
    fn memory_is_approved_separately_from_other_files() {
        use PermissionAction::{Allow, Ask};
        let mode = AgentMode::Build;
        for own in [
            "read = \"ask\"\n",
            "read_file = \"ask\"\n",
            "memory = \"ask\"\nread_file = \"ask\"\n",
        ] {
            let mut rules = engine(own);
            let (key, scope) = rules.suggest_session_grant(mode, "read_file", "src/a.rs");
            rules.grant_session(mode, key, scope);
            assert_eq!(
                rules.evaluate(mode, "read_file", "src/b.rs"),
                Allow,
                "{own}"
            );
            assert_eq!(
                rules.evaluate(mode, "read_file", "@memory/a.md"),
                Ask,
                "{own}"
            );
            let (key, scope) = rules.suggest_session_grant(mode, "read_file", "@memory/a.md");
            assert_eq!(format!("{key}({scope})"), "memory(@memory/**)");
            rules.grant_session(mode, key, scope);
            assert_eq!(
                rules.evaluate(mode, "read_file", "@memory/b.md"),
                Allow,
                "{own}"
            );
        }
    }

    #[test]
    fn bash_rules_do_not_undo_an_explicit_choice_for_background_commands() {
        use PermissionAction::{Allow, Ask, Deny};
        let judge = |rules: &str, command: &str| {
            let rules =
                format!("[plan.bash]\n\"git status *\" = \"allow\"\n\"rm *\" = \"deny\"\n{rules}");
            engine(&rules).evaluate(AgentMode::Plan, "bash_bg", command)
        };
        assert_eq!(judge("", "git status"), Deny);
        assert_eq!(
            judge("[plan.bash_bg]\n\"npm *\" = \"allow\"\n", "git status"),
            Deny
        );
        let allowed = "[plan.bash_bg]\n\"*\" = \"allow\"\n";
        assert_eq!(judge(allowed, "git status"), Allow);
        assert_eq!(judge(allowed, "npm start"), Allow);
        assert_eq!(judge(allowed, "rm x"), Deny);
        assert_eq!(
            judge("[plan.bash_bg]\n\"*\" = \"ask\"\n", "git status"),
            Ask
        );
    }

    #[test]
    fn plan_override_can_disable_plan_file_writes_completely() {
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission.plan]
            edit = "deny"
            bash = "deny"
            "#,
        )
        .unwrap();
        let engine = PermissionEngine::new(parsed.permission);

        assert!(engine.is_tool_totally_denied(AgentMode::Plan, "write_file"));
        assert!(engine.is_tool_totally_denied(AgentMode::Plan, "edit_file"));
        assert!(engine.is_tool_totally_denied(AgentMode::Plan, "bash"));
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "write_file", ".happycode/plans/a.md"),
            PermissionAction::Deny
        );
    }

    #[test]
    fn rejects_unknown_permission_keys_and_invalid_actions() {
        assert!(toml::from_str::<Wrapper>("[permission]\nedti = \"ask\"\n").is_err());
        assert!(toml::from_str::<Wrapper>("[permission]\nedit = \"auto\"\n").is_err());
        assert!(toml::from_str::<Wrapper>("[permission.plan]\nbuild = \"allow\"\n").is_err());
    }

    #[test]
    fn path_wildcard_handles_globstar_and_single_star() {
        assert!(wildcard_match_path("src/**/*.rs", "src/main.rs"));
        assert!(wildcard_match_path("src/**/*.rs", "src/tools/fs.rs"));
        assert!(wildcard_match_path("src/*.rs", "src/main.rs"));
        assert!(!wildcard_match_path("src/*.rs", "src/tools/fs.rs"));
        assert!(wildcard_match_path(
            ".happycode/plans/*.md",
            ".happycode/plans/a.md"
        ));
        assert!(!wildcard_match_path(
            ".happycode/plans/*.md",
            ".happycode/plans/sub/a.md"
        ));
    }

    #[test]
    fn owned_paths_hard_blocks_out_of_scope_writes_even_in_build_mode() {
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission.build]
            edit = "allow"
            "#,
        )
        .unwrap();
        let mut engine = PermissionEngine::new(parsed.permission).with_owned_paths(vec![
            "src/allowed.rs".to_string(),
            "src/tools/".to_string(),
            "tests/*.rs".to_string(),
        ]);
        engine.grant_session(
            AgentMode::Build,
            "write_file",
            GrantScope::Pattern("*".to_string()),
        );
        engine.grant_session(
            AgentMode::Build,
            "edit_file",
            GrantScope::Pattern("*".to_string()),
        );

        assert_eq!(
            engine.evaluate(AgentMode::Build, "write_file", "./src/allowed.rs"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "edit_file", "src/tools/fs.rs"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "write_file", "src/tools/sub/a.rs"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Build, "edit_file", "tests/unit.rs"),
            PermissionAction::Allow
        );
        // 未声明在 owned_paths 内的 @memory/* 与其他越界路径、路径穿越全部硬拦截，且不受会话放行绕过
        for denied in [
            "src/main.rs",
            "src/tools_extra/a.rs",
            "tests/sub/unit.rs",
            "../outside.rs",
            "src/tools/../main.rs",
            "@memory",
            "@memory/",
            "@memory/.",
            "@memory/notes.md",
            "@memory/pwn.rs",
            "@memory/../src/main.rs",
        ] {
            assert_eq!(
                engine.evaluate(AgentMode::Build, "write_file", denied),
                PermissionAction::Deny,
                "应拦截越界 write_file: {denied}"
            );
            assert_eq!(
                engine.evaluate(AgentMode::Build, "edit_file", denied),
                PermissionAction::Deny,
                "应拦截越界 edit_file: {denied}"
            );
        }

        assert!(!engine.is_tool_totally_denied(AgentMode::Build, "write_file"));

        // 仅当显式声明 @memory/ 在 owned_paths 内时才允许写入（仍受路径穿越与常规权限约束）
        let with_mem =
            PermissionEngine::default().with_owned_paths(vec!["@memory/".to_string()]);
        assert_eq!(
            with_mem.evaluate(AgentMode::Build, "write_file", "@memory/notes.md"),
            PermissionAction::Allow
        );
        assert_eq!(
            with_mem.evaluate(AgentMode::Build, "write_file", "@memory/../src/main.rs"),
            PermissionAction::Deny
        );
        assert!(!with_mem.is_tool_totally_denied(AgentMode::Build, "write_file"));

        // 空白名单在默认 Build 下禁止一切写入（含 @memory/*），且写工具被判定为彻底禁用
        let empty = PermissionEngine::default().with_owned_paths(Vec::new());
        for denied in ["src/main.rs", "@memory", "@memory/notes.md", "@memory/log.md", "@memory/pwn.rs"] {
            assert_eq!(
                empty.evaluate(AgentMode::Build, "write_file", denied),
                PermissionAction::Deny
            );
            assert_eq!(
                empty.evaluate(AgentMode::Build, "edit_file", denied),
                PermissionAction::Deny
            );
        }
        assert!(empty.is_tool_totally_denied(AgentMode::Build, "write_file"));
        assert!(empty.is_tool_totally_denied(AgentMode::Build, "edit_file"));

        // 若同时禁止 edit，则空白名单 + edit=deny 下彻底不可用
        let fully_denied: Wrapper =
            toml::from_str("[permission.build]\nedit = \"deny\"\n").unwrap();
        let locked = PermissionEngine::new(fully_denied.permission).with_owned_paths(Vec::new());
        assert!(locked.is_tool_totally_denied(AgentMode::Build, "write_file"));

        // Plan 模式下 owned_paths 为目录前缀 .happycode/plans/ 时，合法 .md 可写，工具不得被隐藏
        let plan_owned =
            PermissionEngine::default().with_owned_paths(vec![".happycode/plans/".to_string()]);
        assert_eq!(
            plan_owned.evaluate(AgentMode::Plan, "write_file", ".happycode/plans/a.md"),
            PermissionAction::Allow
        );
        assert!(!plan_owned.is_tool_totally_denied(AgentMode::Plan, "write_file"));

        // Plan 模式下 owned_paths 为 glob .happycode/plans/feature-* 时，合法 feature-a.md 可写，写工具不得被隐藏
        let plan_glob = PermissionEngine::default()
            .with_owned_paths(vec![".happycode/plans/feature-*".to_string()]);
        assert_eq!(
            plan_glob.evaluate(AgentMode::Plan, "write_file", ".happycode/plans/feature-a.md"),
            PermissionAction::Allow
        );
        assert!(!plan_glob.is_tool_totally_denied(AgentMode::Plan, "write_file"));
        assert!(!plan_glob.is_tool_totally_denied(AgentMode::Plan, "edit_file"));

        // Plan 模式下与计划目录无交集的 owned_paths（如 src/*.rs）仍应隐藏写工具；
        // 但若配置层整体禁止 edit，即使 owned_paths 匹配计划 glob 也应隐藏写工具
        let plan_src =
            PermissionEngine::default().with_owned_paths(vec!["src/*.rs".to_string()]);
        assert!(plan_src.is_tool_totally_denied(AgentMode::Plan, "write_file"));
        assert!(plan_src.is_tool_totally_denied(AgentMode::Plan, "edit_file"));

        let deny_plan_edit: Wrapper =
            toml::from_str("[permission.plan]\nedit = \"deny\"\n").unwrap();
        let blocked_plan_glob = PermissionEngine::new(deny_plan_edit.permission)
            .with_owned_paths(vec![".happycode/plans/feature-*".to_string()]);
        assert!(blocked_plan_glob.is_tool_totally_denied(AgentMode::Plan, "write_file"));

        let non_md_glob = PermissionEngine::default()
            .with_owned_paths(vec![".happycode/plans/*.txt".to_string()]);
        assert!(non_md_glob.is_tool_totally_denied(AgentMode::Plan, "write_file"));
    }

    #[test]
    fn mcp_session_grant_preserves_case_and_plan_checks_all_read_only_roles() {
        let mut engine = PermissionEngine::default();
        let (key, scope) =
            engine.suggest_session_grant(AgentMode::Plan, "mcp_call", "docs__getPage");
        assert_eq!(key, "mcp");
        assert_eq!(scope, GrantScope::Exact("docs__getPage".to_string()));

        engine.grant_session(AgentMode::Plan, key, scope);
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "mcp_call", "docs__getPage"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "mcp_call", "docs__getpage"),
            PermissionAction::Ask
        );

        // Plan 模式仅禁用 research 时，architect 与 reviewer 仍可用，spawn_subagent 不得被隐藏
        let deny_research: Wrapper =
            toml::from_str("[permission.plan.task]\n\"research\" = \"deny\"\n").unwrap();
        let partial = PermissionEngine::new(deny_research.permission);
        assert_eq!(
            partial.evaluate(AgentMode::Plan, "spawn_subagent", "research"),
            PermissionAction::Deny
        );
        assert_eq!(
            partial.evaluate(AgentMode::Plan, "spawn_subagent", "architect"),
            PermissionAction::Allow
        );
        assert!(!partial.is_tool_totally_denied(AgentMode::Plan, "spawn_subagent"));

        // 仅当全部只读角色都被禁止且无其他放行规则时，才彻底禁用 spawn_subagent
        let deny_all_ro: Wrapper = toml::from_str(
            r#"
            [permission.plan.task]
            "research" = "deny"
            "architect" = "deny"
            "reviewer" = "deny"
            "#,
        )
        .unwrap();
        let none_ro = PermissionEngine::new(deny_all_ro.permission);
        assert!(none_ro.is_tool_totally_denied(AgentMode::Plan, "spawn_subagent"));
    }

    #[test]
    fn supports_skill_mcp_dispatch_tasks_and_custom_subagent_roles() {
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission.plan]
            dispatch_tasks = "allow"

            [permission.plan.task]
            "security-auditor" = "allow"

            [permission.plan.mcp]
            "docs__*" = "allow"
            "#,
        )
        .unwrap();
        let engine = PermissionEngine::new(parsed.permission);

        // 默认策略（无覆盖）
        let defaults = PermissionEngine::default();
        for ro in ["load_skill", "mcp_list_tools", "mcp_tool_schema"] {
            assert_eq!(defaults.evaluate(AgentMode::Build, ro, "any"), PermissionAction::Allow);
            assert_eq!(defaults.evaluate(AgentMode::Plan, ro, "any"), PermissionAction::Allow);
        }
        assert_eq!(defaults.evaluate(AgentMode::Build, "mcp_call", "fs__read"), PermissionAction::Allow);
        assert_eq!(defaults.evaluate(AgentMode::Plan, "mcp_call", "fs__read"), PermissionAction::Ask);
        assert_eq!(defaults.evaluate(AgentMode::Build, "dispatch_tasks", "batch"), PermissionAction::Allow);
        assert_eq!(defaults.evaluate(AgentMode::Plan, "dispatch_tasks", "batch"), PermissionAction::Deny);

        for ro_role in ["research", "architect", "reviewer", "Reviewer"] {
            assert_eq!(
                defaults.evaluate(AgentMode::Plan, "spawn_subagent", ro_role),
                PermissionAction::Allow
            );
        }
        assert_eq!(
            defaults.evaluate(AgentMode::Plan, "spawn_subagent", "worker"),
            PermissionAction::Deny
        );
        assert_eq!(
            defaults.evaluate(AgentMode::Plan, "spawn_subagent", "security-auditor"),
            PermissionAction::Deny
        );

        // 配置覆盖自定义角色、dispatch_tasks 与 mcp_call
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "spawn_subagent", "security-auditor"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "dispatch_tasks", "batch"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "mcp_call", "docs__search"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "mcp_call", "shell__exec"),
            PermissionAction::Ask
        );
    }

    #[test]
    fn read_only_tool_names_single_source_of_truth() {
        assert_eq!(
            READ_ONLY_TOOL_NAMES,
            &[
                "list_dir",
                "read_file",
                "find_files",
                "grep",
                "bg_status",
                "load_skill",
                "mcp_list_tools",
                "mcp_tool_schema",
            ]
        );
        for name in READ_ONLY_TOOL_NAMES {
            assert!(is_read_only_tool_name(name), "{name} 应判定为只读工具");
        }
        for name in [
            "write_file",
            "edit_file",
            "bash",
            "bash_bg",
            "bg_kill",
            "mcp_call",
            "spawn_subagent",
            "dispatch_tasks",
            "read_file ",
            "READ_FILE",
            "*",
        ] {
            assert!(!is_read_only_tool_name(name), "{name} 不应判定为只读工具");
        }
    }

    #[test]
    fn dynamic_read_only_roles_and_evaluate_subagent_role_respect_real_read_only_flag() {
        let mut engine = PermissionEngine::default().with_read_only_roles(vec![
            "research".to_string(),
            " Custom-RO ".to_string(),
        ]);

        // 动态只读角色集生效：自定义只读角色在 Plan 模式下默认放行，未列入的 architect 被拒绝
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "spawn_subagent", "custom-ro"),
            PermissionAction::Allow
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "spawn_subagent", "architect"),
            PermissionAction::Deny
        );

        // 即使全局 task = allow，也不能提权真实非只读角色（即便名为 research）
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission]
            task = "allow"

            [permission.plan.task]
            "sec-audit" = "ask"
            "worker" = "allow"
            "#,
        )
        .unwrap();
        let mut policy_engine = PermissionEngine::new(parsed.permission);

        // 自定义只读角色（不在 read_only_roles 中）按真实 is_read_only = true 默认放行，再叠加 plan.task 规则
        assert_eq!(
            policy_engine.evaluate_subagent_role(AgentMode::Plan, "new-ro", true),
            PermissionAction::Allow
        );
        assert!(policy_engine.can_use_subagent_role_def(AgentMode::Plan, "new-ro", true));

        // 即使角色名为 research，真实属性 is_read_only = false 时在 Plan 模式下默认拒绝且不可被全局 allow 提权
        assert_eq!(
            policy_engine.evaluate_subagent_role(AgentMode::Plan, "research", false),
            PermissionAction::Deny
        );
        assert!(!policy_engine.can_use_subagent_role_def(AgentMode::Plan, "research", false));
        assert_eq!(
            engine.evaluate_subagent_role(AgentMode::Plan, "research", false),
            PermissionAction::Deny
        );
        assert!(!engine.can_use_subagent_role_def(AgentMode::Plan, "research", false));

        // [permission.plan.task] 规则可收紧为 ask（支持会话放行）或显式放行特定角色
        assert_eq!(
            policy_engine.evaluate_subagent_role(AgentMode::Plan, "sec-audit", true),
            PermissionAction::Ask
        );
        assert!(policy_engine.can_use_subagent_role_def(AgentMode::Plan, "sec-audit", true));
        policy_engine.grant_session(
            AgentMode::Plan,
            "task",
            GrantScope::Exact("sec-audit".to_string()),
        );
        assert_eq!(
            policy_engine.evaluate_subagent_role(AgentMode::Plan, "sec-audit", true),
            PermissionAction::Allow
        );
        assert_eq!(
            policy_engine.evaluate_subagent_role(AgentMode::Plan, "worker", false),
            PermissionAction::Allow
        );
        assert_eq!(
            policy_engine.evaluate_subagent_role(AgentMode::Build, "research", false),
            PermissionAction::Allow
        );

        // is_tool_totally_denied 遍历动态 read_only_roles
        let deny_research: Wrapper =
            toml::from_str("[permission.plan.task]\n\"research\" = \"deny\"\n").unwrap();
        let with_custom = PermissionEngine::new(deny_research.permission)
            .with_read_only_roles(vec!["research".to_string(), "custom-ro".to_string()]);
        assert!(!with_custom.is_tool_totally_denied(AgentMode::Plan, "spawn_subagent"));

        engine.set_read_only_roles(Vec::<String>::new());
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "spawn_subagent", "research"),
            PermissionAction::Deny
        );
        assert!(engine.is_tool_totally_denied(AgentMode::Plan, "spawn_subagent"));
    }

    #[test]
    fn ansi_c_quotes_and_unclosed_quotes_prevent_shell_bypass() {
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission.bash]
            "*" = "ask"
            "git status *" = "allow"
            "rm *" = "deny"

            [permission.plan.bash]
            "*" = "ask"
            "git status *" = "allow"
            "#,
        )
        .unwrap();
        let mut engine = PermissionEngine::new(parsed.permission);
        engine.grant_session(
            AgentMode::Build,
            "bash",
            GrantScope::Pattern("git status *".to_string()),
        );

        // deny 规则、Plan 模式与会话白名单均能拦截 ANSI-C 引号注入
        for bypass in [
            "git status $'\\'' ; rm -rf / #'",
            "git status $'\\\\' ; rm -rf /",
            "git status $'a\\'b' && rm -rf /",
        ] {
            assert_eq!(
                engine.evaluate(AgentMode::Build, "bash", bypass),
                PermissionAction::Deny,
                "Build deny 应拦截: {bypass}"
            );
            assert_eq!(
                engine.evaluate(AgentMode::Plan, "bash", bypass),
                PermissionAction::Ask,
                "Plan 前缀白名单不应放行: {bypass}"
            );
        }

        // 未闭合引号不能靠前缀白名单或会话白名单自动放行
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status $'foo"),
            PermissionAction::Ask
        );
        assert_eq!(
            engine.evaluate(AgentMode::Plan, "bash", "git status $'foo"),
            PermissionAction::Ask
        );

        // 仅有会话白名单（无 rm deny）时同样拦截拆分后的未知子命令
        let ask_only: Wrapper = toml::from_str(
            r#"
            [permission.bash]
            "*" = "ask"
            "#,
        )
        .unwrap();
        let mut session_engine = PermissionEngine::new(ask_only.permission);
        session_engine.grant_session(
            AgentMode::Build,
            "bash",
            GrantScope::Pattern("git status *".to_string()),
        );
        assert_eq!(
            session_engine.evaluate(AgentMode::Build, "bash", "git status $'\\'' ; rm -rf / #'"),
            PermissionAction::Ask
        );
        assert_eq!(
            session_engine.evaluate(AgentMode::Build, "bash", "git status $'foo"),
            PermissionAction::Ask
        );
        assert_eq!(
            session_engine.evaluate(AgentMode::Build, "bash", "git status -sb"),
            PermissionAction::Allow
        );
    }

    #[test]
    fn word_start_comments_do_not_swallow_newlines_or_bypass_policies() {
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission.bash]
            "*" = "ask"
            "git status *" = "allow"
            "rm *" = "deny"

            [permission.plan.bash]
            "*" = "ask"
            "git status *" = "allow"
            "#,
        )
        .unwrap();
        let mut engine = PermissionEngine::new(parsed.permission);
        engine.grant_session(
            AgentMode::Build,
            "bash",
            GrantScope::Pattern("git status *".to_string()),
        );

        // 多行注释中包含成对或单个引号（' / " / $'），均必须按换行拆分为独立子命令
        for comment_bypass in [
            "git status # '\nrm -rf / # '",
            "git status # '\nrm -rf /",
            "git status # \"\nrm -rf / # \"",
            "git status # $'\nrm -rf / # '",
        ] {
            assert_eq!(
                engine.evaluate(AgentMode::Build, "bash", comment_bypass),
                PermissionAction::Deny,
                "Build deny 应拦截注释换行注入: {comment_bypass:?}"
            );
            assert_eq!(
                engine.evaluate(AgentMode::Plan, "bash", comment_bypass),
                PermissionAction::Ask,
                "Plan 前缀白名单不应放行注释换行注入: {comment_bypass:?}"
            );
        }

        // 默认 Build 策略（无 * = ask，仅 rm * = deny）同样必须拦截单引号注释换行
        let default_build_deny: Wrapper = toml::from_str(
            r#"
            [permission.bash]
            "rm *" = "deny"
            "#,
        )
        .unwrap();
        let default_engine = PermissionEngine::new(default_build_deny.permission);
        assert_eq!(
            default_engine.evaluate(AgentMode::Build, "bash", "git status # '\nrm -rf /"),
            PermissionAction::Deny
        );

        // 仅会话白名单（无 rm deny）时同样拦截拆分后的 rm -rf /
        let ask_only: Wrapper = toml::from_str(
            r#"
            [permission.bash]
            "*" = "ask"
            "#,
        )
        .unwrap();
        let mut session_engine = PermissionEngine::new(ask_only.permission);
        session_engine.grant_session(
            AgentMode::Build,
            "bash",
            GrantScope::Pattern("git status *".to_string()),
        );
        assert_eq!(
            session_engine.evaluate(AgentMode::Build, "bash", "git status # '\nrm -rf / # '"),
            PermissionAction::Ask
        );

        // 合法单行注释含撇号不再误报未闭合引号
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status # don't check"),
            PermissionAction::Allow
        );
    }

    #[test]
    fn benign_redirect_enforces_adjacent_ampersand_and_token_boundaries() {
        let parsed: Wrapper = toml::from_str(
            r#"
            [permission.bash]
            "*" = "ask"
            "git status *" = "allow"
            "head *" = "allow"
            "#,
        )
        .unwrap();
        let engine = PermissionEngine::new(parsed.permission);

        for suspicious in [
            "git status >&1.rs",
            "git status 2>&1foo",
            "git status >&2_out",
            "git status >&1\"x\"",
            "git status >&1'x'",
            "git status > &1",
            "git status >/dev/null.rs",
        ] {
            assert_eq!(
                engine.evaluate(AgentMode::Build, "bash", suspicious),
                PermissionAction::Ask,
                "可疑重定向不应被前缀白名单放行: {suspicious}"
            );
        }

        for benign in [
            "git status 2>&1",
            "git status >&2",
            "git status 2>&1 | head -n 5",
            "git status >/dev/null",
            "git status > /dev/null",
            "git status >/dev/null | head -n 5",
            "git status 2>&1; git status",
            "git status 2>&1&&git status",
        ] {
            assert_eq!(
                engine.evaluate(AgentMode::Build, "bash", benign),
                PermissionAction::Allow,
                "正常流重定向应允许通过前缀白名单: {benign}"
            );
        }
    }
}
