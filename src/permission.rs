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

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Plan 模式下默认允许写入/编辑的计划文档匹配模式
pub const PLAN_GLOB_PATTERN: &str = ".happycode/plans/*.md";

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

/// 会话级动态放行记录（用于 `/mode` 展示与运行时匹配）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionGrant {
    pub mode: AgentMode,
    pub key: String,
    pub pattern: String,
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
        let static_action = self.evaluate_static(mode, tool_name, target);
        if static_action != PermissionAction::Ask {
            return static_action;
        }

        if self.matches_session_grant(mode, tool_name, target) {
            PermissionAction::Allow
        } else {
            PermissionAction::Ask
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
            return self.evaluate_bash_static(mode, tool_name, target);
        }

        let path_mode = is_path_tool(tool_name);
        let normalized_target = if path_mode {
            normalize_rel_path(target)
        } else {
            target.trim().to_string()
        };
        if matches!(tool_name, "write_file" | "edit_file")
            && let Some(owned) = &self.owned_paths
            && !is_owned_write_target(owned, &normalized_target)
        {
            return PermissionAction::Deny;
        }
        self.evaluate_single_static(mode, tool_name, &normalized_target, path_mode)
    }

    /// 记录一次会话级同类放行（审批选择 `a` 后调用）
    pub fn grant_session(&mut self, mode: AgentMode, tool_name: &str, pattern: impl Into<String>) {
        let key = grant_key_for_tool(tool_name).to_string();
        let pattern = pattern.into();
        if self
            .session_grants
            .iter()
            .any(|g| g.mode == mode && g.key == key && g.pattern == pattern)
        {
            return;
        }
        self.session_grants.push(SessionGrant { mode, key, pattern });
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

    /// 生成审批提示中展示的「本会话同类放行」建议规则，返回 `(显示键, 匹配模式)`
    pub fn suggest_session_grant(&self, tool_name: &str, target: &str) -> (String, String) {
        let key = grant_key_for_tool(tool_name).to_string();
        let pattern = match key.as_str() {
            "bash" | "bash_bg" => suggest_bash_grant_pattern(target),
            "edit" => {
                let norm = normalize_rel_path(target);
                if is_plan_file_path(&norm) {
                    PLAN_GLOB_PATTERN.to_string()
                } else {
                    "*".to_string()
                }
            }
            "task" => {
                let role = target.trim().to_ascii_lowercase();
                if role.is_empty() {
                    "*".to_string()
                } else {
                    role
                }
            }
            "mcp" => {
                // MCP 目标名区分大小写，与 matches_session_grant 的匹配规则保持一致
                let target_trimmed = target.trim();
                if target_trimmed.is_empty() {
                    "*".to_string()
                } else {
                    target_trimmed.to_string()
                }
            }
            _ => "*".to_string(),
        };
        (key, pattern)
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

        // 检查内置特例（Plan 模式计划文件、全部当前只读子代理角色）是否仍非 Deny
        match tool_name {
            "write_file" | "edit_file" => {
                if self.evaluate_static(mode, tool_name, ".happycode/plans/__probe__.md")
                    != PermissionAction::Deny
                {
                    return false;
                }
                if let Some(owned) = &self.owned_paths {
                    // 若 owned_paths 与 Plan 计划文件范围存在交集，且未在策略层被整体禁止，则保留工具交由 evaluate 精确裁决
                    let plan_base_allowed = self.evaluate_single_static(
                        mode,
                        tool_name,
                        ".happycode/plans/__probe__.md",
                        true,
                    ) != PermissionAction::Deny;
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
        let normalized = role_name.trim();
        let static_action = self.evaluate_single_static_with_role(
            mode,
            "spawn_subagent",
            normalized,
            false,
            Some(is_read_only),
        );
        if static_action != PermissionAction::Ask {
            return static_action;
        }
        if self.matches_session_grant(mode, "spawn_subagent", normalized) {
            PermissionAction::Allow
        } else {
            PermissionAction::Ask
        }
    }

    /// 按角色真实只读属性判断当前模式下是否允许派发该子代理角色（静态裁决非 `Deny`）
    pub fn can_use_subagent_role_def(
        &self,
        mode: AgentMode,
        role_name: &str,
        is_read_only: bool,
    ) -> bool {
        let normalized = role_name.trim();
        self.evaluate_single_static_with_role(
            mode,
            "spawn_subagent",
            normalized,
            false,
            Some(is_read_only),
        ) != PermissionAction::Deny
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
        rows.push(("read".to_string(), self.evaluate(mode, "read_file", "src/main.rs").as_str().to_string()));
        rows.push(("edit".to_string(), edit_desc));
        rows.push((
            "bash".to_string(),
            describe_category_summary(self, mode, "bash", "__other__"),
        ));
        rows.push((
            "bash_bg".to_string(),
            self.evaluate(mode, "bash_bg", "__other__").as_str().to_string(),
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
            format!("research {} · worker {}", research.as_str(), worker.as_str()),
        ));
        rows
    }

    fn mode_ruleset(&self, mode: AgentMode) -> &PermissionRuleset {
        match mode {
            AgentMode::Build => &self.config.build,
            AgentMode::Plan => &self.config.plan,
        }
    }

    fn evaluate_single_static(
        &self,
        mode: AgentMode,
        tool_name: &str,
        target: &str,
        path_mode: bool,
    ) -> PermissionAction {
        self.evaluate_single_static_with_role(mode, tool_name, target, path_mode, None)
    }

    fn evaluate_single_static_with_role(
        &self,
        mode: AgentMode,
        tool_name: &str,
        target: &str,
        path_mode: bool,
        subagent_read_only: Option<bool>,
    ) -> PermissionAction {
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
        let global = eval_ruleset(&self.config.global, tool_name, target, path_mode);
        let after_global = match (mode, global) {
            (_, None) => base,
            (AgentMode::Build, Some(g)) => g,
            (AgentMode::Plan, Some(g)) => base.strictest(g),
        };
        let mode_override = eval_ruleset(self.mode_ruleset(mode), tool_name, target, path_mode);
        mode_override.unwrap_or(after_global)
    }

    /// 评估 `bash` / `bash_bg` 命令权限：
    /// 1. 先检查整条命令与拆分后的每个子命令，任一命中 `deny` 即返回 `deny`；
    /// 2. 对存在未加引号的输出重定向或命令替换的命令，禁止仅靠前缀白名单（非 `*` 规则）自动放行，
    ///    防止 `git status > src/main.rs` 或 `git status $(rm -rf /)` 绕过限制；
    /// 3. 复合命令取全部子命令中最严格的结果（`deny > ask > allow`）。
    fn evaluate_bash_static(
        &self,
        mode: AgentMode,
        tool_name: &str,
        command: &str,
    ) -> PermissionAction {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return self.evaluate_single_static(mode, tool_name, "", false);
        }

        let whole_action = self.evaluate_single_static(mode, tool_name, trimmed, false);
        if whole_action == PermissionAction::Deny {
            return PermissionAction::Deny;
        }

        let parsed = parse_shell_command(trimmed);
        let mut combined = PermissionAction::Allow;

        if parsed.subcommands.is_empty() {
            combined = whole_action;
        } else {
            for sub in &parsed.subcommands {
                let sub_action = self.evaluate_single_static(mode, tool_name, sub, false);
                combined = combined.strictest(sub_action);
                if combined == PermissionAction::Deny {
                    return PermissionAction::Deny;
                }
            }
        }

        // 若整条命令本身有更严格的显式规则（例如针对整条命令的 ask），同样纳入最严格值
        if parsed.subcommands.len() <= 1 {
            combined = combined.strictest(whole_action);
        }

        if parsed.has_unsafe_syntax && combined == PermissionAction::Allow {
            // 若通配默认规则本身就是 allow（例如默认 build 模式），仍允许正常重定向与管道；
            // 仅当默认策略并非 allow、只是被前缀白名单放行时，收紧回默认策略（通常是 ask）
            let wildcard_fallback =
                self.evaluate_single_static(mode, tool_name, "__happycode_unsafe_probe__", false);
            if wildcard_fallback != PermissionAction::Allow {
                return wildcard_fallback;
            }
        }

        combined
    }

    fn matches_session_grant(&self, mode: AgentMode, tool_name: &str, target: &str) -> bool {
        let (exact_key, category_key) = tool_permission_keys(tool_name);
        let is_bash = is_bash_tool(tool_name);
        let path_mode = is_path_tool(tool_name);

        let matching_grants: Vec<&SessionGrant> = self
            .session_grants
            .iter()
            .filter(|g| g.mode == mode && (g.key == exact_key || g.key == category_key || g.key == "*"))
            .collect();

        if matching_grants.is_empty() {
            return false;
        }

        if is_bash {
            let trimmed = target.trim();
            // 精确匹配整条命令的授权（例如复合命令或高危命令只授精确值）
            if matching_grants
                .iter()
                .any(|g| g.pattern == trimmed || g.pattern == "*")
            {
                return true;
            }
            let parsed = parse_shell_command(trimmed);
            if parsed.has_unsafe_syntax || parsed.subcommands.is_empty() {
                return false;
            }
            // 所有子命令都必须已获授权（静态 Allow 或命中会话放行）
            return parsed.subcommands.iter().all(|sub| {
                self.evaluate_single_static(mode, tool_name, sub, false) == PermissionAction::Allow
                    || matching_grants
                        .iter()
                        .any(|g| wildcard_match_cmd(&g.pattern, sub))
            });
        }

        let norm = if path_mode {
            normalize_rel_path(target)
        } else {
            target.trim().to_string()
        };
        matching_grants.iter().any(|g| {
            if path_mode {
                wildcard_match_path(&g.pattern, &norm)
            } else {
                wildcard_match_cmd(&g.pattern, &norm)
            }
        })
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

fn grant_key_for_tool(tool_name: &str) -> &'static str {
    match tool_name {
        "write_file" | "edit_file" => "edit",
        name if is_read_only_tool_name(name) => "read",
        "mcp_call" => "mcp",
        "bash" => "bash",
        "bash_bg" => "bash_bg",
        "bg_kill" => "bg_kill",
        "spawn_subagent" | "dispatch_tasks" => "task",
        _ => "unknown",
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
                if is_plan_file_path(target) {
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

/// 在单层规则集中按「最高具体度优先（精确 > 类别 > `*`；同分取更严格）」匹配目标
fn eval_ruleset(
    ruleset: &PermissionRuleset,
    tool_name: &str,
    target: &str,
    path_mode: bool,
) -> Option<PermissionAction> {
    let (exact_key, category_key) = tool_permission_keys(tool_name);
    let mut best: Option<(MatchRank, PermissionAction)> = None;

    let mut consider = |key: &str, key_priority: u8| {
        let Some(rules) = ruleset.entries.get(key) else {
            return;
        };
        for (pattern, action) in rules {
            let matched = if path_mode {
                wildcard_match_path(pattern, target)
            } else {
                wildcard_match_cmd(pattern, target)
            };
            if !matched {
                continue;
            }
            let rank = pattern_rank(pattern, key_priority);
            match best {
                None => best = Some((rank, *action)),
                Some((best_rank, best_action)) => {
                    if rank > best_rank {
                        best = Some((rank, *action));
                    } else if rank == best_rank {
                        best = Some((best_rank, best_action.strictest(*action)));
                    }
                }
            }
        }
    };

    consider(exact_key, 2);
    if category_key != exact_key {
        consider(category_key, 1);
    }
    consider("*", 0);

    best.map(|(_, action)| action)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MatchRank {
    /// 非通配规则优先于 `"*"` 兜底规则
    is_specific: u8,
    /// 字面量字符数越多越具体（如 `git push --force *` > `git push *` > `git *`）
    literal_chars: usize,
    /// 完全字面量（无 `*` / `?`）优先于通配符模式
    is_exact: u8,
    /// 同等模式具体度时，具体工具名优先于类别名优先于全局 `*`
    key_priority: u8,
}

fn pattern_rank(pattern: &str, key_priority: u8) -> MatchRank {
    let trimmed = pattern.trim();
    let is_catch_all = trimmed == "*" || trimmed == "**";
    let literal_chars = trimmed.chars().filter(|&c| c != '*' && c != '?').count();
    let is_exact = u8::from(!trimmed.contains('*') && !trimmed.contains('?'));
    MatchRank {
        is_specific: u8::from(!is_catch_all),
        literal_chars,
        is_exact,
        key_priority,
    }
}

fn candidate_non_deny_patterns(ruleset: &PermissionRuleset, tool_name: &str) -> Vec<String> {
    let (exact_key, category_key) = tool_permission_keys(tool_name);
    let mut out = Vec::new();
    for key in [exact_key, category_key, "*"] {
        if let Some(rules) = ruleset.entries.get(key) {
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

struct ParsedShell {
    subcommands: Vec<String>,
    has_unsafe_syntax: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuoteState {
    None,
    Single,
    Double,
    AnsiC,
}

/// 轻量级 Shell 命令拆分器：按顶层 `&&` / `||` / `;` / `|` / `&` / `\n` 拆分，
/// 正确跟踪普通单引号 `'...'`、双引号 `"..."` 与 Bash ANSI-C 引号 `$'...'`，
/// 并标记可能绕过前缀白名单的未闭合引号、未引用重定向与命令替换（`$(...)`、`` `...` ``、`>`、`<(`）。
fn parse_shell_command(command: &str) -> ParsedShell {
    let chars: Vec<char> = command.chars().collect();
    let len = chars.len();
    let mut subcommands = Vec::new();
    let mut current = String::new();
    let mut has_unsafe_syntax = false;

    let mut quote_state = QuoteState::None;
    let mut at_word_start = true;
    let mut i = 0;

    while i < len {
        let ch = chars[i];

        match quote_state {
            QuoteState::Single => {
                current.push(ch);
                if ch == '\'' {
                    quote_state = QuoteState::None;
                    at_word_start = false;
                }
                i += 1;
                continue;
            }
            QuoteState::AnsiC => {
                if ch == '\\' && i + 1 < len {
                    current.push(ch);
                    current.push(chars[i + 1]);
                    i += 2;
                    continue;
                }
                current.push(ch);
                if ch == '\'' {
                    quote_state = QuoteState::None;
                    at_word_start = false;
                }
                i += 1;
                continue;
            }
            QuoteState::Double => {
                if ch == '\\' && i + 1 < len {
                    current.push(ch);
                    current.push(chars[i + 1]);
                    i += 2;
                    continue;
                }
                // 双引号内依然会触发命令替换 $(...) 和反引号
                if (ch == '$' && i + 1 < len && chars[i + 1] == '(') || ch == '`' {
                    has_unsafe_syntax = true;
                }
                current.push(ch);
                if ch == '"' {
                    quote_state = QuoteState::None;
                    at_word_start = false;
                }
                i += 1;
                continue;
            }
            QuoteState::None => {}
        }

        if ch == '\\' && i + 1 < len {
            let next = chars[i + 1];
            current.push(ch);
            current.push(next);
            // POSIX/Bash 行续行 `\` + `\n` 保持词首状态，其余转义序列均视为词内字符
            if next != '\n' {
                at_word_start = false;
            }
            i += 2;
            continue;
        }

        match ch {
            '#' if at_word_start => {
                // POSIX/Bash 词首注释持续到行尾，不消费 `\n` 也不改变引号状态
                while i < len && chars[i] != '\n' {
                    i += 1;
                }
            }
            ' ' | '\t' => {
                current.push(ch);
                at_word_start = true;
                i += 1;
            }
            '$' if i + 1 < len && chars[i + 1] == '\'' => {
                quote_state = QuoteState::AnsiC;
                at_word_start = false;
                current.push('$');
                current.push('\'');
                i += 2;
            }
            '\'' => {
                quote_state = QuoteState::Single;
                at_word_start = false;
                current.push(ch);
                i += 1;
            }
            '"' => {
                quote_state = QuoteState::Double;
                at_word_start = false;
                current.push(ch);
                i += 1;
            }
            '`' => {
                has_unsafe_syntax = true;
                at_word_start = false;
                current.push(ch);
                i += 1;
            }
            '$' if i + 1 < len && chars[i + 1] == '(' => {
                has_unsafe_syntax = true;
                at_word_start = false;
                current.push(ch);
                i += 1;
            }
            '(' => {
                has_unsafe_syntax = true;
                at_word_start = true;
                current.push(ch);
                i += 1;
            }
            ')' => {
                at_word_start = true;
                current.push(ch);
                i += 1;
            }
            '<' if i + 1 < len && chars[i + 1] == '(' => {
                has_unsafe_syntax = true;
                at_word_start = false;
                current.push(ch);
                i += 1;
            }
            '>' => {
                if !is_benign_redirect(&chars, i) {
                    has_unsafe_syntax = true;
                }
                at_word_start = false;
                current.push(ch);
                i += 1;
            }
            ';' | '\n' => {
                push_subcommand(&mut subcommands, &mut current);
                at_word_start = true;
                i += 1;
            }
            '|' => {
                push_subcommand(&mut subcommands, &mut current);
                at_word_start = true;
                if i + 1 < len && chars[i + 1] == '|' {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            '&' => {
                if i + 1 < len && chars[i + 1] == '&' {
                    push_subcommand(&mut subcommands, &mut current);
                    at_word_start = true;
                    i += 2;
                } else if i + 1 < len && chars[i + 1] == '>' {
                    has_unsafe_syntax = true;
                    at_word_start = false;
                    current.push('&');
                    current.push('>');
                    i += 2;
                } else if i > 0 && chars[i - 1] == '>' {
                    // 如 2>&1 中的 `&` 不是后台分隔符
                    at_word_start = false;
                    current.push(ch);
                    i += 1;
                } else {
                    push_subcommand(&mut subcommands, &mut current);
                    at_word_start = true;
                    i += 1;
                }
            }
            _ => {
                current.push(ch);
                at_word_start = false;
                i += 1;
            }
        }
    }

    if quote_state != QuoteState::None {
        has_unsafe_syntax = true;
    }

    push_subcommand(&mut subcommands, &mut current);
    ParsedShell {
        subcommands,
        has_unsafe_syntax,
    }
}

fn is_redirect_token_boundary(after: &str) -> bool {
    after.is_empty()
        || after.starts_with(|c: char| c.is_whitespace() || matches!(c, ';' | '|' | '&'))
}

/// 识别无文件写入风险的常见流合并/丢弃重定向：`2>&1`、`>&2`、`>/dev/null`
fn is_benign_redirect(chars: &[char], gt_idx: usize) -> bool {
    let rest: String = chars[gt_idx + 1..].iter().collect();
    if let Some(after) = rest
        .strip_prefix("&1")
        .or_else(|| rest.strip_prefix("&2"))
        && is_redirect_token_boundary(after)
    {
        return true;
    }
    let trimmed = rest.trim_start();
    if let Some(after) = trimmed.strip_prefix("/dev/null")
        && is_redirect_token_boundary(after)
    {
        return true;
    }
    false
}

fn push_subcommand(out: &mut Vec<String>, current: &mut String) {
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    current.clear();
}

/// 为审批弹窗推导合理的「本会话同类放行」Shell 模式：
/// - 复合命令、重定向/命令替换、或高危/通用解释器命令仅授精确命令；
/// - 常见二级子命令 CLI（如 `git status -sb`、`cargo test --lib`）推导为 `<cli> <subcmd> *`；
/// - 其余简单命令推导为 `<cli> *`。
fn suggest_bash_grant_pattern(command: &str) -> String {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return "*".to_string();
    }
    let parsed = parse_shell_command(trimmed);
    if parsed.has_unsafe_syntax || parsed.subcommands.len() != 1 {
        return trimmed.to_string();
    }

    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let Some(&first) = tokens.first() else {
        return trimmed.to_string();
    };

    // 含环境变量前缀（FOO=1 cmd）或高危/通用解释器命令不做宽泛通配，防止越权
    if first.contains('=') || is_exact_only_command(first) {
        return trimmed.to_string();
    }

    if is_subcommand_cli(first)
        && let Some(&second) = tokens.get(1)
        && !second.starts_with('-')
        && !second.contains(['/', '.', '*'])
    {
        return format!("{first} {second} *");
    }

    format!("{first} *")
}

fn is_exact_only_command(cmd: &str) -> bool {
    matches!(
        cmd,
        "sh" | "bash"
            | "zsh"
            | "fish"
            | "dash"
            | "eval"
            | "exec"
            | "sudo"
            | "su"
            | "rm"
            | "rmdir"
            | "mv"
            | "dd"
            | "chmod"
            | "chown"
            | "kill"
            | "pkill"
            | "killall"
            | "curl"
            | "wget"
            | "python"
            | "python3"
            | "node"
            | "deno"
            | "perl"
            | "ruby"
            | "xargs"
            | "env"
            | "tee"
    )
}

fn is_subcommand_cli(cmd: &str) -> bool {
    matches!(
        cmd,
        "git"
            | "cargo"
            | "rustup"
            | "npm"
            | "pnpm"
            | "yarn"
            | "bun"
            | "go"
            | "docker"
            | "kubectl"
            | "gh"
            | "pip"
            | "pip3"
            | "uv"
            | "brew"
            | "systemctl"
            | "mise"
    )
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
                f.write_str("权限规则映射表（键为工具类别或工具名，值为 allow/ask/deny 或模式映射表）")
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
            engine.evaluate(AgentMode::Plan, "write_file", ".happycode/plans/sub/auth.md"),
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
            engine.suggest_session_grant("bash", "cargo test --lib"),
            ("bash".to_string(), "cargo test *".to_string())
        );
        // 高危命令与复合命令仅建议精确模式
        assert_eq!(
            engine.suggest_session_grant("bash", "rm -f tmp.txt"),
            ("bash".to_string(), "rm -f tmp.txt".to_string())
        );
        assert_eq!(
            engine.suggest_session_grant("bash", "git status && ls"),
            ("bash".to_string(), "git status && ls".to_string())
        );

        engine.grant_session(AgentMode::Build, "bash", "cargo *");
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
        assert!(wildcard_match_path(".happycode/plans/*.md", ".happycode/plans/a.md"));
        assert!(!wildcard_match_path(".happycode/plans/*.md", ".happycode/plans/sub/a.md"));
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
        engine.grant_session(AgentMode::Build, "write_file", "*");
        engine.grant_session(AgentMode::Build, "edit_file", "*");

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
        let (key, pattern) = engine.suggest_session_grant("mcp_call", "docs__getPage");
        assert_eq!(key, "mcp");
        assert_eq!(pattern, "docs__getPage");

        engine.grant_session(AgentMode::Plan, "mcp_call", pattern);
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
        policy_engine.grant_session(AgentMode::Plan, "spawn_subagent", "sec-audit");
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
        let escaped_close = parse_shell_command("git status $'\\'' ; rm -rf / #'");
        assert_eq!(
            escaped_close.subcommands,
            vec!["git status $'\\''", "rm -rf /"]
        );
        // 末尾 `#'` 位于词首，按 POSIX/Bash 注释跳过至行尾，不产生未闭合单引号误报
        assert!(!escaped_close.has_unsafe_syntax);

        let escaped_backslash = parse_shell_command("git status $'\\\\' ; rm -rf /");
        assert_eq!(
            escaped_backslash.subcommands,
            vec!["git status $'\\\\'", "rm -rf /"]
        );
        assert!(!escaped_backslash.has_unsafe_syntax);

        let escaped_inner = parse_shell_command("git status $'a\\'b' && rm -rf /");
        assert_eq!(
            escaped_inner.subcommands,
            vec!["git status $'a\\'b'", "rm -rf /"]
        );
        assert!(!escaped_inner.has_unsafe_syntax);

        // 普通单引号无反斜杠转义：'\' 结束单引号，后续 ; rm -rf / 仍作为独立子命令拆分
        let plain_single = parse_shell_command("git status '\\' ; rm -rf /");
        assert_eq!(
            plain_single.subcommands,
            vec!["git status '\\'", "rm -rf /"]
        );
        assert!(!plain_single.has_unsafe_syntax);

        // 双引号内保留 $( 与反引号检测
        let double_subst = parse_shell_command("git status \"$(id)\"");
        assert!(double_subst.has_unsafe_syntax);
        let double_tick = parse_shell_command("git status \"`id`\"");
        assert!(double_tick.has_unsafe_syntax);

        // 未闭合引号（ANSI-C / 单引号 / 双引号）一律置 has_unsafe_syntax = true
        for unclosed in [
            "git status $'foo",
            "git status $'foo\\",
            "git status 'foo",
            "git status \"foo",
        ] {
            let parsed = parse_shell_command(unclosed);
            assert!(
                parsed.has_unsafe_syntax,
                "未闭合引号应置 has_unsafe_syntax = true: {unclosed}"
            );
        }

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
        engine.grant_session(AgentMode::Build, "bash", "git status *");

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
        session_engine.grant_session(AgentMode::Build, "bash", "git status *");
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
        engine.grant_session(AgentMode::Build, "bash", "git status *");

        // 多行注释中包含成对或单个引号（' / " / $'），均必须按换行拆分为独立子命令
        for comment_bypass in [
            "git status # '\nrm -rf / # '",
            "git status # '\nrm -rf /",
            "git status # \"\nrm -rf / # \"",
            "git status # $'\nrm -rf / # '",
        ] {
            let parsed_cmd = parse_shell_command(comment_bypass);
            assert_eq!(
                parsed_cmd.subcommands,
                vec!["git status", "rm -rf /"],
                "注释中引号不应吞掉换行: {comment_bypass:?}"
            );
            assert!(
                !parsed_cmd.has_unsafe_syntax,
                "注释中引号不应误置 has_unsafe_syntax: {comment_bypass:?}"
            );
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
        session_engine.grant_session(AgentMode::Build, "bash", "git status *");
        assert_eq!(
            session_engine.evaluate(AgentMode::Build, "bash", "git status # '\nrm -rf / # '"),
            PermissionAction::Ask
        );

        // 合法单行注释含撇号不再误报未闭合引号
        let single_line = parse_shell_command("git status # don't check");
        assert_eq!(single_line.subcommands, vec!["git status"]);
        assert!(!single_line.has_unsafe_syntax);
        assert_eq!(
            engine.evaluate(AgentMode::Build, "bash", "git status # don't check"),
            PermissionAction::Allow
        );

        // 词中 `#`、转义 `\$#`、转义空格 `\ #` 均不开启注释，引号语义保持原样
        let mid_word = parse_shell_command("git status foo#'bar'");
        assert_eq!(mid_word.subcommands, vec!["git status foo#'bar'"]);
        assert!(!mid_word.has_unsafe_syntax);

        let mid_word_unclosed = parse_shell_command("git status foo#'; rm -rf /");
        assert!(mid_word_unclosed.has_unsafe_syntax);
        assert_eq!(
            mid_word_unclosed.subcommands,
            vec!["git status foo#'; rm -rf /"]
        );

        let escaped_dollar_hash = parse_shell_command("git status \\$# 'a;b'");
        assert_eq!(
            escaped_dollar_hash.subcommands,
            vec!["git status \\$# 'a;b'"]
        );
        assert!(!escaped_dollar_hash.has_unsafe_syntax);

        let escaped_space_hash = parse_shell_command("git status \\ # 'a;b'");
        assert_eq!(
            escaped_space_hash.subcommands,
            vec!["git status \\ # 'a;b'"]
        );
        assert!(!escaped_space_hash.has_unsafe_syntax);

        // 行续行 `\` + `\n` 保持词首状态
        let continued_blank = parse_shell_command("git status \\\n# 'comment");
        assert_eq!(continued_blank.subcommands, vec!["git status \\"]);
        assert!(!continued_blank.has_unsafe_syntax);

        let continued_mid_word = parse_shell_command("git status a\\\n# 'comment");
        assert!(continued_mid_word.has_unsafe_syntax);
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
            "git status >&1-",
            "git status > &1",
            "git status >/dev/null.rs",
        ] {
            assert!(
                parse_shell_command(suspicious).has_unsafe_syntax,
                "可疑重定向应标记 has_unsafe_syntax = true: {suspicious}"
            );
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
            assert!(
                !parse_shell_command(benign).has_unsafe_syntax,
                "正常流重定向不应标记 has_unsafe_syntax: {benign}"
            );
            assert_eq!(
                engine.evaluate(AgentMode::Build, "bash", benign),
                PermissionAction::Allow,
                "正常流重定向应允许通过前缀白名单: {benign}"
            );
        }
    }
}
