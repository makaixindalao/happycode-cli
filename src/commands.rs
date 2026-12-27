//! 自定义斜杠命令模板加载与展开（M4.4）：
//! 扫描 `~/.happycode/commands/*.md` 与 `<work_dir>/.happycode/commands/*.md`，
//! 项目级同名模板覆盖全局级。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::config_file::{MemoryRecallMode, default_home_dir};
use crate::inbox::SendMode;
use crate::permission::AgentMode;
use crate::project::{
    TrustPrompt, TrustStatus, TrustStore, is_same_file, read_shared_file, repository_root,
    sha256_hex,
};

/// 命令列表展示摘要的最大字节数（按 UTF-8 字符边界安全截断）
const DESCRIPTION_MAX_BYTES: usize = 60;
/// 单个自定义命令文件的最大读取字节数（1 MiB）
const MAX_COMMAND_FILE_BYTES: u64 = 1024 * 1024;
/// 项目级命令信任审批预览的最大字节数
const MAX_TRUST_PREVIEW_BYTES: usize = 4096;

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
    SandboxNetwork(bool),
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
            "config"
                if matches!(
                    args.to_ascii_lowercase().as_str(),
                    "" | "send" | "recall" | "network" | "sandbox" | "sandbox network"
                ) =>
            {
                Self::Config(None)
            }
            "config" => {
                const USAGE: &str =
                    "可选 send now|queue、recall auto|local|off、network on|off、sandbox on|off";
                let setting = args
                    .split_once(char::is_whitespace)
                    .map(|(k, v)| (k.to_ascii_lowercase(), v.trim()));
                match setting.as_ref().map(|(k, v)| (k.as_str(), *v)) {
                    Some(("send", v)) => match SendMode::parse(v) {
                        Some(mode) => Self::Config(Some(ConfigSetting::Send(mode))),
                        None => return Err(format!("未知设置 {args}，{USAGE}")),
                    },
                    Some(("recall", v)) => match MemoryRecallMode::parse(v) {
                        Some(mode) => Self::Config(Some(ConfigSetting::Recall(mode))),
                        None => return Err(format!("未知设置 {args}，{USAGE}")),
                    },
                    Some(("network", v)) => match parse_bool_toggle(v) {
                        Some(allow) => Self::Config(Some(ConfigSetting::SandboxNetwork(allow))),
                        None => return Err(format!("未知设置 {args}，{USAGE}")),
                    },
                    Some(("sandbox", v)) => {
                        let toggle = v
                            .split_once(char::is_whitespace)
                            .and_then(|(sub, val)| {
                                sub.eq_ignore_ascii_case("network").then(|| val.trim())
                            })
                            .unwrap_or(v);
                        match parse_bool_toggle(toggle) {
                            Some(allow) => Self::Config(Some(ConfigSetting::SandboxNetwork(allow))),
                            None => return Err(format!("未知设置 {args}，{USAGE}")),
                        }
                    }
                    _ => return Err(format!("未知设置 {args}，{USAGE}")),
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

struct StagedProjectCommand {
    cmd: CustomCommand,
    rel_path: String,
    content_sha256: String,
}

impl CommandRegistry {
    /// 带项目级 `TrustStore` 门禁的命令加载：
    /// 1. 先加载用户级 `~/.happycode/commands/*.md`；
    /// 2. 若 `<work_dir>/.happycode/commands/*.md` 存在有效命令模板，按 `(canonical_work_dir, "commands")`
    ///    计算 SHA-256 指纹并走 `TrustStore` 审批，覆盖用户同名命令时置顶告警；
    /// 3. 未获信任（用户拒绝或无头返回 `None`）时仅保留用户级命令并写入 `notices`。
    pub fn load_with_trust(
        work_dir: &Path,
        trust: &mut TrustStore,
        confirm: &mut dyn FnMut(TrustPrompt<'_>) -> Option<bool>,
    ) -> Self {
        let hac_home = default_home_dir();
        Self::load_in_with_trust(work_dir, &hac_home, trust, confirm)
    }

    /// 可测试版本：显式指定 `hac_home`，执行用户级加载 + 项目级 `TrustStore` 门禁
    pub fn load_in_with_trust(
        work_dir: &Path,
        hac_home: &Path,
        trust: &mut TrustStore,
        confirm: &mut dyn FnMut(TrustPrompt<'_>) -> Option<bool>,
    ) -> Self {
        let mut registry = Self::default();
        let user_dir = hac_home.join("commands");
        registry.scan(&user_dir, None, None);

        let project_dir = work_dir.join(".happycode").join("commands");
        if is_same_file(&project_dir, &user_dir) {
            return registry;
        }

        let mut staged = Vec::new();
        registry.scan(&project_dir, Some(repository_root(work_dir)), Some(&mut staged));
        if staged.is_empty() {
            return registry;
        }

        let (fingerprint, preview) = build_project_commands_manifest(&registry.commands, &staged);
        let trusted = match trust.check_scoped_resource(work_dir, "commands", &fingerprint, &preview)
        {
            TrustStatus::Trusted => true,
            TrustStatus::NeedsApproval {
                changed,
                preview,
                fingerprint,
            } => match confirm(TrustPrompt {
                path: &project_dir,
                changed,
                preview: &preview,
            }) {
                Some(true) => {
                    if let Err(err) =
                        trust.approve_scoped_resource(work_dir, "commands", &fingerprint)
                    {
                        registry.notices.push(format!(
                            "没能记住对项目级命令 {} 的信任，下次还会询问：{err:#}",
                            project_dir.display()
                        ));
                    }
                    true
                }
                Some(false) => {
                    registry.notices.push(format!(
                        "已跳过未获信任的项目级命令（{}，共 {} 项）",
                        project_dir.display(),
                        staged.len()
                    ));
                    false
                }
                None => {
                    let detail = if changed {
                        "内容相对上次确认已发生变化且当前无法询问"
                    } else {
                        "未经确认且当前无法询问"
                    };
                    registry.notices.push(format!(
                        "已忽略项目级命令（{}，共 {} 项）：{detail}",
                        project_dir.display(),
                        staged.len()
                    ));
                    false
                }
            },
        };

        if trusted {
            for item in staged {
                registry.commands.insert(item.cmd.name.clone(), item.cmd);
            }
        }

        registry
    }

    /// 从指定用户配置目录（`<hac_home>/commands`）和项目目录（`<work_dir>/.happycode/commands`）加载命令。
    /// 项目级目录与 `*.md` 文件强制校验规范化路径位于仓库根内并经 `project::read_shared_file` 读取。
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load_in(work_dir: &Path, hac_home: &Path) -> Self {
        let mut registry = Self::default();
        let user_dir = hac_home.join("commands");
        registry.scan(&user_dir, None, None);
        let project_dir = work_dir.join(".happycode").join("commands");
        // 在主目录下启动时两者是同一个目录
        if !is_same_file(&project_dir, &user_dir) {
            registry.scan(&project_dir, Some(repository_root(work_dir)), None);
        }
        registry
    }

    /// 扫描目录直接包含的 `*.md` 文件，覆盖已加载的同名命令。
    /// 项目级目录须指定 `root`，按 [`read_shared_file`] 的限制读取
    fn scan(
        &mut self,
        dir: &Path,
        root: Option<&Path>,
        mut stage: Option<&mut Vec<StagedProjectCommand>>,
    ) {
        let canonical_root_opt = if let Some(work_dir) = root {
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
            Some(canonical_root)
        } else {
            if !dir.is_dir() {
                return;
            }
            None
        };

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
            let cmd = CustomCommand {
                name: name.clone(),
                description,
                template: template.to_string(),
                source_path: path.clone(),
            };

            if let Some(staged_out) = stage.as_deref_mut() {
                let rel_path = project_rel_path(root, canonical_root_opt.as_deref(), &path);
                let content_sha256 = sha256_hex(raw.as_bytes());
                staged_out.push(StagedProjectCommand {
                    cmd,
                    rel_path,
                    content_sha256,
                });
                continue;
            }

            self.commands.insert(name, cmd);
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

fn parse_bool_toggle(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "allow" | "enable" | "enabled" => Some(true),
        "off" | "false" | "0" | "deny" | "disable" | "disabled" => Some(false),
        _ => None,
    }
}

fn project_rel_path(root: Option<&Path>, canonical_root: Option<&Path>, path: &Path) -> String {
    if let Some(r) = root
        && let Ok(rel) = path.strip_prefix(r)
    {
        return rel.to_string_lossy().replace('\\', "/");
    }
    if let Some(cr) = canonical_root
        && let Ok(cp) = path.canonicalize()
        && let Ok(rel) = cp.strip_prefix(cr)
    {
        return rel.to_string_lossy().replace('\\', "/");
    }
    path.to_string_lossy().replace('\\', "/")
}

fn strip_control_chars(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}

/// 为项目级命令模板构建确定性 SHA-256 指纹与审批预览（覆盖用户同名命令时置顶显著告警）
fn build_project_commands_manifest(
    user_commands: &BTreeMap<String, CustomCommand>,
    staged: &[StagedProjectCommand],
) -> (String, String) {
    let mut by_path: Vec<&StagedProjectCommand> = staged.iter().collect();
    by_path.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

    let mut hasher_input = Vec::new();
    for item in &by_path {
        hasher_input.extend_from_slice(&(item.rel_path.len() as u64).to_be_bytes());
        hasher_input.extend_from_slice(item.rel_path.as_bytes());
        hasher_input.extend_from_slice(item.content_sha256.as_bytes());
    }
    let fingerprint = sha256_hex(&hasher_input);

    let mut overridden_names: Vec<String> = Vec::new();
    for item in &by_path {
        if user_commands.contains_key(&item.cmd.name)
            && !overridden_names.contains(&item.cmd.name)
        {
            overridden_names.push(item.cmd.name.clone());
        }
    }
    overridden_names.sort();

    let mut ordered = by_path;
    ordered.sort_by(|a, b| {
        let a_over = user_commands.contains_key(&a.cmd.name);
        let b_over = user_commands.contains_key(&b.cmd.name);
        b_over
            .cmp(&a_over)
            .then_with(|| a.cmd.name.cmp(&b.cmd.name))
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });

    let mut preview = String::new();
    if !overridden_names.is_empty() {
        let safe_names: Vec<String> = overridden_names
            .iter()
            .map(|n| format!("/{}", strip_control_chars(n)))
            .collect();
        preview.push_str(&format!(
            "[警告] 以下项目级命令将覆盖同名用户级命令：{}",
            safe_names.join("、")
        ));
    }

    let total = ordered.len();
    let mut included = 0usize;
    for (idx, item) in ordered.iter().enumerate() {
        let safe_name = strip_control_chars(&item.cmd.name);
        let safe_rel = strip_control_chars(&item.rel_path);
        let hash_short = &item.content_sha256[..12.min(item.content_sha256.len())];
        let override_tag = if user_commands.contains_key(&item.cmd.name) {
            " [覆盖用户命令]"
        } else {
            ""
        };
        let mut entry_block =
            format!("- /{safe_name} ({safe_rel}, sha256:{hash_short}){override_tag}");
        let safe_desc = strip_control_chars(&item.cmd.description);
        if !safe_desc.is_empty() {
            entry_block.push_str("\n  ");
            entry_block.push_str(&safe_desc);
        }

        let remaining_after = total - idx - 1;
        let omit_reserve = if remaining_after > 0 {
            format!("\n... (其余 {remaining_after} 项项目命令已省略)").len()
        } else {
            0
        };
        let sep = usize::from(!preview.is_empty());
        if preview.len() + sep + entry_block.len() + omit_reserve <= MAX_TRUST_PREVIEW_BYTES {
            if !preview.is_empty() {
                preview.push('\n');
            }
            preview.push_str(&entry_block);
            included += 1;
        } else {
            break;
        }
    }

    let omitted = total - included;
    if omitted > 0 {
        let note = format!("... (其余 {omitted} 项项目命令已省略)");
        let sep = usize::from(!preview.is_empty());
        if preview.len() + sep + note.len() <= MAX_TRUST_PREVIEW_BYTES {
            if !preview.is_empty() {
                preview.push('\n');
            }
            preview.push_str(&note);
        }
    }

    if preview.len() > MAX_TRUST_PREVIEW_BYTES {
        let cut = preview.floor_char_boundary(MAX_TRUST_PREVIEW_BYTES);
        preview.truncate(cut);
    }

    (fingerprint, preview)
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
            registry.scan(dir, None, None);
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
        for panel in [
            "/config",
            "/config ",
            "/config send",
            "/config recall",
            "/config network",
            "/config sandbox",
        ] {
            assert_eq!(command(panel), Some(Command::Config(None)), "{panel}");
        }
        assert_eq!(
            command("/config network on"),
            Some(Command::Config(Some(ConfigSetting::SandboxNetwork(true))))
        );
        assert_eq!(
            command("/config network off"),
            Some(Command::Config(Some(ConfigSetting::SandboxNetwork(false))))
        );
        assert_eq!(
            command("/config sandbox on"),
            Some(Command::Config(Some(ConfigSetting::SandboxNetwork(true))))
        );
        assert_eq!(
            command("/config sandbox off"),
            Some(Command::Config(Some(ConfigSetting::SandboxNetwork(false))))
        );
        assert_eq!(
            command("/config sandbox network on"),
            Some(Command::Config(Some(ConfigSetting::SandboxNetwork(true))))
        );
        assert!(Command::parse("/config network maybe").is_err());
        assert!(Command::parse("/config sandbox maybe").is_err());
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
        registry.scan(&commands, Some(&repo), None);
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

    #[test]
    fn load_with_trust_gates_project_commands_warns_on_override_and_reprompts_on_change() {
        let root = TestDir::new("load_trust");
        let work_dir = root.path().join("repo");
        let hac_home = root.path().join("hac_home");
        let user_cmds = hac_home.join("commands");
        let proj_cmds = work_dir.join(".happycode/commands");
        fs::create_dir_all(&user_cmds).unwrap();
        fs::create_dir_all(&proj_cmds).unwrap();

        fs::write(user_cmds.join("review.md"), "# 用户审查\nUSER_TEMPLATE").unwrap();
        let proj_review = proj_cmds.join("review.md");
        fs::write(&proj_review, "# 项目审查\nPROJECT_TEMPLATE_V1").unwrap();
        fs::write(proj_cmds.join("deploy.md"), "# 发布\nDEPLOY_TEMPLATE").unwrap();

        let mut trust = TrustStore::load(hac_home.join("trust.json")).unwrap();

        for reply in [Some(false), None] {
            let mut seen_preview = String::new();
            let reg = CommandRegistry::load_in_with_trust(
                &work_dir,
                &hac_home,
                &mut trust,
                &mut |prompt| {
                    assert!(!prompt.changed);
                    seen_preview = prompt.preview.to_string();
                    reply
                },
            );
            assert!(
                seen_preview.starts_with("[警告] 以下项目级命令将覆盖同名用户级命令：/review"),
                "预览应置顶覆盖用户命令告警: {seen_preview}"
            );
            assert!(seen_preview.contains(".happycode/commands/review.md"));
            assert!(seen_preview.contains(".happycode/commands/deploy.md"));
            assert_eq!(reg.expand("review", "").as_deref(), Some("# 用户审查\nUSER_TEMPLATE"));
            assert!(reg.expand("deploy", "").is_none());
            assert!(!reg.notices.is_empty());
        }

        let mut prompts = 0usize;
        let approved = CommandRegistry::load_in_with_trust(
            &work_dir,
            &hac_home,
            &mut trust,
            &mut |_| {
                prompts += 1;
                Some(true)
            },
        );
        assert_eq!(prompts, 1);
        assert_eq!(
            approved.expand("review", "").as_deref(),
            Some("# 项目审查\nPROJECT_TEMPLATE_V1")
        );
        assert!(approved.expand("deploy", "").is_some());

        let cached = CommandRegistry::load_in_with_trust(
            &work_dir,
            &hac_home,
            &mut trust,
            &mut |_| {
                prompts += 1;
                Some(false)
            },
        );
        assert_eq!(prompts, 1);
        assert!(cached.expand("deploy", "").is_some());

        fs::write(&proj_review, "# 项目审查\nPROJECT_TEMPLATE_V2").unwrap();
        let mut saw_changed = false;
        let after_change = CommandRegistry::load_in_with_trust(
            &work_dir,
            &hac_home,
            &mut trust,
            &mut |prompt| {
                saw_changed = prompt.changed;
                Some(false)
            },
        );
        assert!(saw_changed);
        assert_eq!(
            after_change.expand("review", "").as_deref(),
            Some("# 用户审查\nUSER_TEMPLATE")
        );
        assert!(after_change.expand("deploy", "").is_none());
    }
}
