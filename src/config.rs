//! 基础设施层：运行时配置。
//!
//! 各层配置（默认值 < 用户级文件 < 项目级文件 < 环境变量 < 命令行）保留来源，不预先合并成一份：
//! - 上层只覆盖它写明的字段，没写的仍取自下层，因此项目配置不会让用户的权限规则悄悄失效；
//! - 接口地址、密钥与默认模型是一套，总是取自同一层，避免把一家服务的密钥发给另一家；
//! - 启动、运行中切换模型、判断「保存后下次启动会怎样」都由 [`Config::resolve`] 按同一规则得出，
//!   区别只在于有哪些层参与。

use anyhow::{Context, Result, bail};
use reqwest::Url;
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::config_file::{
    FileConfig, FileHooksConfig, FileMcpConfig, FileModelProfile, FileSandboxConfig,
    MemoryRecallMode, clean, write_bool_setting, write_setting,
};
pub use crate::config_file::default_home_dir;
use crate::inbox::SendMode;
use crate::permission::{AgentMode, PermissionConfig};
use crate::project::{self, Confirm, TrustStore};
use crate::protocol::{ApiProtocol, LlmTarget};

/// 默认对接 DeepSeek 的 OpenAI 兼容接口
pub const DEFAULT_BASE_URL: &str = "https://api.deepseek.com/v1";
pub const DEFAULT_MODEL: &str = "deepseek-chat";
pub const DEFAULT_CONFIG_FILE: &str = "config.toml";
/// 思考等级的特殊取值：不发送该字段，由接口决定
pub const DEFAULT_EFFORT: &str = "default";
/// 兜底上下文窗口：仅在用户未配置、且无法从接口 `/models` 获取时使用
pub const DEFAULT_CONTEXT_WINDOW: u64 = 128_000;
const MIN_CONTEXT_WINDOW: u64 = 8_000;

/// 命令行覆盖参数（由 main.rs 的 clap 解析后传入）
#[derive(Debug, Default, Clone)]
pub struct CliOverrides {
    pub config: Option<PathBuf>,
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub mode: Option<AgentMode>,
}

/// 一个接口：地址、发给它的密钥与通信协议
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Connection {
    pub base_url: String,
    pub api_key: String,
    pub protocol: ApiProtocol,
}

/// 按名称解析出的模型：连到哪里、用什么设置
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelProfile {
    /// 在配置中的名称：预设别名或模型 ID
    pub name: String,
    /// 发给接口的模型 ID
    pub model: String,
    pub connection: Connection,
    /// 用户显式配置的上下文窗口；`None` 表示以接口声明为准
    pub context_window: Option<u64>,
    /// 用户想用的思考等级；`None` 表示由接口决定
    pub reasoning_effort: Option<String>,
}

impl ModelProfile {
    pub fn target(&self) -> LlmTarget {
        let base_url = self.connection.base_url.trim_end_matches('/');
        let protocol = self.connection.protocol;
        let endpoint = match protocol {
            ApiProtocol::OpenAi => {
                if base_url.ends_with("/chat/completions") {
                    base_url.to_string()
                } else {
                    format!("{base_url}/chat/completions")
                }
            }
            ApiProtocol::Anthropic => {
                if base_url.ends_with("/messages") {
                    base_url.to_string()
                } else if base_url.ends_with("/v1") {
                    format!("{base_url}/messages")
                } else {
                    format!("{base_url}/v1/messages")
                }
            }
        };
        LlmTarget {
            endpoint,
            api_key: self.connection.api_key.clone(),
            model: self.model.clone(),
            reasoning_effort: self.reasoning_effort.clone(),
            protocol,
            max_output: None,
        }
    }
}

/// 保存默认模型的结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Saved {
    To(PathBuf),
    /// 没有保存，附原因
    No(&'static str),
}

/// 运行时配置
#[derive(Debug, Clone, Default)]
pub struct Config {
    /// 默认权限模式（`build` 或 `plan`）
    pub mode: AgentMode,
    /// 模型运行期间按回车后的发送方式
    pub send_mode: SendMode,
    /// 自动记忆召回策略（`auto` / `local` / `off`）
    pub memory_recall: MemoryRecallMode,
    /// 可选：专门用于语义召回记忆的轻量模型预设别名或模型 ID
    pub memory_recall_model: Option<String>,
    /// `[permission]` 细粒度权限规则配置
    pub permission: PermissionConfig,
    /// `[sandbox]` 子进程 OS 沙箱配置（项目层写明即覆盖，未写沿用用户层）
    pub sandbox: FileSandboxConfig,
    /// `[mcp]` 按需 stdio MCP 服务器配置（项目层写明即覆盖，未写沿用用户层）
    pub mcp: FileMcpConfig,
    /// `[hooks]` 生命周期钩子配置（项目层写明即覆盖，未写沿用用户层）
    pub hooks: FileHooksConfig,
    pub work_dir: PathBuf,
    pub project_guide: Option<(PathBuf, String)>,
    /// 加载时跳过了哪些内容及原因
    pub notices: Vec<String>,
    /// 配置文件，优先级由高到低；至少有一层
    layers: Vec<Layer>,
    env: EnvOverrides,
    cli: CliOverrides,
    /// 启动时查找项目级配置的结果；用 `-c` 指定配置时不查找
    search: Option<Search>,
}

/// 查找到的项目级配置及其内容，不论用户是否同意使用；没有时 `found` 为 `None`
#[derive(Debug, Clone, PartialEq, Eq)]
struct Search {
    user_config: PathBuf,
    found: Option<(PathBuf, FileConfig)>,
}

impl Search {
    fn run(work_dir: &Path, user_config: &Path) -> Self {
        let read = |path: PathBuf| {
            let raw = fs::read_to_string(&path).unwrap_or_default();
            match FileConfig::parse(&raw) {
                Ok(Some(file)) => Some((path, file)),
                // 别的工具的同名文件不算
                Ok(None) => None,
                Err(_) => Some((path, FileConfig::default())),
            }
        };
        Self {
            user_config: user_config.to_path_buf(),
            found: project::locate_config(work_dir, user_config).and_then(read),
        }
    }
}

/// 一份配置文件；文件还不存在时内容为空，保存设置时新建
#[derive(Debug, Clone, Default)]
struct Layer {
    path: PathBuf,
    file: FileConfig,
    /// 文件顶层显式写明的键集合（用于精确区分“未写”与“显式写空表”）
    keys: BTreeSet<String>,
}

impl Layer {
    fn read(path: PathBuf) -> Result<Self> {
        let (file, keys) = match path.exists() {
            true => {
                let raw = fs::read_to_string(&path)
                    .with_context(|| format!("读取配置文件失败：{}", path.display()))?;
                FileConfig::parse_with_keys(&raw)
                    .with_context(|| format!("配置文件格式有误：{}", path.display()))?
                    .unwrap_or_default()
            }
            false => (FileConfig::default(), BTreeSet::new()),
        };
        Ok(Self { path, file, keys })
    }

    fn from_file(path: PathBuf, raw: &str) -> Result<Self> {
        let (file, keys) = FileConfig::parse_with_keys(raw)
            .with_context(|| format!("配置文件格式有误：{}", path.display()))?
            .unwrap_or_default();
        Ok(Self { path, file, keys })
    }

    fn has_connection(&self) -> bool {
        clean(&self.file.base_url).is_some() || clean(&self.file.api_key).is_some()
    }

    fn base_url(&self) -> String {
        clean(&self.file.base_url).unwrap_or_else(|| DEFAULT_BASE_URL.to_string())
    }

    /// 按名称查找预设，返回配置中的原键名（保存时按它定位）与内容
    fn preset(&self, name: &str) -> Option<(&String, &FileModelProfile)> {
        self.file
            .models
            .iter()
            .find(|(key, _)| key.trim() == name)
    }
}

#[derive(Debug, Default, Clone)]
struct EnvOverrides {
    keys: EnvKeys,
    base_url: Option<String>,
    model: Option<String>,
    context_window: Option<u64>,
}

#[derive(Debug, Default, Clone)]
struct EnvKeys {
    deepseek: Option<String>,
    openai: Option<String>,
    opencode: Option<String>,
    anthropic: Option<String>,
    generic: Option<String>,
}

impl EnvOverrides {
    fn from_process() -> Self {
        Self {
            keys: EnvKeys {
                deepseek: non_empty_env("DEEPSEEK_API_KEY"),
                openai: non_empty_env("OPENAI_API_KEY"),
                opencode: non_empty_env("OPENCODE_API_KEY"),
                anthropic: non_empty_env("ANTHROPIC_API_KEY"),
                generic: non_empty_env("LLM_API_KEY"),
            },
            base_url: non_empty_env("LLM_BASE_URL"),
            model: non_empty_env("LLM_MODEL"),
            context_window: non_empty_env("LLM_CONTEXT_WINDOW").and_then(|v| v.parse::<u64>().ok()),
        }
    }
}

/// 有专用密钥环境变量的官方服务
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Service {
    DeepSeek,
    OpenAi,
    OpenCode,
    Anthropic,
}

impl Service {
    fn of(base_url: &str) -> Option<Self> {
        let url = Url::parse(base_url).ok()?;
        let host = url.host_str()?.trim_end_matches('.');
        [
            ("deepseek.com", Self::DeepSeek),
            ("openai.com", Self::OpenAi),
            ("opencode.ai", Self::OpenCode),
            ("anthropic.com", Self::Anthropic),
        ]
        .into_iter()
        .find(|(domain, _)| {
            host.strip_suffix(domain)
                .is_some_and(|rest| rest.is_empty() || rest.ends_with('.'))
        })
        .map(|(_, service)| service)
    }
}

impl EnvKeys {
    fn dedicated(&self, service: Service) -> Option<String> {
        match service {
            Service::DeepSeek => self.deepseek.clone(),
            Service::OpenAi => self.openai.clone(),
            Service::OpenCode => self.opencode.clone(),
            Service::Anthropic => self.anthropic.clone(),
        }
    }
}

impl Config {
    /// 加载配置。用 `-c` 指定时只使用那一份；否则为项目级叠加在用户级之上，
    /// 项目级须经 `confirm` 由用户确认，见 [`project::find_config_with_raw`]
    pub fn load(cli: &CliOverrides, confirm: Confirm<'_>) -> Result<Self> {
        let work_dir = env::current_dir().context("无法获取当前工作目录")?;
        let user_path = user_config_path();
        let mut notices = Vec::new();

        let explicit = cli
            .config
            .clone()
            .or_else(|| non_empty_env("HAPPYCODE_CONFIG").map(PathBuf::from));
        let mut search = None;
        let layers = if let Some(path) = explicit {
            let raw = fs::read_to_string(&path)
                .with_context(|| format!("读取配置文件失败：{}", path.display()))?;
            vec![Layer::from_file(path, &raw)?]
        } else {
            search = Some(Search::run(&work_dir, &user_path));
            let mut trust = TrustStore::load(default_home_dir().join("trust.json"))?;
            let project = project::find_config_with_raw(
                &work_dir,
                &user_path,
                &mut trust,
                confirm,
                &mut notices,
            )?;
            let project_layer = match project {
                Some((path, raw, _)) => Some(Layer::from_file(path, &raw)?),
                None => None,
            };
            project_layer
                .into_iter()
                .map(Ok)
                .chain([Layer::read(user_path)])
                .collect::<Result<_>>()?
        };

        let mut config = Self::from_layers(layers, cli.clone(), EnvOverrides::from_process());
        config.project_guide = project::discover_guide(&work_dir, &mut notices);
        config.work_dir = work_dir;
        config.notices = notices;
        config.search = search;
        Ok(config)
    }

    fn from_layers(layers: Vec<Layer>, cli: CliOverrides, env: EnvOverrides) -> Self {
        let mut config = Self {
            layers,
            env,
            cli,
            ..Self::default()
        };
        config.mode = config
            .cli
            .mode
            .or(config.first(|file| file.mode))
            .unwrap_or_default();
        config.send_mode = config.first(|file| file.send_mode).unwrap_or_default();
        config.memory_recall = config.first(|file| file.memory_recall).unwrap_or_default();
        config.memory_recall_model = config.first(|file| clean(&file.memory_recall_model));
        let written = |file: &FileConfig| {
            Some(&file.permission)
                .filter(|rules| **rules != PermissionConfig::default())
                .cloned()
        };
        config.permission = config.first(written).unwrap_or_default();
        config.sandbox = config
            .first_section("sandbox", |file| &file.sandbox)
            .unwrap_or_default();
        config.mcp = config
            .first_section("mcp", |file| &file.mcp)
            .unwrap_or_default();
        config.hooks = config
            .first_section("hooks", |file| &file.hooks)
            .unwrap_or_default();
        config
    }

    /// 各层中优先级最高的一个取值
    fn first<T>(&self, pick: impl Fn(&FileConfig) -> Option<T>) -> Option<T> {
        self.layers.iter().find_map(|layer| pick(&layer.file))
    }

    /// 各层中优先级最高且显式写明的配置节（保留空表覆写语义）
    fn first_section<T: Clone + Default + PartialEq>(
        &self,
        key: &str,
        pick: impl Fn(&FileConfig) -> &T,
    ) -> Option<T> {
        self.layers.iter().find_map(|layer| {
            let value = pick(&layer.file);
            (layer.keys.contains(key) || *value != T::default()).then(|| value.clone())
        })
    }

    /// 与第 `at` 层共用一个接口的各层：以写明接口的层为界，它上面没有写明接口的层也用它的接口。
    /// 其中的地址、密钥、模型与窗口是一套，不与别的接口混用
    fn connected_layers(&self, at: usize) -> &[Layer] {
        let (above, below) = self.layers.split_at(at);
        let start = above.iter().rposition(Layer::has_connection).map_or(0, |at| at + 1);
        let end = below.iter().position(Layer::has_connection);
        &self.layers[start..end.map_or(self.layers.len(), |end| at + end + 1)]
    }

    /// 已存在的配置文件，优先级由高到低
    pub fn config_paths(&self) -> impl Iterator<Item = &Path> {
        self.layers
            .iter()
            .map(|layer| layer.path.as_path())
            .filter(|path| path.exists())
    }

    /// 启动时使用的模型
    pub fn initial_model(&self) -> Result<ModelProfile> {
        let in_file = || {
            let mut layers = self.connected_layers(0).iter();
            layers.find_map(|layer| clean(&layer.file.model))
        };
        let name = clean(&self.cli.model)
            .or_else(|| self.env.model.clone())
            .or_else(in_file)
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());
        self.resolve(&name, None)
    }

    /// 按名称解析模型。`name` 是预设别名时使用预设，省略的字段继承它所在那层的顶层配置；
    /// 否则视为模型 ID，连到 `current`（正在使用的接口），没有时连到默认接口
    pub fn resolve(&self, name: &str, current: Option<&Connection>) -> Result<ModelProfile> {
        let name = name.trim();
        let found = self.find_preset(name);
        let home = found.as_ref().map_or(0, |(_, home)| *home);
        let preset = found.as_ref().map(|(preset, _)| preset);
        let layers = self.connected_layers(home);
        let connection = match (preset, current) {
            (None, Some(current)) => current.clone(),
            _ => self.connection(preset, layers)?,
        };
        let usable = |window: &u64| *window >= MIN_CONTEXT_WINDOW;
        let shared_window = || {
            let in_file = || layers.iter().find_map(|layer| layer.file.context_window);
            self.env.context_window.or_else(in_file).filter(usable)
        };
        Ok(ModelProfile {
            name: name.to_string(),
            model: preset
                .and_then(|preset| clean(&preset.model))
                .unwrap_or_else(|| name.to_string()),
            connection,
            context_window: preset
                .and_then(|preset| preset.context_window)
                .filter(usable)
                .or_else(shared_window),
            reasoning_effort: preset
                .and_then(|preset| clean(&preset.reasoning_effort))
                .or_else(|| self.first(|file| clean(&file.reasoning_effort)))
                .filter(|effort| effort != DEFAULT_EFFORT),
        })
    }

    /// 供自定义子代理角色解析 `[models.*]` 预设；未命中预设时沿用 `current` 连接替换模型名
    pub fn resolve_model_target(&self, name: &str, current: &Connection) -> Result<LlmTarget> {
        let key = name.trim();
        if key.is_empty() {
            bail!("模型名称或预设别名不能为空");
        }
        let profile = self.resolve(key, Some(current))?;
        if profile.connection.base_url.trim().is_empty() {
            bail!("模型 `{key}` 缺少 base_url");
        }
        if profile.connection.api_key.trim().is_empty() {
            bail!("模型 `{key}` 缺少 API Key");
        }
        Ok(profile.target())
    }

    /// 确定接口地址，以及能发给这个地址的密钥
    fn connection(
        &self,
        preset: Option<&FileModelProfile>,
        layers: &[Layer],
    ) -> Result<Connection> {
        let home = layers.last().cloned().unwrap_or_default();
        let from_cli = clean(&self.cli.base_url);
        let from_preset = preset.and_then(|preset| clean(&preset.base_url));
        // 地址由用户在本次运行的环境里指定时，环境里的密钥与它是一套
        let set_by_environment =
            from_cli.is_some() || (from_preset.is_none() && self.env.base_url.is_some());
        let base_url = from_cli
            .clone()
            .or_else(|| from_preset.clone())
            .or_else(|| self.env.base_url.clone())
            .unwrap_or_else(|| home.base_url());

        // 文件里的密钥只发给与它同属一类的接口：官方服务密钥绝不外泄给第三方/自定义地址，
        // 写给自定义地址的密钥也不发给官方服务
        let service = Service::of(&base_url);
        let fits = |written_for: &str| Service::of(written_for) == service;
        let own = preset
            .and_then(|preset| clean(&preset.api_key))
            .filter(|_| fits(from_preset.as_deref().unwrap_or(&home.base_url())));
        let in_file = clean(&home.file.api_key).filter(|_| fits(&home.base_url()));
        let from_env = match service {
            Some(service) => self.env.keys.dedicated(service),
            None => self.env.keys.generic.clone(),
        };
        // 预设写明的密钥优先，除非它的地址已被命令行换掉
        let api_key = if from_cli.is_some() {
            from_env.or(own).or(in_file)
        } else if service.is_some() || set_by_environment {
            own.or(from_env).or(in_file)
        } else {
            own.or(in_file).or(from_env)
        };
        let Some(api_key) = api_key else {
            bail!(
                "未检测到 API Key：没有可用于 {base_url} 的密钥。\n\
                 请在 ~/.happycode/{DEFAULT_CONFIG_FILE} 中填写 api_key，或设置对应的环境变量：\
                 DEEPSEEK_API_KEY、OPENAI_API_KEY、OPENCODE_API_KEY、ANTHROPIC_API_KEY 用于各自的官方接口，\
                 自定义或第三方代理地址请设置 LLM_API_KEY（或在配置文件中为该地址显式填写 api_key）。"
            );
        };
        // 是否为同一个接口按地址比较，末尾的斜杠不算差别
        let base_url = base_url.trim_end_matches('/').to_string();
        // 只要 CLI / 环境变量 / 预设改变了 base_url，就绝不继承被覆盖层的 home.file.protocol
        let explicit_protocol = if from_cli.is_some() || set_by_environment {
            None
        } else if from_preset.is_some() {
            preset.and_then(|p| p.protocol)
        } else {
            preset.and_then(|p| p.protocol).or(home.file.protocol)
        };
        let protocol =
            explicit_protocol.unwrap_or_else(|| ApiProtocol::infer_from_base_url(&base_url));
        Ok(Connection {
            base_url,
            api_key,
            protocol,
        })
    }

    /// 预设的内容，以及补齐其余字段的那一层。多层都有同名预设时逐字段叠加；
    /// 地址、密钥与协议是一套，取自同一连接层
    fn find_preset(&self, name: &str) -> Option<(FileModelProfile, usize)> {
        let found: Vec<_> = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(at, layer)| Some((at, layer.preset(name)?.1)))
            .collect();
        let connected = found.iter().find(|(_, preset)| {
            clean(&preset.base_url).is_some() || clean(&preset.api_key).is_some()
        });
        let named = found
            .iter()
            .position(|(_, preset)| clean(&preset.model).is_some());
        let home = connected.or(named.map(|at| &found[at])).or(found.first())?.0;
        // 窗口是针对模型写的，不取比模型更低的层
        let mut about_model = found.iter().take(named.map_or(found.len(), |at| at + 1));
        let preset = FileModelProfile {
            model: named.and_then(|at| clean(&found[at].1.model)),
            base_url: connected.and_then(|(_, preset)| preset.base_url.clone()),
            api_key: connected.and_then(|(_, preset)| preset.api_key.clone()),
            protocol: match connected {
                Some((_, preset)) => preset.protocol,
                None => found.iter().find_map(|(_, preset)| preset.protocol),
            },
            context_window: about_model.find_map(|(_, preset)| preset.context_window),
            reasoning_effort: found
                .iter()
                .find_map(|(_, preset)| clean(&preset.reasoning_effort)),
        };
        Some((preset, home))
    }

    pub fn is_preset(&self, name: &str) -> bool {
        self.find_preset(name).is_some()
    }

    /// 全部预设的别名，按字典序排列
    pub fn preset_names(&self) -> impl Iterator<Item = &str> {
        let keys = self
            .layers
            .iter()
            .flat_map(|layer| layer.file.models.keys());
        let names: BTreeSet<&str> = keys
            .map(|key| key.trim())
            .filter(|key| !key.is_empty())
            .collect();
        names.into_iter()
    }

    /// 保存发送方式，返回写入的路径
    pub fn save_send_mode(&mut self, mode: SendMode) -> Result<PathBuf> {
        let at = self.preference_layer(|file| file.send_mode.is_some())?;
        self.layers[at].file.send_mode = Some(mode);
        self.write(at, &["send_mode"], mode.as_str())
    }

    /// 保存自动记忆召回策略，返回写入的路径
    pub fn save_memory_recall(&mut self, mode: MemoryRecallMode) -> Result<PathBuf> {
        let at = self.preference_layer(|file| file.memory_recall.is_some())?;
        self.layers[at].file.memory_recall = Some(mode);
        self.write(at, &["memory_recall"], mode.as_str())
    }

    /// 保存沙箱联网开关（`[sandbox].allow_network`），返回写入的路径
    pub fn save_sandbox_allow_network(&mut self, allow: bool) -> Result<PathBuf> {
        let on_disk = self.on_disk()?;
        if on_disk.is_empty() {
            bail!("没有可写入的配置文件");
        }
        let at = on_disk
            .iter()
            .position(|layer| {
                layer.keys.contains("sandbox") || layer.file.sandbox != FileSandboxConfig::default()
            })
            .unwrap_or(on_disk.len() - 1);
        let path = self.layers[at].path.clone();
        write_bool_setting(&path, &["sandbox", "allow_network"], allow)?;
        self.layers[at].file.sandbox.allow_network = Some(allow);
        self.layers[at].keys.insert("sandbox".to_string());
        self.sandbox.allow_network = Some(allow);
        if let Some(search) = &mut self.search {
            *search = Search::run(&self.work_dir, &search.user_config);
        }
        Ok(path)
    }

    /// 若配置了专用记忆召回模型，解析为可发送的 `LlmTarget`（默认不带高思考等级，保证召回低延迟）
    pub fn resolve_recall_target(
        &self,
        current: &Connection,
    ) -> Result<Option<(LlmTarget, String)>> {
        let Some(name) = self.memory_recall_model.as_deref() else {
            return Ok(None);
        };
        let profile = self.resolve(name, Some(current))?;
        let mut target = profile.target();
        target.reasoning_effort = None;
        Ok(Some((target, profile.model)))
    }

    /// 记住思考等级并保存，返回写入的路径。预设单独指定了等级时改预设，否则改通用等级
    pub fn save_effort(&mut self, name: &str, effort: Option<&str>) -> Result<PathBuf> {
        let value = effort.unwrap_or(DEFAULT_EFFORT);
        let on_disk = self.on_disk()?;
        let own = on_disk.iter().enumerate().find_map(|(at, layer)| {
            let (key, preset) = layer.preset(name)?;
            clean(&preset.reasoning_effort)?;
            Some((at, key.clone()))
        });
        if let Some((at, key)) = own {
            if let Some(preset) = self.layers[at].file.models.get_mut(&key) {
                preset.reasoning_effort = Some(value.to_string());
            }
            return self.write(at, &["models", &key, "reasoning_effort"], value);
        }
        let at = self.preference_layer(|file| clean(&file.reasoning_effort).is_some())?;
        self.layers[at].file.reasoning_effort = Some(value.to_string());
        self.write(at, &["reasoning_effort"], value)
    }

    /// 仅在内存中更新运行期思考等级，供后续派发子代理同步生效（不写盘）。
    /// `name` 为 `Some` 且对应预设显式声明了 `reasoning_effort` 时仅更新该预设，
    /// 否则更新顶层通用等级。
    pub fn set_runtime_effort(&mut self, name: Option<&str>, effort: Option<&str>) {
        let value = effort.unwrap_or(DEFAULT_EFFORT).to_string();
        if let Some(name) = name {
            let own = self.layers.iter().enumerate().find_map(|(at, layer)| {
                let (key, preset) = layer.preset(name)?;
                clean(&preset.reasoning_effort)?;
                Some((at, key.clone()))
            });
            if let Some((at, key)) = own {
                if let Some(preset) = self.layers[at].file.models.get_mut(&key) {
                    preset.reasoning_effort = Some(value);
                }
                return;
            }
        }
        if let Some(at) = self
            .layers
            .iter()
            .position(|layer| clean(&layer.file.reasoning_effort).is_some())
        {
            self.layers[at].file.reasoning_effort = Some(value);
        } else if let Some(layer) = self.layers.first_mut() {
            layer.file.reasoning_effort = Some(value);
        } else {
            self.layers.push(Layer {
                path: PathBuf::new(),
                file: FileConfig {
                    reasoning_effort: Some(value),
                    ..FileConfig::default()
                },
                keys: BTreeSet::new(),
            });
        }
    }

    #[cfg(test)]
    pub(crate) fn default_for_test(
        base_url: &str,
        api_key: &str,
        model: &str,
        work_dir: PathBuf,
    ) -> Self {
        Self {
            work_dir,
            layers: vec![Layer {
                path: PathBuf::new(),
                file: FileConfig {
                    base_url: Some(base_url.to_string()),
                    api_key: Some(api_key.to_string()),
                    model: Some(model.to_string()),
                    ..FileConfig::default()
                },
                keys: BTreeSet::new(),
            }],
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn insert_test_preset(
        &mut self,
        alias: &str,
        model: &str,
        base_url: &str,
        api_key: &str,
        context_window: Option<u64>,
        reasoning_effort: Option<&str>,
    ) {
        if self.layers.is_empty() {
            self.layers.push(Layer {
                path: PathBuf::new(),
                file: FileConfig::default(),
                keys: BTreeSet::new(),
            });
        }
        self.layers[0].file.models.insert(
            alias.to_string(),
            FileModelProfile {
                model: Some(model.to_string()),
                base_url: Some(base_url.to_string()),
                api_key: Some(api_key.to_string()),
                protocol: None,
                context_window,
                reasoning_effort: reasoning_effort.map(str::to_string),
            },
        );
    }

    /// 各层配置文件现在的内容，保存设置时据此决定写到哪里。用户级配置可能刚被另一个 hac 改过，
    /// 以文件为准；项目级配置若与启动时不同（如切换了分支），正在使用的设置已经过时，不再保存
    fn on_disk(&self) -> Result<Vec<Layer>> {
        if let Some(search) = &self.search {
            let now = Search::run(&self.work_dir, &search.user_config);
            if now != *search {
                let (path, _) = now.found.or_else(|| search.found.clone()).unwrap_or_default();
                bail!("项目级配置 {} 在启动后有变化，请重启 hac", path.display());
            }
        }
        let layers = self.layers.iter().map(|layer| Layer::read(layer.path.clone()));
        layers.collect()
    }

    /// 个人偏好写到第几层：默认为最下层（用户级）；上层自己指定了该项时改那里，否则下次启动会被它覆盖
    fn preference_layer(&self, defines: impl Fn(&FileConfig) -> bool) -> Result<usize> {
        let on_disk = self.on_disk()?;
        let at = on_disk.iter().position(|layer| defines(&layer.file));
        Ok(at.unwrap_or(on_disk.len() - 1))
    }

    /// 把一项设置写进第 `at` 层的文件，返回写入的路径
    fn write(&mut self, at: usize, keys: &[&str], value: &str) -> Result<PathBuf> {
        let path = self.layers[at].path.clone();
        write_setting(&path, keys, value)?;
        // hac 自己写入的不算变化
        if let Some(search) = &mut self.search {
            *search = Search::run(&self.work_dir, &search.user_config);
        }
        Ok(path)
    }

    /// 把正在使用的模型保存为默认。保存后重启若会连到别的接口、换用别的密钥、
    /// 用上别的模型或无法启动，则不保存，并说明原因
    pub fn save_model(&mut self, profile: &ModelProfile) -> Result<Saved> {
        // 下次启动时命令行参数不再生效
        let restarted = |layers: &[Layer], env: &EnvOverrides| {
            Self::from_layers(layers.to_vec(), CliOverrides::default(), env.clone())
        };
        let mut layers = self.on_disk()?;
        let current = restarted(&layers, &self.env);
        let connected = current.connected_layers(0);
        let defined = connected
            .iter()
            .position(|layer| clean(&layer.file.model).is_some());
        let at = defined.unwrap_or(connected.len() - 1);
        layers[at].file.model = Some(profile.name.clone());
        let same_after = |layers: &[Layer], env: &EnvOverrides| {
            restarted(layers, env).initial_model().is_ok_and(|next| {
                next.model == profile.model && next.connection == profile.connection
            })
        };
        // 地址和模型的环境变量可能长期设置，也可能只为这一次；两种情况下都一致才保存。
        // 密钥通常固定写在 shell 配置里，视为仍然存在；文件里没写地址时，地址也只能来自环境变量
        let no_address = |layer: &Layer| clean(&layer.file.base_url).is_none();
        let lasting = EnvOverrides {
            keys: self.env.keys.clone(),
            base_url: self
                .env
                .base_url
                .clone()
                .filter(|_| layers.iter().all(no_address)),
            ..EnvOverrides::default()
        };
        let (now, later) = (same_after(&layers, &self.env), same_after(&layers, &lasting));
        if self.env.model.is_some() && !now && later {
            return Ok(Saved::No("环境变量 LLM_MODEL 指定了另一个模型"));
        }
        if !now || !later {
            return Ok(Saved::No("它用的接口或密钥不是下次启动时的默认值"));
        }
        // 写进用户级配置后对所有项目生效，不能依赖这个项目才有的内容
        let without_project = restarted(&layers[at..], &lasting);
        if !same_after(&layers[at..], &lasting)
            || current.is_preset(&profile.name) != without_project.is_preset(&profile.name)
        {
            return Ok(Saved::No("它来自项目级配置，不能设为所有项目的默认模型"));
        }
        self.write(at, &["model"], &profile.name).map(Saved::To)
    }
}

/// 用户级配置，对所有项目生效
fn user_config_path() -> PathBuf {
    default_home_dir().join(DEFAULT_CONFIG_FILE)
}

fn non_empty_env(name: &str) -> Option<String> {
    clean(&env::var(name).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config_file::{FileHookRule, SandboxMode};

    const DEEPSEEK: &str = "https://api.deepseek.com/v1";
    const OPENCODE: &str = "https://opencode.ai/inference/go/openai/v1";

    fn layer(raw: &str) -> Layer {
        Layer::from_file(PathBuf::from("/nonexistent/config.toml"), raw).unwrap()
    }

    fn config(raw: &str, cli: CliOverrides, env: EnvOverrides) -> Config {
        Config::from_layers(vec![layer(raw)], cli, env)
    }

    /// 项目级叠加在用户级之上
    fn stacked(project: &str, user: &str) -> Config {
        let layers = vec![layer(project), layer(user)];
        Config::from_layers(layers, CliOverrides::default(), EnvOverrides::default())
    }

    fn at(base_url: &str) -> CliOverrides {
        CliOverrides {
            base_url: Some(base_url.into()),
            ..CliOverrides::default()
        }
    }

    fn keys(deepseek: Option<&str>, openai: Option<&str>) -> EnvOverrides {
        EnvOverrides {
            keys: EnvKeys {
                deepseek: deepseek.map(Into::into),
                openai: openai.map(Into::into),
                opencode: None,
                anthropic: None,
                generic: None,
            },
            ..EnvOverrides::default()
        }
    }

    fn connection(base_url: &str, api_key: &str) -> Connection {
        Connection {
            base_url: base_url.into(),
            api_key: api_key.into(),
            protocol: ApiProtocol::infer_from_base_url(base_url),
        }
    }

    #[test]
    fn keys_are_only_sent_to_the_service_they_belong_to() {
        let ds_file = "api_key = \"sk-ds\"";
        let resolved = config(ds_file, at(OPENCODE), keys(None, None)).initial_model();
        assert!(resolved.is_err());

        let env = keys(Some("env-ds"), Some("env-oa"));
        let model = config(ds_file, at("https://api.openai.com/v1"), env)
            .initial_model()
            .unwrap();
        assert_eq!(model.connection.api_key, "env-oa");

        // 同名官方子域名视为同一服务；前缀相似的其他域名不是
        let fake = "https://evil-deepseek.com/v1";
        assert_eq!(Service::of("https://sub.deepseek.com/v1"), Some(Service::DeepSeek));
        assert_eq!(Service::of(fake), None);
        let env = keys(Some("env-ds"), None);
        let model = config(ds_file, at("https://sub.deepseek.com/v1"), env)
            .initial_model()
            .unwrap();
        assert_eq!(model.connection.api_key, "env-ds");

        // 预设为另一家官方服务指定了地址却没有自己的密钥时，不能借用顶层密钥
        let mixed = format!("{ds_file}\n[models.oa]\nbase_url = \"https://api.openai.com/v1\"");
        assert!(config(&mixed, CliOverrides::default(), keys(None, None)).resolve("oa", None).is_err());
        let env = keys(None, Some("env-oa"));
        let oa = config(&mixed, CliOverrides::default(), env).resolve("oa", None).unwrap();
        assert_eq!(oa.connection.api_key, "env-oa");

        // 同一服务下，预设写明的密钥优先于环境变量；地址被命令行换掉时改用环境变量
        let with_own = "api_key = \"top\"\n[models.alt]\napi_key = \"alt-key\"";
        let env = keys(Some("env-ds"), None);
        let alt = config(with_own, CliOverrides::default(), env.clone())
            .resolve("alt", None)
            .unwrap();
        assert_eq!(alt.connection.api_key, "alt-key");
        let alt = config(with_own, at(DEEPSEEK), env)
            .resolve("alt", None)
            .unwrap();
        assert_eq!(alt.connection.api_key, "env-ds");
    }

    #[test]
    fn switching_to_a_raw_model_id_stays_on_the_current_connection() {
        let cfg = config(
            "api_key = \"k1\"\n[models.other]\nbase_url = \"https://other.example/v1\"\napi_key = \"k2\"",
            CliOverrides::default(),
            EnvOverrides::default(),
        );
        let current = connection("https://other.example/v1", "k2");
        let resolved = cfg.resolve("raw-id", Some(&current)).unwrap();
        assert_eq!(resolved.connection, current);
        assert_eq!(resolved.model, "raw-id");
    }

    #[test]
    fn project_layers_keep_user_preferences_and_isolate_connections() {
        let user = "base_url = \"https://user.example/v1\"\napi_key = \"u\"\nmodel = \"u-model\"\nsend_mode = \"queue\"\nreasoning_effort = \"high\"\n[permission]\nread = \"deny\"\n[models.u]\nmodel = \"user-preset\"\n[models.shared]\nmodel = \"s-model\"\ncontext_window = 64000\n";
        let project = "base_url = \"https://proj.example/v1\"\napi_key = \"p\"\n[models.shared]\nreasoning_effort = \"low\"\n";
        let cfg = stacked(project, user);
        assert_eq!(cfg.send_mode, SendMode::Queue);
        assert_eq!(
            crate::permission::PermissionEngine::new(cfg.permission.clone())
                .evaluate(AgentMode::Build, "read_file", "a.rs"),
            crate::permission::PermissionAction::Deny
        );
        let init = cfg.initial_model().unwrap();
        assert_eq!(init.connection, connection("https://proj.example/v1", "p"));
        // 项目层没有写默认模型，但写了连接：不能把用户层的默认模型套到项目连接上
        assert_eq!(init.model, DEFAULT_MODEL);
        // 预设跨层合并时，model/window 取自用户层，effort 取自项目层，连接跟着 model 所在层
        let shared = cfg.resolve("shared", None).unwrap();
        assert_eq!(shared.connection, connection("https://user.example/v1", "u"));
        assert_eq!(shared.model, "s-model");
        assert_eq!(shared.context_window, Some(64_000));
        assert_eq!(shared.reasoning_effort.as_deref(), Some("low"));
    }

    #[test]
    fn project_config_overrides_sandbox_mcp_and_hooks_sections_even_when_empty() {
        let user = r#"
api_key = "k"

[sandbox]
mode = "off"

[mcp.servers.u]
command = "u-mcp"

[[hooks.stop]]
command = "echo user"
"#;
        let inherit = stacked("model = \"m\"\n", user);
        assert_eq!(inherit.sandbox.mode, Some(SandboxMode::Off));
        assert!(inherit.mcp.servers.contains_key("u"));
        assert_eq!(inherit.hooks.stop.len(), 1);

        let override_some = stacked(
            r#"
[sandbox]
mode = "read-only"

[mcp]

[[hooks.stop]]
command = "echo proj"
"#,
            user,
        );
        assert_eq!(override_some.sandbox.mode, Some(SandboxMode::ReadOnly));
        assert!(override_some.mcp.servers.is_empty());
        assert_eq!(
            override_some.hooks.stop,
            vec![FileHookRule {
                matcher: "*".to_string(),
                command: "echo proj".to_string(),
                timeout_secs: None,
                strict: false,
            }]
        );
    }

    #[test]
    fn saving_preferences_and_models_guards_against_drift_and_env_overrides() {
        let dir = env::temp_dir().join(format!("happycode_config_save_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let user_path = dir.join("user.toml");
        let project_path = dir.join("proj.toml");
        fs::write(&user_path, "api_key = \"u\"\nmodel = \"m1\"\n").unwrap();
        fs::write(&project_path, "[models.local]\nmodel = \"lm\"\n").unwrap();

        let layers = vec![
            Layer::read(project_path.clone()).unwrap(),
            Layer::read(user_path.clone()).unwrap(),
        ];
        let mut cfg = Config::from_layers(layers, CliOverrides::default(), EnvOverrides::default());
        let local = cfg.resolve("local", None).unwrap();
        assert_eq!(
            cfg.save_model(&local).unwrap(),
            Saved::No("它来自项目级配置，不能设为所有项目的默认模型")
        );
        let saved = cfg.save_send_mode(SendMode::Queue).unwrap();
        assert_eq!(saved, user_path);
        fs::write(&project_path, "model = \"m2\"\n[models.local]\nmodel = \"lm\"\n").unwrap();
        let m1 = cfg.resolve("m1", None).unwrap();
        assert_eq!(cfg.save_model(&m1).unwrap(), Saved::To(project_path.clone()));
        assert!(fs::read_to_string(&project_path).unwrap().contains("model = \"m1\""));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_model_target_validates_and_resolves_presets_and_raw_ids() {
        let cfg = config(
            "api_key = \"top\"\n[models.fast]\nmodel = \"fast-id\"\nbase_url = \"https://fast.example/v1\"\napi_key = \"fk\"\nreasoning_effort = \"low\"\n",
            CliOverrides::default(),
            EnvOverrides::default(),
        );
        let current = connection("https://cur.example/v1", "ck");
        let fast = cfg.resolve_model_target("fast", &current).unwrap();
        assert_eq!(fast.endpoint, "https://fast.example/v1/chat/completions");
        assert_eq!(fast.api_key, "fk");
        assert_eq!(fast.model, "fast-id");
        assert_eq!(fast.reasoning_effort.as_deref(), Some("low"));

        let raw = cfg.resolve_model_target("raw-model", &current).unwrap();
        assert_eq!(raw.endpoint, "https://cur.example/v1/chat/completions");
        assert_eq!(raw.api_key, "ck");
        assert_eq!(raw.model, "raw-model");

        assert!(cfg.resolve_model_target("   ", &current).is_err());
    }

    #[test]
    fn resolve_recall_target_clears_reasoning_effort() {
        let cfg = config(
            "api_key = \"k\"\nmemory_recall_model = \"mini\"\n[models.mini]\nmodel = \"mini-id\"\nreasoning_effort = \"high\"\n",
            CliOverrides::default(),
            EnvOverrides::default(),
        );
        let (target, model) = cfg
            .resolve_recall_target(&connection(DEEPSEEK, "k"))
            .unwrap()
            .unwrap();
        assert_eq!(model, "mini-id");
        assert_eq!(target.reasoning_effort, None);
    }

    #[test]
    fn anthropic_protocol_inference_and_api_key_isolation() {
        let mut env = EnvOverrides::default();
        env.keys.anthropic = Some("sk-ant-env".to_string());
        env.keys.deepseek = Some("sk-ds-env".to_string());

        // 官方 Anthropic 地址自动识别协议、优先使用 ANTHROPIC_API_KEY 且不外泄给 DeepSeek
        let cfg = config(
            "base_url = \"https://api.anthropic.com\"\nmodel = \"claude-sonnet-4-6\"\n",
            CliOverrides::default(),
            env.clone(),
        );
        let target = cfg.initial_model().unwrap().target();
        assert_eq!(target.protocol, ApiProtocol::Anthropic);
        assert_eq!(target.endpoint, "https://api.anthropic.com/v1/messages");
        assert_eq!(target.api_key, "sk-ant-env");

        // 第三方代理可显式指定 protocol = "anthropic"
        let proxy_cfg = config(
            "base_url = \"https://gateway.example/claude\"\napi_key = \"gw-key\"\nprotocol = \"anthropic\"\nmodel = \"claude-opus-4-6\"\n",
            CliOverrides::default(),
            EnvOverrides::default(),
        );
        let proxy_target = proxy_cfg.initial_model().unwrap().target();
        assert_eq!(proxy_target.protocol, ApiProtocol::Anthropic);
        assert_eq!(proxy_target.endpoint, "https://gateway.example/claude/v1/messages");
        assert_eq!(proxy_target.api_key, "gw-key");

        // Anthropic 官方密钥不得发给 DeepSeek 官方接口
        let mut only_ant = EnvOverrides::default();
        only_ant.keys.anthropic = Some("sk-ant-only".to_string());
        let ds_cfg = config(
            "base_url = \"https://api.deepseek.com/v1\"\nmodel = \"deepseek-chat\"\n",
            CliOverrides::default(),
            only_ant,
        );
        assert!(ds_cfg.initial_model().is_err());
    }

    #[test]
    fn official_keys_never_leak_to_unofficial_urls_and_fqdn_dot_is_normalized() {
        // FQDN 末尾点必须归一化识别为官方服务，防止绕过服务归属校验
        assert_eq!(
            Service::of("https://api.deepseek.com./v1"),
            Some(Service::DeepSeek)
        );
        assert_eq!(
            Service::of("https://api.anthropic.com./v1"),
            Some(Service::Anthropic)
        );

        // 文件中的 DeepSeek 官方密钥与环境变量 DEEPSEEK_API_KEY 均绝不能发给未知第三方 URL
        let ds_file = "api_key = \"sk-official-ds\"";
        let ds_env = keys(Some("env-ds"), Some("env-oa"));
        assert!(
            config(ds_file, at("https://evil-deepseek.com/v1"), ds_env.clone())
                .initial_model()
                .is_err()
        );

        // 预设切往第三方 URL 且未自带 api_key 时，也不能借用顶层官方密钥或官方环境变量
        let preset_third_party =
            "api_key = \"sk-official-ds\"\n[models.third]\nbase_url = \"https://proxy.example/v1\"\n";
        assert!(
            config(preset_third_party, CliOverrides::default(), ds_env)
                .resolve("third", None)
                .is_err()
        );

        // 第三方 URL 显式设置 LLM_API_KEY 时可使用 generic 密钥；官方 URL 不使用第三方文件密钥
        let mut generic_env = EnvOverrides::default();
        generic_env.keys.deepseek = Some("env-ds".to_string());
        generic_env.keys.generic = Some("sk-generic-llm".to_string());
        let custom = config(ds_file, at("https://proxy.example/v1"), generic_env)
            .initial_model()
            .unwrap();
        assert_eq!(custom.connection.api_key, "sk-generic-llm");

        let custom_file = "base_url = \"https://proxy.example/v1\"\napi_key = \"sk-proxy\"\n";
        assert!(
            config(custom_file, at(DEEPSEEK), EnvOverrides::default())
                .initial_model()
                .is_err()
        );
    }

    #[test]
    fn overridden_base_url_does_not_inherit_stale_protocol_across_presets_env_or_layers() {
        // 1) 顶层声明 protocol = "anthropic"，但预设换到 OpenAI 兼容地址且未声明 protocol -> 自动推断 OpenAi
        let cross_preset = r#"
base_url = "https://gateway.example/claude"
api_key = "gw-ant"
protocol = "anthropic"

[models.ds]
base_url = "https://api.deepseek.com/v1"
api_key = "sk-ds"
model = "deepseek-chat"
"#;
        let ds = config(cross_preset, CliOverrides::default(), EnvOverrides::default())
            .resolve("ds", None)
            .unwrap();
        assert_eq!(ds.connection.protocol, ApiProtocol::OpenAi);
        assert_eq!(ds.target().endpoint, "https://api.deepseek.com/v1/chat/completions");
        assert_eq!(ds.target().max_output, None);

        // 2) 顶层声明 protocol = "anthropic"，环境变量 LLM_BASE_URL 换到 OpenAI -> 不继承顶层 Anthropic 协议
        let env_override = EnvOverrides {
            base_url: Some("https://api.openai.com/v1".to_string()),
            keys: EnvKeys {
                openai: Some("sk-oa".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        let via_env = config(cross_preset, CliOverrides::default(), env_override)
            .initial_model()
            .unwrap();
        assert_eq!(via_env.connection.protocol, ApiProtocol::OpenAi);

        // 3) 跨层同名预设：项目层提供新 base_url（无 protocol）时，绝不继承用户层旧 protocol
        let user = r#"
[models.shared]
base_url = "https://gw.example/claude"
api_key = "u-ant"
protocol = "anthropic"
model = "claude-sonnet-4-6"
"#;
        let project = r#"
[models.shared]
base_url = "https://api.deepseek.com/v1"
api_key = "p-ds"
model = "deepseek-chat"
"#;
        let shared = stacked(project, user).resolve("shared", None).unwrap();
        assert_eq!(shared.connection.protocol, ApiProtocol::OpenAi);
        assert_eq!(shared.connection.api_key, "p-ds");
    }

    #[test]
    fn save_sandbox_allow_network_persists_bool_and_updates_runtime_config() {
        let dir = env::temp_dir().join(format!("happycode_sb_net_save_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let user_path = dir.join("user.toml");
        fs::write(&user_path, "api_key = \"u\"\nmodel = \"m1\"\n").unwrap();

        let layers = vec![Layer::read(user_path.clone()).unwrap()];
        let mut cfg = Config::from_layers(layers, CliOverrides::default(), EnvOverrides::default());
        assert_eq!(cfg.sandbox.allow_network, None);

        let saved_path = cfg.save_sandbox_allow_network(true).unwrap();
        assert_eq!(saved_path, user_path);
        assert_eq!(cfg.sandbox.allow_network, Some(true));
        let reread = FileConfig::read(&user_path).unwrap();
        assert_eq!(reread.sandbox.allow_network, Some(true));

        cfg.save_sandbox_allow_network(false).unwrap();
        assert_eq!(cfg.sandbox.allow_network, Some(false));
        let reread = FileConfig::read(&user_path).unwrap();
        assert_eq!(reread.sandbox.allow_network, Some(false));

        let _ = fs::remove_dir_all(&dir);
    }
}
