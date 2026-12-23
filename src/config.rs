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

use crate::config_file::{FileConfig, FileModelProfile, clean, write_setting};
use crate::inbox::SendMode;
use crate::llm::LlmTarget;
use crate::memory::MemoryRecallMode;
use crate::permission::{AgentMode, PermissionConfig};
use crate::project::{self, Confirm, TrustStore};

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

/// 一个接口：地址与发给它的密钥
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Connection {
    pub base_url: String,
    pub api_key: String,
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
        LlmTarget {
            endpoint: format!("{base_url}/chat/completions"),
            api_key: self.connection.api_key.clone(),
            model: self.model.clone(),
            reasoning_effort: self.reasoning_effort.clone(),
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
}

impl Layer {
    fn read(path: PathBuf) -> Result<Self> {
        let file = match path.exists() {
            true => FileConfig::read(&path)?,
            false => FileConfig::default(),
        };
        Ok(Self { path, file })
    }

    fn has_connection(&self) -> bool {
        clean(&self.file.base_url).is_some() || clean(&self.file.api_key).is_some()
    }

    fn base_url(&self) -> String {
        clean(&self.file.base_url).unwrap_or_else(|| DEFAULT_BASE_URL.to_string())
    }

    /// 预设及其在文件中的键名。键名两端的空白不影响匹配，但完全相同的优先
    fn preset(&self, name: &str) -> Option<(&String, &FileModelProfile)> {
        if name.is_empty() {
            return None;
        }
        let presets = &self.file.models;
        let trimmed = || presets.iter().find(|(key, _)| key.trim() == name);
        presets.get_key_value(name).or_else(trimmed)
    }
}

/// 从环境变量提取的覆盖项（独立结构便于单元测试避免修改全局环境）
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
}

impl EnvOverrides {
    fn from_process() -> Self {
        Self {
            keys: EnvKeys {
                deepseek: non_empty_env("DEEPSEEK_API_KEY"),
                openai: non_empty_env("OPENAI_API_KEY"),
                opencode: non_empty_env("OPENCODE_API_KEY"),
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
}

impl Service {
    fn of(base_url: &str) -> Option<Self> {
        let url = Url::parse(base_url).ok()?;
        let host = url.host_str()?;
        [
            ("deepseek.com", Self::DeepSeek),
            ("openai.com", Self::OpenAi),
            ("opencode.ai", Self::OpenCode),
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
        }
    }

    fn any(&self) -> Option<String> {
        let all = [&self.deepseek, &self.openai, &self.opencode];
        all.into_iter().flatten().next().cloned()
    }
}

impl Config {
    /// 加载配置。用 `-c` 指定时只使用那一份；否则为项目级叠加在用户级之上，
    /// 项目级须经 `confirm` 由用户确认，见 [`project::find_config`]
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
            let file = FileConfig::read(&path)?;
            vec![Layer { path, file }]
        } else {
            search = Some(Search::run(&work_dir, &user_path));
            let trust = TrustStore::new(default_home_dir().join("trusted"));
            let project =
                project::find_config(&work_dir, &user_path, &trust, confirm, &mut notices)?;
            project
                .map(|(path, file)| Ok(Layer { path, file }))
                .into_iter()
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
        config
    }

    /// 各层中优先级最高的一个取值
    fn first<T>(&self, pick: impl Fn(&FileConfig) -> Option<T>) -> Option<T> {
        self.layers.iter().find_map(|layer| pick(&layer.file))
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

        // 文件里的密钥是配合文件里的地址写的，不发给另一家官方服务；自建或代理地址不受限
        let service = Service::of(&base_url);
        let fits = |written_for: &str| service.is_none() || service == Service::of(written_for);
        let own = preset
            .and_then(|preset| clean(&preset.api_key))
            .filter(|_| fits(from_preset.as_deref().unwrap_or(&home.base_url())));
        let in_file = clean(&home.file.api_key).filter(|_| fits(&home.base_url()));
        let from_env = match service {
            Some(service) => self.env.keys.dedicated(service),
            None => self.env.keys.any(),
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
                 DEEPSEEK_API_KEY、OPENAI_API_KEY、OPENCODE_API_KEY 用于各自的官方接口，\
                 其他地址使用其中已设置的一个。"
            );
        };
        // 是否为同一个接口按地址比较，末尾的斜杠不算差别
        let base_url = base_url.trim_end_matches('/').to_string();
        Ok(Connection { base_url, api_key })
    }

    /// 预设的内容，以及补齐其余字段的那一层。多层都有同名预设时逐字段叠加；
    /// 地址与密钥是一套，取自同一层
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

/// hac 自己的目录：`~/.happycode`
pub fn default_home_dir() -> PathBuf {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir)
        .join(".happycode")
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

    const DEEPSEEK: &str = "https://api.deepseek.com/v1";
    const OPENCODE: &str = "https://opencode.ai/inference/go/openai/v1";

    fn layer(raw: &str) -> Layer {
        Layer {
            path: PathBuf::from("/nonexistent/config.toml"),
            file: toml::from_str(raw).unwrap(),
        }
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
            },
            ..EnvOverrides::default()
        }
    }

    fn connection(base_url: &str, api_key: &str) -> Connection {
        Connection {
            base_url: base_url.into(),
            api_key: api_key.into(),
        }
    }

    /// 写入临时配置文件并在测试结束后删除
    struct TempConfig(PathBuf);

    impl TempConfig {
        fn new(label: &str, raw: &str) -> Self {
            let dir = env::temp_dir().join(format!("happycode_{label}_{}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.toml"), raw).unwrap();
            Self(dir)
        }

        fn path(&self) -> PathBuf {
            self.0.join("config.toml")
        }

        fn start(&self, cli: CliOverrides, env: EnvOverrides) -> Config {
            Config::from_layers(vec![Layer::read(self.path()).unwrap()], cli, env)
        }

        fn restart(&self) -> ModelProfile {
            self.start(CliOverrides::default(), EnvOverrides::default())
                .initial_model()
                .unwrap()
        }
    }

    impl Drop for TempConfig {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn preset_names_and_addresses_ignore_insignificant_differences() {
        let raw = "url = \"https://a.example/v1\"\nkey = \"k\"\n[models.\" x \"]\nmodel = \"padded\"\n[models.x]\nmodel = \"exact\"\n[models.\" y\"]\nmodel = \"y1\"\n";
        let slash = CliOverrides {
            base_url: Some("https://a.example/v1/".into()),
            ..CliOverrides::default()
        };
        let cfg = config(raw, slash, EnvOverrides::default());
        assert_eq!(cfg.resolve("x", None).unwrap().model, "exact");
        assert_eq!(cfg.resolve("y", None).unwrap().model, "y1");
        assert_eq!(cfg.preset_names().collect::<Vec<_>>(), ["x", "y"]);
        let expected = connection("https://a.example/v1", "k");
        assert_eq!(cfg.resolve("x", None).unwrap().connection, expected);
    }

    const USER: &str = r#"
        base_url = "https://user.example/v1"
        api_key = "sk-user"
        model = "user-model"
        context_window = 200000
        reasoning_effort = "max"
        send_mode = "queue"
        mode = "plan"
        permission.bash = "deny"
        models.fast.model = "user-fast"
    "#;

    #[test]
    fn a_project_config_only_overrides_what_it_spells_out() {
        use crate::permission::{PermissionAction, PermissionEngine};
        let bash = |cfg: &Config| {
            PermissionEngine::new(cfg.permission.clone()).evaluate(AgentMode::Build, "bash", "ls")
        };
        let user = connection("https://user.example/v1", "sk-user");

        // 只写模型：接口、权限、默认模式仍是用户自己的
        let cfg = stacked("model = \"m1\"", USER);
        let profile = cfg.initial_model().unwrap();
        assert_eq!((profile.model.as_str(), &profile.connection), ("m1", &user));
        assert_eq!(profile.reasoning_effort.as_deref(), Some("max"));
        assert_eq!(
            (cfg.mode, cfg.send_mode),
            (AgentMode::Plan, SendMode::Queue)
        );
        assert_eq!(bash(&cfg), PermissionAction::Deny);

        // 写了地址：密钥、模型与窗口不再取用户级的，预设各自留在所属的接口
        let cfg = stacked(
            "url = \"https://project.example/v1\"\nkey = \"sk-p\"\n[models.own]\n",
            USER,
        );
        let project = connection("https://project.example/v1", "sk-p");
        let profile = cfg.initial_model().unwrap();
        assert_eq!(
            (profile.model.as_str(), &profile.connection),
            (DEFAULT_MODEL, &project)
        );
        assert_eq!(profile.context_window, None);
        assert_eq!(cfg.resolve("own", None).unwrap().connection, project);
        assert_eq!(cfg.resolve("fast", None).unwrap().connection, user);
        assert_eq!(cfg.preset_names().collect::<Vec<_>>(), ["fast", "own"]);
        assert_eq!(bash(&cfg), PermissionAction::Deny);
        // 只有地址没有密钥时报错，不借用用户级的密钥
        assert!(
            stacked("url = \"https://project.example/v1\"", USER)
                .initial_model()
                .is_err()
        );

        // 写明的偏好与权限以项目为准；`default` 表示交给接口决定
        let cfg = stacked(
            "reasoning_effort = \"default\"\npermission.bash = \"ask\"",
            USER,
        );
        assert_eq!(cfg.initial_model().unwrap().reasoning_effort, None);
        assert_eq!(bash(&cfg), PermissionAction::Ask);
    }

    #[test]
    fn presets_with_the_same_name_are_layered_field_by_field() {
        let user = "url = \"https://a.example/v1\"\nkey = \"k\"\n[models.pro]\nmodel = \"m2\"\nkey = \"k-pro\"\ncontext_window = 64000\n";
        let resolve = |project: &str| stacked(project, user).resolve("pro", None).unwrap();
        let own = connection("https://a.example/v1", "k-pro");

        let tuned = resolve("[models.pro]\nreasoning_effort = \"high\"\n");
        assert_eq!((tuned.model.as_str(), &tuned.connection), ("m2", &own));
        assert_eq!(tuned.context_window, Some(64_000));
        assert_eq!(tuned.reasoning_effort.as_deref(), Some("high"));
        // 换了模型，原来的窗口不再适用
        let renamed = resolve("[models.pro]\nmodel = \"m3\"\n");
        assert_eq!((renamed.model.as_str(), &renamed.connection), ("m3", &own));
        assert_eq!(renamed.context_window, None);
        // 项目另有接口时，用户的预设仍连自己的接口；写明地址的预设不借用用户的预设密钥
        let elsewhere = "url = \"https://p.example/v1\"\nkey = \"kp\"\n[models.pro]\n";
        assert_eq!(resolve(elsewhere).connection, own);
        let moved = resolve(&format!("{elsewhere}url = \"https://q.example/v1\"\n"));
        assert_eq!(moved.connection, connection("https://q.example/v1", "kp"));
    }

    #[test]
    fn project_files_are_checked_again_before_saving() {
        let user = TempConfig::new("recheck_user", "url = \"https://a.example/v1\"\nkey = \"k\"\nmodel = \"good\"\n");
        let project = TempConfig::new("recheck_project", "[models.fast]\nmodel = \"x\"\n");
        let layers = [&project, &user].map(|saved| Layer::read(saved.path()).unwrap());
        let mut cfg = Config {
            work_dir: project.0.clone(),
            search: Some(Search::run(&project.0, &user.path())),
            ..Config::from_layers(layers.to_vec(), CliOverrides::default(), EnvOverrides::default())
        };
        // 只有这个项目才有的预设不能写进用户级配置
        let fast = cfg.resolve("fast", None).unwrap();
        assert!(matches!(cfg.save_model(&fast).unwrap(), Saved::No(reason) if reason.contains("项目级")));
        let plain = cfg.resolve("x", None).unwrap();
        assert_eq!(cfg.save_model(&plain).unwrap(), Saved::To(user.path()));

        // 切换分支后，原来的文件清空、消失或被专用位置取代，都不再写
        let mut refuses = |step: &str| {
            assert!(cfg.save_model(&plain).is_err(), "{step}");
            assert!(cfg.save_effort("x", Some("high")).is_err(), "{step}");
            assert!(cfg.save_send_mode(SendMode::Queue).is_err(), "{step}");
        };
        fs::write(project.path(), "# 模板\n").unwrap();
        refuses("清空");
        fs::remove_file(project.path()).unwrap();
        refuses("删除");
        fs::write(project.path(), "[models.fast]\nmodel = \"x\"\n").unwrap();
        fs::create_dir_all(project.0.join(".happycode")).unwrap();
        fs::write(project.0.join(".happycode/config.toml"), "model = \"other\"\n").unwrap();
        refuses("被取代");
        assert_eq!(fs::read_to_string(project.path()).unwrap(), "[models.fast]\nmodel = \"x\"\n");
    }

    #[test]
    fn a_project_window_applies_to_every_model_on_the_same_interface() {
        let user = "url = \"https://a.example/v1\"\nkey = \"k\"\ncontext_window = 160000\n[models.fast]\nmodel = \"x\"\n[models.wide]\nmodel = \"y\"\ncontext_window = 90000\n";
        let window = |project: &str, name| {
            stacked(project, user).resolve(name, None).unwrap().context_window
        };
        let project = "context_window = 24000\n";
        assert_eq!(window(project, "x"), Some(24_000));
        assert_eq!(window(project, "fast"), Some(24_000));
        assert_eq!(window(project, "wide"), Some(90_000));
        // 项目另有接口时，它的窗口与用户的预设无关
        let own = format!("{project}url = \"https://p.example/v1\"\nkey = \"kp\"\n");
        assert_eq!(window(&own, "fast"), Some(160_000));
    }

    #[test]
    fn a_project_config_that_appears_later_is_noticed_before_saving() {
        let user = TempConfig::new("appear_user", "url = \"https://a.example/v1\"\nkey = \"k\"\nmodel = \"good\"\n");
        let project = TempConfig::new("appear_project", "title = \"博客\"\n");
        let mut cfg = Config {
            work_dir: project.0.clone(),
            search: Some(Search::run(&project.0, &user.path())),
            ..Config::from_layers(
                vec![Layer::read(user.path()).unwrap()],
                CliOverrides::default(),
                EnvOverrides::default(),
            )
        };
        // 别的工具的配置不影响保存
        let other = cfg.resolve("x", None).unwrap();
        assert_eq!(cfg.save_model(&other).unwrap(), Saved::To(user.path()));
        let before = fs::read_to_string(user.path()).unwrap();
        fs::write(project.path(), "model = \"other\"\nsend_mode = \"now\"\n").unwrap();
        assert!(cfg.save_model(&other).is_err());
        assert!(cfg.save_send_mode(SendMode::Queue).is_err());
        assert!(cfg.save_effort("x", Some("high")).is_err());
        assert_eq!(fs::read_to_string(user.path()).unwrap(), before);
    }

    #[test]
    fn a_project_config_that_changes_later_is_noticed_before_saving() {
        let user = TempConfig::new("now_user", "url = \"https://a.example/v1\"\nkey = \"k\"\nmodel = \"good\"\n");
        let started_with = "send_mode = \"now\"\n[models.same]\n";
        let project = TempConfig::new("now_project", started_with);
        let start = |layers: &[&TempConfig]| Config {
            work_dir: project.0.clone(),
            search: Some(Search::run(&project.0, &user.path())),
            ..Config::from_layers(
                layers.iter().map(|saved| Layer::read(saved.path()).unwrap()).collect(),
                CliOverrides::default(),
                EnvOverrides::default(),
            )
        };
        let mut cfg = start(&[&project, &user]);
        // 与模型同名的预设也只属于这个项目
        let same = cfg.resolve("same", None).unwrap();
        assert!(matches!(cfg.save_model(&same).unwrap(), Saved::No(reason) if reason.contains("项目级")));
        // 自己写入的不算变化；用户级配置可以被另一个 hac 改动
        assert_eq!(cfg.save_send_mode(SendMode::Queue).unwrap(), project.path());
        write_setting(&user.path(), &["model"], "other").unwrap();
        assert_eq!(cfg.save_effort("good", Some("high")).unwrap(), user.path());

        // 切换分支后同一位置换了内容；启动时没有同意使用的配置也一样
        fs::write(project.path(), started_with).unwrap();
        let plain = cfg.resolve("x", None).unwrap();
        let before = fs::read_to_string(user.path()).unwrap();
        for mut cfg in [start(&[&project, &user]), start(&[&user])] {
            fs::write(project.path(), "send_mode = \"now\"\nreasoning_effort = \"low\"\n").unwrap();
            assert!(cfg.save_model(&plain).is_err());
            assert!(cfg.save_send_mode(SendMode::Queue).is_err());
            assert!(cfg.save_effort("x", Some("high")).is_err());
        }
        assert_eq!(fs::read_to_string(user.path()).unwrap(), before);
    }

    #[test]
    fn settings_are_saved_to_the_layer_that_defines_them() {
        let user = TempConfig::new(
            "layers_user",
            "api_key = \"k\"\nmodel = \"a\"\n[models.pro]\nreasoning_effort = \"low\"\n",
        );
        let project = TempConfig::new("layers_project", "model = \"b\"\nsend_mode = \"now\"\n");
        let start = || {
            let layers = [&project, &user]
                .map(|saved| Layer::read(saved.path()).unwrap())
                .to_vec();
            Config {
                work_dir: project.0.clone(),
            search: Some(Search::run(&project.0, &user.path())),
                ..Config::from_layers(layers, CliOverrides::default(), EnvOverrides::default())
            }
        };
        let mut cfg = start();
        assert_eq!(cfg.save_send_mode(SendMode::Queue).unwrap(), project.path());
        assert_eq!(cfg.save_effort("x", Some("high")).unwrap(), user.path());
        assert_eq!(cfg.save_effort("pro", Some("max")).unwrap(), user.path());
        let chosen = cfg.resolve("pro", None).unwrap();
        assert_eq!(cfg.save_model(&chosen).unwrap(), Saved::To(project.path()));
        let next = start();
        assert_eq!(next.initial_model().unwrap(), chosen);
        assert_eq!(chosen.reasoning_effort.as_deref(), Some("max"));
        assert_eq!(next.send_mode, SendMode::Queue);
    }

    #[test]
    fn each_official_service_only_receives_its_own_key() {
        let resolve = |raw: &str, cli, env| {
            let found = config(raw, cli, env).initial_model();
            found.map(|profile| profile.connection.api_key).ok()
        };
        let none = CliOverrides::default;
        let file = "base_url = \"https://api.deepseek.com/v1\"\napi_key = \"file\"";
        let key = |key: &str| Some(key.to_string());

        // 无关的环境变量不会盖过配置里的密钥；对应的仍然优先于配置文件
        assert_eq!(
            resolve(file, none(), keys(None, Some("openai"))),
            key("file")
        );
        assert_eq!(
            resolve(file, none(), keys(Some("ds"), Some("openai"))),
            key("ds")
        );
        // 没有对应的密钥时宁可报错，也不把别家的密钥发出去
        assert_eq!(resolve("", none(), keys(None, Some("openai"))), None);
        assert_eq!(
            resolve(
                "",
                at("https://api.openai.com/v1"),
                keys(Some("ds"), Some("openai"))
            ),
            key("openai")
        );
        assert_eq!(
            resolve("", at("https://api.openai.com/v1"), keys(Some("ds"), None)),
            None
        );
        // 文件里的密钥是给文件里的地址用的，不随临时地址或预设发给另一家
        assert_eq!(
            resolve(file, at("https://api.openai.com/v1"), keys(None, None)),
            None
        );
        assert_eq!(
            resolve(
                file,
                at("https://api.openai.com/v1"),
                keys(None, Some("openai"))
            ),
            key("openai")
        );
        assert_eq!(
            resolve(file, at("http://localhost:1/v1"), keys(None, None)),
            key("file")
        );
        let preset =
            format!("model = \"gpt\"\n{file}\n[models.gpt]\nurl = \"https://api.openai.com/v1\"\n");
        assert_eq!(resolve(&preset, none(), keys(None, None)), None);
        assert_eq!(
            resolve(&preset, none(), keys(None, Some("openai"))),
            key("openai")
        );
        // 域名须完整匹配
        assert_eq!(
            resolve(
                "",
                at("https://notdeepseek.com/v1"),
                keys(None, Some("openai"))
            ),
            key("openai")
        );

        // 自建地址：写在文件里就用文件的密钥，本次临时指定就优先用环境里的
        let own = "base_url = \"https://llm.example/v1\"\napi_key = \"file\"";
        assert_eq!(resolve(own, none(), keys(Some("ds"), None)), key("file"));
        assert_eq!(
            resolve(own, at("http://localhost:1/v1"), keys(Some("ds"), None)),
            key("ds")
        );
        assert_eq!(
            resolve(
                "url = \"https://llm.example/v1\"",
                none(),
                keys(Some("ds"), None)
            ),
            key("ds")
        );
    }

    const PRESETS: &str = r#"
        base_url = "https://api.deepseek.com/v1"
        api_key = "sk-top"
        model = "deepseek-chat"
        context_window = 160000
        reasoning_effort = "high"

        [models.flash]
        model = "deepseek-v4.1-flash"
        context_window = 200000

        [models.pro]
        model = "deepseek-v4-pro"
        url = "https://opencode.ai/inference/go/openai/v1"
        key = "sk-pro"
        context_window = 256000
        reasoning_effort = "max"

        [models.deepseek-reasoner]
    "#;

    #[test]
    fn presets_inherit_what_they_leave_out() {
        let cfg = config(PRESETS, CliOverrides::default(), EnvOverrides::default());
        let summary = |name: &str| {
            let found = cfg.resolve(name, None).unwrap();
            (
                found.model,
                found.connection,
                found.context_window,
                found.reasoning_effort,
            )
        };
        let high = Some("high".to_string());
        let top = connection(DEEPSEEK, "sk-top");
        assert_eq!(
            summary("flash"),
            (
                "deepseek-v4.1-flash".into(),
                top.clone(),
                Some(200_000),
                high.clone()
            )
        );
        assert_eq!(
            summary(" pro "),
            (
                "deepseek-v4-pro".into(),
                connection(OPENCODE, "sk-pro"),
                Some(256_000),
                Some("max".into())
            )
        );
        // 缺省 model 字段时等于预设别名
        assert_eq!(
            summary("deepseek-reasoner"),
            ("deepseek-reasoner".into(), top, Some(160_000), high)
        );
        assert_eq!(
            cfg.preset_names().collect::<Vec<_>>(),
            ["deepseek-reasoner", "flash", "pro"]
        );
        assert_eq!(cfg.initial_model().unwrap().name, "deepseek-chat");

        let target = cfg.resolve("pro", None).unwrap().target();
        assert_eq!(target.endpoint, format!("{OPENCODE}/chat/completions"));
    }

    #[test]
    fn a_model_id_stays_on_the_connection_in_use() {
        let cfg = config(PRESETS, CliOverrides::default(), EnvOverrides::default());
        let pro = cfg.resolve("pro", None).unwrap();
        let bare = cfg.resolve("other-model", Some(&pro.connection)).unwrap();
        assert_eq!(bare.connection, pro.connection);
        // 预设自己的窗口与思考等级不会带给别的模型
        assert_eq!(bare.context_window, Some(160_000));
        assert_eq!(bare.reasoning_effort.as_deref(), Some("high"));
        // 预设总是用它自己的接口
        assert_eq!(
            cfg.resolve("flash", Some(&pro.connection))
                .unwrap()
                .connection
                .base_url,
            DEEPSEEK
        );
    }

    #[test]
    fn command_line_address_applies_to_the_whole_run() {
        let cli = CliOverrides {
            model: Some("pro".into()),
            ..at("https://proxy.local/v1")
        };
        let cfg = config(PRESETS, cli, EnvOverrides::default());
        let started = cfg.initial_model().unwrap();
        assert_eq!(started.model, "deepseek-v4-pro");
        assert_eq!(
            started.connection,
            connection("https://proxy.local/v1", "sk-pro")
        );
        assert_eq!(started.context_window, Some(256_000));
        assert_eq!(
            cfg.resolve("pro", Some(&started.connection)).unwrap(),
            started
        );
    }

    #[test]
    fn saved_effort_takes_effect_on_the_next_start() {
        let saved = TempConfig::new(
            "save_effort",
            "api_key = \"k\"\nreasoning_effort = \"low\"\n[models.pro]\nreasoning_effort = \"high\"\n[models.flash]\n",
        );
        let start = || saved.start(CliOverrides::default(), EnvOverrides::default());
        let effort = |cfg: &Config, name| cfg.resolve(name, None).unwrap().reasoning_effort;

        // 通用等级：本次与下次启动都对没有单独指定等级的模型生效
        let mut cfg = start();
        assert_eq!(
            cfg.save_effort("some-model", Some("max")).unwrap(),
            saved.path()
        );
        for cfg in [&cfg, &start()] {
            assert_eq!(effort(cfg, "flash").as_deref(), Some("max"));
            assert_eq!(effort(cfg, "other").as_deref(), Some("max"));
            assert_eq!(effort(cfg, "pro").as_deref(), Some("high"));
        }
        // 预设单独指定了等级时只改该预设；`default` 不会退回通用等级
        cfg.save_effort("pro", None).unwrap();
        for cfg in [&cfg, &start()] {
            assert_eq!(effort(cfg, "pro"), None);
            assert_eq!(effort(cfg, "flash").as_deref(), Some("max"));
        }
        // 配置写坏时报错，而不是改存到别处
        fs::write(saved.path(), "api_key = ").unwrap();
        assert!(cfg.save_effort("other", None).is_err());
    }

    #[test]
    fn a_model_is_saved_only_if_the_next_start_would_use_it_the_same_way() {
        let raw = "base_url = \"https://a.example/v1\"\n[models.pro]\napi_key = \"sk-pro\"\n[models.b]\nurl = \"https://b.example/v1\"\nkey = \"kb\"\n[models.plain]\n";
        let saved = TempConfig::new("save_model", raw);
        let plain = CliOverrides::default;
        let try_save = |cfg: &Config, name: &str, current: Option<&Connection>| {
            let profile = cfg.resolve(name, current).unwrap();
            matches!(cfg.clone().save_model(&profile).unwrap(), Saved::To(_))
        };
        let untouched = || assert_eq!(fs::read_to_string(saved.path()).unwrap(), raw);

        // 密钥只写在预设里：换成模型 ID 后重启会缺少密钥，不保存
        let cfg = saved.start(plain(), EnvOverrides::default());
        let pro = cfg.resolve("pro", None).unwrap();
        assert!(!try_save(&cfg, "bare", Some(&pro.connection)));
        // 别家接口上的模型 ID，重启后会连回默认接口
        let b = cfg.resolve("b", None).unwrap();
        assert!(!try_save(&cfg, "bare", Some(&b.connection)));
        // 地址只在本次有效：来自命令行或环境变量，预设也一样
        let cfg = saved.start(at("https://tmp.example/v1"), keys(Some("ds"), None));
        assert!(!try_save(&cfg, "plain", None) && !try_save(&cfg, "bare", None));
        let env = EnvOverrides {
            base_url: Some("https://tmp.example/v1".into()),
            ..keys(Some("ds"), None)
        };
        assert!(!try_save(&saved.start(plain(), env.clone()), "bare", None));
        // 环境变量指定了模型或另一个地址：保存了重启后也不是它
        let fixed_model = EnvOverrides {
            model: Some("m1".into()),
            ..keys(Some("ds"), None)
        };
        assert!(!try_save(&saved.start(plain(), fixed_model), "bare", None));
        let elsewhere = saved.start(plain(), env);
        assert!(!try_save(
            &elsewhere,
            "bare",
            Some(&connection("https://a.example/v1", "ds"))
        ));
        untouched();

        // 重启后完全一致才保存；固定在环境变量里的密钥视为仍然存在
        let cfg = saved.start(plain(), keys(Some("ds"), None));
        assert!(try_save(&cfg, "bare", None));
        assert!(try_save(&cfg, "b", None));
        assert_eq!(saved.restart(), b);

        // 运行期间文件里的地址被改掉：以文件现在的内容为准
        fs::write(saved.path(), raw.replace("a.example", "moved.example")).unwrap();
        assert!(!try_save(&cfg, "bare", None));
    }

    #[test]
    fn parses_default_mode_and_permission_rules_with_cli_override() {
        use crate::permission::{PermissionAction, PermissionEngine};

        let raw = r#"
            mode = "plan"
            [permission]
            edit = "ask"
            [permission.bash]
            "*" = "ask"
            "rm *" = "deny"
            [permission.plan.bash]
            "git status *" = "allow"
            [permission.build]
            edit = "allow"
        "#;
        let cfg = config(raw, CliOverrides::default(), EnvOverrides::default());
        assert_eq!(cfg.mode, AgentMode::Plan);

        let engine = PermissionEngine::new(cfg.permission.clone());
        let check = |mode, tool, target| engine.evaluate(mode, tool, target);
        assert_eq!(
            check(AgentMode::Build, "edit_file", "src/main.rs"),
            PermissionAction::Allow
        );
        assert_eq!(
            check(AgentMode::Plan, "bash", "git status -s"),
            PermissionAction::Allow
        );
        assert_eq!(
            check(AgentMode::Plan, "bash", "rm -rf target"),
            PermissionAction::Deny
        );

        // 命令行的 --mode 覆盖配置
        let cli = CliOverrides {
            mode: Some(AgentMode::Build),
            ..CliOverrides::default()
        };
        assert_eq!(
            config(raw, cli, EnvOverrides::default()).mode,
            AgentMode::Build
        );
    }
}
