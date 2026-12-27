//! 编排层：正在使用的模型。启动与 `/model` 走同一条路径：解析出的档案 + 接口声明 → 实际使用的
//! 窗口与思考等级，因此同一个模型无论何时启用，结果都一样。

use crate::config::{Connection, DEFAULT_CONTEXT_WINDOW, ModelProfile};
use crate::llm::{LlmTarget, ModelLimits, OpenAiClient};
use crate::models::{EffortSource, EffortSupport, ModelCatalog};

/// 尚未查询到模型目录
static NO_CATALOG: ModelCatalog = ModelCatalog::EMPTY;

/// 各接口的模型目录。只记住查到内容的结果；换了地址或密钥都算另一个接口
#[derive(Default)]
struct Catalogs(Vec<(Connection, ModelCatalog)>);

impl Catalogs {
    fn get(&self, connection: &Connection) -> Option<&ModelCatalog> {
        let mut known = self.0.iter();
        known
            .find(|(known, _)| known == connection)
            .map(|(_, catalog)| catalog)
    }

    /// 还没有目录时查询一次，返回现在有没有
    async fn load(&mut self, client: &OpenAiClient, profile: &ModelProfile) -> bool {
        if self.get(&profile.connection).is_some() {
            return true;
        }
        match client.fetch_models(&profile.target()).await {
            Ok(catalog) if catalog.is_empty() => false,
            Ok(catalog) => {
                self.0.push((profile.connection.clone(), catalog));
                true
            }
            Err(err) => {
                tracing::warn!(error = %err, "查询模型目录失败，下次需要时重试");
                false
            }
        }
    }
}

/// 启用一个模型的结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Activation {
    pub target: LlmTarget,
    /// 激活所使用的精确连接信息（保留原始 `base_url` 与 `protocol`，避免从 `endpoint` 反推畸变）
    pub connection: Connection,
    pub limits: ModelLimits,
    /// 模型不支持、因而本次没有使用的思考等级
    pub dropped_effort: Option<String>,
    pub listing: Listing,
}

/// 接口的模型列表里有没有某个模型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Listing {
    Listed,
    Missing,
    /// 接口没有给出列表
    Unknown,
}

pub struct ModelSwitcher {
    active: ModelProfile,
    effort: Option<String>,
    catalogs: Catalogs,
}

impl ModelSwitcher {
    /// 启动时启用第一个模型
    pub async fn start(client: &OpenAiClient, profile: ModelProfile) -> (Self, Activation) {
        let mut switcher = Self {
            active: profile.clone(),
            effort: None,
            catalogs: Catalogs::default(),
        };
        let activation = switcher.activate(client, profile, false).await;
        (switcher, activation)
    }

    /// 启用一个模型，由调用方把返回的结果交给 Agent。`verify` 表示须核实接口有没有这个模型
    pub async fn activate(
        &mut self,
        client: &OpenAiClient,
        profile: ModelProfile,
        verify: bool,
    ) -> Activation {
        self.active = profile;
        // 窗口已配置、又没有要核实的内容时，不必等待网络
        if verify || self.active.context_window.is_none() || self.active.reasoning_effort.is_some()
        {
            self.catalogs.load(client, &self.active).await;
        }
        self.settle()
    }

    /// 查询当前模型支持的思考等级。以前没查到、这次才查到接口声明时，
    /// 一并返回按新资料得出的结果，由调用方交给 Agent
    pub async fn refresh(&mut self, client: &OpenAiClient) -> (EffortSupport, Option<Activation>) {
        let known = self.catalogs.get(&self.active.connection).is_some();
        let learned = !known && self.catalogs.load(client, &self.active).await;
        let changed = learned.then(|| self.settle());
        (self.known_efforts(), changed)
    }

    fn settle(&mut self) -> Activation {
        let catalog = self.catalogs.get(&self.active.connection);
        let activation = settle(&self.active, catalog.unwrap_or(&NO_CATALOG));
        self.effort = activation.target.reasoning_effort.clone();
        activation
    }

    pub fn active(&self) -> &ModelProfile {
        &self.active
    }

    /// 正在发送的思考等级；`None` 表示由接口决定
    pub fn effort(&self) -> Option<&str> {
        self.effort.as_deref()
    }

    pub fn set_effort(&mut self, effort: Option<String>) {
        self.active.reasoning_effort = effort.clone();
        self.effort = effort;
    }

    /// 当前模型支持的思考等级，只使用已有的资料
    pub fn known_efforts(&self) -> EffortSupport {
        let catalog = self.catalogs.get(&self.active.connection);
        EffortSupport::resolve(catalog.unwrap_or(&NO_CATALOG), &self.active.model)
    }
}

/// 由档案与接口声明得出实际使用的窗口与思考等级
fn settle(profile: &ModelProfile, catalog: &ModelCatalog) -> Activation {
    let declared = catalog.limits(&profile.model);
    let limits = match profile.context_window {
        Some(context_window) => ModelLimits {
            context_window,
            max_output: declared.and_then(|d| d.max_output),
        },
        None => declared.unwrap_or(ModelLimits {
            context_window: DEFAULT_CONTEXT_WINDOW,
            max_output: None,
        }),
    };
    let mut target = profile.target();
    target.max_output = limits.max_output;
    let support = EffortSupport::resolve(catalog, &profile.model);
    // 无从得知支持哪些等级时，按用户写的发送
    let dropped_effort = target
        .reasoning_effort
        .take_if(|effort| support.source != EffortSource::Unknown && !support.allows(effort));
    let listing = match catalog.contains(&profile.model) {
        true => Listing::Listed,
        false if catalog.is_empty() => Listing::Unknown,
        false => Listing::Missing,
    };
    Activation {
        target,
        connection: profile.connection.clone(),
        limits,
        dropped_effort,
        listing,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(model: &str, window: Option<u64>, effort: Option<&str>) -> ModelProfile {
        ModelProfile {
            name: model.into(),
            model: model.into(),
            connection: Connection {
                base_url: "https://a.example/v1".into(),
                api_key: "k1".into(),
                protocol: crate::protocol::ApiProtocol::OpenAi,
            },
            context_window: window,
            reasoning_effort: effort.map(str::to_string),
        }
    }

    #[test]
    fn unsupported_efforts_are_dropped_whatever_the_source_says() {
        let catalog = ModelCatalog::parse(
            r#"{"data":[
            {"id":"fixed","context_window":64000,"capabilities":{"reasoning":{"supported":true}}},
            {"id":"private"}]}"#,
        )
        .unwrap();
        let settled = |model, effort| {
            let result = settle(&profile(model, None, Some(effort)), &catalog);
            (result.target.reasoning_effort, result.dropped_effort)
        };
        let max = || Some("max".to_string());
        // 接口声明不可调、内置资料没有该等级：都不发送
        assert_eq!(settled("fixed", "max"), (None, max()));
        assert_eq!(settled("gemini-3.1-pro", "max"), (None, max()));
        // 支持，或无从得知：照常发送
        assert_eq!(settled("deepseek-v4-pro", "max"), (max(), None));
        assert_eq!(
            settled("private", "extreme"),
            (Some("extreme".into()), None)
        );
    }

    #[test]
    fn configured_window_wins_over_the_declared_one() {
        let catalog = ModelCatalog::parse(
            r#"{"data":[{"id":"m","context_window":64000,"max_output_tokens":8192}]}"#,
        )
        .unwrap();
        let window = |model, configured| {
            settle(&profile(model, configured, None), &catalog)
                .limits
                .context_window
        };
        assert_eq!(window("m", None), 64_000);
        assert_eq!(window("m", Some(200_000)), 200_000);
        assert_eq!(window("other", None), DEFAULT_CONTEXT_WINDOW);

        // 用户显式配置 context_window 时仍应保留接口声明的 max_output，并同步写入 target.max_output
        let act = settle(&profile("m", Some(200_000), None), &catalog);
        assert_eq!(act.limits.context_window, 200_000);
        assert_eq!(act.limits.max_output, Some(8_192));
        assert_eq!(act.target.max_output, Some(8_192));
    }

    #[test]
    fn activation_preserves_exact_connection_and_syncs_anthropic_max_output() {
        let catalog = ModelCatalog::parse(
            r#"{"data":[{"type":"model","id":"claude-sonnet-4-6","max_input_tokens":200000,"max_tokens":64000}]}"#,
        )
        .unwrap();
        let mut p = profile("claude-sonnet-4-6", None, Some("high"));
        p.connection = Connection {
            base_url: "https://proxy.example/anthropic".into(),
            api_key: "sk-ant-k".into(),
            protocol: crate::protocol::ApiProtocol::Anthropic,
        };
        let act = settle(&p, &catalog);
        assert_eq!(act.connection, p.connection);
        assert_eq!(act.connection.base_url, "https://proxy.example/anthropic");
        assert_eq!(
            act.target.endpoint,
            "https://proxy.example/anthropic/v1/messages"
        );
        assert_eq!(act.limits.context_window, 200_000);
        assert_eq!(act.limits.max_output, Some(64_000));
        assert_eq!(act.target.max_output, Some(64_000));
    }

    #[test]
    fn catalogs_are_kept_per_address_and_key() {
        let first = profile("m", None, None).connection;
        let other_key = Connection {
            api_key: "k2".into(),
            ..first.clone()
        };
        let catalogs = Catalogs(vec![(first.clone(), ModelCatalog::EMPTY)]);
        assert!(catalogs.get(&first).is_some());
        assert!(catalogs.get(&other_key).is_none());
    }

    #[tokio::test]
    async fn a_failed_lookup_is_retried() {
        // 端口 9 没有服务，查询立即失败
        let mut failing = profile("m", None, None);
        failing.connection.base_url = "http://127.0.0.1:9/v1".into();
        let client = OpenAiClient::new(failing.target()).unwrap();
        let (switcher, activation) = ModelSwitcher::start(&client, failing).await;
        assert_eq!(activation.listing, Listing::Unknown);
        assert!(switcher.catalogs.0.is_empty());
    }

    #[tokio::test]
    async fn a_late_answer_is_applied_to_the_model_in_use() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut late = profile("fixed", None, Some("high"));
        late.connection.base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let body = r#"{"data":[{"id":"fixed","context_window":24000,"capabilities":{"reasoning":{"supported":true}}}]}"#;
            for (status, body) in [("503 Busy", ""), ("200 OK", body)] {
                // 跳过客户端建立后又放弃的连接
                let mut stream = loop {
                    let (mut stream, _) = listener.accept().unwrap();
                    if matches!(stream.read(&mut [0; 4096]), Ok(1..)) {
                        break stream;
                    }
                };
                let length = body.len();
                write!(stream, "HTTP/1.1 {status}\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n{body}").unwrap();
            }
        });

        let client = OpenAiClient::new(late.target()).unwrap();
        let (mut switcher, first) = ModelSwitcher::start(&client, late).await;
        assert_eq!(first.target.reasoning_effort.as_deref(), Some("high"));
        let (support, changed) = switcher.refresh(&client).await;
        server.join().unwrap();
        let changed = changed.expect("查到新资料后应重新得出结果");
        assert!(support.levels.is_empty());
        assert_eq!(
            (
                changed.limits.context_window,
                changed.target.reasoning_effort
            ),
            (24_000, None)
        );
        assert_eq!(switcher.effort(), None);
        // 已有资料后不再重复查询
        assert!(switcher.refresh(&client).await.1.is_none());
    }
}
