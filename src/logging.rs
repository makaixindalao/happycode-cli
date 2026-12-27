//! 按天滚动的本地文件调试日志（M4.3）：
//! 将结构化 `tracing` 事件异步写入 `~/.happycode/logs/hac.log.YYYY-MM-DD`，
//! 绝不向交互式终端的 stdout / stderr 输出日志。

use std::env;
use std::fs;
use std::path::PathBuf;
use tracing_appender::non_blocking::WorkerGuard;
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::EnvFilter;

/// 未配置 `HAC_LOG` / `RUST_LOG` 时的默认日志级别过滤器
const DEFAULT_LOG_FILTER: &str = "happycode=info,hac=info";

/// 后台异步日志写线程守护句柄；需在进程生命周期内持有以确保缓冲日志完整刷盘
pub struct LogGuard {
    _guard: WorkerGuard,
    pub log_dir: PathBuf,
}

/// 默认日志目录：`~/.happycode/logs`
pub fn default_logs_dir() -> PathBuf {
    crate::config_file::default_home_dir().join("logs")
}

/// 初始化按天滚动的非阻塞文件日志。
/// 目录或日志文件无法写入（如曾用 sudo 运行过），或全局 subscriber 已被初始化时，返回 `None` 而不中断主流程。
pub fn init_file_logging() -> Option<LogGuard> {
    let log_dir = default_logs_dir();
    fs::create_dir_all(&log_dir).ok()?;

    let file_appender = RollingFileAppender::builder()
        .rotation(Rotation::DAILY)
        .filename_prefix("hac.log")
        .build(&log_dir)
        .ok()?;
    let (non_blocking, guard) = tracing_appender::non_blocking(file_appender);
    let filter = build_env_filter();

    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(non_blocking)
        .with_ansi(false)
        .with_target(true)
        .try_init()
        .ok()?;

    Some(LogGuard {
        _guard: guard,
        log_dir,
    })
}

fn build_env_filter() -> EnvFilter {
    let hac_log = env::var("HAC_LOG").ok();
    let rust_log = env::var("RUST_LOG").ok();
    resolve_filter(hac_log.as_deref(), rust_log.as_deref())
}

fn resolve_filter(hac_log: Option<&str>, rust_log: Option<&str>) -> EnvFilter {
    for raw in [hac_log, rust_log].into_iter().flatten() {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && let Ok(filter) = EnvFilter::try_new(trimmed)
        {
            return filter;
        }
    }
    EnvFilter::new(DEFAULT_LOG_FILTER)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_logs_dir_ends_with_logs() {
        let dir = default_logs_dir();
        assert!(dir.ends_with("logs"));
        assert_eq!(dir, crate::config_file::default_home_dir().join("logs"));
    }

    #[test]
    fn env_filter_prefers_hac_log_then_rust_log_then_default() {
        let from_hac = resolve_filter(Some("happycode=debug"), Some("hac=warn")).to_string();
        assert!(from_hac.contains("happycode=debug"));
        assert!(!from_hac.contains("hac=warn"));

        let from_rust = resolve_filter(Some("   "), Some("hac=debug")).to_string();
        assert!(from_rust.contains("hac=debug"));

        let from_fallback = resolve_filter(Some("===invalid==="), Some("hac=warn")).to_string();
        assert!(from_fallback.contains("hac=warn"));

        let default_rendered = resolve_filter(None, None).to_string();
        assert!(default_rendered.contains("happycode=info"));
        assert!(default_rendered.contains("hac=info"));
    }
}
