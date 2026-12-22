# HappyCode

一个用 Rust 从零实现的极简命令行 Coding Agent，追求核心原语极简、架构清晰、单向分层。

## 当前能力（M2 Auto 模式）

- **OpenAI 兼容模型接入**：支持 DeepSeek、OpenCode Go 及其他 OpenAI Chat Completions 兼容接口（自动携带 `User-Agent` 与每会话 `x-opencode-session`）。
- **核心 Agent Loop**：无限步数的「思考 → 调工具 → 回传结果 → 自纠」闭环，带单轮出错历史回滚。
- **5 个核心工具**：
  - `list_dir`：查看目录结构
  - `read_file`：带行号分段读取与长度截断
  - `write_file`：新建/覆写文件（自动建父目录）
  - `edit_file`：局部精准替换（唯一匹配校验、保留 CRLF 换行、`- / +` 变更预览）
  - `bash`：工作目录内执行命令（超时强杀进程树、输出限流与截断、`stdin` 隔离）
- **安全护栏**：文件读写严格限制在当前工作目录内，禁止模型读取或修改 `config.toml` / `.env` / `.git`。
- **终端交互**：基于 `rustyline` 支持中文/Emoji 退格与折行、上下键翻历史、`Ctrl+C` 清空当前行。

## 目录结构（四层单向依赖）

```text
src/
├── main.rs      # 交互层：CLI REPL 与事件渲染
├── agent.rs     # 编排层：Agent Loop 状态机与会话管理
├── llm.rs       # 能力层：极薄 OpenAI 兼容 HTTP 客户端
├── tools.rs     # 能力层：本地 5 工具箱与路径/密钥安全校验
└── config.rs    # 基础设施层：配置加载（默认值 < config.toml < 环境变量）
```

## 快速开始

1. 复制配置模板并填入你的 API Key（`config.toml` 已加入 `.gitignore`，不会被提交）：

```bash
cp config.example.toml config.toml
```

2. 运行：

```bash
cargo run
```

也可以通过环境变量覆盖配置（如 `HAPPYCODE_CONFIG`、`DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`）。

## 开发与测试

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```
