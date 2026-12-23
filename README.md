# HappyCode

一个用 Rust 从零实现的极简命令行 Coding Agent，追求核心原语极简、架构清晰、单向分层。

## 当前能力（M3 完整日常版 · Auto 模式）

- **SSE 流式打字机输出**：实时流式打印推理过程与正文回复，按 `index` 重组分片 `tool_calls`，解析输入/输出/缓存命中 Token 用量。
- **`Ctrl+C` 优雅中断**：在模型思考或执行 `bash` 期间按 `Ctrl+C`，立刻中止当前 HTTP 流并强杀子进程树、保持会话历史一致，回到提示符继续对话而不退出进程。
- **7 个核心工具箱**：
  - `list_dir`：查看单层目录结构
  - `read_file`：带行号分段读取与长度截断
  - `find_files`：基于 `ignore` + `globset` 的 `.gitignore` 感知高速文件搜索
  - `grep`：基于 `ignore` + `regex` 的高速正则代码搜索（自动跳过二进制与密钥文件）
  - `write_file`：新建/覆写文件（自动建父目录）
  - `edit_file`：局部精准替换（唯一匹配校验、保留 CRLF 换行、`- / +` 变更预览）
  - `bash`：工作目录内执行命令（超时/取消强杀进程树、输出限流与截断、`stdin` 隔离）
- **会话持久化与项目规范**：
  - 每次对话以只追加 `.jsonl` 保存在 `~/.happycode/sessions/`，支持 `--resume` / `--resume <id>` 与 `/sessions` 查看恢复。
  - 启动时自动向上查找至 Git 根目录加载 `AGENTS.md` / `CLAUDE.md`。
  - 超大用户粘贴（> 3000 字符或 > 50 行）自动无损归档至会话 `pastes/` 目录，压缩后模型仍可按需 `read_file` 回读。
- **上下文窗口自动识别**：启动时从接口 `/models` 读取当前模型的窗口与最大输出（兼容 DeepSeek 官方与 OpenCode Go 的字段）；优先级为 `LLM_CONTEXT_WINDOW` > `config.toml` 的 `context_window` > 接口返回值 > 默认 128K，获取失败不影响启动。
- **两级上下文压缩（`/compact` + 自动水位）**：
  - 水位默认为窗口的 60% / 80%；若模型最大输出较大，会为输出预留空间（最多预留窗口的 50%），两档水位等比下调。
  - **第 1 档（60% 软水位）**：零 LLM 成本批量折叠早期大工具输出，保护近期窗口。
  - **第 2 档（80% 自动 / `/compact [重点]` 手动）**：安全对齐 `user` 边界不拆散工具调用、代码级追踪 `<read-files>` / `<modified-files>`、硬保留历史用户原话（短指令全文保留、大粘贴 Head+Tail 保留并附归档路径、总预算锁定首条与最新）、6 段式增量结构化交接摘要，并在 `.jsonl` 中非破坏追加压缩边界。
- **安全护栏与终端体验**：
  - 文件读写严格限制在工作目录内，禁止模型读取或修改 `config.toml` / `.env` / `.git`。
  - 基于 `rustyline` 支持中文/Emoji 退格与折行、上下键翻历史。

## 目录结构（四层单向依赖）

```text
src/
├── main.rs      # 交互层：clap 参数、rustyline、Ctrl+C 监听、流式渲染
├── agent.rs     # 编排层：Agent Loop 状态机、取消与回滚、自动两级压缩、持久化调度
├── compact.rs   # 编排辅助：两级压缩引擎（Prune + 边界对齐 + 文件追踪 + 用户意图保真 + 6 段增量摘要）
├── llm.rs       # 能力层：SSE 流式 OpenAI 兼容客户端（含分片 tool_calls 重组与 usage 解析）
├── tools.rs     # 能力层：本地 7 工具箱（含 ignore/globset/regex 搜索与可取消 bash）
├── session.rs   # 基础设施层：.jsonl 只追加会话存储、--resume 边界回放与 pastes/ 归档
└── config.rs    # 基础设施层：配置加载（默认 < config.toml < 环境变量 < CLI）与 AGENTS.md 发现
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

常用参数与斜杠命令：

```bash
cargo run -- --resume              # 恢复当前目录最近一次会话
cargo run -- --resume <session_id> # 恢复指定会话
cargo run -- -m deepseek-reasoner  # 临时切换模型
cargo run -- -c /path/config.toml  # 指定配置文件
```

交互中支持：`/compact [重点]`、`/sessions`、`/clear`、`/help`、`/exit`。

## 开发与测试

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```
