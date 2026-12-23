# HappyCode (`hac`)

一个用 Rust 从零实现的极简命令行 Coding Agent，追求核心原语极简、架构清晰、单向分层、零 `unsafe`。

## 核心能力（M4 工程化完整版）

- **全局命令 `hac` 与无头单次模式（`-p`）**：支持 `hac -p "任务"` 与管道输入（如 `git diff | hac -p "做 code review"`），非 TTY 或 `NO_COLOR` 自动输出纯净文本。
- **多模型预设与 `/model` 运行时热切**：在 `config.toml` 中通过 `[models.<别名>]` 定义多个模型预设，对话中途随时 `/model <别名或模型名>` 热切换，不丢失当前会话历史；启动时自动探测 `/models` 真实上下文窗口与最大输出预留。
- **`Auto / Plan / Ask` 三种工作模式**：
  - `auto`（默认）：全自动执行读写与命令。
  - `plan`：只读规划模式，仅暴露 4 个只读工具，适合先对齐方案再动手。
  - `ask`：写入/修改/执行命令前展示基于 `similar` 的彩色 Unified Diff 或命令预览，支持 `[y] 允许一次 / [a] 切为 Auto / [n] 拒绝`。
- **SSE 流式打字机 & 终端观感**：实时流式输出推理过程与 Markdown 高亮正文（标题/代码块/行内代码/红绿 Diff）、自适应深浅终端 `dim` 层次与动态模式提示符（`hac ›` / `hac [plan] ›` / `hac [ask] ›`）。
- **`Ctrl+C` 优雅中断**：在模型思考或执行 `bash` 期间按 `Ctrl+C`，立即中止 HTTP 流并强杀子进程树，保持会话历史协议合法，回到提示符继续对话而不退出进程。
- **11 个模块化内置工具（`src/tools/` + 子代理编排）**：`list_dir`、`read_file`、`find_files`（`.gitignore` 感知 glob）、`grep`（`.gitignore` 感知正则搜索）、`write_file`、`edit_file`（唯一匹配 + CRLF 保留 + Unified Diff）、`bash`（超时/取消进程树清理 + 输出限流 + `stdin` 隔离）、**后台命令管理**（`bash_bg` / `bg_status` / `bg_kill`，64KB 环形日志缓冲 + 退出自动清理防孤儿进程）以及 **子代理委派**（`spawn_subagent`：支持同轮多个只读 `research` 子代理真并行调研 + 独立上下文 `worker` 执行，深度限 1 防递归且支持 `Ctrl+C` 级联中断）。
- **两级上下文压缩 & 用户意图保真**：
  - 60% 软水位零 LLM 成本批量折叠早期大工具输出；
  - 80% 自动 / `/compact [重点]` 手动：严格对齐 `user` 边界、代码级追踪 `<read-files>` / `<modified-files>`、硬保留历史用户原话（短指令全文保留，大粘贴保留首尾并附归档路径，总预算锁定首条与最新）、6 段式增量交接摘要。
- **持久化、规范、自定义命令与文件日志**：
  - 会话以只追加 `.jsonl` 保存在 `~/.happycode/sessions/`，支持 `--resume [ID]`、`/sessions` 以及大粘贴无损归档至 `pastes/`；
  - 自动向上查找至 Git 根目录加载 `AGENTS.md` / `CLAUDE.md`；
  - 支持在 `~/.happycode/commands/*.md` 或 `.happycode/commands/*.md` 定义自定义 `/命令`（支持 `$ARGUMENTS` 占位符）；
  - 每日滚动调试日志写入 `~/.happycode/logs/hac.log.*`（`HAC_LOG=debug` 可调级别），零污染终端输出。

## 目录结构（四层单向依赖）

```text
src/
├── main.rs        # 交互层：clap CLI、无头 -p 模式、rustyline、Ctrl+C 监听、命令分发
├── ui.rs          # 交互层：Operate 风格欢迎栏、流式 Markdown 高亮、彩色 Diff、Ask 审批 UI
├── agent.rs       # 编排层：Agent Loop 状态机、模式策略、模型热切、取消回滚、自动压缩调度
├── compact.rs     # 编排辅助：两级压缩引擎（Prune + 边界对齐 + 文件追踪 + 用户意图保真 + 6 段增量摘要）
├── llm.rs         # 能力层：SSE 流式 OpenAI 兼容客户端（热切目标、分片 tool_calls、usage、/models 探测）
├── tools/         # 能力层：模块化 7 工具箱与权限/预览策略
│   ├── mod.rs     # AgentMode / ToolKind / ToolBox 分发、路径沙箱与密钥保护
│   ├── fs.rs      # list_dir / read_file / write_file / edit_file + Unified Diff 预览
│   ├── search.rs  # ignore + globset + regex 的 find_files / grep
│   ├── bash.rs    # 可取消、带超时与进程树清理的跨平台命令执行
│   └── bg.rs      # 后台命令管理器（bash_bg / bg_status / bg_kill、64KB 滚动日志与 Drop 清理）
├── session.rs     # 基础设施层：.jsonl 只追加会话存储、--resume 边界回放与 pastes/ 归档
├── commands.rs    # 基础设施层：全局与项目级 `.happycode/commands/*.md` 自定义斜杠命令
├── logging.rs     # 基础设施层：tracing-appender 按天滚动文件日志
└── config.rs      # 基础设施层：配置加载（默认 < config.toml < 环境变量 < CLI）、模型预设与 AGENTS.md
```

## 快速开始

1. 安装全局命令 `hac`：

```bash
cargo install --path .
```

2. 准备全局配置（任一项目目录直接运行 `hac` 都会自动加载）：

```bash
mkdir -p ~/.happycode
cp config.example.toml ~/.happycode/config.toml
# 编辑 ~/.happycode/config.toml 填入你的 api_key
```

3. 常用命令：

```bash
hac                                 # 启动交互式 REPL（默认 auto 模式）
hac --mode plan                     # 以只读规划模式启动
hac --mode ask                      # 以审批确认模式启动
hac --resume                        # 恢复当前目录最近一次会话
hac -m pro                          # 使用 [models.pro] 预设启动
hac -p "总结当前仓库架构"              # 无头单次执行
git diff | hac -p "检查有没有 bug"   # 管道输入单次执行
```

## 开发与测试

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```
