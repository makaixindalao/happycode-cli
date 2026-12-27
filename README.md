# HappyCode (`hac`)

一个用 Rust 从零实现的命令行 Coding Agent，强调**严格四层单向依赖 + Tarjan SCC 全图无环静态守卫、全局 `#![forbid(unsafe_code)]`、显式安全信任边界、Prompt Cache 前缀稳定性与可观测工程实践**。

> [!IMPORTANT]
> **首次使用必读（OS 沙箱默认开启且默认禁外网）**
> `hac` 默认对 `bash` / `bash_bg` 开启 OS 级进程沙箱（Build 模式默认 `workspace-write`，Plan 模式自动收紧为 `read-only`），且默认 `allow_network = false`，启动欢迎栏会直接展示当前后端、模式与联网状态（如 `已启用（seatbelt · workspace-write · 禁外网）`）：
> - **macOS（Seatbelt `/usr/bin/sandbox-exec`）**：`workspace-write` 禁外网时仅放行**本机 TCP 回环（`127.0.0.1` / `localhost`）**、工作区内的 Unix 套接字以及**窄范围纯编译/锁中间缓存**（`~/.cache/go-build`、`Library/Caches/go-build`、`~/.cargo/.package-cache*`、`~/.rustup/tmp`）；**严禁全局 Unix socket**（防止访问 Docker / SSH Agent / mDNS 等宿主套接字）与**全局包源码缓存写权限**（不放行 `~/.cache`、`~/.cargo/registry`、`~/.npm`、`~/go/pkg/mod` 等，杜绝跨项目供应链投毒）；同时禁止写入 `.git/hooks` 与 `.git/config`，并强封 `~/.ssh`、`~/.aws`、`~/.gnupg`、`~/.kube`、`~/.cargo/credentials*`、`~/.npmrc`、工作区 `.env` / `.happycode/config.toml` 等敏感凭据。
> - **环境变量清理**：子进程始终自动清理 `DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`OPENCODE_API_KEY`、`LLM_API_KEY` 等 API Key 环境变量；禁网模式下还会自动清理 `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` / `NO_PROXY`（含小写）及 `SSH_AUTH_SOCK`、`DOCKER_HOST`。
> - **Linux（`bwrap` bubblewrap）平台差异**：禁网时通过 `bwrap --unshare-net` 启用独立网络命名空间，**会同时隔离宿主机回环网络**（无法连接宿主机 `127.0.0.1` 上运行的服务，仅容器内部自起回环可用）；未安装 `bwrap` 或内核受限时不会伪装已隔离，而是启动时显式告警降级。
> - **需要执行 `npm install`、`git push`、下载依赖等联网命令时**：可在会话内直接通过 `/config` 设置面板（或 `/config network on|off`）实时切换沙箱联网并写回配置，也可在 `~/.happycode/config.toml`（或项目级 `.happycode/config.toml`）中添加：
>   ```toml
>   [sandbox]
>   allow_network = true
>   ```
> - 需要彻底关闭沙箱可设 `mode = "off"`；需要额外可写目录可配置 `extra_writable = [...]`。

## 核心能力

### 1. 多协议 LLM、多模态图片与热切换
- **双协议支持**：原生支持 **OpenAI Chat Completions**（DeepSeek、OpenAI、OpenCode Go 及兼容网关）与 **Anthropic Messages API**（`/v1/messages`、`x-api-key`、`anthropic-version: 2023-06-01`、自动 Prompt Caching 断点与扩展思考 `thinking` 映射）。访问 `*.anthropic.com` 自动识别为 Anthropic 协议，第三方代理可通过顶层或 `[models.<别名>].protocol = "anthropic"` 显式指定。
- **多模态图片输入与外置归档**：在对话或 `-p` 提示词中用 `@path/to/image.png`（含空格可用 `@"path with space.webp"`，`@path` 补全会自动为含空格路径加引号）即可直接附带工作区内的图片（支持 PNG / JPEG / GIF / WebP，强制魔数校验、单张 ≤ 5 MiB、单轮最多 4 张、禁止工作区越界与敏感文件），终端会实时回显已附带图片或跳过原因。图片附件自动外置归档到 `<session_id>_images/`，`.jsonl` 会话文件仅记录归档路径而不膨胀，`/fork` 时独立克隆归档。
- **官方密钥隔离**：`DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`OPENCODE_API_KEY`、`ANTHROPIC_API_KEY` 优先用于各自官方接口，绝不跨服务外泄；通用 `LLM_API_KEY` 适用于自建或代理地址；配置文件里写给一家官方服务的密钥也不会发给另一家。
- **多模型预设与运行时热切**：通过 `[models.<别名>]` 配置预设，支持无参 `/model` 交互式选择器与 `/model <别名或模型 ID>` 完整保真热切（不丢会话与协议连接）；`/effort` 按接口 `/models` 声明与内置资料切换思考等级并同步预设运行态；支持 RFC 9110 `Retry-After`、指数退避重试与 12 分钟 SSE 保活排队等待。

### 2. 安全边界、权限引擎与 OS 沙箱
- **`Build / Plan` 双模式与细粒度规则**：
  - `build`（默认）：常规读写与命令默认放行，可按工具名/类别/通配符配置 `allow` / `ask` / `deny` 及 `[permission.build]` 覆写；
  - `plan`：源码严禁修改，仅允许写入/编辑 `.happycode/plans/*.md` 与项目记忆 `.md`，`bash` / `bg_kill` 需交互审批，禁止 `bash_bg` 与可写子代理。
- **fail-closed Shell 解析（`src/shell.rs`）**：`deny` / `ask` 规则按实际运行的命令判定，递归穿透 `sudo`、`env`、`xargs`、`timeout`、`find -exec`、`fd -x`、`eval`、`sh -c`、子 Shell 与命令替换，因此禁止 `rm *` 也能拦截 `sudo rm`、`/bin/rm`、`$(rm …)`；遇到不认识的选项、动态命令名或异构 Shell（`zsh`/`ksh`/`fish`）自动退回询问；`allow` 仅认字面简单命令写法。
- **项目级资源 `TrustStore` 门禁（`src/project.rs`）**：项目目录的 `.happycode/config.toml`（及旧位置 `config.toml`）若含接口地址、密钥、协议、`[permission]`、`[sandbox]`、`[mcp]`、`[hooks]` 或越界软链接，以及项目级 `.happycode/skills/`（含 `.agents`/`.claude`/`.codex` 项目技能）、`.happycode/commands/*.md`、`.happycode/agents/*.md`、`.happycode/workflows/*.toml`，均按 `(canonical_work_dir, scope)` 计算 SHA-256 指纹并在终端脱敏展示确认；内容变更后重新审批；无头模式 `-p` 下 fail-closed 忽略未确认项目资源。
- **OS 级进程沙箱（`src/sandbox.rs`）**：macOS 基于原生 Seatbelt（`/usr/bin/sandbox-exec`），Linux 基于 `bwrap`；在 `/config` 面板支持实时切换沙箱联网；当命令在默认禁网沙箱下失败且输出命中网络/权限特征时，自动向模型和用户附带配置提示。

### 3. 终端交互、快捷键、无头模式与内置工具
- **常驻底栏与边跑边输入**：SSE 流式渲染推理过程与 Markdown 高亮，底栏实时展示模型、思考等级、上下文占用、Prompt Cache 命中率与工作模式；支持 `send_mode = "now" | "queue"` 边跑边发；支持 `/` 交互式命令菜单、`/config` 原地设置面板（运行时输入 / 记忆召回 / 沙箱联网）、`/model` 交互选择器、`@path` 模糊文件补全（含 `.github/`、`.happycode/plans/` 等非敏感隐藏目录，含空格路径自动加引号）及 `!cmd` / `!+cmd` 本地直跑。
- **终端快捷键**：
  - `Tab` / `Shift+Tab`：在 `build` 与 `plan` 权限模式间切换（`/` 或 `@path` 菜单打开时 `Tab` 补全候选）
  - `Shift+Enter` / `Alt+Enter` / `Ctrl+J`（以及行尾 `\` 续行）：多行换行不提交
  - `Ctrl+G`：调用 `$VISUAL` / `$EDITOR`（默认 `vi`）外部编辑器编辑多行文本并回填
  - `Ctrl+C`：运行时中断当前轮并回收子进程；空闲输入时首次清空输入、连按两次退出（`Ctrl+D` 直接退出）
- **无头单次模式（`-p`）**：支持 `hac -p "任务"` 与管道输入（`git diff | hac -p "review"`），支持 `--output-format text|json|stream-json`、`--max-turns <N>`、`--allowed-tools <列表>` 与 `--yes` / `-y` / `--auto-approve`（自动放行命中 `ask` 规则的工具调用，仍严格受 `deny` 规则硬拦截；未传 `--yes` 命中 `ask` 时向 stderr 输出明确拒因与解决指引）；回答截断或断流返回非零退出码。
- **模块化工具箱（`src/tools/`）**：`list_dir`、`read_file`、`find_files`、`.gitignore` 感知 `grep`（支持 `pattern`、`path`、`glob`、`case_insensitive`、`context_lines`、`files_only`、`fixed_strings`）、`write_file`、`edit_file`（`FileReadTracker` 防读后外部篡改 + CRLF 保留 + 原子替换 + Unified Diff 预览）、`bash`（默认超时 60s / 上限 600s、独立进程组树清理、环境变量清理、双流头尾截断与超大输出落盘）、后台任务（`bash_bg` / `bg_status` / `bg_kill`）。

### 4. 扩展机制：MCP、Hooks、Skills、Memory、Checkpoint 与多子代理
- **按需 stdio MCP（`src/mcp.rs`）**：零启动预热，仅在配置了可信 `[mcp.servers.*]`（支持自定义 `cwd`、`env`、`idle_timeout_secs`）时暴露 3 个元工具（`mcp_list_tools` / `mcp_tool_schema` / `mcp_call`），空闲超时自动回收子进程；`/mcp` 查看状态。
- **确定性生命周期钩子（`src/hooks.rs`）**：支持 `pre_tool_use` / `post_tool_use` / `stop` 本地命令钩子，stdin 传入标准 JSON 上下文，退出码 0 放行/回注反馈，退出码 2 阻断。
- **渐进式技能（`src/skills.rs`）**：按需发现 `~/.happycode/skills/`、`<repo>/.happycode/skills/` 并只读兼容 `.agents` / `.claude` / `.codex` 技能目录（项目级受 `TrustStore` 门禁），System Prompt 仅注入 ≤ 2 KiB 索引，正文由 `load_skill` 按需加载；`/skills` 查看。
- **跨会话项目记忆（`src/memory.rs`）**：主记忆存于 `~/.happycode/projects/<project-slug>/memory/*.md`，并只读兼容 Claude Code / OpenAI Codex / Gemini CLI 本地记忆；每轮按需动态召回（`auto` / `local` / `off`）并通过 `<system-reminder>` 注入 ≤ 3 条，不破坏前缀缓存；`/memory` 查看。
- **自动快照、回滚与分叉（`src/checkpoint.rs`）**：兼容 Git 与非 Git 目录的内容寻址文件快照，修改文件前自动打点；支持 `/rewind [ID] [--chat|--files|--both]` 安全回滚（回滚前先打 `PreRewind` 保护快照）与 `/fork [ID]` 会话分叉。
- **多子代理、Worktree 隔离与声明式工作流（`src/subagent.rs` / `src/worktree.rs` / `src/workflow.rs` / `src/orchestrator.rs`）**：支持 `spawn_subagent` / `dispatch_tasks` DAG 波次并行调度、Git Worktree 物理隔离与安全波次合并（非 Git 自动降级为 `owned_paths` 逻辑隔离）、自定义角色（`.happycode/agents/*.md`，`/agents` 查看）及声明式多阶段工作流（`.happycode/workflows/*.toml`，`/workflow` 运行/续跑/重试）。
- **两级上下文压缩 & 前缀缓存保真（`src/compact.rs` / `src/session.rs`）**：支持零 LLM 成本工具输出折叠 + 热前缀复用增量摘要 + 用户原话意图保真；`.jsonl` 只追加会话存储支持文件锁、大粘贴/图片外置归档与崩溃残行自愈。

## 环境变量

| 环境变量 | 用途说明 |
| --- | --- |
| `DEEPSEEK_API_KEY` | DeepSeek 官方接口专用密钥（不跨服务外泄） |
| `OPENAI_API_KEY` | OpenAI 官方接口专用密钥（不跨服务外泄） |
| `ANTHROPIC_API_KEY` | Anthropic 官方接口专用密钥（不跨服务外泄） |
| `OPENCODE_API_KEY` | OpenCode Go 官方接口专用密钥（不跨服务外泄） |
| `LLM_API_KEY` | 通用密钥（用于自建或第三方兼容代理接口） |
| `LLM_BASE_URL` | 覆盖默认上游接口 Base URL |
| `LLM_MODEL` | 覆盖启动默认模型 ID 或预设别名 |
| `LLM_CONTEXT_WINDOW` | 覆盖默认上下文窗口大小（至少 `8000`） |
| `HAPPYCODE_CONFIG` | 指定单个配置文件路径（效果等同于 `-c <路径>`） |
| `HAC_LOG` | 文件日志过滤级别（如 `happycode=debug`，未设时回退 `RUST_LOG`） |
| `NO_COLOR` | 设为任意值即可禁用终端 ANSI 配色 |
| `VISUAL` / `EDITOR` | `Ctrl+G` 唤起外部编辑器使用的命令（优先 `VISUAL`，其次 `EDITOR`，默认 `vi`） |

## 架构与目录结构（严格四层单向依赖）

全部源码文件严格归属于四层（**L1 交互 → L2 编排 → L3 能力 → L4 基础设施**），由单元测试 `protocol::tests::enforces_four_layer_unidirectional_dependencies_and_acyclic_graph`（含 Tarjan SCC 强连通分量检测）在每次 `cargo test` 时静态核验，确保 **0 跨层反向依赖、0 同层循环依赖（`main -> repl` 单向无环）、0 未归层模块、0 `unsafe`（`#![forbid(unsafe_code)]`）**。

```text
src/
├── [L1 交互层]
│   ├── main.rs          # CLI 参数解析、启动装配、无头入口分发
│   ├── repl.rs          # 交互式 REPL 运行上下文、17 个内置斜杠命令处理器与单轮驱动
│   ├── headless.rs      # `-p` 无头模式与 text / json / stream-json 输出编码
│   ├── input.rs         # 输入框、`Tab` 模式切换、`@path` 文件补全、设置面板与交互选择器
│   ├── screen.rs        # 运行期间常驻底栏的实时重绘区域
│   ├── menu.rs          # `/` 命令菜单（输入框与运行底栏共用）
│   ├── composer.rs      # 运行期间单行编辑器与草稿交接
│   ├── status.rs        # 状态栏布局与上下文占用/缓存命中率显示
│   ├── style.rs         # 16 色语义配色、显示宽度截断与控制字符清理
│   └── ui.rs            # 欢迎栏、流式 Markdown/Diff 渲染与交互审批提示
│
├── [L2 编排层]
│   ├── agent.rs         # 核心 Agent 状态机、权限/钩子/快照协调、并行工具与缓存前缀管理
│   ├── history.rs       # 按「步」提交的会话历史、待答复撤回与 Checkpoint 对齐
│   ├── compact.rs       # 两级上下文压缩引擎（工具输出折叠 + 文件追踪 + 用户意图保真 + 增量摘要）
│   ├── switcher.rs      # 启动与 `/model` 共用的模型激活与思考等级协商
│   ├── subagent.rs      # 多子代理 DAG 波次调度、Worktree/owned_paths 双轨隔离与轨迹外置
│   └── orchestrator.rs  # 声明式 Workflow 状态机编排与断点续跑引擎
│
├── [L3 能力层]
│   ├── llm.rs           # 流式 HTTP/SSE 客户端（重连退避、Retry-After、双协议路由与多模态线格式）
│   ├── anthropic.rs     # 原生 Anthropic Messages API 请求/SSE 适配与自动 Prompt Cache 断点
│   ├── models.rs        # `/models` 目录解析与内置思考等级资料
│   ├── mcp.rs           # 按需懒启动 stdio MCP 客户端与 3 个元工具
│   └── tools/           # 本地工具箱
│       ├── mod.rs       # ToolBox 分发、路径边界与密钥防护
│       ├── fs.rs        # list_dir / read_file / write_file / edit_file + FileReadTracker
│       ├── search.rs    # .gitignore 感知的 find_files / grep
│       ├── bash.rs      # 受沙箱约束、可取消、带进程树清理与禁网提示的命令执行（默认 60s / 上限 600s）
│       ├── bg.rs        # 后台命令管理器（bash_bg / bg_status / bg_kill）
│       └── output.rs    # 超大输出头尾截断与磁盘溢出归档
│
└── [L4 基础设施层]
    ├── protocol.rs      # 纯数据结构（LlmTarget / ApiProtocol / Message / ImageAttachment / Base64）与四层依赖静态测试
    ├── config_file.rs   # 配置文件结构解析与保格式改写
    ├── config.rs        # 多层配置合成、官方 API Key 隔离与设置持久化
    ├── project.rs       # TrustStore 信任审批、敏感字段脱敏、AGENTS.md 与密钥文件保护
    ├── sandbox.rs       # 跨平台 OS 进程沙箱（macOS Seatbelt / Linux bwrap）
    ├── shell.rs         # fail-closed Bash 命令行解析器
    ├── permission.rs    # Build / Plan 权限规则引擎与会话动态放行
    ├── session.rs       # `.jsonl` 只追加会话持久化（文件锁、残行自愈与大粘贴归档）
    ├── memory.rs        # 跨会话项目记忆与 Claude/Codex/Gemini 只读兼容
    ├── skills.rs        # 渐进式技能目录发现与按需正文加载
    ├── hooks.rs         # 确定性生命周期命令钩子执行器
    ├── agents.rs        # 内置与自定义子代理角色定义加载
    ├── checkpoint.rs    # 内容寻址自动快照与安全回滚引擎
    ├── worktree.rs      # Git Worktree 物理隔离与波次合并
    ├── workflow.rs      # 声明式工作流 TOML 解析与运行态存储
    ├── commands.rs      # 内置 17 条斜杠命令与自定义 `.happycode/commands/*.md` 加载
    ├── inbox.rs         # 运行期间用户输入收件箱（now / queue）
    ├── atomic_file.rs   # 原子写临时文件替换与硬链接回退保护
    └── logging.rs       # tracing-appender 按天滚动调试日志（`~/.happycode/logs/`）
```

## 快速开始

1. 安装全局命令 `hac`：

```bash
cargo install --path .
```

2. 准备配置文件（参考 [config.example.toml](config.example.toml)）：

```bash
mkdir -p ~/.happycode
cp config.example.toml ~/.happycode/config.toml
# 填入 api_key（或通过 DEEPSEEK_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY / OPENCODE_API_KEY 传入）
# 如需在 bash 中联网（npm install / git push 等），在 [sandbox] 中设置 allow_network = true
```

3. 常用命令：

```bash
hac                                       # 启动交互式 REPL（默认 build 模式，按 Tab 切换 plan）
hac --mode plan                           # 规划模式（源码禁写，可写 .happycode/plans/*.md）
hac --resume                              # 恢复当前目录最近一次未锁定会话
hac -m pro                                # 使用 [models.pro] 预设启动
hac -p "总结当前仓库架构"                  # 无头单次执行
hac -p --yes "运行测试并修复编译错误"       # 无头模式自动放行 ask 规则（仍受 deny 约束）
hac -p "分析 @screenshots/ui.png 布局问题" # 无头模式附带本地图片分析
git diff | hac -p "检查有没有 bug"         # 管道输入代码审查
hac -p --output-format json --max-turns 5 "列出待办"
```

## 开发与验证

```bash
cargo test --no-fail-fast
cargo clippy --all-targets -- -D warnings
cargo doc --no-deps
```
