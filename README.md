# HappyCode (`hac`)

一个用 Rust 从零实现的极简命令行 Coding Agent，追求核心原语极简、架构清晰、单向分层、零 `unsafe`。

## 核心能力（M4 工程化完整版）

- **全局命令 `hac` 与无头单次模式（`-p`）**：支持 `hac -p "任务"` 与管道输入（如 `git diff | hac -p "做 code review"`），非 TTY 或 `NO_COLOR` 自动输出纯净文本。只有回答完整且全部写出时退出码才是 0：回答被截断、连接中途断开或输出写不出去都返回非零；按一次 `Ctrl+C` 中断任务，再按一次立即退出。
- **多模型预设与 `/model` 运行时热切**：在 `config.toml` 中通过 `[models.<别名>]` 定义多个模型预设，对话中途随时 `/model <别名或模型名>` 热切换，不丢失当前会话历史；启动时自动探测 `/models` 真实上下文窗口与最大输出预留。
- **`Build / Plan` 权限模式与细粒度规则（参考 OpenCode）**：
  - `build`（默认）：完整构建执行模式，默认放行读写与命令，可通过 `config.toml` 的 `[permission]` 按工具/通配符细粒度配置 `allow` / `ask` / `deny` 及 `[permission.build]` 覆盖；
  - `plan`：规划模式，源码严禁修改，仅允许写入/编辑 `.happycode/plans/*.md` 计划文档，`bash` / `bg_kill` 触发交互审批（`ask`），禁止 `bash_bg` 与可写 `worker` 子代理；支持 `[permission.plan]` 单独覆盖（如放行只读 `git status *`）；
  - 规则写得越具体越优先（完整内容 > 通配符 > `*`），针对具体工具的更严格的规则不会被类别规则放宽；`deny` / `ask` 命令规则按实际运行的命令判断，`(rm x)`、`/bin/rm x`、`sudo rm x`、`$(rm x)` 都算 `rm x`，而 `allow` 只认命令本身的写法；存在这类具体规则时，不能确定会运行什么的命令（如 `$CMD x`、`curl … | sh`、带有不认识的选项的 `sudo`）改为询问。规则用来防止误操作，不是沙箱：脚本文件与程序内部做什么不在判断范围内；`grep` / `find_files` 会跳过规则不允许读取的文件并注明数量；
  - 输入时按 **`Tab`** 或 **`Shift+Tab`**（或 `/mode build|plan`）即时切换，从 `plan` 切回 `build` 时自动向模型注入切换提醒与计划文档路径；命中 `ask` 规则时展示基于 `similar` 的彩色 Unified Diff 或命令预览，支持 `[y] 允许一次 / [a] 本会话放行 / [n] 拒绝`；放行范围写在选项里：`git status`、`cargo test`、`ls` 这类能从名称判断后果的命令放行同类，其余只放行完全相同的这一条，前台与后台命令分别放行。放行只放宽触发这次询问的规则，别的询问规则仍然有效（放行 `git push *` 之后，写有 `"*--force*" = "ask"` 时强制推送仍会询问）；同意搜索也不等于同意读取写明要询问的文件；
- **回复是否完整一目了然**：连接中途断开、空回复会报错；达到输出长度上限时保留已收到的部分并提示，参数只写了一半的工具调用不会执行，由模型拆小后重试；服务商排队时只要仍在保活就继续等待（最多 12 分钟）。
- **SSE 流式打字机 & 终端观感**：实时流式输出推理过程与 Markdown 高亮正文（标题/代码块/行内代码/红绿 Diff）、自适应深浅终端 `dim` 层次。
- **输入框与常驻底栏**：输入行带上下两条边线，下方状态栏显示模型、思考等级、上下文占用（60% 变黄、80% 变红）、工作模式与当前目录，终端较窄时从右往左省略。模型运行期间输入框与状态栏常驻底部，上边线上方显示当前动作与耗时，可以继续打字；审批提问在输入行内完成。每轮结束汇总步数、耗时与 Token 用量。
- **边跑边输入**：模型运行期间照常打字，回车后按设置处理，用 `/config` 切换并写回当前配置文件（`send_mode`）：
  - 立刻发出（`now`，默认）：模型下一次被调用时就能看到，不打断正在执行的工具或正在输出的回复；
  - 排队（`queue`）：当前任务结束后，按顺序逐条作为新的一轮处理；
  - 未处理的内容列在动作行上方，空行按 `↑` 撤回最近一条；内置命令总是等当前任务结束后执行；中断、失败（包括 `/compact`）或命令的参数写错时，未处理的内容放回输入框等待确认，其中的命令逐条放回。
- **`/` 命令菜单**：输入 `/` 即弹出可用命令与中文说明（含自定义命令），继续输入按前缀过滤，`↑↓` 选择、`Tab` 补全、回车执行。模型运行期间同样可用，选中的内置命令等当前任务结束后执行。
- **设置面板**：`/config` 每个设置占一行，`↑↓` 选择，`←→`、空格或回车切换，切换后立即生效，`Esc` 关闭；也可以直接输入 `/config send queue`、`/config recall off` 这样的完整写法。
- **思考等级**：`/effort` 弹出当前模型实际支持的等级供选择。依据依次为接口 `/models` 的声明、内置的官方模型资料（兼容网关改名，如词序或日期后缀不同）；两者都没有时列出全部常见取值并注明。不支持的等级会被拒绝；切换模型后若不支持原等级，改用接口默认值。选「由接口决定」则不随请求发送。
- **配置分层**：项目级配置叠加在用户级 `~/.happycode/config.toml` 之上，只覆盖它写明的字段；接口地址、密钥与默认模型是一套，项目级写了地址或密钥时不再取用户级的。权限规则也是一套，项目级写了就整组取代。用 `-c` 指定时只使用那一份。
- **记住选择**：`/model`、`/effort`、`/config` 的修改会写回配置文件并在下次启动时生效，其余内容与注释不变。默认写入用户级配置，对所有项目生效；项目级配置自己指定了该项时改那里。模型名只在「不带参数重新启动也会用同样的接口、密钥和模型」时才保存；接口列表里没有的模型名、无法核实的模型 ID，以及只在项目级配置里才有的预设（写进用户级会影响别的项目）仅本次有效。项目级配置在启动后有变化时（如切换了分支）不保存，并提示重启。
- **项目级配置须先确认**：项目目录的 `.happycode/config.toml`（或旧位置 `config.toml`）能决定密钥发往哪里、哪些操作不用询问，因此含有这些内容时会展示出来并询问是否信任，变化后重新询问；只写模型名、思考等级等偏好时不询问。`-p` 等无法询问的场合会忽略未确认的配置并提示，也可用 `-c` 明确指定。不是 hac 配置的同名文件会被忽略。`AGENTS.md` 与自定义命令不能指向仓库之外的文件或密钥文件。
- **密钥只发给对应的服务**：`DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`OPENCODE_API_KEY` 对各自的官方接口优先于配置文件，且不会发给另外两家；其他地址优先使用配置文件里的 `api_key`，没有时才用已设置的环境变量（地址由 `--base-url` 或 `LLM_BASE_URL` 指定时相反）。配置文件里为一家官方服务写的密钥也不会发给另一家。预设里写明的地址与密钥优先于环境变量，`--base-url` 对本次运行的所有模型生效。
- **`Ctrl+C` 优雅中断**：在模型思考或执行 `bash` 期间按 `Ctrl+C`，立即中止 HTTP 流并强杀子进程树，回到提示符继续对话而不退出进程；已经执行的操作（含被打断的那个）保留在对话里，没轮到的记为没有执行，还没得到回复的提问撤回，途中追加的内容放回输入框；在提示符处按一次 `Ctrl+C` 清空输入，连按两次退出。
- **11 个模块化内置工具（`src/tools/` + 子代理编排）**：`list_dir`、`read_file`、`find_files`（`.gitignore` 感知 glob）、`grep`（`.gitignore` 感知正则搜索）、`write_file`、`edit_file`（唯一匹配 + CRLF 保留 + Unified Diff）、`bash`（超时/取消进程树清理 + 输出限流 + `stdin` 隔离；超时、中断或留下后台进程时仍交出已有输出）、**后台命令管理**（`bash_bg` / `bg_status` / `bg_kill`，64KB 环形日志缓冲 + 退出自动清理防孤儿进程）以及 **子代理委派**（`spawn_subagent`：支持同轮多个只读 `research` 子代理真并行调研 + 独立上下文 `worker` 执行，深度限 1 防递归且支持 `Ctrl+C` 级联中断）。
- **两级上下文压缩 & 用户意图保真**：
  - 60% 软水位零 LLM 成本批量折叠早期大工具输出；
  - 80% 自动 / `/compact [重点]` 手动：在完整的步骤之间切分，长任务的第一轮也能压缩，并原样保留当前这一轮的提问；摘要为空或没写完时对话保持原样；代码级追踪 `<read-files>` / `<modified-files>`、硬保留历史用户原话（短指令全文保留，大粘贴保留首尾并附归档路径，总预算锁定首条与最新）、6 段式增量交接摘要。
- **跨会话项目记忆与多工具只读兼容**：
  - 项目自有记忆默认存放在 `~/.happycode/projects/<project-slug>/memory/*.md`（按 Git 根目录聚合），同时自动只读兼容 **Claude Code**（`~/.claude/projects/<slug>/memory/`）、**OpenAI Codex**（`~/.codex/memories[_v2]/`）与 **Gemini**（`~/.gemini/GEMINI.md`、项目 `GEMINI.md` 及 `~/.gemini/**/memory/`）；
  - **System Prompt 保持极简，绝不静态倾倒全部记忆列表**；模型可按需主动 `list_dir` / `read_file` 查阅记忆目录，且每轮前动态扫描元数据并按需相关性召回（`memory_recall = "auto"` 默认语义精选并在超时/异常时降级本地匹配，也可在 `/config` 中切换 `local` 或 `off`，支持 `memory_recall_model` 指定轻量模型），只把真正相关的 ≤ 3 条正文通过 `<system-reminder>` 注入当轮，会话内去重、零前缀缓存破坏；
  - 独立 `memory` 权限分类：默认在 `build` 与 `plan` 模式下均可读写主记忆目录 `.md`（外部兼容来源严格只读，也可通过 `[permission] memory = "ask"|"deny"` 控制）；内置 `/memory` 命令可随时查看目录与已扫描条目。
- **持久化、规范、自定义命令与文件日志**：
  - 会话以只追加 `.jsonl` 保存在 `~/.happycode/sessions/`，模型每完成一步写入一次，写入失败时提示并在之后补写；恢复时自动清除没写完的末行、跳过损坏的行，同一会话不能同时在两个 hac 里打开，也不会覆盖别的程序对它的改动；支持 `--resume [ID]`（不带 ID 时恢复当前目录最近且没有在使用的会话）、`/sessions` 以及大粘贴无损归档至 `pastes/`；
  - 自动向上查找至 Git 根目录加载 `AGENTS.md` / `CLAUDE.md`；
  - 支持在 `~/.happycode/commands/*.md` 或 `.happycode/commands/*.md` 定义自定义 `/命令`（支持 `$ARGUMENTS` 占位符）；
  - 每日滚动调试日志写入 `~/.happycode/logs/hac.log.*`（`HAC_LOG=debug` 可调级别），零污染终端输出。

## 目录结构（四层单向依赖）

```text
src/
├── main.rs        # 交互层：clap CLI、无头 -p 模式、rustyline、Ctrl+C 监听、命令分发
├── input.rs       # 交互层：输入框、`Tab`/`Shift+Tab` 模式切换、Ctrl+C 双击退出
├── screen.rs      # 交互层：运行期间常驻底部的实时区域（正文流式写在其上方）
├── menu.rs        # 交互层：`/` 命令菜单的过滤、选择与绘制，输入框与运行底栏共用
├── composer.rs    # 交互层：运行期间的单行编辑器（按键解析、粘贴、草稿交接）
├── status.rs      # 交互层：输入框与底栏共用的边线和状态栏
├── style.rs       # 交互层：语义化配色、按显示宽度截断/对齐、控制字符清理
├── ui.rs          # 交互层：Operate 风格欢迎栏、流式 Markdown 高亮、彩色 Diff、权限审批 UI
├── agent.rs       # 编排层：Agent Loop 状态机、Build/Plan 权限裁决与切换提醒、模型热切、自动压缩调度
├── history.rs     # 编排辅助：会话历史，以「一步」为单位提交，消息与会话文件保持一致
├── compact.rs     # 编排辅助：两级压缩引擎（Prune + 边界对齐 + 文件追踪 + 用户意图保真 + 6 段增量摘要）
├── switcher.rs    # 编排层：正在使用的模型，启动与 `/model` 共用同一条启用路径
├── models.rs      # 能力层：模型目录（`/models` 声明的容量与思考等级、内置等级资料）
├── llm.rs         # 能力层：SSE 流式 OpenAI 兼容客户端（热切目标、分片 tool_calls、usage、/models 探测）
├── tools/         # 能力层：模块化 10 工具箱与目标解析/预览策略
│   ├── mod.rs     # ToolBox 分发、按策略裁剪工具定义、路径沙箱与密钥保护
│   ├── fs.rs      # list_dir / read_file / write_file / edit_file + Unified Diff 预览
│   ├── search.rs  # ignore + globset + regex 的 find_files / grep
│   ├── bash.rs    # 可取消、带超时与进程树清理的跨平台命令执行
│   └── bg.rs      # 后台命令管理器（bash_bg / bg_status / bg_kill、64KB 滚动日志与 Drop 清理）
├── permission.rs  # 基础设施层：Build / Plan 权限模式、allow/ask/deny 规则引擎、通配符匹配与会话放行
├── memory.rs      # 基础设施层：跨会话项目记忆（自有存储 + Claude/Codex/Gemini 只读兼容）与按需动态召回
├── shell.rs       # 基础设施层：把 shell 命令解析成实际会运行的各条命令，供权限裁决使用
├── inbox.rs       # 基础设施层：运行期间用户发出内容的收件箱与发送方式
├── session.rs     # 基础设施层：.jsonl 只追加会话存储（加锁、残行修复）、--resume 边界回放与 pastes/ 归档
├── atomic_file.rs # 基础设施层：先写临时文件再替换；有硬链接等情况直接写入，失败时恢复原内容
├── commands.rs    # 基础设施层：内置命令的清单与解析，全局与项目级 `.happycode/commands/*.md` 自定义斜杠命令
├── logging.rs     # 基础设施层：tracing-appender 按天滚动文件日志
├── project.rs     # 基础设施层：项目自带内容的信任边界（项目级配置确认、AGENTS.md、密钥文件与软链接检查）
├── config_file.rs # 基础设施层：配置文件的结构、读取与改写
└── config.rs      # 基础设施层：分层配置（默认 < 用户级 < 项目级 < 环境变量 < CLI）、按名称解析模型、保存设置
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
hac                                 # 启动交互式 REPL（默认 build 模式，按 Tab 切换 plan）
hac --mode plan                     # 以规划模式启动（源码禁写，可写 .happycode/plans/*.md，bash 需审批）
hac --mode build                    # 显式以构建执行模式启动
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

### 最近一次集成验收凭据（`gap2-u7`）

- 实测代码基线提交：`3f01147be2bc5575b5c21333286e7379d266702f`（已包含 `gap2-u1`..`gap2-u6` 全部变更及 `gap2-u7` 清理的 6 处临时 `#[cfg_attr(not(test), allow(dead_code))]`；相对该提交仅更新本节文档记录，未修改任何源码或 `Cargo.toml`，未提交构建产物）
- 工具链与平台：`rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1 (3acc79c0c 2026-11-05)` / `clippy 0.1.100 (20ddd01716 2026-11-25)`（`aarch64-apple-darwin`）
- 验收命令实跑结果：
  - `cargo clippy --all-targets -- -D warnings` → exit `0`（0 warnings，0 errors，`Finished dev profile [unoptimized + debuginfo] target(s) in 0.26s`）
  - `cargo doc --no-deps` → exit `0`（0 warnings，0 errors，`Finished dev profile [unoptimized + debuginfo] target(s) in 1.56s`）
  - `cargo test --no-fail-fast` → exit `0`（`test result: ok. 450 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 5.93s`）
- 静态核查：全部 38 个 `src/**/*.rs` 文件四层单向依赖 `0` 跨层反向依赖（仅存在既有能力层同层引用 `llm <-> models`）、源码 `0` `unsafe` 代码块（仅注释说明、测试文案、标识符与 `src/sandbox.rs` 的 `#![forbid(unsafe_code)]`）、`0` `#[ignore]` 回归用例
- 第 2 轮终验 8 项 P0/P1 阻断缺陷对应自动化回归用例（均已在上述 `450 passed` 中核验 `... ok`，共 27 项）：
  1. Shell ANSI-C 引号与未闭合引号 fail-closed：`permission::tests::{ansi_c_quotes_and_unclosed_quotes_prevent_shell_bypass,word_start_comments_do_not_swallow_newlines_or_bypass_policies}`
  2. 无害重定向严格边界校验：`permission::tests::benign_redirect_enforces_adjacent_ampersand_and_token_boundaries`
  3. 跨平台大小写不敏感凭据与 `.git` 防护：`tools::tests::blocks_secret_and_git_variants_case_insensitively_across_tools`
  4. Checkpoint 元数据缓存与 `PreRewind` 强制实盘哈希：`checkpoint::tests::{pre_rewind_bypasses_stat_cache_for_same_mtime_same_len_in_place_edit,stat_cache_invalidates_on_preserve_mtime_replace_and_rewind_restores}`
  5. Session `.jsonl` 崩溃残行截断与换行自愈：`session::tests::{heals_torn_json_tail_and_allows_subsequent_appends,heals_torn_utf8_multibyte_tail_and_preserves_visibility_before_repair,appends_missing_trailing_newline_on_last_valid_entry,rejects_middle_corrupt_line_and_missing_meta_without_mutating_file,concurrent_recovery_and_append_are_serialized_without_losing_messages,concurrent_summary_and_structural_version_wait_for_exclusive_repair_lock}`
  6. 项目级工作流 `TrustStore` 门禁：`workflow::tests::{project_workflows_require_trust_gate_and_reapprove_on_change,workflow_preview_sanitizes_control_chars_secrets_and_warns_on_gate_removal_or_skip,user_level_dev_workflow_overrides_builtin_without_trust_prompt,long_preceding_workflows_cannot_hide_dev_override_or_gate_weakening,preview_redacts_secrets_in_rel_path_and_role_and_bounds_long_role,preview_strictly_respects_byte_limit_for_many_stages_files_and_tight_remainders,massive_user_ci_gate_warning_cannot_hide_effective_builtin_dev_override}`、`tests::workflow_trust_policy_fail_closed_and_persists_approval`
  7. 内存 `Config` 激活模型与思考等级单一真值源：`config::tests::{apply_active_model_syncs_provider_routing_and_guards_save_model,set_effort_syncs_reasoning_effort_only_for_active_model_name}`、`tests::apply_model_switch_syncs_config_across_providers_and_guards_save_model`
  8. Worktree 跨会话孤儿回收与工作流 `MainTurn` 收件箱隔离：`worktree::tests::reclaim_orphans_under_root_reclaims_dead_history_and_enforces_boundaries`、`agent::tests::{clear_history_releases_old_worktrees_and_reclaims_cross_session_orphans,run_turn_isolated_preserves_inbox_and_run_turn_consumes_it}`、`tests::workflow_op_isolates_inbox_and_restores_draft_on_gate_pause`
