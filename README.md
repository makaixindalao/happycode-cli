# HappyCode (`hac`)

一个用 Rust 从零实现的极简命令行 Coding Agent，追求核心原语极简、架构清晰、单向分层、零 `unsafe`。

## 核心能力（M4 工程化完整版）

- **全局命令 `hac` 与无头单次模式（`-p`）**：支持 `hac -p "任务"` 与管道输入（如 `git diff | hac -p "做 code review"`），非 TTY 或 `NO_COLOR` 自动输出纯净文本。
- **多模型预设与 `/model` 运行时热切**：在 `config.toml` 中通过 `[models.<别名>]` 定义多个模型预设，对话中途随时 `/model <别名或模型名>` 热切换，不丢失当前会话历史；启动时自动探测 `/models` 真实上下文窗口与最大输出预留。
- **`Build / Plan` 权限模式与细粒度规则（参考 OpenCode）**：
  - `build`（默认）：完整构建执行模式，默认放行读写与命令，可通过 `config.toml` 的 `[permission]` 按工具/通配符细粒度配置 `allow` / `ask` / `deny` 及 `[permission.build]` 覆盖；
  - `plan`：规划模式，源码严禁修改，仅允许写入/编辑 `.happycode/plans/*.md` 计划文档，`bash` / `bg_kill` 触发交互审批（`ask`），禁止 `bash_bg` 与可写 `worker` 子代理；支持 `[permission.plan]` 单独覆盖（如放行只读 `git status *`）；
  - 输入时按 **`Tab`** 或 **`Shift+Tab`**（或 `/mode build|plan`）即时切换，从 `plan` 切回 `build` 时自动向模型注入切换提醒与计划文档路径；命中 `ask` 规则时展示基于 `similar` 的彩色 Unified Diff 或命令预览，支持 `[y] 允许一次 / [a] 本会话同类放行 / [n] 拒绝`。
- **SSE 流式打字机 & 终端观感**：实时流式输出推理过程与 Markdown 高亮正文（标题/代码块/行内代码/红绿 Diff）、自适应深浅终端 `dim` 层次。
- **输入框与常驻底栏**：输入行带上下两条边线，下方状态栏显示模型、思考等级、上下文占用（60% 变黄、80% 变红）、工作模式与当前目录，终端较窄时从右往左省略。模型运行期间输入框与状态栏常驻底部，上边线上方显示当前动作与耗时，可以继续打字；审批提问在输入行内完成。每轮结束汇总步数、耗时与 Token 用量。
- **边跑边输入**：模型运行期间照常打字，回车后按设置处理，用 `/config` 切换并写回当前配置文件（`send_mode`）：
  - 立刻发出（`now`，默认）：模型下一次被调用时就能看到，不打断正在执行的工具或正在输出的回复；
  - 排队（`queue`）：当前任务结束后，按顺序逐条作为新的一轮处理；
  - 未处理的内容列在动作行上方，空行按 `↑` 撤回最近一条；内置命令总是等当前任务结束后执行；中断或失败时，未处理的内容放回输入框。
- **`/` 命令菜单**：输入 `/` 即弹出可用命令与中文说明（含自定义命令），继续输入按前缀过滤，`↑↓` 选择、`Tab` 补全、回车执行。
- **思考等级**：`/effort` 弹出当前模型实际支持的等级供选择。依据依次为接口 `/models` 的声明、内置的官方模型资料（兼容网关改名，如词序或日期后缀不同）；两者都没有时列出全部常见取值并注明。不支持的等级会被拒绝；切换模型后若不支持原等级，改用接口默认值。选「由接口决定」则不随请求发送。
- **记住选择**：`/model`、`/effort`、`/config` 的修改会写回配置文件并在下次启动时生效，其余内容与注释不变。思考等级与发送方式默认写入用户级 `~/.happycode/config.toml`，对所有项目生效；当前目录的 `config.toml` 自己指定了该项时改那里。模型名与接口地址是一套，写入当前生效的那份配置；接口列表里没有的模型、临时接口（`--base-url`）上的模型不保存。
- **`Ctrl+C` 优雅中断**：在模型思考或执行 `bash` 期间按 `Ctrl+C`，立即中止 HTTP 流并强杀子进程树，保持会话历史协议合法，回到提示符继续对话而不退出进程；在提示符处按一次 `Ctrl+C` 清空输入，连按两次退出。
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
├── input.rs       # 交互层：输入框、`/` 命令菜单、`Tab`/`Shift+Tab` 模式切换、Ctrl+C 双击退出
├── screen.rs      # 交互层：运行期间常驻底部的实时区域（正文流式写在其上方）
├── composer.rs    # 交互层：运行期间的单行编辑器（按键解析、粘贴、草稿交接）
├── status.rs      # 交互层：输入框与底栏共用的边线和状态栏
├── style.rs       # 交互层：语义化配色、按显示宽度截断/对齐、控制字符清理
├── ui.rs          # 交互层：Operate 风格欢迎栏、流式 Markdown 高亮、彩色 Diff、权限审批 UI
├── agent.rs       # 编排层：Agent Loop 状态机、Build/Plan 权限裁决与切换提醒、模型热切、取消回滚、自动压缩调度
├── compact.rs     # 编排辅助：两级压缩引擎（Prune + 边界对齐 + 文件追踪 + 用户意图保真 + 6 段增量摘要）
├── models.rs      # 能力层：模型目录（`/models` 声明的容量与思考等级、内置等级资料）
├── llm.rs         # 能力层：SSE 流式 OpenAI 兼容客户端（热切目标、分片 tool_calls、usage、/models 探测）
├── tools/         # 能力层：模块化 10 工具箱与目标解析/预览策略
│   ├── mod.rs     # ToolBox 分发、按策略裁剪工具定义、路径沙箱与密钥保护
│   ├── fs.rs      # list_dir / read_file / write_file / edit_file + Unified Diff 预览
│   ├── search.rs  # ignore + globset + regex 的 find_files / grep
│   ├── bash.rs    # 可取消、带超时与进程树清理的跨平台命令执行
│   └── bg.rs      # 后台命令管理器（bash_bg / bg_status / bg_kill、64KB 滚动日志与 Drop 清理）
├── permission.rs  # 基础设施层：Build / Plan 权限模式、allow/ask/deny 规则引擎、通配符匹配与会话放行
├── inbox.rs       # 基础设施层：运行期间用户发出内容的收件箱与发送方式
├── session.rs     # 基础设施层：.jsonl 只追加会话存储、--resume 边界回放与 pastes/ 归档
├── commands.rs    # 基础设施层：内置命令清单，全局与项目级 `.happycode/commands/*.md` 自定义斜杠命令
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

### 最近一次集成验收凭据（`gap1-u9`）

- 实测代码基线提交：`3f84732af1cdf7c38c6cc3ebd6f97810c6483ffe`（相对该提交仅新增本节文档记录，未修改任何源码或 `Cargo.toml`，未提交构建产物）
- 工具链与平台：`rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1 (3acc79c0c 2026-11-05)` / `clippy 0.1.100 (20ddd01716 2026-11-25)`（`aarch64-apple-darwin`）
- 验收命令实跑结果：
  - `cargo clippy --all-targets -- -D warnings` → exit `0`（0 warnings，0 errors，`Finished dev profile [unoptimized + debuginfo] target(s) in 0.32s`）
  - `cargo doc --no-deps` → exit `0`（0 warnings，0 errors，`Finished dev profile [unoptimized + debuginfo] target(s) in 0.13s`）
  - `cargo test --no-fail-fast` → exit `0`（`test result: ok. 423 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 5.77s`）
- 静态核查：全部 38 个 `.rs` 文件四层单向依赖 `0` 倒挂、源码 `0` `unsafe` 代码块（仅注释说明与 `src/sandbox.rs` 的 `#![forbid(unsafe_code)]`）
- 第 1 轮终验 P0 与 6 组功能 P1 对应自动化回归用例（均已在上述 423 passed 中核验 `... ok`，共 55 项）：
  - 安全边界与 TrustStore：`config::tests::discover_project_guide_blocks_escape_secrets_and_stops_at_boundary`、`config::tests::project_mode_requires_trust_and_blocks_symlink_or_cross_repo_inheritance`、`commands::tests::load_in_blocks_project_command_symlinks_outside_repo_and_to_secrets`、`project::tests::{harmless_keys_exclude_sensitive_sections,trust_store_scopes_generic_resources_by_work_dir_and_kind,trust_store_rejects_uncanonicalizable_paths_and_encodes_path_keys_losslessly}`
  - 思考等级单一真值源：`config::tests::resolves_model_target_for_preset_and_bare_model_id`、`agent::tests::{runtime_effort_update_syncs_explicit_preset_in_subagent_env_without_affecting_others,set_reasoning_effort_and_set_model_reasoning_effort_propagate_to_subagent_env}`、`tests::{downgrade_unsupported_effort_clears_matching_config_scope,model_switch_clears_rejected_explicit_preset_for_subagents_and_rebuild,workflow_inbox_restore_and_rebuild_preserves_runtime_model_state}`
  - 角色只读契约与权限引擎：`agents::tests::{builtin_roles_match_contract,project_override_cannot_escalate_builtin_read_only_roles,project_override_rejects_inherited_writable_user_builtin_role,invalid_only_project_dir_skips_trust_prompt_and_preview_redacts_inline_secrets,project_role_symlink_escape_and_invalid_frontmatter_are_blocked}`、`permission::tests::{read_only_tool_names_single_source_of_truth,dynamic_read_only_roles_and_evaluate_subagent_role_respect_real_read_only_flag,mcp_session_grant_preserves_case_and_plan_checks_all_read_only_roles,owned_paths_hard_blocks_out_of_scope_writes_even_in_build_mode}`、`agent::tests::plan_mode_enforces_real_role_read_only_attributes_end_to_end`、`tests::role_trust_policy_reuses_approval_and_caches_decline_without_reprompt`
  - LLM 容错、MCP 有界落盘与读取跟踪器：`llm::tests::{chat_once_retries_on_429_retry_after_and_503_and_transient_errors,chat_once_cancels_immediately_during_retry_backoff,parse_chat_response_and_chat_once_classify_context_length_error_payloads}`、`mcp::tests::{meta_tools_truncate_large_outputs_and_spill_to_outputs_dir,meta_tools_truncate_large_errors_and_spill_to_outputs_dir}`、`agent::tests::mcp_large_outputs_spill_to_outputs_dir_in_parallel_and_regular_paths`、`tools::tests::clear_read_tracker_resets_digests_and_exposes_outputs_dir`
  - Worktree 孤儿回收、Workflow 状态机与编排自愈：`worktree::tests::{reclaim_orphans_reclaims_dead_pid_and_preserves_active_live_unknown_and_foreign,create_worktree_reclaims_dead_orphan_and_rejects_live_unknown_or_mismatched_paths,public_reclaim_orphans_and_create_worktree_use_real_unix_pid_probe,cleanup_and_drop_and_orphan_recovery_leave_no_residue,stale_orphan_snapshot_and_active_lock_do_not_delete_recreated_worktree,lock_file_left_by_killed_process_allows_orphan_recovery_and_recreate}`、`workflow::tests::validate_rejects_duplicate_stage_in_same_tier_and_allows_cross_tier_reuse`、`orchestrator::tests::{auto_tier_prefers_custom_default_tier_over_classifier,retry_run_force_on_completed_workflow_resets_state_status_to_pending,non_git_workflow_writable_subagent_and_dag_wave_capture_pre_write_checkpoint}`、`subagent::tests::{skills_index_omitted_when_load_skill_not_in_tool_defs,non_git_writable_wave_captures_pre_write_checkpoint_and_fails_closed}`、`agent::tests::{skill_index_gated_by_allowed_tools_permissions_and_mode_switch,context_length_exceeded_auto_compacts_and_retries_once,single_turn_context_exceeded_prunes_with_zero_budget_and_escalates_cleanly,bash_bg_and_mcp_call_trigger_pre_edit_checkpoint_and_has_checkpoint,clear_history_and_rewind_clear_read_tracker_and_reclaim_orphans,rewind_first_restore_pre_commit_failure_preserves_read_tracker}`
  - 交互层命令收口、Ctrl+J 换行与跨平台降级：`composer::tests::ctrl_j_inserts_newline_and_enter_submits_multiline`、`tests::{parses_case_insensitive_and_tab_separated_builtins_and_deliverable_prompt,resolve_rewind_scope_checks_existence_before_scope_prompt,parse_workflow_args_preserves_multiline_goal_and_list_structure,resolve_workflow_run_avoids_guessing_when_selector_unavailable}`、`input::tests::supports_interactive_selector_checks_tty_and_term`、`agent::tests::has_checkpoint_refreshes_disk_index_and_handles_lock_contention`
