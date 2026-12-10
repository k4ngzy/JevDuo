# JevDuo 架构总览

JevDuo 采用**四层正交解耦架构**（分布在三个物理仓库中），核心原则是：**每层只关心自己的职责；替换调度器、Benchmark 环境或 Harness 时，其余各层无需修改。**

## 一、四层边界与三仓映射

```text
Layer 4: 调度与算力层（互不依赖，均通过单题 CLI 调用 Layer 3）
  ├── rjob-runner（JevDuo-infra/packages/rjob-runner）   轻量批量 rjob 调度
  └── SAfactory（外部平台，参考 JevDuo-infra/integrations/safactory） 沙盒并发 rollout
            │
            │ 契约 A：osworld21-run 单题协议
            ▼
Layer 3: Benchmark 环境层（JevDuo-infra/packages/osworld21-env）
  └── 幂等 DinD 准备、VM reset、按声明注入 agent-desktop、多阶段、官方评分、
      UDS 桌面工具 API（动作代理 + action_history + 官方 user_simulator）、隔离容器
            │
            │ 契约 B：cua-contracts（Request / Progress / Result v1 & v1.1）
            │ 契约 C：UDS 桌面工具 API（screenshot / gui_action / exec / ask_user）
            ▼
Layer 2: Harness 层
  ├── JevDuo（本仓库）                                    快慢编排 Harness（Slow + Fast Router + Subagents）
  └── harness-adapters（JevDuo-infra/packages/harness-adapters） 原生外部 CLI（Codex / kimi-cli）+ MCP 桥
            │
            │ 契约 D：agent-desktop CLI JSON 契约（仅声明需要的 Harness）
            ▼
Layer 1: 客体桌面工具层（../agent-desktop）
  └── Rust CLI + Linux clipboard helper，按需每题注入 VM
```

协议唯一来源位于 `../JevDuo-infra/packages/cua-contracts/`（独立纯标准库 Python 包，兼容 Python 3.10+）。`JevDuo` 仅依赖 `cua-contracts` 包，不 import 任何 Infra、OSWorld 或调度器代码。

## 二、本仓库（`JevDuo`）内部模块划分

```text
src/jevduo/
├── execution/          # 对外协议入口：jevduo run / preflight / create_request / 模型端点注入 / 单 session 导出
├── subagents/          # 顶层独立 Subagent 插件体系（互不 import）
│   ├── protocol.py     # SubagentSpec、BaseSubagent、BaseSubagentPlugin
│   ├── registry.py     # 插件注册、配置解析、冲突检测与 role 过滤
│   ├── helpers.py      # 公共无状态辅助（图文观察、受限 GUI DSL、历史/坐标投影）
│   ├── gui/            # 无 Shell，支持像素操作和受控文本槽位的截图子代理
│   ├── gui_jev/        # 原生 AX 执行器（内含 jev_desktop）
│   ├── general/        # 视觉截图 + PyAutoGUI / Shell 补位执行器
│   └── user/           # 环境层 UDS ask_user 的轻量客户端子代理
├── agents/desktop/     # Slow 编排核心（orchestration / fast_router / factory / 截图观察）
├── agentkit/           # 编排状态机、RunBudget 预记账、ScopedRuntime、本地执行循环
├── agentinfra/         # NexAU 适配、模型调用与 provider 用量/回执采集
├── choice_model/       # gui_jev 与 Fast Router 共用的有限选择模型客户端
├── core/               # 配置模型、终态枚举、坐标与基础类型
└── reporting/          # 单 session 轨迹查看器与导出辅助
```

## 三、关键边界门禁（CI 静态检查强制守卫）

1. **`subagents/<a>/` 禁止 import `subagents/<b>/`**：每个 Subagent 自成独立子包。
2. **编排、执行与 core 配置只通过 `subagents.{protocol,registry,helpers}` 访问 Subagent**：具体插件 import 门禁覆盖 `core/`，配置只接受 `orchestration.subagents.<name>`。`open_trajectory` 显式声明路径和通用格式，`execution/history_export.py` 按声明解析动作事件和模型观察，不按插件名选择解析器。新增插件无需修改编排、core 或导出器；见[插件指南](../src/jevduo/subagents/README.md)和[轨迹格式](SUBAGENT_TRAJECTORIES.md)。离线报告仍保留旧归档读取，不承诺旧 session 可恢复执行。
3. **`jev_desktop` 仅限 `subagents/gui_jev/` 内部使用**。
4. **`JevDuo` 全仓（含 `src/` 与 `tests/`）禁止 import `jevduo_infra`、`osworld21_env`、`rjob_runner`、`cua_harness_adapters`**。
