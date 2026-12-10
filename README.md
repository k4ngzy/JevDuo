<p align="center">
  <img src="docs/assets/jevduo-wordmark.svg" alt="JevDuo" width="360">
</p>

<p align="center"><strong>JEV 驱动的开源计算机操作 Harness</strong></p>

<p align="center">
  <a href="https://xxxyxun.github.io/jevduo/">项目主页</a> ·
  <a href="https://xxxyxun.github.io/jevduo/#film">演示影片</a> ·
  <a href="https://xxxyxun.github.io/jevduo/downloads/JevDuo-v16-4K.mp4">下载 4K 影片</a>
</p>

https://github.com/user-attachments/assets/f48203cb-eb2b-496e-8020-83c1ffbf7838

## 仓库定位与三仓分工

本仓库只包含 **JevDuo Harness**（Slow 编排、可选 Fast Router、独立插件化的 `subagents/`、以及对外协议执行入口），不依赖集群调度器或评测评分代码。

| 仓库 | 目录 | 职责 |
|---|---|---|
| **JevDuo（本仓）** | `.` | Python 3.12 Harness（`jevduo`）：编排内核、Subagents（`gui` / `gui_jev` / `general` / `user`）、`jevduo run` / `preflight` 与单 session 导出 |
| **JevDuo-infra** | `../JevDuo-infra` | 评测与调度底座：`packages/cua-contracts`（唯一协议 Schema）、`packages/osworld21-env`（OSWorld 2.1 单题环境与官方评分）、`packages/rjob-runner`（通用 rjob 调度）、`packages/harness-adapters`（Codex / kimi-cli 适配器）与 `integrations/safactory` |
| **Agent-Desktop** | `../agent-desktop` | Rust 客体桌面 CLI 与 Linux clipboard helper 发布包 |

集群评测配置与提交入口请见 `../JevDuo-infra/README.md`。本仓的 `config.yaml` 仅包含 `models`（模型端点与凭据环境变量引用）和 `harness`（编排、Subagent、桌面连接策略与预算），作为基线行为与确定性回放参考（Router 关闭、上下文压缩关闭、用户模拟器关闭）。rjob 资源、VM 镜像、benchmark 与评分等配置由 `../JevDuo-infra/config.yaml` 管理。

## 安装

```bash
bash scripts/setup_env.sh
.venv/bin/jevduo --help
```

- 环境由 `uv >= 0.13.6` 管理，依赖锁定在 `requirements.lock`（NexAU 固定到 `28511d9f0362191a6c378fd441b2be55309a9e32`），并安装 `../JevDuo-infra/packages/cua-contracts` 与本包。
- Python 3.12 解释器本体安装在共享盘 `python/` 下，`.venv/` 软链指向它（供集群 worker 可见，**不要删除 `python/`**）。可用 `JEVDUO_ENV`、`JEVDUO_PYTHON` 覆盖路径。
- 安装其他位置的 `cua-contracts` 源包时可设置 `CUA_CONTRACTS_SOURCE`；依赖的是该独立包，不需要安装 Infra、环境包或调度器。
- OSWorld 路径不要求本机安装 `playwright`、`pyautogui`、`mss` 或 `pywinctl`；如需原生桌面后端可安装 `native` extra。

## 快速运行

### 1. 通过公开协议运行（推荐）

```bash
.venv/bin/jevduo run --request /absolute/request.json --result /absolute/result.json
```

对应 Python API：`jevduo.create_request`、`jevduo.run_request`、`jevduo.execute`。CLI 与 API 共用同一初始化入口（保留 SDK 隐藏重试限制与 tool 回执配对修复）。

### 2. 直接连接已有桌面

连接已经运行 OSWorld HTTP 服务且客体已安装 `/opt/jev/agent-desktop/bin/agent-desktop` 的桌面（不负责起机或评分）：

```bash
.venv/bin/python scripts/run_existing_desktop.py \
  --endpoint http://VM_HOST:5000 \
  --desktop-instance-id INSTANCE_ID \
  --query '在已有桌面中完成这条指令' \
  --output runs/direct-desktop-001 \
  --cycles 3 --seconds 300
```

`INSTANCE_ID` 必须标识当前桌面实例，VM reset 后需更换；模型凭据通过环境变量或 `0600` 凭据文件提供。

采集像素 GUI 教师轨迹时，使用独立、自包含的实验配置，不改变上述基线：

```bash
.venv/bin/python scripts/run_existing_desktop.py \
  --config src/jevduo/execution/gui_distillation_example.json \
  --endpoint http://VM_HOST:5000 \
  --desktop-instance-id INSTANCE_ID \
  --query '采集一条有界 GUI 子任务' \
  --output runs/gui-distillation-smoke-001 \
  --cycles 20 --seconds 10800
```

该配置固定 `k3.1-pro-high` 教师、`jev-latest` Router、原子 `gui` 和纯 `general: coding`。
Router 凭据仍需 `TYPESAFE_API_KEY`；远程 HTTP Router 按文档显式允许。直接运行只做配置/冒烟验证，
不负责 VM reset 或官方评分，不能据此直接生成已准入 SFT 数据。正式采集必须来自带官方评分的
episode，再按 [轨迹导出文档](docs/JEV_TRAJECTORIES.md) 执行蒸馏过滤。

## 许可证

本项目采用 [Apache License 2.0](LICENSE)，项目声明见 [NOTICE](NOTICE)。第三方组件及依赖的说明见 [第三方声明](src/jevduo/resources/licenses/THIRD_PARTY_NOTICES.md)。

## 扩展 Subagent

所有 Subagent 独立位于 `src/jevduo/subagents/`（`gui/`、`gui_jev/`、`general/`、`user/`），通过 `BaseSubagent` + `BaseSubagentPlugin` 接入，编排主循环与 `execution/` 派发路径无需插件特判。新增插件的 4 步路线见 [src/jevduo/subagents/README.md](src/jevduo/subagents/README.md)，轨迹通过 [open_trajectory 通用格式](docs/SUBAGENT_TRAJECTORIES.md)进入公开视图。

插件配置只接受 `orchestration.subagents.<name>`。旧顶层 `orchestration.gui` / `orchestration.gui_jev` / `orchestration.general` 已移除，需将整段配置移到 `subagents` 下；旧输入会报错。旧配置快照和中断会话不自动改写，迁移配置后请创建新 session。

## 本地测试

```bash
uv tool run --from 'uv>=0.13.6' uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests
```

源码与测试通过静态 import 边界门禁隔离，且 `pytest` `pythonpath` 仅包含 `src`，只需安装独立的 `cua-contracts`，不需要 `jevduo-infra`、`osworld21-env`、`rjob-runner` 或 `cua-harness-adapters`。静态门禁不保证现有环境没有旧安装；拆仓前的 `.venv` 可能仍含这些包。setup 脚本拒绝覆盖已有环境，可指定新目录验证隔离：

```bash
JEVDUO_ENV="$PWD/runs/harness-clean-001" bash scripts/setup_env.sh
uv tool run --from 'uv>=0.13.6' uv pip install \
  --python runs/harness-clean-001/bin/python -e '.[dev]'
runs/harness-clean-001/bin/python -m pytest -q
runs/harness-clean-001/bin/python -m ruff check src tests
```

目录名需未被使用；创建新环境不改变原 `.venv`。测试包含确定性 HTTP 回放 golden、Subagent 插件隔离与边界门禁、进程取消与恢复测试，不启动 VM，也不调用真实模型。

## 文档索引

| 文档 | 内容 |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 四层边界、三仓分工与 Subagent 插件架构总览 |
| [docs/HARNESS_PROTOCOL.md](docs/HARNESS_PROTOCOL.md) | JevDuo 对 `cua-contracts` 协议的 CLI / API 实现与单 session 导出 |
| [docs/ORCHESTRATION.md](docs/ORCHESTRATION.md) | Slow + Subagent 快慢编排机制、预算与恢复语义 |
| [docs/FAST_ROUTER.md](docs/FAST_ROUTER.md) | 可选 Fast Router 的配置、路由与恢复说明 |
| [docs/JEV_CLI_ADAPTATION.md](docs/JEV_CLI_ADAPTATION.md) | `gui_jev` 与 `agent-desktop` 的文本、剪贴板与资源路径契约 |
| [docs/JEV_TRAJECTORIES.md](docs/JEV_TRAJECTORIES.md) | `gui_jev` 独立逐步轨迹格式、归档截图与导出查看器 |
| [docs/MODEL_USAGE.md](docs/MODEL_USAGE.md) | `model_usage.jsonl` 分 Agent / 用途记账与汇总导出 |
| [docs/USER_INTERACTION.md](docs/USER_INTERACTION.md) | 通过环境层 UDS `ask_user` 接入官方用户模拟器 |
| [src/jevduo/subagents/README.md](src/jevduo/subagents/README.md) | 新增 Subagent 的标准 4 步指南与边界约束 |
| [docs/SUBAGENT_TRAJECTORIES.md](docs/SUBAGENT_TRAJECTORIES.md) | 插件轨迹源声明、通用事件格式与模型观察导出 |

原上游分叉点 `7069e43` 的 Apache-2.0 许可与第三方声明保留在 `src/jevduo/resources/licenses/`。
