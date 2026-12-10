# Subagent 通用轨迹声明

`open_trajectory(ctx)` 返回上下文管理器，进入时产出 `TrajectorySession(recorder, sources)`。`recorder` 供插件运行期间记录证据；`sources` 为 `TrajectorySource` 元组，指定导出器支持的格式和实际文件路径。类型从 `jevduo.subagents.protocol` 导入。

框架把声明与派发身份一起写入 `orchestration.jsonl` 的 `dispatch_started`。单 session 导出只读取这些声明，不根据 `agent_id`、目录名或文件名推测格式。路径必须解析到当前 episode 内，归档搬迁沿用 episode 路径映射。离线报告的旧归档解析保持独立。

## 格式

| format | 声明字段 | 用途 |
|---|---|---|
| `events-v1` | `path` | JSONL 动作、选择与截图事件；导出为 attempt 的 `trajectory` |
| `model-observations-v1` | `path`、`agent_path`、可选 `teacher_eligible` | 共享 LLM trace 中精确匹配该逻辑路径的模型观察；导出为 attempt 的 `observations` |

`teacher_eligible` 默认 `false`，是插件对蒸馏数据资格的显式公共声明，而不是根据工具名或 agent_id 推断。
当前仅 `gui` 在默认模型观察源上声明 `true`；General、Jev 和自定义插件必须显式选择加入，否则蒸馏导出以
`teacher_not_eligible` 隔离。该标记只开放后续过滤入口，不代表样本已通过 reward、执行或语义验收。

`BaseSubagent.open_trajectory` 默认声明当前模型 trace 与 `subagents/<agent_id>/<attempt_id>` 选择器。没有模型调用时文件可不存在；这不代表遗漏了实际调用。一个共享文件只扫描一次，提取每次推理的最后一条明确观察引用，模型工具提议与真实执行回执保持分离。GUI/General 将模型 `ToolUseBlock.id` 作为 `tool_call_id` 写入 `tool_started/tool_finished/tool_failed`，查看器和蒸馏导出据此精确配对；旧归档的名称回退仅用于查看，不能生成执行型 SFT 正样本。

`events-v1` 的每行必须有 `schema_version=1`、从 1 连续递增的整数 `sequence`、`attempt_id`、`cycle_id`、`agent_id` 和 `event`。三个身份字段必须与派发记录完全一致。事件字段如下：

| event | 字段 |
|---|---|
| `decision_requested` / `decision_returned` / `decision_failed` | `decision_id`，以及 `request` / `result` / `error_type` |
| `model_response` | `decision_id`、`http_status`、`response_body`，保留原始日志引用 |
| `action_started` | `action_id`、`operation`、`arguments`、可选 `decision_ids` |
| `action_finished` | `action_id`、`operation`、`result`、可选 `receipt` / `error_type` / `dispatch_invoked` |
| `screenshot` | `action_id`、`phase`、`observation`（含 `screenshot_path` / `observation_id`） |
| `subgoal_observation` | `image_available`、`observation`；独立的返回观察 |
| `screenshot_unavailable` | `action_id`、`phase`、`reason` |
| `loop_event` | 可选 `action_id`、`data.turn`，保留原始步号与目标 |

插件可记录其他事件，原始 JSONL 仍保留完整证据；通用视图只解释上述事件。一个 attempt 的动作视图来自一个事件源，重复声明不会覆盖已有证据。身份/版本冲突时拒绝关联；损坏尾部或序号断裂保留可读前缀及告警。只有开始记录的动作保持 `start_without_receipt`，不推断交付或任务成功。

## 插件接入

```python
from contextlib import contextmanager
from jevduo.subagents.protocol import TrajectorySession, TrajectorySource

@contextmanager
def open_trajectory(self, ctx):
    with super().open_trajectory(ctx) as common:
        with self.create_recorder(ctx.directory, ctx.metadata) as recorder:
            yield TrajectorySession(
                recorder=recorder,
                sources=(*common.sources, TrajectorySource(
                    format="events-v1", path=str(recorder.path),
                )),
            )
```

`create_recorder` 由插件实现，负责凭据脱敏、权限、追加持久化和关闭资源。上下文在子代理及在途操作收敛后退出；不得为了修复日志重放动作。`gui_jev` 保留自身完整原始轨迹，通过同一声明机制导出，见 [JEV_TRAJECTORIES.md](JEV_TRAJECTORIES.md)。
