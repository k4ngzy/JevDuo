# Jev 逐步轨迹

本文记录 JevDuo Harness 的私有逐步轨迹，由本仓 `jevduo.reporting` 与轨迹记录器维护。环境和调度器消费的公开导出另见[协议实现说明](HARNESS_PROTOCOL.md)，不需要解析这里的私有事件。

各 Agent 的调用与 token 独立记账见 [模型用量](MODEL_USAGE.md)。`gui_jev` 的候选选择与字段文本回调可分别统计。

`JevDuo` 默认保存 `gui_jev` 独立轨迹，并在每个语义动作前后归档截图。截图不送入 Jev 选择模型或字段文本回调；原有的纯文本选择输入保持不变。`general` 的轨迹链路和父代理观察逻辑不变。

## 目录与配置

```text
episodes/<task>/agent/<session>/
  query_0001/
    orchestration.jsonl
    observations/<observation_id>.png
    subagents/gui_jev/<attempt_id>/trajectory.jsonl
```

多阶段任务保留各自的 phase/session 目录。每个 attempt 使用独立目录，已有目录不会被覆盖。
JSONL 以追加方式逐条 flush/fsync，目录权限 700、日志权限 600，已配置的模型凭据会脱敏，
不记录 Authorization headers。记录不再依赖长度有限的 `SubagentResult.summary`。

当前根配置显式启用：

```yaml
harness:
  orchestration:
    subagents:
      gui_jev:
        trajectory:
          enabled: true
          screenshots: true
```

`screenshots: false` 关闭新增的逐动作截图，仍记录选择、AX、动作和回执；父代理和子目标
边界的原有观察仍会进行。`enabled: false` 关闭独立轨迹及新增截图，保留原有摘要日志。
直接使用 `jevduo` app YAML 时字段位于 `orchestration.subagents.gui_jev.trajectory`。顶层 `orchestration.gui_jev` 已移除。

## 保存的证据

| 事件 | 内容 |
|---|---|
| `attempt_started` / `agent_started` | 原始任务、合同、输入、历史、配置及有效 scope/keys/resources 等 |
| `ax_observation` | SDK 实际返回的 AX 节点及 screen 信息，保留其 complete/truncated 等边界 |
| `decision_requested` | 实际完整 Jev 请求：state、questions、当前候选、目标/操作/选项/核验问题 |
| `model_request` / `model_response` | 每次 HTTP 尝试的请求正文、状态码和原始文本响应正文，含供应商返回的 usage/reasoning |
| `decision_returned` / `decision_failed` | 选择模型返回的 answers，或失败类型；不把返回回答自动视为已执行或训练正例 |
| `text_requested` / `text_returned` | 字段内容回调的输入与原始返回，保留空白与多行文本 |
| `action_started` / `action_finished` | 操作、scope、目标、文字参数、相关 decision_ids、实际结果、交付证据和异常 |
| `native_started` / `native_finished` / `native_interrupted` | 每条实际 CLI argv、超时、收到的原始 JSON 回执、native_call_id、所属 action_id |
| `screenshot` / `screenshot_unavailable` | before_action/after_action 图片路径及观察 ID，或缺失原因；始终标记非策略输入 |
| `loop_event` | SDK 原有事件逐条保存，包括恢复、动作、停止等；不做摘要级截断 |
| `subgoal_observation` / `attempt_finished` | 现有子目标返回观察、最终或中断结果、真实调用用量和独立轨迹引用 |

这里的“一步”指 Jev 的语义操作或应用启动，包括观察导航操作；不是每次 AX 读取，
也不是剪贴板后端的每个 Ctrl+A/C/V。低层命令各自保存 argv/回执，共享外层动作 ID，
避免把同一个 `OPEN_RESOURCE` 内的 launch 重复记成两个语义动作。

图片只沿用现有桌面观察通道，不添加截图 HTTP 入口。额外的归档读取受原有墙钟预算
限制，不消耗额外模型或 GUI 工具调用额度，也不替换返回给父代理的正常 `last_observation`。
AX 与截图是分开的读取，不声称二者原子同步；应使用阶段和事件时间判断其时序。

## 中断与失败

动作回执先保存，再尝试 `after_action` 截图。已提交命令在取消时仍等待已有请求结束，
记录收到的回执并保留原有 replay guard，不为补日志或图片重发动作。取消发生在
`before_action` 截图期间且尚未进入执行器时，`dispatch_invoked: false`，不误报未知写入。
`dispatch_invoked: true` 只表示进入执行器，不证明物理交付；必须继续检查 result/receipt。

截图失败用 `screenshot_unavailable` 明确记录，不拿其他时刻图片冒充，也不重复动作。
轨迹写入失败会停止正常执行并保留已有回执/防重放信息；所需资源清理仍会尝试。
损坏尾部不被截掉或覆盖。文件系统故障或强制终止可能使轨迹只留下可读前缀，不能从
开始事件推断动作已完成。正常取消与超时的部分结果仍进入原有 orchestration journal。

## 查看与导出

单 session 的公开视图导出（`session_view`）由 `jevduo.execution.history_export` 在运行结束时自动生成；批量 HTML 查看器由 `jevduo.reporting.trajectories` 提供，按 `attempt_id` / `cycle_id` / `decision_id` / `action_id` 关联：

```bash
.venv/bin/python scripts/export_jevduo_trajectories.py /abs/path/to/runs/<run_id> --embed-images
```

> 在 `JevDuo-infra` 仓内执行同名 `scripts/export_jevduo_trajectories.py` 时，会通过 `JEVDUO_HARNESS_PYTHON` 转发到本仓的 `jevduo.reporting.trajectories`。

页面中的“Jev 动作与选择证据”显示完整动作及相关选项、回答；“每次候选输入与模型回答”
也包含没有执行动作的决策。逐动作图片进入截图浏览器。完整原始 HTTP 文本、AX 与
低层命令记录仍以 JSONL 为准，页面不重复嵌入成功回复的完整原始 HTTP 包。

旧日志继续使用摘要展示，不补造缺失选项和图片；身份冲突不猜测关联，尾部损坏时显示
可读前缀和警告。轨迹归档不会仅因 Slow 报告 SUCCESS 就自动生成训练正例；官方分数、实际候选合法性、
交付及语义前后条件仍需通过专用过滤入口。

## GUI 蒸馏样本导出

采集运行配置见打包的 `src/jevduo/execution/gui_distillation_example.json`；它只负责执行策略，
正式样本仍必须来自官方评分 episode。在包含官方 `evaluation.json` / `episode.json` 的 run、job、batch 或单 episode 归档上执行：

```bash
.venv/bin/python scripts/export_jevduo_distillation.py /abs/path/to/run -o /new/output
```

默认只接受官方评分 `score == 1.0` 且已标记 `scored` 的 episode。导出器读取公开
`view.json` 和 attempt 显式声明为 `teacher_eligible=true` 的 `model-observations-v1` 原始 trace；未由插件
显式开放教师资格的来源（包括 General hybrid）一律隔离。导出保留教师实际看到的 system、
精简请求、历史与截图，并将原始动作参数和执行时的坐标投影参数分开保存。执行型动作必须通过
`(attempt_id, tool_call_id)` 与唯一、成功且安全的公共回执关联；旧的无 ID 归档不会按顺序猜测。
还须核验原始参数与回执中的执行参数一致。归一化坐标使用当步记录的坐标系和屏幕尺寸重算后核验。
原始参数与执行参数存在坐标变换而归档未记录投影时，该动作会被隔离。
连续至少三次相同且前后图片几乎一致的动作会被隔离。`--history-steps`、`--screenshots`、`--episode`、
`--attempt-id` 和 `--step` 可进一步收窄范围。

输出包含 `samples.jsonl`、`rejected.jsonl`、`manifest.json` 和 `images/`；图片使用外链，不在 JSONL
中重复 base64。输出目录必须不存在或为空，不会被覆盖。

`input_text_slot` 的截图变化不能证明正确文本已进入目标字段，因此默认以 `text_unverified` 隔离。
导出器会核对槽位参数及教师所见槽位文本和实际执行合同的绑定值。
人工、OCR 或 VLM 复核后，可用 `--review review.json` 显式解除这一项隔离：

```json
{"schema_version": 1, "reviews": [
  {"episode": "episodes/002", "attempt_id": "attempt-id",
   "inference_id": "inference-id", "text_verified": true}
]}
```

也支持按 `sample_id` 复核及每行一个 review 对象的 JSONL。复核不会绕过 reward、attempt、原子性、
执行回执、当前/后续截图或重复无效果动作过滤。完整选项及 sidecar 说明见命令 `--help`。

使用低于 `1.0` 的 `--min-reward` 时，部分得分的 episode 还须在同一 sidecar 中提供子项复核。
`episode` 使用归档相对路径，`score` 必须等于官方得分，`subcriteria_evidence` 记录逐项通过依据。

```json
{"schema_version": 1, "reviews": [
  {"episode": "episodes/002", "score": 0.9, "subcriteria_passed": true,
   "subcriteria_evidence": {"Required form fields": "Official field checks passed"}}
]}
```
