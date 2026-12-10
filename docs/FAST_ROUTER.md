# Fast Router

Slow 负责规划和验收。它提供有成功条件、约束和预算的 `SubgoalIntent`。
Fast Router 根据当前界面、已有进展和候选能力，在同一目标内选择、续跑或转派
`gui_jev` 和 `general`；显式启用支持像素操作和受控文本槽位的 `gui` 后，它也会成为候选。代码默认 preferred/fallback
为 `gui_jev`/`general`，本工程根配置已将 preferred 改为 `gui` 且未启用 `gui_jev`；最终成功仍由
Slow 根据新观察确认。

## 启用

根目录 `config.yaml` 中的 Fast Router 默认关闭。打包的 GUI 采集实验
`src/jevduo/execution/gui_distillation_example.json` 同样关闭 Router 走 Slow 直派：在
`gui` + `general(coding)` 正交双执行者阶段，盲评压分叠加 `fallback_agent: null` 会让整轮周期作废，
直派可把这些周期全部还给真实执行。其中保留的 Router 字段（`preferred_agent: gui`、
`fallback_agent: null`、`require_declared_capabilities: true`）供重新开启时使用。自定义实验可将下面的配置合入
`harness.orchestration`（或直接配置在 app YAML 的顶层 `orchestration` 下）：

```yaml
fast_router:
  enabled: true
  max_attempts: 3
  attempt_model_calls: 50
  attempt_tool_calls: 60
```

在 `.env.local` 配置 `TYPESAFE_API_KEY`。Router 使用 Jev System One 协议，
从 `TYPESAFE_BASE_URL` 和 `TYPESAFE_MODEL` 读取可选覆盖。可以用
`fast_router.model` 单独覆盖 Router 的模型名。远程 HTTP 端点需要显式设置
`TYPESAFE_ALLOW_HTTP=1`。Jev 子代理本身仍可使用单独配置的 Chat Completions 后端。

## 执行与恢复

- Slow 的目标意图随每次派发交给执行者，包括应用要求和精确文本。`gui` 将 `intent.text`
  绑定为只读 `agent_input.text`，模型只能通过 `input_text_slot(slot_id=...)` 引用，不能传入自由文本。
  框架校验插件输入，并按插件声明和可选的 `allowed_tools` 白名单绑定工具权限。直派模式下，
  Slow 直接填写同样的 `agent_input={"text": [...]}`，由同一输入模型校验。
- 已注册官方用户澄清服务且允许 `ask_user` 时，Slow 可以通过 `user_question` 提出一个
  明确问题。框架直接派发这次澄清，并将回答交回 Slow。
- Router 使用只读原生界面概况、最近的执行证据和剩余预算。截图留给 Slow 验收。
  Slow 可在 `SubgoalIntent.required_capabilities` 中声明目标所需能力；该声明作为 Router 的上下文保留，
  不用于提前过滤候选或拒绝 Router 选中的执行者。所有已启用且满足工具白名单、输入绑定约束的执行者
  都进入评分，由 Router 根据目标、界面和能力描述判断。`require_declared_capabilities` 只要求 Slow
  显式填写该上下文字段。优先执行者须达到能力阈值，并且与最高分的差距在 `preference_margin` 内。
- 候选分数都低于 `capability_threshold` 时，Router 先比较相对优势：未被本目标排除的最高分候选
  若不低于 `min_capability_floor`（默认 `0.5`）且领先次高分至少 `dominance_margin`（默认 `0.2`），
  按 `relative_dominance_supported` 直接派发该候选。绝对可靠度在缺少可用原生观测时会被系统性压低，
  此判据只依赖候选间的排序，不绑定任何执行者名称。排序不明确时才回落到配置的 `fallback_agent`
  （默认 `general`，`general_fallback_for_uncertainty`）；两者都不成立才记 `no_reliable_candidate`
  并交回 Slow。当 General 使用纯 `coding` 模式时必须设置 `fallback_agent: null`，
  否则无视觉能力的执行者不能作为 GUI 兜底；此时相对优势派发是唯一的阈值死区出口。
- 一次目标共享模型、工具和时间预算。固定周期配置下，
  `subagent_steps_per_cycle` 是整个目标的额度。Router 调用、重试、读取和子代理尝试
  都在对应预算内计量，框架预留 Slow 验收所需的调用和时间。每次 attempt 默认最多 50 次模型调用、
  60 次工具调用；派发前后的 Router 调用也占用目标额度，并保留一次收尾评估。因此周期额度为 50
  时子代理实际得到 48 次模型调用；周期额度 52 完整用于 1 次首次路由、50 次子代理调用和 1 次
  收尾路由。已有 attempt 结果时，最后 1 次额度即可进入收尾评估，但只有预算充足才能继续派发。推荐实验值为 60。
- 局部额度耗尽时，执行者交回当前进展。发生阻塞时可以改派。完成声明、未确认投递、
  预算耗尽或路由服务故障会把控制权交回 Slow。恢复时先获取新观察，再核对中断前的尝试。
  像素 GUI 动作和槽位输入进入投递前都会记录待核验写入。投递状态未确认时，后续周期仍可截屏或执行已声明的
  只读工具。Slow 需要在 `verification` 中说明依据，并在 `evidence_refs` 中引用当前观察和
  `current_state.pending_write.delivery_refs` 的一个状态，后续写入才会放行。

`orchestration.jsonl` 记录 Router 决策和读取。`model_usage.jsonl` 以 `fast_router` 记录
每次模型请求、响应和失败，包含重试（详见 [模型用量](MODEL_USAGE.md)）。每个周期的 `attempts`
包含各次执行合同和结果，`routing` 包含选择与分数，`subagent_result` 保留最后一次
结果。可用 `.venv/bin/python scripts/export_jevduo_trajectories.py /abs/path/to/runs/<run_id>` 导出查看（详见 [Jev 逐步轨迹](JEV_TRAJECTORIES.md)）。
