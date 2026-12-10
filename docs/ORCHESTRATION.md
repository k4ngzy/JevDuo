# Slow Orchestrator 框架

启用 [Fast Router](FAST_ROUTER.md) 后，Slow 定义目标和验收条件，框架根据 Fast 提供的
执行能力与进展信号派发子代理。两种模式共用插件、工具隔离和清理协议。

提供编排框架、插件协议和可选的 `gui`、`gui_jev`、`general` 适配器。Subagent Registry 默认空；
按各插件配置显式注册。`game_jev` 尚未实现。Desktop 唯一执行模式为编排模式；
本工程根目录 `config.yaml` 配置了预算并启用两个插件。

## 配置方式

评测工程必须提供以下预算字段，由 `jevduo.execution.configuration` 校验并生成 `app.yaml` 传递给编排运行时。
`orchestration.enabled` 总开关已删除；旧配置须删除该字段，缺少预算或保留总开关都会明确报错：

```yaml
harness:
  orchestration:
    max_cycles: 20
    max_seconds: 600
    max_model_calls: 100
    max_tool_calls: 1000
    min_subagent_steps: 30
    empty_response_retries: 2
```

直接使用 `jevduo` app YAML 时，将 `orchestration` 放在顶层。当前仅支持本地
`RuntimeMode.LOCAL` 下的 `run_query` 编排入口（公开推荐经 `jevduo run` / `jevduo.run_request` 调用），
包括通过 UDS 工具通道或 OSWorld HTTP 后端连接任务 VM。需设置
`evaluation.enabled: false`；OSWorld 外部官方评分不受此开关影响。
非 `LOCAL` 模式（原远端 WebSocket 服务端已移除）、单步 `run_round` 和固定输入截图不支持该执行链路，调用时明确报错。

空池可以初始化、观察、调用 Slow 并输出轨迹。若任务已完成，Slow 可以根据当前
Observation 返回 SUCCESS；需要执行时返回 `configuration_error / no_subagent_available`，
不进入反复规划或自动回退。空池不会完成尚需动作的实际任务。

## 执行与接口

框架沿用 `AgentSessionRuntime → AgentRoundRuntime → AgentStepRuntime`。
`DesktopOrchestrationPorts` 通过现有 `PortStepPipelineExecutor` 连接：

```text
Observation → SlowContext → SlowDecision → Registry/Subagent → CycleRecord
          ↑                                               ↓
          └──────────── History / Note / Budget ────────────┘
```

一个外层 step 是一次 Slow 决策，加 CONTINUE 分支的一次有预算的 Subgoal 尝试。
终态分支不调用 Subagent。`max_cycles` 和评测入口 `max_steps` 都限制编排轮数，
生成配置时取较小值；`agent_result.json.step_unit` 固定为 `orchestration_cycle`。step_count 是当前任务累计的
实际编排轮数，包含恢复前保存的轮数，不包含运行前预算终态的 synthetic 记录。内部调用另行计量；
model_calls 在框架最终 provider 调用边界计量，不保证覆盖底层 SDK 内部不可见的网络重试。
tool_calls 计入 runtime.execute 的执行尝试，不包含 Observation 内部探针；环境观察同样受时间预算约束。
Token usage 保留在 LLM trace，目前不提供 token 或金额硬预算。

`min_subagent_steps` 默认 30。每次派发时，框架将子任务的 `max_model_calls` 和
`max_tool_calls` 分别补足到该下限；Slow 给出的更大额度保留。有效预算写入 Contract 和轨迹，
并在 Slow 提示中说明。这里的“步数”按现有模型调用额度计量，工具额度也同步保底；
实际可执行次数仍受全局剩余额度、父 agent 核验预留和时间限制约束，子任务可以提前完成。
设置为 0 可关闭该下限，便于独立的小额度测试；本工程根配置显式设置为 30。

输入输出定义在 `jevduo.agentkit.orchestration.contracts`：

| 类型 | 内容 |
|---|---|
| Slow 对话事件 | 固定 Task/插件/预算前缀，追加 cycle 结果、当前 Observation、Note、用量和剩余时间 |
| `SlowDecision` | SUCCESS / FAIL / CONTINUE、当前 observation_id、核验说明、证据、可选 Contract 和 Note |
| `SubgoalContract` | ID、Agent ID、目标、成功标准、约束、工具白名单、能力要求、预算、插件参数 |
| `SubagentRequest` | Session/Round/Attempt 身份、原始任务、Contract、初始 Observation、History 和 Note |
| `SubagentResult` | achieved/yielded/blocked/failed、原因、完成声明、证据、最后观察、轨迹引用、Usage、Note 建议 |

后续插件实现 `spec: SubagentSpec` 和
`async run(request, runtime) -> SubagentResult`，通过
`app.facade.runtime_factory.subagents.register(plugin)` 显式注册。
`input_model` 使用 Pydantic 校验插件参数，Registry 校验协议、能力和必需工具。
没有动态发现；`gui`、`gui_jev` 和 `general` 由配置显式注册，测试中的 Fake 不注册到生产环境。

GUI/General 的模型可见启动请求通过共享 `render_subagent_request()` 投影：只保留原始任务、当前合同、
应用、有效 notes、窗口元信息、可选文本槽位和当前子目标最近两次精简尝试；不序列化全量 history 或
重复 intent，观察路径不进入该 JSON。GUI/General 通过声明式 `retain_history=False` 让内部 history
同样为空；需要完整恢复与防重放历史的插件（如 Jev）保留默认行为。
文本槽位和近期历史也随原生模型 trace 进入轨迹，供后续蒸馏筛选；只有高奖励 episode 才应作为 SFT
正样本，协议错误、blocked/failed 和未确认写入需要按文档策略过滤。

`runtime.observe()`、`execute(tool_name, arguments)`、`infer(prompt)` 绑定当前任务环境。
普通 execute 显式绑定 `DesktopNativeActionExecutor` 并透传桌面坐标策略。
`gui_jev` 的 `agent_desktop` 有独立的当前 VM 路由；其他 CLI 或工具不会通过名称
自动落到控制器主机 Shell。
工具白名单为空时禁止工具。结构化工具权限、次数与 deadline 由框架检查；自然语言约束
仍需要插件及 Slow 遵守。插件是受信任的进程内代码，这一接口不提供安全沙箱。
插件返回或取消后，handle 关闭并取消、等待其在途异步操作。底层已投递请求或线程中的
物理动作无法通过取消撤销，其结果仍需要观察核验。Subagent `achieved` 是待核验声明，下一轮 Slow 必须基于新观察
核验；最后一轮不能再分发子目标，因为需要保留核验轮数。预算不足时保留 unverified 状态，
不能将其记作全局成功。Subagent 的 Note 只是建议，由下一次 Slow 决定是否写入。

Slow 复用 `AgentKitModelStepExecutor` 的模型配置、fallback、上下文管理与 trace，清空
环境工具、原生子 Agent、MCP 和原有 hooks/middleware，抑制 app MCP 注入，并检查实际
provider 工具表。输出必须是符合 schema 的 JSON，SUCCESS 必须引用当前 observation_id。
这项结构校验不替代任务语义核验和官方评分。

### 追加对话与压缩

Slow 在同一题内保留独立对话。规则、响应 schema、原始任务和插件说明构成固定前缀；
每轮追加已完成 cycle 的回执、新观察、剩余预算和模型原始回答。历史 cycle 按 ID
只加入一次。子 agent 结果以 `subagent_result` 事件保存完整内容，cycle 回执和当前状态
通过会话内 `ref` 引用同一份结果；同一 attempt 的内容变化会产生新版本，不覆盖旧回执。
cycle 用 `decision_ref` 指向已有的原始 Slow 回答，框架调整的子目标预算单独记录为
`contract_budget_override`；无法精确对应原回答的恢复记录保留完整决策。直派与 Fast Router planning
共用这套追加式对话，最终核验指令只追加到最新 `current_state.instruction`，不改 SYSTEM。planning
的 cycle 投影排除内部 `attempts` 合同和 `routing` 分数，改用 `attempt_result_refs` 与 outcome 摘要；
完整的合同、路由和结果仍只保留在审计记录中。

notes 按 key 追加变化事件，未变化的内容不重发。`current_state.notes_refs` 给出当前有效
notes 的完整引用清单，删除也有明确事件。压缩前将最近结果、对应已派发决策及当前有效
notes 标记为保留对象，仅修改本次请求副本的元数据，provider 可见的历史前缀保持原文。
决策纠错及最后一轮核验仍追加消息，当前截图继续完整发送；原始 cycle、结果和 notes
审计记录不受投影去重影响。旧会话升级只追加协议和所需记录，不重写已发送的消息。

Slow 的原始消息追加保存在每题 `query_XXXX/conversations/slow.sqlite3` 中，文件权限
为 600。恢复会保留消息内容和元数据。对话检测到过期的并发写入时，会在写入前报错。
请求前缀的稳定性可通过离线测试验证。缓存命中还取决于实际 provider、缓存有效期和路由。

### 空响应恢复与完整响应记录

Slow、Jev 共享模型推理及 `general` 的模型调用，在非流式 OpenAI Chat SDK 返回后、NexAU
转换为 message 前，将完整响应正文追加到 session artifact 根目录的 `provider_responses.jsonl`。
记录保留 `choices[].finish_reason`、`message`（含 reasoning/tool calls）、原始 `usage` 和扩展字段，
并包含 cycle/session/round/agent_path、`inference_id`、从 1 开始的 `attempt` 及同一尝试内的
`response_index`。文件权限为 0600，每条写入加锁并落盘；遇到不完整的既有 JSONL 或保存失败时终止推理，
不因此重复请求模型。日志只保存 SDK 响应正文，不收集请求凭据或 HTTP headers。
正常返回的 `llm_trace.response` 保留现有 message 字段，另增加 `provider_response` 完整响应、
`inference_id` 和 `attempt`，并将 `llm_trace.stop_reason` 设置为该响应的 `finish_reason`。
被空响应策略中断的尝试只记录在 `provider_responses.jsonl` 中，避免被后一次成功响应覆盖。

`empty_response_retries` 默认 2，即初次请求后最多再试 2 次；允许 0–5。只有正文为空（含纯空白）、
没有 tool/function calls 的响应才触发此策略；reasoning 非空不算有效正文。
空响应带 `refusal` 或 `finish_reason=content_filter` 时直接终止。非空但不合 schema 的 JSON、
工具调用及其他异常不触发这项重试。相同的 prompt/tools 在新尝试中保持不变，所有尝试仍经过现有
provider guard，消耗全局/子目标 model_calls，并受剩余时间、子目标期限和后续核验预留预算限制。
内部专用中断信号使空响应绕过 NexAU 的通用重试及模型 fallback，防止重试次数叠加；
底层 SDK 的网络错误重试仍遵循既有配置，不计为这里的空响应重试。
次数耗尽时返回包含尝试次数、finish_reason 和记录路径的 `EmptyModelResponseError`。
取消仍向外传播，不重试或吞掉取消。
捕获范围绑定本次模型步骤实际使用的 caller；上下文摘要等辅助模型的响应不会被误记或触发此重试。

上述完整响应记录和空响应恢复针对当前配置 `stream: false`。流式调用保持既有行为；
尚未返回 SDK completion 的 HTTP/传输错误也没有完整响应正文可记录。

## 状态与中断

RoundState 与原 SessionManager 保存编排状态，只有外层 Runtime 推进全局计数。
已有 ArtifactStore 下的 `query_NNNN/orchestration.jsonl` 记录调用消耗、dispatch 起止
和状态 checkpoint；调用消耗先于动作写入，包括失败尝试。主 `steps.jsonl` 保留 CycleRecord，
`llm_trace.jsonl` 用 agent_path 区分 Slow 和子 Agent 调用。每次观察的截图另存独立引用，
避免同一步内探针覆盖原图。

取消继续向上传播，未完成 attempt 的意图与调用消耗留在 journal。持久化环境允许
跨进程恢复；Session backend 本身为 memory 时，不能把进程退出后的 Session 视为仍可用。
已存在的持久化 Session 可以用相同 query、session_id 和
`DesktopRunRequest(metadata={"resume": True})` 显式恢复。
恢复会对账主步骤并重新观察。若取消时取得了身份匹配的子代理部分结果，会保留原始
退出原因与投递标记；无部分结果的未完成 attempt 才标为 interrupted。取消回执作为独立
恢复历史持久化，传给 Slow 和后续子代理，即使中间又执行了其他周期也不会丢失；这些
记录不推进已完成周期计数，已消耗的调用额度仍保留。不会自动重放子目标。
已终止任务不能 resume，应创建新轮次或 Session。

环境动作与本地状态不是原子事务，不保证 exactly-once。日志损坏或尾部撕裂会明确拒绝恢复，
不会覆盖或接续写入坏记录，应保留证据并使用新 Session。

## 接入 agent-desktop Jev

Jev 默认保存独立逐步轨迹：候选输入、模型回答、完整动作/回执、AX 观察及归档截图（存放在 `<session>/query_0001/subagents/gui_jev/<attempt_id>/trajectory.jsonl`，详见 [Jev 逐步轨迹](JEV_TRAJECTORIES.md)）。

`gui_jev` 位于 `src/jevduo/subagents/gui_jev/`，内置 `jev_desktop`（`src/jevduo/subagents/gui_jev/jev_desktop/`），复用 `JevLoop`、`AgentDesktop`、候选集、动作选择、文本写入前重新观察、值核验和资源清理。
Rust CLI 和 Linux helper 由独立仓库 `../agent-desktop` 发布并由环境层按需注入 VM；当前适配目标是 OSWorld 桌面环境。

`bash scripts/setup_env.sh` 会自动安装本包与 `cua-contracts`，可使用以下命令核验：

```bash
.venv/bin/python -c 'from jevduo.subagents.gui_jev.jev_desktop import AgentDesktop, JevLoop'
```

在 `harness.orchestration.subagents` 中配置：

```yaml
gui_jev:
  enabled: true
  decision:
    backend: chat_completions
    model: k3.1-pro  # 本工程 models.apis 中的名称
    max_tokens: 4096
  launch_args:
    google-chrome.desktop: [--force-renderer-accessibility]
  desktop:
    binary: /path/in/vm/agent-desktop
    headed: true
    # snapshot_timeout_ms: 15000
    # verify_ms: 2000
  options:
    cursor: false
    values: true
    confirm_destructive: false
    # scope: {app: SomeApp, window_id: window-id}
    # text: [explicit field content]
  limits:
    steps: 40
    calls: 80
    stalled_turns: 3
```

直接使用 `jevduo` app YAML 时，该段在 `orchestration.subagents.gui_jev` 下；没有本工程的
`models.apis` 解析步骤，因此 Chat 模式还必须显式提供 `decision.base_url`、实际 API
模型名，以及只引用环境变量名的 `decision.api_key_env`。不要把 key 写进 app YAML。
`desktop` 使用原 `DesktopConfig.from_env(remote=True, overrides=...)`；
显式配置覆盖 `AGENT_DESKTOP_BIN`、`AGENT_DESKTOP_SNAPSHOT_TIMEOUT_MS`、
`AGENT_DESKTOP_SESSION`、`AGENT_DESKTOP_AGENT_ID`、`JEV_VERIFY_MS`。
`options` 对应原 RunOptions（`text_model` 固定为共享 Slow），`limits` 对应原 Limits；
省略的字段沿用包内默认值。VM 中需要已安装 agent-desktop，并具有可用的桌面会话、
辅助功能接口；自动发现应用还需要原 Jev 要求的 python3-gi/Gio。

每次未固定 `window_id` 或 `root` 的子任务先选择应用，即使当前已有 Writer 等窗口，
`app` 为空也会执行。适配器复用原 `applications()` 的 Gio 安装目录，并读取原生
`list-apps` 和 `list-windows`；Jev 从现有窗口或已安装应用中选择，`app` 仅作为偏好提示。
原 `launch_request`、`validate_choice` 负责候选分页和选择校验，没有按应用名称猜别名。

选中安装应用时，通过同一共享运行时执行一次 `agent-desktop launch <desktop-id>`。
`launch_args` 的键是安装目录中的精确 desktop entry ID，值按 `--arg=<value>` 传递；
参数来自配置，不能由 Contract 随意生成。上例会向 Chrome 传入原辅助功能启动标志。
运行时代码没有 Chrome 专用分支，未配置的应用不增加参数。

launch 后重新获取运行中应用与窗口列表，仅保留启动结果所证明的 PID、process_instance
及应用名对应的窗口，再让 Jev 选择。暂未出现窗口时在 20 秒观察窗口内轮询，单次调用仍受共享 deadline 限制；不重放 launch，
不会回退到任意新窗口或当前窗口。选定后以真实 `app_name/window_id` 进入未改动的原
JevLoop，不额外要求前置焦点确认；语义动作按其能力执行，物理输入仍由原生动作验证
窗口和焦点。明确给出 `window_id/root` 时保持严格 scope，
跳过应用选择；失败不会悄悄切换到其他窗口。

应用选择和启动沿用共享预算与取消机制；选择调用会从原 Jev `limits.calls` 中扣除。
返回结果保留应用选择阶段、启动动作及具体失败信息，便于下一轮 Slow 重新规划。
原生动作报告 `frame_not_active` 且文本尚未投递时，结果为 `blocked`，退出原因是
`window_activation_unconfirmed`。Slow 应诊断或报告环境阻塞，不能仅换子任务 ID 重复派发。

`headed: true` 显式允许原包的物理文本替换：对于可读、可编辑但缺少 SetValue 的字段，
先确认窗口和焦点、证明全选范围，再键入并核验完整值。支持 SetValue 的字段继续使用
语义写入。只读、密码、隐藏字段和含控制字符的目标文本会拒绝；无法证明完整选区时
也会停止。当前 JevDuo 默认启用有条件的剪贴板整字段替换：仅原生明确返回
not_delivered/safe 的特定拒绝后，重新证明目标、焦点及完整原选区，再粘贴一次并 AX
精确读回。读回只证明字段值，保存/提交仍需核验。不自动重放未知投递结果；
完整条件见 [CLI 适配说明](JEV_CLI_ADAPTATION.md)。

本工程当前使用 `decision.backend: chat_completions`。`decision.model: k3.1-pro`
由 driver 独立解析为 `models.apis.k3.1-pro` 的地址、实际模型名、凭据和请求设置；
即使 `--model` 切换主 Slow，这个选择器仍使用 k3.1-pro。driver 将其 key 写入权限为
600 的私有 spec，worker 通过专用 `JEVDUO_JEV_CHAT_API_KEY` 环境变量传给 agent；
公开 spec 副本打码，生成的 app YAML 只含环境变量名。网关地址保持配置原值。

原始 Jev 请求中的 state、questions、候选和历史原样作为 Chat user message；新增 system
message 只规定回答协议。模型必须返回原 `answers` 对象，choice 包含 type、choice、
confidence、probabilities，noul 回答包含 type 和 noul。所有标签须来自本次候选，
概率必须有效且归一化。不补造 one-hot 概率；confidence/probabilities 是 Chat 模型自报
估计，不能解释为原 Jev 服务的概率或已校准置信度。

Chat 使用非流式 `/chat/completions` 和 JSON object 输出。截断、工具调用、空内容、
Markdown 包裹、重复 JSON key、缺失问题或非法选项都会拒绝，当前决策不执行动作。
`decision.max_tokens` 默认 4096，包含供应商计算的思考 token；其他超时、重试、
reasoning_effort 和 direct_api 设置沿用对应模型条目，decision 中可覆盖。当前条目
max_retries=0；每次实际 HTTP 尝试都计入共享模型预算，取消与截止时间仍生效。

需要切回原服务时设置 `decision: {backend: typesafe}`。此时使用 `TYPESAFE_MODEL`
（默认 `jev-latest`）、`TYPESAFE_BASE_URL`、`TYPESAFE_API_KEY`，保留原有配置与协议。
省略 decision 的旧配置也继续走 TypeSafe。字段文本生成始终调用当前 JevDuo 的 Slow
模型及其凭据，不读取 `TEXT_MODEL_*`；显式 text 优先，耗尽后才生成。

为支持异步预算和取消，两种 HTTP 后端均由薄适配器发送。TypeSafe 保留原有
429/503/529 的有限退避规则；Chat 仅在配置重试额度内对这些状态退避。
原 JevLoop 仍校验模型只能从提供的选项中选择，不新增置信度执行阈值。
慢模型返回 JSON 中的 text 字段，避免通用响应规范化改变文本首尾空白。

Slow 会看到 `gui_jev` 的描述和输入 schema。CONTINUE Contract 必须设置
`agent_id: gui_jev` 和 `allowed_tools: [agent_desktop]`；`agent_input` 可提供
`app`、`root`、`window_id`、`text`，不能更改 VM、二进制或模型凭据。
子任务 goal、success_criteria、constraints 一起交给 Jev。预算同时受原 Jev Limits、
SubgoalBudget 和全局预算限制。Jev 的 done 仅映射为 achieved 声明，下一轮 Slow
仍须用新的 Observation 核验。子任务不能消耗全局最后一次模型调用，该次调用保留给
后续 Slow 验证；时间预算仍是整个任务的硬上限。
正常退出 JevLoop 并完成清理后，适配器再获取一次 JevDuo Observation，作为统一结果的
last_observation；异常或取消前未获取该观察时，该字段为空，派发前观察仍单独保留在请求里。

所有 CLI 请求（含 snapshot、应用发现和 launch）通过共享 handle 访问
`desktop.osworld.vm_ip/server_port` 指定的当前 VM；`AGENT_DESKTOP_VM_URL` 不参与路由。
每个 `/execute` POST 仅发送一次；不确定的写入不会自动重试或切换到 paste。
CLI 请求/响应在 journal 中标为
redacted，Jev 返回的动作摘要沿用原包的文本脱敏；Slow 模型 trace 仍包含实际模型输入输出。

框架按每次 `snapshot --timeout-ms` 的实际参数设置 HTTP 超时下限，至少比原生快照预算多
5 秒。自动恢复延长快照预算时，这一下限同步延长；父任务的共享 deadline 继续生效。
子任务摘要中的 `execution_diagnostics` 保留最近八次执行的预算、耗时、HTTP 状态和失败阶段，
以及快照返回的完整性标志。该字段不保存命令参数、异常消息或响应正文；读取失败时仍可据此
区分传输超时、HTTP 状态错误、响应 JSON、执行封装和原生命令输出错误。
普通工具抛异常或被取消时，journal 写入 `tool_failed`，记录工具名、异常类型和耗时后继续抛出；
这条记录不声明动作是否已投递，也不授权重放。

同步 JevLoop 在单个线程运行，模型和动作经桥接进入异步 handle。取消会关闭后续调用，
等待已提交的命令返回或超时、完成原 run_context 清理并等待线程退出，再交回编排器。
不能撤销已经投递到 VM 的动作，丢失响应时仍需重新观察。
当前 Jev 只清理光标 overlay，不保存或恢复剪贴板；运行时清理通道每个 attempt
最多两次、每次最多五秒，独立计入 `cleanup_tool_calls`，可在正常
预算耗尽后执行；它不提供普通动作或新模型调用。清理失败会留下 journal 记录并使子任务失败。

## 本地验证

从仓库根目录执行：

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests
```

框架测试使用 Fake Model/Subagent；`tests/test_jev_subagent.py` 使用真实 JevLoop
和内存 HTTP transport，验证模型分工、同 VM 路由、输入、预算、取消和清理。
测试不启动 VM，不访问模型 API，不代表真实 GUI 或 OSWorld 任务成功。

## 通用补位 Subagent

`general` 参考同目录树下 `OSWorld/mm_agents/kimi` 的 GUI/hybrid 能力与原生工具调用协议，
独立实现有预算的子目标循环，不导入整个 OSWorld 工程，不增加模型密钥或新的模型选择。
它复用父 Slow 的模型配置、fallback、上下文管理和 LLM trace；历史 reasoning 是否回放可由
下方的 `history_type` 控制。在父 Slow 的 provider 工具面仍为空的同时，general 的单次推理单独声明原生 function tools，
推理层不能直接执行工具；返回后统一通过 ScopedRuntime 执行。

```yaml
harness:
  orchestration:
    subagents:
      general:
        enabled: true
        mode: hybrid  # gui=视觉；hybrid=视觉+命令；coding=纯命令/文件/数据
        max_steps: 300
        fail_on_max_steps: false
        coordinate_type: absolute  # 也可为 relative 或 qwen25
        screen_size: [1920, 1080]  # null 表示读取每次实际截图尺寸
        max_history_length: 100
        history_type: thought_history
        history_slide_chunk: 10
        num_max_images: 8
        num_compact_images: 3
        # tool_result_max_chars: 20000  # 可选，仅截断模型回放，不改原始结果
      gui:
        enabled: true
      gui_jev:
        enabled: true
```

这些字段承接 OSWorld-V2 PR494 的 Agent 侧配置，但不迁移独立模型端点、密钥、生成参数、
HTTP 重试、`ask_user` 或 runner/VM 配置；它们仍分别由全局模型、user 子代理和执行入口负责。
`max_steps` 是单次 General attempt 的本地模型轮次上限，实际额度仍取它与共享模型/工具/时间
预算的较小值；`fail_on_max_steps: true` 只让子目标以 `blocked/max_steps_exhausted` 返回，
不直接判定整任务失败。`max_history_length` 按完整 assistant/tool 事务并按
`history_slide_chunk` 分块裁剪，保留 system、原始 request 和最新观察。`history_type` 不含
`thought` 时不回放历史 reasoning。`num_compact_images` 启用分块图片压缩；General、GUI 和 Slow
默认均为 `num_max_images: 8`、`num_compact_images: 3`，即超过 8 张时批量压回 3 张，随后数轮保持
前缀稳定。启用压缩时必须满足 `1 <= compact_images < max_images`；Slow 对应字段为
`slow_max_images/slow_compact_images`。`tool_result_max_chars` 默认不截断。

归一化坐标只扩展 General 原有的字面量 GUI DSL，不开放 PR494 的任意 Python；
`relative` 使用 0–1，`qwen25` 使用 0–1000，执行前转换为配置尺寸或实际截图的绝对像素。
这些内部执行字段不会进入 Slow 的 `budget.general`，因此增加配置本身不会改变父级模型输入。

本工程 `config.yaml` 已启用 `subagents.gui.enabled` 和 `subagents.general.enabled`，并禁用
`subagents.gui_jev.enabled`；运行时由 Slow 在支持受控文本槽位的 `gui` 与 General 之间选择执行者。
插件配置模型中的 `gui` 仍默认关闭，只有显式启用时才加入候选。当前默认模型为 `k3.1-pro`，general 继承
该模型配置，与父 Slow 共用。`jevduo` app 示例和配置模型中插件仍默认关闭。
当前只支持 `desktop.backend: osworld`，所有 GUI/Python/Bash 都发往当前任务 VM 的
`desktop.osworld.vm_ip/server_port`；没有控制器主机执行或另起 VM 的回退。

父 Slow 可从 Registry 发现以下能力和工具，自行决定何时从 `gui_jev` 切换：

| 模式 | 能力 | 子目标 allowed_tools |
|---|---|---|
| gui | 截图坐标点击、拖拽、画布操作、快捷键、文本 | `execute_pyautogui_code` |
| hybrid | 上述 GUI 操作，加文件检查、Bash/Python 脚本及结果核验 | `execute_pyautogui_code`，需要命令时另加 `run_command` |
| coding | 纯 Bash/Python、文件、API、数据和 artifact 核验，无视觉能力 | `run_command` |

`coding` 模式不注册截图或坐标工具，启动和每步命令后都不读取或追加截图，也不执行内部
`runtime.observe()`；其 `last_observation` 为空字典，初始 `observation_id` 仍保留在 `evidence_refs`，
父级在下一次 Slow/Fast Router 验收前补拍新鲜观察。采轨迹配置使用该模式时必须把
`fast_router.fallback_agent` 设为 `null`，避免视觉子目标盲派给纯 coding 执行者。

`coding` 模式不注册 GUI 工具，但 Shell 仍能调用 `xdotool`、`wmctrl`、`scrot` 等隐式 X11 客户端，
在 Slow 的子目标契约显式要求时重建一条桌面操控链，从而截流 `gui` 轨迹。GUI 蒸馏采数配置
可设 `subagents.general.forbid_desktop_control: true`（默认 `false`，生产行为不变，且
`exclude=True` 不进入模型可见预算）：开启后每条 guest 命令都以 `env -u DISPLAY -u XAUTHORITY
-u WAYLAND_DISPLAY` 前缀投递，结构性阻断所有依赖显示环境的工具，纯文件、OCR 与计算命令零误伤。
该开关要求 `mode: coding`，否则配置校验失败。同 UID 下模型若被显式指令仍可手工拼出
`DISPLAY=:0`，浏览器远程调试端口（CDP）也不受此开关影响；彻底切断需要 Infra 侧在 VM 准备阶段
按 run 封锁调试端口，两层互为防线。

等待动作需要额外允许 `wait_for_state`。`take_screenshot`、`finish_task` 是子循环的观察与终止接口，
不需要加入 execute 白名单。`agent_id` 为 `general`，`agent_input` 必须为 `{}`。
GUI 模式在模型工具面和执行端均拒绝 `run_command`；hybrid 也受合同工具白名单约束。
主 Slow 继续进行语义规划和验收；支持的语义 GUI 操作优先交给 `gui_jev`，其他操作可作为
有界子目标交给 general，不会在 Jev 失败时隐式重放其动作。

### 像素 GUI 与受控文本槽位 Subagent

`gui` 以 OSWorld-V2 PR494 的 Kimi GUI mode 为执行策略来源，但仍是 JevDuo 的有界子代理：
支持截图、像素 PyAutoGUI、受控文本槽位、等待和结束，不提供 Shell、`ask_user` 或独立模型配置。
它保留直线调用、字面量参数和白名单 AST DSL，不开放循环、赋值、任意 Python 或嵌套调用。
自由文本仍不能由 GUI 模型生成；精确字符串由 Slow 通过 `intent.text`（Fast Router）或直派合同的
`agent_input={"text": [...]}` 提供。启动输入将其渲染为带整数 `slot_id` 的只读 `text_slots`，
模型调用 `input_text_slot` 时只能给出索引、`replace` 和 `press_enter`，执行层从原合同查表，
不会信任模型传入的文本字段。guest 使用固定脚本和 JSON argv 传递 Unicode/换行文本，并在同一
Python 进程内先准备并确认剪贴板，再按需清空、粘贴和执行可选 Enter；剪贴板准备失败不会清空旧内容，越界索引不会触发远程执行。

```yaml
harness:
  orchestration:
    subagents:
      gui:
        enabled: true
        max_steps: 300
        atomic_actions: true
        coordinate_type: absolute
        max_history_length: 100
        num_max_images: 8
        num_compact_images: 3
```

插件配置模型中的 `gui` 默认关闭，本工程根配置已显式启用；未配置或 `enabled: false` 时不进入
Slow 的候选或 budget。它支持与 General 相同的
`max_steps/fail_on_max_steps`、坐标/屏幕尺寸、历史/reasoning、图片压缩和 `tool_result_max_chars`
配置，类默认值同样保持绝对坐标、8/3 分块图片窗口和共享预算优先；内部字段不会进入 Slow budget。

允许点击、拖拽、滚动、鼠标按下/释放，以及 Enter、Tab、Esc、方向键、Home/End、PageUp/PageDown、
功能键和控制/修饰键。`hotkey` 可组合 Ctrl/Alt/Win 等修饰键形成非文本快捷键，例如
`hotkey('ctrl', 's')`、`hotkey('alt', 'f4')`。以下路径在投递前直接拒绝：

- `write`、`typewrite`、所有 `pyperclip` 操作；
- `press('a')`、`keyDown('v')` 等字符键，以及空格；
- Ctrl/Command/Win 加 C、V、X、Insert 等复制、剪切、粘贴组合，以及 Shift+Insert/Delete；
- Ctrl+Space 和其他未列入控制白名单的按键；普通 Backspace/Delete 仅用于删除选中项或单个多余字符。

没有所需槽位时应返回明确 blocker，不能通过字符键、模型代码中的剪贴板或粘贴绕过。`input_text_slot`
由框架内部使用剪贴板，与模型可写的 PyAutoGUI DSL 是两条隔离路径。`gui` 与 General 一样经过
`ScopedRuntime` 计费和截止控制，采用单次投递、`delivery=unknown` 防重放和父级新观察核验；
文本或普通 GUI 脚本的非零退出都按可能已部分执行的 `unsafe_to_replay` 处理，并立即交回父级；
默认 `atomic_actions: true` 要求每次 GUI 代码调用恰好执行一个 PyAutoGUI 动作，避免批量部分失败后重发整批。
`finish_task(success)` 不等于整任务成功。

### Slow 的路由优先级

实际 system prompt 位于
[`prompt/orchestration.py`](../src/jevduo/agents/desktop/prompt/orchestration.py)，
由 `DesktopOrchestrationPorts.project()` 拼接当前响应 schema 和预算策略后发送。
三个插件的 `SubagentSpec.description` 通过 `available_subagents` 同时进入 Slow 的输入；
插件分别声明 Jev、像素/槽位 GUI 和 General 的能力、工具合同及限制，避免提示与执行器能力脱节。

默认优先将桌面 UI 工作交给 `gui`：截图坐标、菜单和对话框、画布对象、滚动、导航/控制键、
搜索和已知文本的表单填写。`gui_jev` 只在显式启用后作为 AX 与原生能力补充；General 处理文件、
命令、数据或注册模式明确支持的补位工作。不要为了等待 Jev 或 General 先试错而绕过可胜任的 `gui`。

混合任务按能力交接：未知值先由 General 只读研究并写入 notes，再由 Slow 将精确值有序放入下一
GUI 合同的文本槽位；文件/确定性核验仍交给 General。若重新启用 Jev，可在确实需要 AX 身份或
原生能力时选择 Jev，但不改变视觉 UI 工作优先考虑 `gui` 的规则。

子目标必须按清晰执行角色原子化，不能把研究、文件/API 处理、Shell 核验和许多不相关 UI 修改合并为
一个大目标。典型顺序是：General 只读研究 → `gui` 视觉导航/搜索/填表 → General 文件核验 →
`gui` 后续视觉操作。`gui` 子目标不得包含 PDF/OCR、API、文件检查、Shell、文件创建/合并或程序化
导出核验，也不得为“方便起见”附加 `run_command`。连续且共用一个可见完成状态的视觉动作和槽位
输入可以合并；如果上一步结果给出混合工作流，Slow 必须先拆分，不能原样交给 `gui`。

General 使用当前注册模式允许的工具，hybrid 的命令能力也按合同需要开放。路由偏好不放宽
未知写入防重放、严格窗口
身份、父观察核验或共享预算约束，也不增加新的阶段控制器。

模型每轮必须返回一个原生 tool call；多调用响应不会执行其中任何动作，会为每个 call ID
回放未执行说明。纯文本不会被当作代码解析。执行后回放真实的 stdout、stderr、退出码、
超时和截断标志；视觉模式附上新的截图，coding 模式只保留文本工具结果。历史保留真实工具结果，
图片按 8/3 窗口分块压缩，文本硬裁剪使用实际首个 assistant 之前的动态前缀，避免孤儿 tool call。
`gui` 坐标默认是原始截图的绝对像素，也可配置 relative/qwen25；General 同样支持归一化投影。
两者的 PyAutoGUI 代码都采用结构校验，支持直线调用和字面量参数，不支持循环、赋值或任意 Python。
General hybrid 可用 `pyperclip.copy` 输入 Unicode；`gui` 仅通过受控槽位在 guest 内部粘贴 Unicode。
VM 需要安装 PyAutoGUI，剪贴板路径另需 pyperclip（可回退 xclip），并具有活动桌面会话。

命令通过 VM `/execute` 的一次 POST 投递；不进行写入重试。guest wrapper 使用进程组执行，
命令最多 90 秒，GUI 代码最多 30 秒，同时缩短至子任务剩余时间。超时会杀死该进程组，
输出通过临时文件采集，每路返回最多 32768 字节并标明截断。此机制不是任意 shell 的沙箱，
自行脱离进程组的后台服务不在进程组终止保证之内。
取消会停止后续调用，并等待已提交 HTTP 操作有界结束；丢失响应时还会等待完整 guest 执行窗口，
避免马上恢复父级动作。此收尾等待可能超过原 deadline。unknown/timeout 返回 blocked，
父 Slow 必须重新观察，不得重放可能已执行的写入。
嵌套 deadline 将取消转换为 TimeoutError 之前，会先持久化该 attempt 的投递结果和
`unsafe_to_replay` 标记；恢复时保留这条结果，不会被普通 interrupted 状态覆盖。
用户主动取消仍向上传播，不继续进行下一次模型或工具调用。

`achieved` 仍只是子目标声明，不能把退出码 0 当作任务成功。结果摘要保留最近三条工具结果，
其中 stdout/stderr 各最多 4096 字符并标明截断，完整返回值留在 journal/模型回放中。
文件等非视觉任务需要检查这些实际命令证据，必要时另派只读核验，最终以官方评分为准。
主 Slow 始终保留下一次模型调用和新观察来验收。

`tests/test_general_subagent.py` 覆盖 General 原生 provider 请求序列化、图片输入和真实结果配对、
同 VM 路由、GUI/hybrid 权限、预算、输出截断、guest 进程组超时和取消；
`tests/subagents/test_gui_subagent.py` 另覆盖非文本键盘白名单、文本绕过拒绝和插件合同。
这些是本地 scripted/模拟传输测试，不包含真实模型、VM GUI 或 OSWorld 官方评分。
