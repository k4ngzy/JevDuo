"""General desktop fallback inspired by OSWorld's Kimi GUI/hybrid agent."""

from __future__ import annotations

import asyncio
import json

from nexau.core.messages import Message, Role, TextBlock, ToolResultBlock, ToolUseBlock
from PIL import Image

from jevduo.core.config import DesktopPolicyConfig
from jevduo.subagents.general.environment import TOOL_MODELS, GeneralEnvironment
from jevduo.subagents.helpers import (
    active_screenshots as active_screenshots,
)
from jevduo.subagents.helpers import (
    observation_message,
    project_coordinates,
    project_model_messages,
    render_subagent_request,
    replay_tool_output,
)
from jevduo.subagents.protocol import (
    BaseSubagent,
    SubagentRequest,
    SubagentResult,
    SubagentRuntime,
    SubagentSpec,
)

from .config import GeneralSubagentConfig


class GeneralSubagent(BaseSubagent):
    def __init__(self, config: GeneralSubagentConfig, desktop: DesktopPolicyConfig):
        self.config = config
        self.environment = GeneralEnvironment(
            desktop, mode=config.mode, forbid_desktop_control=config.forbid_desktop_control
        )
        if config.mode == "coding":
            self.spec = SubagentSpec(
                agent_id="general",
                description=(
                    "BOUNDED CODING EXECUTOR for Bash/Python, filesystem, artifact, API and data-validation work "
                    "inside the CURRENT TASK VM. Use only for command-execution goals with concrete textual or "
                    "artifact success evidence. Requires run_command in allowed_tools; wait_for_state is optional. "
                    "It has no screenshots, coordinate actions, GUI tools or desktop interaction. Do not request "
                    "screenshot_gui or coordinate_actions capabilities. Give one coherent coding subgoal, explicit "
                    "success evidence and a return condition. finish_task is only a subgoal claim; the parent "
                    "verifies fresh state. Unknown-delivery writes are never replayed."
                ),
                capabilities=("shell", "filesystem", "coding"),
                required_tools=("run_command",),
                optional_tools=("wait_for_state",),
                retain_history=False,
                capability_tools=(("shell", "run_command"), ("filesystem", "run_command")),
            )
            return
        capabilities = ("screenshot_gui", "coordinate_actions")
        if config.mode == "hybrid":
            capabilities += ("shell", "filesystem")
        self.spec = SubagentSpec(
            agent_id="general",
            description=(
                f"BOUNDED {config.mode.upper()} FALLBACK. Use for a demonstrated visual or command-only "
                "portion outside gui_jev's current native targets, supported keys and input contract. "
                "It reasons over screenshots and executes literal PyAutoGUI calls for pixel locations, "
                "drawing/canvas gestures, inaccessible visual objects, mouse/keyboard sequences and text. "
                "Examples include dragging an object with no usable AX identity or performing a visual "
                "canvas manipulation; ordinary visual work and known controlled text slots should go to gui, "
                "while native AX-specific text work may go to gui_jev when registered. "
                "Jev can itself use supported keyboard shortcuts and pointer actions on bound AX elements, "
                "so needing a click, drag or hotkey alone does not require general. "
                "Its GUI language permits straight-line calls with literal arguments, pyperclip.copy and "
                "time.sleep; general Python logic belongs in the separate shell tool when available. "
                "Requires execute_pyautogui_code in allowed_tools even for a hybrid contract; "
                + (
                    "hybrid mode additionally supports run_command for task-required filesystem inspection, "
                    "Bash/Python operations, artifact checks and concrete environment diagnosis inside the "
                    "CURRENT TASK VM. Add run_command to allowed_tools only for the required command portion. "
                    if config.mode == "hybrid"
                    else "GUI mode exposes no shell or filesystem command tool. "
                )
                + "Add wait_for_state if waiting is needed; observation and finish interfaces are internal. "
                "Do not add undeclared agent_input fields. Give a concrete capability gap, one coherent fallback "
                "goal, explicit "
                "success evidence and a return condition. It receives fresh screenshots and real tool results, "
                "but a successful tool call or finish claim does not establish whole-task completion. "
                "After the unsupported portion is resolved, return visual and controlled-text work to gui and "
                "native AX-specific work to gui_jev when available. Changing to general never authorizes replay of an unresolved "
                "write. It uses the same VM, task constraints, shared budgets and parent verification; it is "
                "not a replacement for gui or Jev "
                "merely because an application or instruction appears complex."
            ),
            capabilities=capabilities,
            required_tools=("execute_pyautogui_code",),
            optional_tools=("wait_for_state", "run_command")
            if config.mode == "hybrid"
            else ("wait_for_state",),
            retain_history=False,
            capability_tools=(("shell", "run_command"), ("filesystem", "run_command")),
        )

    def _model_messages(self, messages: list[Message]) -> list[Message]:
        return project_model_messages(messages, self.config)

    def _execution_arguments(self, name, arguments, observation):
        values = arguments.model_dump()
        if name == "execute_pyautogui_code" and self.config.coordinate_type != "absolute":
            screen_size = self.config.screen_size
            if screen_size is None:
                with Image.open(observation["screenshot_path"]) as image:
                    screen_size = image.size
            values["code"] = project_coordinates(
                values["code"], screen_size, self.config.coordinate_type
            )
        return values

    def _replay_tool_output(self, output):
        return replay_tool_output(output, self.config.tool_result_max_chars)

    async def run(self, request: SubagentRequest, runtime: SubagentRuntime) -> SubagentResult:
        # History is evidence for the next bounded subgoal, not a permanent
        # executor lock. Slow must be able to dispatch reconciliation after an
        # uncertain write. A new uncertain receipt still ends this attempt below.
        tools = []
        for name, (model, description) in TOOL_MODELS.items():
            if self.config.mode == "coding" and name in {"execute_pyautogui_code", "take_screenshot"}:
                continue
            if name == "run_command" and self.config.mode not in {"hybrid", "coding"}:
                continue
            if name in {"execute_pyautogui_code", "run_command", "wait_for_state"}:
                if name not in request.contract.allowed_tools:
                    continue
            if name == "execute_pyautogui_code" and self.config.coordinate_type != "absolute":
                scale = "0 to 1" if self.config.coordinate_type == "relative" else "0 to 1000"
                description = description.replace(
                    "using absolute screenshot pixels",
                    f"using normalized coordinates from {scale} on each axis, converted to absolute "
                    "screenshot pixels before execution",
                )
            tools.append({"name": name, "description": description, "parameters": model.model_json_schema()})
        coordinate_prompt = {
            "absolute": (
                "Coordinates are absolute pixels of the ORIGINAL screenshot (see screen_size), regardless of "
                "any normalized-coordinate convention used by the parent. "
            ),
            "relative": (
                "Coordinates use normalized values from 0 to 1 on each axis and are converted to absolute "
                "pixels of the ORIGINAL screenshot (see screen_size) before execution. "
            ),
            "qwen25": (
                "Coordinates use normalized values from 0 to 1000 on each axis and are converted to absolute "
                "pixels of the ORIGINAL screenshot (see screen_size) before execution. "
            ),
        }[self.config.coordinate_type]
        coding_system = (
            "You are the coding subagent. Complete only this bounded subgoal in the current task VM using "
            "Bash/Python, filesystem operations and deterministic data or artifact checks. Return exactly ONE "
            "native tool call per turn: run_command, wait_for_state when available, or finish_task. Do not attempt "
            "desktop interaction. Inspect real stdout, stderr, exit codes, timeouts and truncation flags; a command "
            "finishing or a finish claim alone does not establish success. Never repeat a write after unknown "
            "delivery or timeout. finish_task reports a SUBGOAL claim; the parent verifies it. If blocked, finish "
            "with failure and explain the exact blocker. Reserve the final call for an explicit handoff with "
            "verified findings, exact artifacts, unresolved delivery and remaining work."
        )
        system = coding_system if self.config.mode == "coding" else (
            "You are the general desktop subagent. Complete only this bounded subgoal, respecting the "
            "original "
            "task, success criteria and constraints. Work in the current task VM, using the requested native "
            "application when its final state matters. Honor any supplied application and preserve every "
            "text_slots value exactly. The attempt limits are in contract.budget. "
            "Use the supplied screenshots as visual evidence. "
            + coordinate_prompt
            + "Return exactly ONE primary native tool "
            "call per turn: an action, take_screenshot, or finish_task. Only an empty take_screenshot "
            "after one action may be a second call. "
            "GUI code accepts straight-line pyautogui calls with literal arguments, plus pyperclip.copy and "
            "time.sleep; no loops, assignments, arbitrary Python or nested calls. Batch only actions whose "
            "targets do not depend on an unseen intermediate screen. Use run_command for Bash/Python/file "
            "operations when that tool is available. Real tool output and a fresh screenshot follow "
            "each action automatically. An appended empty take_screenshot request shares that same "
            "fresh capture; never request a second action in the same turn. "
            "A nonzero exit code or truncated output does not establish success. Never repeat a write after "
            "unknown delivery or timeout. finish_task reports a SUBGOAL claim; the parent verifies it. "
            "If blocked, finish with failure and explain the exact blocker. Reserve time for verification."
        )
        messages = [
            Message(role=Role.SYSTEM, content=[TextBlock(text=system)]),
            Message(
                role=Role.USER,
                content=[
                    TextBlock(
                        text=render_subagent_request(
                            request, include_text_slots=True, include_intent_text=True
                        )
                    )
                ],
            ),
        ]
        if self.config.mode != "coding":
            messages.append(observation_message(request.observation))
        observation = request.observation
        tool_results = []
        steps = 0

        def result(outcome: str, reason: str, summary: str, *, unresolved: bool = False):
            summary_payload = {
                "message": summary,
                "unresolved_delivery": unresolved,
                "tool_results": tool_results[-3:],
            }
            if self.config.mode == "coding":
                summary_payload["no_internal_observation"] = True
            return SubagentResult(
                subgoal_id=request.contract.subgoal_id,
                attempt_id=request.attempt_id,
                outcome=outcome,
                exit_reason=reason,
                summary=json.dumps(summary_payload, ensure_ascii=False),
                evidence_refs=[observation["observation_id"]],
                criterion_claims=request.contract.success_criteria if outcome == "achieved" else [],
                last_observation={} if self.config.mode == "coding" else observation,
            )

        try:
            while runtime.remaining_budget().max_model_calls and (
                self.config.max_steps is None or steps < self.config.max_steps
            ):
                steps += 1
                remaining = runtime.remaining_budget()
                ending = remaining.max_model_calls == 1 or remaining.max_tool_calls == 0
                if ending:
                    messages.append(
                        Message(
                            role=Role.USER,
                            content=[
                                TextBlock(
                                    text=(
                                        "Your execution budget is ending. Call finish_task now with an explicit handoff: "
                                        "verified findings, exact artifacts, completed writes, unresolved delivery, "
                                        "remaining work and current environment state. Use failure if the subgoal is incomplete. "
                                        "Do not perform another action or repeat research."
                                    )
                                )
                            ],
                        )
                    )
                surface = [t for t in tools if t["name"] == "finish_task"] if ending else tools
                reply = await runtime.infer_tools(self._model_messages(messages), surface)
                messages.append(reply)
                calls = [block for block in reply.content if isinstance(block, ToolUseBlock)]
                if not calls:
                    return result("blocked", "no_tool_call", "Model returned no native tool call")
                if (
                    not ending
                    and self.config.fail_on_max_steps
                    and self.config.max_steps is not None
                    and steps >= self.config.max_steps
                    and not (len(calls) == 1 and calls[0].name == "finish_task")
                ):
                    return result("blocked", "max_steps_exhausted", "General reached its configured max_steps")
                appended_screenshot = None
                if (
                    not ending
                    and self.config.mode != "coding"
                    and len(calls) == 2
                    and calls[0].name in {"execute_pyautogui_code", "run_command", "wait_for_state"}
                    and calls[1].name == "take_screenshot"
                    and calls[0].id != calls[1].id
                ):
                    try:
                        TOOL_MODELS["take_screenshot"][0].model_validate(calls[1].input)
                    except ValueError:
                        pass
                    else:
                        appended_screenshot = calls[1]
                if len(calls) != 1 and appended_screenshot is None:
                    # One message per receipt: the Chat serializer otherwise keeps
                    # only the first ToolResultBlock and loses the other feedback.
                    messages.extend(
                        Message(
                            role=Role.TOOL,
                            content=[
                                ToolResultBlock(
                                    tool_use_id=call.id,
                                    content=json.dumps(
                                        {
                                            "ok": False,
                                            "delivery": "not_sent",
                                            "error": "invalid_tool_call_count",
                                            "call_count": len(calls),
                                            "message": "Not executed: return exactly one tool call. "
                                            "Screenshots follow execution automatically. "
                                            "This is a model protocol error, not a transport failure.",
                                        }
                                    ),
                                    is_error=True,
                                ),
                            ],
                        )
                        for call in calls
                    )
                    continue
                call = calls[0]
                try:
                    if call.name not in {item["name"] for item in surface}:
                        raise ValueError("tool_not_available")
                    arguments = TOOL_MODELS[call.name][0].model_validate(call.input)
                    if call.name == "finish_task":
                        return result(
                            "achieved"
                            if arguments.status == "success"
                            else "yielded"
                            if ending
                            else "blocked",
                            "criteria_claimed"
                            if arguments.status == "success"
                            else "model_budget_exhausted"
                            if ending
                            else "model_reported_blocker",
                            arguments.answer,
                        )
                    if call.name == "take_screenshot":
                        output = {"ok": True, "observation_requested": True}
                    else:
                        output = await runtime.execute(
                            call.name,
                            self._execution_arguments(call.name, arguments, observation),
                            tool_call_id=call.id,
                            readonly=call.name == "wait_for_state",
                        )
                except (ValueError, SyntaxError) as error:
                    output = {"ok": False, "error": str(error), "delivery": "not_sent"}
                messages.append(
                    Message(
                        role=Role.TOOL,
                        content=[
                            ToolResultBlock(
                                tool_use_id=call.id,
                                content=json.dumps(self._replay_tool_output(output), ensure_ascii=False),
                                is_error=not output.get("ok", False),
                            )
                        ],
                    )
                )
                evidence = dict(output)
                for key in ("stdout", "stderr"):
                    if isinstance(evidence.get(key), str) and len(evidence[key]) > 4096:
                        evidence[key] = evidence[key][:4096]
                        evidence[f"{key}_truncated"] = True
                tool_results.append({"tool_call_id": call.id, "tool": call.name, "result": evidence})
                if output.get("unsafe_to_replay"):
                    if appended_screenshot is not None:
                        messages.append(
                            Message(
                                role=Role.TOOL,
                                content=[
                                    ToolResultBlock(
                                        tool_use_id=appended_screenshot.id,
                                        is_error=True,
                                        content=json.dumps(
                                            {
                                                "ok": False,
                                                "delivery": "not_sent",
                                                "error": "action_requires_parent_reconciliation",
                                            }
                                        ),
                                    )
                                ],
                            )
                        )
                    # Do not spend another model call deciding whether to retry a
                    # possibly delivered action. Return the exact feedback to Slow.
                    return result(
                        "blocked",
                        "unsafe_to_replay",
                        json.dumps(output, ensure_ascii=False),
                        unresolved=True,
                    )
                if self.config.mode != "coding":
                    observation = await runtime.observe()
                    if appended_screenshot is not None:
                        # Acknowledge both IDs before the next user/image message.
                        # Only the unique action was executed; use its ordinary
                        # post-action observation instead of another capture.
                        messages.append(
                            Message(
                                role=Role.TOOL,
                                content=[
                                    ToolResultBlock(
                                        tool_use_id=appended_screenshot.id,
                                        content=json.dumps(
                                            {
                                                "ok": True,
                                                "observation_requested": True,
                                                "observation_id": observation["observation_id"],
                                            }
                                        ),
                                    )
                                ],
                            )
                        )
                    messages.append(observation_message(observation))
            if self.config.max_steps is not None and steps >= self.config.max_steps:
                return result(
                    "blocked" if self.config.fail_on_max_steps else "yielded",
                    "max_steps_exhausted",
                    "General reached its configured max_steps",
                )
            return result("yielded", "model_budget_exhausted", "Return to parent for fresh verification")
        except (Exception, asyncio.CancelledError) as error:
            # The dispatcher accepts this partial result, including through
            # asyncio.timeout's cancellation cause. Cover tool/observation and
            # budget-check failures as well as model waits; never replay here.
            cancelled = isinstance(error, asyncio.CancelledError)
            error.subagent_result = result(
                "yielded" if cancelled else "failed",
                type(error).__name__,
                "Execution interrupted; verify retained partial results"
                if cancelled or not str(error)
                else str(error),
            )
            raise

    async def execute_tool(self, name, arguments, *, max_seconds, request):
        try:
            return await self.environment.execute(name, arguments, max_seconds=max_seconds)
        except asyncio.CancelledError as error:
            delivery = getattr(error, "general_delivery_result", None)
            if delivery is not None:
                error.subagent_result = SubagentResult(
                    subgoal_id=request.contract.subgoal_id,
                    attempt_id=request.attempt_id,
                    outcome="blocked",
                    exit_reason="unsafe_to_replay",
                    summary=json.dumps(
                        {
                            "message": "Execution interrupted; observe before any further action",
                            "unresolved_delivery": True,
                            "tool_results": [{"tool": name, "result": delivery}],
                        },
                        ensure_ascii=False,
                    ),
                )
                error.subagent_event = "general_delivery_interrupted"
            raise
