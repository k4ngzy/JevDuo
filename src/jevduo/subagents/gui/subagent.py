"""Bounded Kimi-style GUI subagent with controlled slot-based text input."""

from __future__ import annotations

import asyncio
import json

from nexau.core.messages import Message, Role, TextBlock, ToolResultBlock, ToolUseBlock
from PIL import Image
from pydantic import Field

from jevduo.core.config import DesktopPolicyConfig
from jevduo.subagents.gui.environment import GUI_WRITE_TOOLS, TOOL_MODELS, GuiActionNotSent, GuiEnvironment
from jevduo.subagents.helpers import (
    observation_message,
    project_coordinates,
    project_model_messages,
    render_subagent_request,
    replay_tool_output,
)
from jevduo.subagents.protocol import (
    BaseSubagent,
    ContractModel,
    CoordinateProjection,
    SubagentRequest,
    SubagentResult,
    SubagentRuntime,
    SubagentSpec,
)

from .config import GuiSubagentConfig


class GuiInput(ContractModel):
    text: list[str] = Field(default_factory=list)


class GuiSubagent(BaseSubagent):
    teacher_eligible = True

    def __init__(self, config: GuiSubagentConfig, desktop: DesktopPolicyConfig):
        self.config = config
        self.environment = GuiEnvironment(desktop, atomic_actions=config.atomic_actions)
        self.spec = SubagentSpec(
            agent_id="gui",
            description=(
                "PREFERRED BOUNDED VISUAL GUI EXECUTOR. Use for desktop navigation, search, forms and other "
                "screenshot-based interaction through literal PyAutoGUI pixel actions and controlled text slots. "
                "It supports clicks, drags, scrolling, mouse buttons, navigation/control keys and non-text "
                "shortcuts. Exact known strings are supplied in intent.text (or direct agent_input.text) and "
                "entered only by integer slot_id through input_text_slot; the model cannot supply arbitrary text. "
                "It has no shell and its GUI DSL still forbids write, typewrite, clipboard operations, character "
                "keys, space and paste shortcuts. Requires execute_pyautogui_code; input_text_slot is available "
                "when text slots are configured and allowed, and wait_for_state is optional. Observation and "
                "finish interfaces are internal. Give one coherent visual subgoal, success evidence and a return "
                "condition. finish_task is only a subgoal claim; the parent verifies fresh state. It uses the "
                "current task VM, shared budgets and single-delivery reconciliation, and never authorizes replay "
                "of an unresolved write."
            ),
            capabilities=("screenshot_gui", "coordinate_actions", "non_text_gui", "slot_text_input"),
            required_tools=("execute_pyautogui_code",),
            optional_tools=("input_text_slot", "wait_for_state"),
            input_model=GuiInput,
            bind_input=lambda intent: {"text": list(intent.text)} if intent.text else {},
            retain_history=False,
            guarded_writes=GUI_WRITE_TOOLS,
            capability_tools=(("slot_text_input", "input_text_slot"),),
            capability_inputs=(("slot_text_input", "text"),),
        )

    def _model_messages(self, messages: list[Message]) -> list[Message]:
        return project_model_messages(messages, self.config)

    def _execution_arguments(self, name, arguments, observation):
        values = arguments.model_dump()
        projection = None
        if name == "execute_pyautogui_code" and self.config.coordinate_type != "absolute":
            screen_size = self.config.screen_size
            if screen_size is None:
                with Image.open(observation["screenshot_path"]) as image:
                    screen_size = image.size
            projection = CoordinateProjection(
                coordinate_type=self.config.coordinate_type, screen_size=screen_size
            )
            values["code"] = project_coordinates(values["code"], screen_size, self.config.coordinate_type)
        return values, projection

    def _replay_tool_output(self, output):
        return replay_tool_output(output, self.config.tool_result_max_chars)

    async def run(self, request: SubagentRequest, runtime: SubagentRuntime) -> SubagentResult:
        slots = GuiInput.model_validate(request.contract.agent_input).text
        tools = []
        for name, (model, description) in TOOL_MODELS.items():
            if name in {"execute_pyautogui_code", "input_text_slot", "wait_for_state"}:
                if name not in request.contract.allowed_tools:
                    continue
            if name == "input_text_slot" and not slots:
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
                "Use the supplied screenshots as visual evidence and absolute pixels of the ORIGINAL screenshot "
                "(see screen_size). "
            ),
            "relative": (
                "Use the supplied screenshots as visual evidence and normalized coordinates from 0 to 1 on each "
                "axis; they are converted to absolute pixels of the ORIGINAL screenshot before execution. "
            ),
            "qwen25": (
                "Use the supplied screenshots as visual evidence and normalized coordinates from 0 to 1000 on "
                "each axis; they are converted to absolute pixels of the ORIGINAL screenshot before execution. "
            ),
        }[self.config.coordinate_type]
        system = (
            "You are the GUI-only desktop subagent, following the Kimi GUI-mode execution policy for this "
            "bounded subgoal. Work through the visible application in the current task VM. Do not use shell, "
            "scripts, application macros or controller-side workarounds. Use the requested native application "
            "when its final visible state matters. "
            + coordinate_prompt
            + "Return exactly ONE primary native tool call per turn: an action, take_screenshot, or finish_task. "
            "Only an empty take_screenshot after one action may be a second call. "
            + (
                "Each execute_pyautogui_code call must contain exactly one PyAutoGUI action; use separate "
                "turns for dependent or independent actions. "
                if self.config.atomic_actions
                else "Batch pointer or control-key actions only when later targets do not depend on an unseen "
                "intermediate screen. "
            )
            + "Real tool output and a fresh screenshot follow each action automatically. "
            "GUI code accepts only straight-line pyautogui calls with literal arguments and time.sleep; no "
            "loops, assignments, arbitrary Python or nested calls. FREE-FORM TEXT INPUT IS DISABLED in GUI code: "
            "never use write, typewrite, clipboard operations, character keys, space, or paste shortcuts. "
            "Backspace and delete may only remove a selected item or a single extra character. For exact text, "
            "focus the target visually, then call input_text_slot with an integer slot_id from text_slots; use "
            "replace=true to clear the field and press_enter=true only when submission is required. Never put "
            "text in tool arguments. If no suitable slot exists, finish with failure and identify the missing "
            "exact value instead of bypassing the policy. Before finish_task(success), verify the visible result "
            "and ensure no error or recovery dialog "
            "remains. finish_task reports a SUBGOAL claim; the parent verifies it. Never repeat a write after "
            "unknown delivery, timeout, or a failed GUI process that may have acted. If blocked, explain the "
            "exact blocker and reserve time for handoff."
        )
        messages = [
            Message(role=Role.SYSTEM, content=[TextBlock(text=system)]),
            Message(
                role=Role.USER,
                content=[TextBlock(text=render_subagent_request(request, include_text_slots=True))],
            ),
            observation_message(request.observation),
        ]
        observation = request.observation
        tool_results = []
        steps = 0

        def result(outcome: str, reason: str, summary: str, *, unresolved: bool = False):
            return SubagentResult(
                subgoal_id=request.contract.subgoal_id,
                attempt_id=request.attempt_id,
                outcome=outcome,
                exit_reason=reason,
                summary=json.dumps(
                    {
                        "message": summary,
                        "unresolved_delivery": unresolved,
                        "tool_results": tool_results[-3:],
                    },
                    ensure_ascii=False,
                ),
                evidence_refs=[observation["observation_id"]],
                criterion_claims=request.contract.success_criteria if outcome == "achieved" else [],
                last_observation=observation,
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
                                        "remaining work and current GUI position. Use failure if the subgoal is incomplete. "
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
                    return result("blocked", "max_steps_exhausted", "GUI reached its configured max_steps")
                appended_screenshot = None
                if (
                    not ending
                    and len(calls) == 2
                    and calls[0].name in {"execute_pyautogui_code", "input_text_slot", "wait_for_state"}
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
                                )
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
                        values, projection = self._execution_arguments(call.name, arguments, observation)
                        output = await runtime.execute(
                            call.name,
                            values,
                            tool_call_id=call.id,
                            readonly=call.name == "wait_for_state",
                            coordinate_projection=projection,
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
                    return result(
                        "blocked",
                        "unsafe_to_replay",
                        json.dumps(output, ensure_ascii=False),
                        unresolved=True,
                    )
                observation = await runtime.observe()
                if appended_screenshot is not None:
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
                    "GUI reached its configured max_steps",
                )
            return result("yielded", "model_budget_exhausted", "Return to parent for fresh verification")
        except (Exception, asyncio.CancelledError) as error:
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
            if name != "input_text_slot":
                return await self.environment.execute(name, arguments, max_seconds=max_seconds)
            slots = GuiInput.model_validate(request.contract.agent_input).text
            raw_slot_id = arguments.get("slot_id")
            if type(raw_slot_id) is int and raw_slot_id < 0:
                return {
                    "ok": False,
                    "delivery": "not_sent",
                    "error": "invalid_slot_id",
                    "slot_count": len(slots),
                }
            slot = TOOL_MODELS[name][0].model_validate(arguments)
            if slot.slot_id >= len(slots):
                return {
                    "ok": False,
                    "delivery": "not_sent",
                    "error": "invalid_slot_id",
                    "slot_count": len(slots),
                }
            return await self.environment.execute(
                name,
                arguments,
                max_seconds=max_seconds,
                resolved_text=slots[slot.slot_id],
            )
        except GuiActionNotSent as error:
            return {"ok": False, "delivery": "not_sent", "error": str(error)}
        except asyncio.CancelledError as error:
            delivery = getattr(error, "gui_delivery_result", None)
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
                error.subagent_event = "gui_delivery_interrupted"
            raise
