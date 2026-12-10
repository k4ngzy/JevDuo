"""General fallback: native tool/result replay, guest routing, budgets and interruption."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from nexau.archs.main_sub.execution.hooks import AfterModelHookInput, BeforeModelHookInput
from nexau.archs.main_sub.execution.model_response import ModelResponse, ModelToolCall
from nexau.core.messages import ImageBlock, Message, Role, TextBlock, ToolResultBlock, ToolUseBlock
from PIL import Image

from jevduo.agentinfra.providers.provider_payloads import build_provider_request_payload
from jevduo.agentkit.local_execution.agent_config import RuntimeAgentConfigBuilder
from jevduo.agentkit.orchestration.runtime import Journal, RunBudget, ScopedRuntime
from jevduo.agents.desktop.runtime.contracts import DesktopRuntimeOptions
from jevduo.core.config import DesktopPolicyConfig
from jevduo.core.config_base import OrchestrationConfig
from jevduo.core.errors import MCPRegistryError
from jevduo.core.models import AssistantToolCallRecord
from jevduo.subagents.general.config import GeneralSubagentConfig
from jevduo.subagents.general.coordinates import project_coordinates
from jevduo.subagents.general.environment import (
    _WRAPPER,
    DISPLAY_VARIABLES,
    TOOL_MODELS,
    GeneralEnvironment,
    validate_gui_code,
)
from jevduo.subagents.general.subagent import GeneralSubagent, active_screenshots, observation_message
from jevduo.subagents.helpers import assistant_message, configure_tools, render_subagent_request
from jevduo.subagents.protocol import (
    OrchestrationState,
    SubagentRequest,
    SubagentResult,
    SubgoalAttempt,
    SubgoalIntent,
)
from tests import test_orchestration as fixtures


def tool(name, arguments, identity="call-1"):
    return Message(role=Role.ASSISTANT, content=[ToolUseBlock(id=identity, name=name, input=arguments)])


class GeneralSubagentTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.picture = self.root / "screen.png"
        Image.new("RGB", (64, 48), "white").save(self.picture)
        self.desktop = DesktopPolicyConfig(backend="osworld", osworld={"vm_ip": "current-task-vm"})
        self.agent = GeneralSubagent(GeneralSubagentConfig(enabled=True), self.desktop)
        self.request = SubagentRequest(
            session_id="session",
            round_num=1,
            attempt_id="attempt",
            task="Draw a shape and save it",
            contract=fixtures.contract(
                agent_id="general",
                allowed_tools=["execute_pyautogui_code", "run_command", "wait_for_state"],
                budget={"max_model_calls": 5, "max_tool_calls": 3, "max_seconds": 10},
            ),
            observation={"observation_id": "before", "screenshot_path": str(self.picture)},
        )
        self.state = OrchestrationState(round_num=1, started_at=time.time())
        self.budget = RunBudget(
            OrchestrationConfig(max_model_calls=10), self.state, Journal(self.root / "log.jsonl")
        )
        self.prompts, self.surfaces = [], []
        self.tool_descriptions = []
        self.observer = AsyncMock(
            return_value={"observation_id": "after", "screenshot_path": str(self.picture)}
        )
        self.executor = AsyncMock(
            return_value={
                "ok": True,
                "stdout": "真实输出\n",
                "stderr": "",
                "returncode": 0,
                "timed_out": False,
            }
        )

    def runtime(self, responses):
        replies = iter(responses)

        async def infer(messages, tools, charge):
            charge()
            self.prompts.append(messages)
            self.surfaces.append({item["name"] for item in tools})
            self.tool_descriptions.append({item["name"]: item["description"] for item in tools})
            return next(replies)

        runtime = ScopedRuntime(
            self.request,
            self.budget,
            self.observer,
            self.executor,
            AsyncMock(),
            reserve_model_calls=1,
            infer_tools=infer,
        )
        self.addAsyncCleanup(runtime.close)
        return runtime

    async def test_prompt_contains_exact_planner_text_and_application(self):
        self.request.intent = SubgoalIntent(
            subgoal_id="planned",
            goal="Transcribe a value",
            success_criteria=["The text is visible"],
            budget=self.request.contract.budget,
            application="LibreOffice Writer",
            text=["  中文\ntext  "],
        )
        runtime = self.runtime([tool("finish_task", {"status": "success", "answer": "transcribed"})])

        await self.agent.run(self.request, runtime)

        payload = json.loads(self.prompts[0][1].content[0].text)
        self.assertNotIn("intent", payload)
        self.assertNotIn("history", payload)
        self.assertEqual(payload["application"], "LibreOffice Writer")
        self.assertEqual(payload["text_slots"], [{"slot_id": 0, "text": "  中文\ntext  "}])
        self.assertNotIn("agent_input", payload["contract"])

    async def test_gui_and_shell_replay_real_results_with_correlated_ids_and_images(self):
        runtime = self.runtime(
            [
                tool("execute_pyautogui_code", {"code": "pyautogui.dragTo(10, 20, duration=0.2)"}, "drag"),
                tool("run_command", {"command": "ls /home/user/Desktop"}, "inspect"),
                tool("finish_task", {"status": "success", "answer": "saved"}, "finish"),
            ]
        )
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.outcome, "achieved")
        self.assertEqual(self.executor.await_count, 2)
        self.assertEqual(self.observer.await_count, 2)
        self.assertEqual(runtime.usage.model_calls, 3)
        self.assertEqual(runtime.usage.tool_calls, 2)
        content = [block for message in self.prompts[-1] for block in message.content]
        outputs = [block for block in content if isinstance(block, ToolResultBlock)]
        self.assertEqual([block.tool_use_id for block in outputs], ["drag", "inspect"])
        self.assertEqual(json.loads(outputs[0].content)["stdout"], "真实输出\n")
        self.assertTrue(
            any(
                isinstance(block, ImageBlock) and block.url.startswith("data:image/png;") for block in content
            )
        )

    async def test_gui_mode_and_contract_both_gate_shell_before_execution(self):
        for gui_mode in (True, False):
            with self.subTest(gui_mode=gui_mode):
                agent = GeneralSubagent(
                    GeneralSubagentConfig(mode="gui" if gui_mode else "hybrid"), self.desktop
                )
                if not gui_mode:
                    self.request.contract.allowed_tools.remove("run_command")
                runtime = self.runtime(
                    [
                        tool("run_command", {"command": "forbidden"}),
                        tool("finish_task", {"status": "failure", "answer": "no shell"}),
                    ]
                )
                result = await agent.run(self.request, runtime)
                self.assertEqual(result.outcome, "blocked")
                self.assertNotIn("run_command", self.surfaces[-1])
                self.executor.assert_not_awaited()
                self.assertEqual(runtime.usage.tool_calls, 0)

    async def test_invalid_gui_syntax_is_reported_as_unexecuted_tool_result(self):
        self.executor.side_effect = SyntaxError("invalid GUI code")
        runtime = self.runtime(
            [
                tool("execute_pyautogui_code", {"code": "pyautogui.click("}, "invalid"),
                tool("finish_task", {"status": "failure", "answer": "invalid code"}),
            ]
        )
        await self.agent.run(self.request, runtime)
        outputs = [
            block
            for message in self.prompts[-1]
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual(outputs[0].tool_use_id, "invalid")
        self.assertEqual(json.loads(outputs[0].content)["delivery"], "not_sent")

    async def test_unknown_delivery_exits_without_a_second_model_or_action(self):
        self.executor.return_value = {"ok": False, "delivery": "unknown", "unsafe_to_replay": True}
        runtime = self.runtime([tool("run_command", {"command": "one write"})])
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.exit_reason, "unsafe_to_replay")
        self.assertTrue(json.loads(result.summary)["unresolved_delivery"])
        self.assertEqual((runtime.usage.model_calls, self.executor.await_count), (1, 1))

    async def test_readonly_reconciliation_runs_after_a_prior_uncertain_write(self):
        self.executor.return_value = {"ok": False, "delivery": "unknown", "unsafe_to_replay": True}
        first = self.runtime([tool("run_command", {"command": "original write"})])
        pending = await self.agent.run(self.request, first)
        self.assertEqual(pending.exit_reason, "unsafe_to_replay")
        self.assertEqual((first.usage.model_calls, first.usage.tool_calls), (1, 1))

        self.request.history = [{"subagent_result": pending.model_dump(mode="json")}]
        self.request.attempt_id = "reconcile"
        self.request.contract.subgoal_id = "reconcile-pending-write"
        self.request.contract.goal = "Inspect process and artifact state without repeating the write"
        self.executor.return_value = {"ok": True, "stdout": "artifact exists", "delivery": "confirmed"}
        read_command = "stat /home/user/Desktop/result.txt"
        second = self.runtime([
            tool("run_command", {"command": read_command}),
            tool("finish_task", {"status": "success", "answer": "Artifact confirmed; no write replayed"}),
        ])
        result = await self.agent.run(self.request, second)

        self.assertEqual(result.exit_reason, "criteria_claimed")
        self.assertEqual((second.usage.model_calls, second.usage.tool_calls), (2, 1))
        self.assertEqual(
            [call.args[1]["command"] for call in self.executor.await_args_list],
            ["original write", read_command],
        )
        context = json.loads(self.prompts[-1][1].content[0].text)
        self.assertNotIn("history", context)
        self.assertEqual(self.request.history[0]["subagent_result"]["attempt_id"], "attempt")
        self.assertTrue(
            json.loads(self.request.history[0]["subagent_result"]["summary"])["unresolved_delivery"]
        )

    async def test_gui_action_history_does_not_prevent_general_state_inspection(self):
        for unresolved in (False, True):
            with self.subTest(unresolved=unresolved):
                self.request.history = [{"subagent_result": {"summary": json.dumps({
                    "unresolved_delivery": unresolved,
                    "unsafe_to_replay": [{"operation": "CLICK", "delivery": "delivered_unverified"}],
                })}}]
                runtime = self.runtime([
                    tool("run_command", {"command": "ls /home/user/Desktop"}),
                    tool("finish_task", {"status": "success", "answer": "Current files inspected"}),
                ])
                result = await self.agent.run(self.request, runtime)
                self.assertEqual(result.exit_reason, "criteria_claimed")
                self.assertEqual((runtime.usage.model_calls, runtime.usage.tool_calls), (2, 1))

    async def test_new_uncertain_receipt_during_reconciliation_still_ends_attempt(self):
        self.request.history = [{"subagent_result": {"summary": json.dumps({"unresolved_delivery": True})}}]
        self.executor.return_value = {"ok": False, "delivery": "unknown", "unsafe_to_replay": True}
        runtime = self.runtime([tool("run_command", {"command": "stat /tmp/result"})])
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.exit_reason, "unsafe_to_replay")
        self.assertTrue(json.loads(result.summary)["unresolved_delivery"])
        self.assertEqual((runtime.usage.model_calls, runtime.usage.tool_calls), (1, 1))

    async def test_multi_call_response_executes_nothing_and_returns_each_skipped_id(self):
        runtime = self.runtime(
            [
                Message(
                    role=Role.ASSISTANT,
                    content=[
                        ToolUseBlock(id="one", name="run_command", input={"command": "write"}),
                        ToolUseBlock(
                            id="two", name="finish_task", input={"status": "success", "answer": "done"}
                        ),
                    ],
                ),
                tool("finish_task", {"status": "failure", "answer": "blocked"}),
            ]
        )
        await self.agent.run(self.request, runtime)
        self.executor.assert_not_awaited()
        outputs = [
            block
            for message in self.prompts[-1]
            if message.role == Role.TOOL
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual([block.tool_use_id for block in outputs], ["one", "two"])
        # Both receipts must survive the actual legacy Chat message projection.
        projected = [
            message._as_legacy_openai_chat_dict() for message in self.prompts[-1] if message.role == Role.TOOL
        ]
        self.assertEqual([message["tool_call_id"] for message in projected], ["one", "two"])
        self.assertTrue(
            all(json.loads(message["content"])["delivery"] == "not_sent" for message in projected)
        )
        self.assertTrue(all(block.is_error for block in outputs))

    async def test_one_action_followed_by_empty_screenshot_uses_one_effect_and_one_capture(self):
        runtime = self.runtime(
            [
                Message(
                    role=Role.ASSISTANT,
                    content=[
                        ToolUseBlock(id="action", name="run_command", input={"command": "single action"}),
                        ToolUseBlock(id="capture", name="take_screenshot", input={}),
                    ],
                ),
                tool("finish_task", {"status": "success", "answer": "verified"}),
            ]
        )
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.outcome, "achieved")
        self.assertEqual(self.executor.await_count, 1)
        self.assertEqual(self.observer.await_count, 1)
        self.assertEqual(runtime.usage.tool_calls, 1)
        projected = [
            message._as_legacy_openai_chat_dict() for message in self.prompts[-1] if message.role == Role.TOOL
        ]
        self.assertEqual([message["tool_call_id"] for message in projected], ["action", "capture"])
        self.assertEqual(json.loads(projected[1]["content"])["observation_id"], "after")

    async def test_appended_capture_never_replays_an_unknown_write(self):
        self.executor.return_value = {"ok": False, "delivery": "unknown", "unsafe_to_replay": True}
        runtime = self.runtime(
            [
                Message(
                    role=Role.ASSISTANT,
                    content=[
                        ToolUseBlock(id="action", name="run_command", input={"command": "single write"}),
                        ToolUseBlock(id="capture", name="take_screenshot", input={}),
                    ],
                )
            ]
        )
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.exit_reason, "unsafe_to_replay")
        self.assertEqual(self.executor.await_count, 1)
        self.observer.assert_not_awaited()
        self.assertEqual(runtime.usage.model_calls, 1)

    async def test_multiple_actions_reversed_capture_or_invalid_capture_execute_nothing(self):
        invalid = [
            [
                ToolUseBlock(id="first", name="run_command", input={"command": "one"}),
                ToolUseBlock(id="second", name="run_command", input={"command": "two"}),
            ],
            [
                ToolUseBlock(id="first", name="take_screenshot", input={}),
                ToolUseBlock(id="second", name="run_command", input={"command": "one"}),
            ],
            [
                ToolUseBlock(id="first", name="run_command", input={"command": "one"}),
                ToolUseBlock(id="second", name="take_screenshot", input={"unexpected": True}),
            ],
        ]
        for calls in invalid:
            with self.subTest(names=[call.name for call in calls]):
                self.state.usage.model_calls = 0
                self.request.contract.budget.max_model_calls = 2
                runtime = self.runtime(
                    [
                        Message(role=Role.ASSISTANT, content=calls),
                        tool("finish_task", {"status": "failure", "answer": "no action"}),
                    ]
                )
                await self.agent.run(self.request, runtime)
                self.executor.assert_not_awaited()
                self.observer.assert_not_awaited()

    async def test_model_budget_returns_to_parent_and_preserves_verification_reserve(self):
        self.budget.config.max_model_calls = 2
        runtime = self.runtime([tool("execute_pyautogui_code", {"code": "pyautogui.click(1, 2)"})])
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.outcome, "yielded")
        self.assertEqual(self.state.usage.model_calls, 1)
        self.assertEqual(self.observer.await_count, 1)
        self.executor.assert_not_awaited()

    async def test_model_timeout_retains_confirmed_receipts_without_replaying_an_action(self):
        runtime = self.runtime([tool("run_command", {"command": "read input"})])
        original = runtime._infer_tools

        async def infer(messages, tools, charge):
            if runtime.usage.model_calls:
                charge()
                raise TimeoutError("scripted model timeout")
            return await original(messages, tools, charge)

        runtime._infer_tools = infer
        with self.assertRaises(TimeoutError) as caught:
            await self.agent.run(self.request, runtime)
        partial = caught.exception.subagent_result
        self.assertEqual(partial.outcome, "failed")
        self.assertEqual(partial.last_observation["observation_id"], "after")
        receipt = json.loads(partial.summary)["tool_results"][0]
        self.assertEqual(receipt["result"]["stdout"], "真实输出\n")
        self.assertEqual(self.executor.await_count, 1)
        self.assertEqual(runtime.usage.model_calls, 2)

    async def test_subgoal_deadline_preserves_partial_handoff_on_timeout_cause(self):
        runtime = self.runtime([tool("run_command", {"command": "read input"})])
        original = runtime._infer_tools

        async def infer(messages, tools, charge):
            if runtime.usage.model_calls:
                charge()
                await asyncio.sleep(5)
            return await original(messages, tools, charge)

        runtime._infer_tools = infer
        with self.assertRaises(TimeoutError) as caught:
            async with asyncio.timeout(0.1):
                await self.agent.run(self.request, runtime)
        partial = caught.exception.__cause__.subagent_result
        self.assertEqual(partial.outcome, "yielded")
        self.assertEqual(partial.last_observation["observation_id"], "after")
        self.assertEqual(json.loads(partial.summary)["tool_results"][0]["result"]["stdout"], "真实输出\n")
        self.assertEqual(self.executor.await_count, 1)

    async def test_observation_failure_retains_the_completed_action_receipt(self):
        self.observer.side_effect = TimeoutError("scripted observation failure")
        runtime = self.runtime([tool("run_command", {"command": "one write"})])
        with self.assertRaises(TimeoutError) as caught:
            await self.agent.run(self.request, runtime)
        partial = caught.exception.subagent_result
        self.assertEqual(partial.outcome, "failed")
        self.assertEqual(partial.last_observation["observation_id"], "before")
        receipt = json.loads(partial.summary)["tool_results"][0]
        self.assertEqual(receipt["result"]["stdout"], "真实输出\n")
        self.assertEqual(self.executor.await_count, 1)
        self.assertEqual(runtime.usage.model_calls, 1)

    async def test_missing_or_invalid_screenshot_prevents_any_model_or_action(self):
        self.picture.write_text("invalid image")
        runtime = self.runtime([])
        with self.assertRaises(OSError):
            await self.agent.run(self.request, runtime)
        self.assertEqual(self.state.usage.model_calls, 0)
        self.executor.assert_not_awaited()

    async def test_cancel_during_model_never_executes_following_tool(self):
        entered = asyncio.Event()

        async def infer(messages, tools, charge):
            charge()
            entered.set()
            await asyncio.Event().wait()

        runtime = self.runtime([])
        runtime._infer_tools = infer
        task = asyncio.create_task(self.agent.run(self.request, runtime))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.executor.assert_not_awaited()

    def test_gui_language_validation_does_not_allow_python_escape(self):
        validate_gui_code("import pyautogui\npyautogui.click(1, 2)\npyperclip.copy('中文')")
        for code in (
            "import os",
            "open('/tmp/write','w')",
            "pyautogui.os.system('id')",
            "pyautogui.click(*[1, 2])",
            "pyautogui.write(str(1))",
            "x = 1",
        ):
            with self.subTest(code=code), self.assertRaises((ValueError, SyntaxError)):
                validate_gui_code(code)

    def test_screenshot_window_retains_all_actual_tool_results(self):
        messages = []
        for index in range(8):
            messages.extend(
                [
                    tool("run_command", {"command": "one"}, str(index)),
                    Message(
                        role=Role.TOOL, content=[ToolResultBlock(tool_use_id=str(index), content="actual")]
                    ),
                    observation_message(self.request.observation),
                ]
            )
        projected = active_screenshots(messages)
        blocks = [block for message in projected for block in message.content]
        self.assertEqual(sum(isinstance(block, ImageBlock) for block in blocks), 3)
        self.assertEqual(sum(isinstance(block, ToolResultBlock) for block in blocks), 8)

    def test_malformed_native_arguments_fail_before_execution(self):
        state = SimpleNamespace(
            tool_executions=[],
            reasoning="",
            reasoning_encrypted_content="",
            assistant_text="",
            assistant_tool_calls=[AssistantToolCallRecord(id="x", name="run_command", arguments="[]")],
        )
        with self.assertRaises(ValueError):
            assistant_message(SimpleNamespace(trace_state=state, response_text=""))


    def test_pr494_coordinate_projection_preserves_literal_gui_contract(self):
        cases = (
            ("relative", "pyautogui.click(0.5, 0.5)", "pyautogui.click(32, 24)"),
            ("qwen25", "pyautogui.click(500, 500)", "pyautogui.click(32, 24)"),
            ("relative", "pyautogui.moveTo(x=-0.1, y=1.5)", "pyautogui.moveTo(x=0, y=47)"),
            ("qwen25", "pyautogui.click((500, 500))", "pyautogui.click((32, 24))"),
        )
        for coordinate_type, code, expected in cases:
            with self.subTest(coordinate_type=coordinate_type, code=code):
                projected = project_coordinates(code, (64, 48), coordinate_type)
                self.assertEqual(projected, expected)
                validate_gui_code(projected)
        absolute = "pyautogui.click(0.5, 0.5)"
        self.assertEqual(project_coordinates(absolute, (64, 48), "absolute"), absolute)

    async def test_normalized_coordinates_use_actual_observation_size(self):
        agent = GeneralSubagent(
            GeneralSubagentConfig(enabled=True, coordinate_type="relative"), self.desktop
        )
        runtime = self.runtime(
            [
                tool("execute_pyautogui_code", {"code": "pyautogui.click(0.5, 0.5)"}),
                tool("finish_task", {"status": "success", "answer": "clicked"}),
            ]
        )
        await agent.run(self.request, runtime)
        self.assertEqual(self.executor.await_args_list[0].args[1]["code"], "pyautogui.click(32, 24)")
        self.assertIn("0 to 1", self.tool_descriptions[0]["execute_pyautogui_code"])

    async def test_local_max_steps_and_failure_policy(self):
        for fail_on_max_steps, outcome, executions in ((False, "yielded", 1), (True, "blocked", 0)):
            with self.subTest(fail_on_max_steps=fail_on_max_steps):
                self.executor.reset_mock()
                agent = GeneralSubagent(
                    GeneralSubagentConfig(
                        enabled=True, max_steps=1, fail_on_max_steps=fail_on_max_steps
                    ),
                    self.desktop,
                )
                runtime = self.runtime([tool("wait_for_state", {"seconds": 1})])
                result = await agent.run(self.request, runtime)
                self.assertEqual(result.outcome, outcome)
                self.assertEqual(result.exit_reason, "max_steps_exhausted")
                self.assertEqual(self.executor.await_count, executions)

    def test_pr494_history_window_preserves_complete_tool_transactions(self):
        agent = GeneralSubagent(
            GeneralSubagentConfig(
                enabled=True,
                max_history_length=2,
                history_slide_chunk=1,
                history_type="screenshot_history",
                num_max_images=10,
            ),
            self.desktop,
        )
        messages = [
            Message(role=Role.SYSTEM, content=[]),
            Message(role=Role.USER, content=[]),
            observation_message(self.request.observation),
        ]
        for index in range(4):
            assistant = tool("run_command", {"command": "pwd"}, str(index))
            assistant.metadata["reasoning"] = [{"type": "reasoning", "summary": []}]
            messages.extend(
                [
                    assistant,
                    Message(
                        role=Role.TOOL,
                        content=[ToolResultBlock(tool_use_id=str(index), content="actual")],
                    ),
                    observation_message(self.request.observation),
                ]
            )
        projected = agent._model_messages(messages)
        assistant_ids = [
            block.id
            for message in projected
            if message.role == Role.ASSISTANT
            for block in message.content
            if isinstance(block, ToolUseBlock)
        ]
        result_ids = [
            block.tool_use_id
            for message in projected
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual(assistant_ids, ["2", "3"])
        self.assertEqual(result_ids, assistant_ids)
        self.assertTrue(all(not message.metadata.get("reasoning") for message in projected))

    def test_pr494_image_compaction_retains_tool_results(self):
        messages = []
        for index in range(8):
            messages.extend(
                [
                    tool("run_command", {"command": "pwd"}, str(index)),
                    Message(
                        role=Role.TOOL,
                        content=[ToolResultBlock(tool_use_id=str(index), content="actual")],
                    ),
                    observation_message(self.request.observation),
                ]
            )
        projected = active_screenshots(messages, max_images=3, compact_images=1)
        blocks = [block for message in projected for block in message.content]
        self.assertEqual(sum(isinstance(block, ImageBlock) for block in blocks), 1)
        self.assertEqual(sum(isinstance(block, ToolResultBlock) for block in blocks), 8)

    def test_chunked_image_compaction_keeps_stable_prefixes_between_events(self):
        for total, expected in ((8, 8), (9, 3), (10, 4), (13, 7), (14, 3)):
            with self.subTest(total=total):
                messages = [
                    Message(
                        role=Role.USER,
                        content=[TextBlock(text=f"observation-{index}"), ImageBlock(url=f"image-{index}")],
                    )
                    for index in range(total)
                ]
                projected = active_screenshots(messages, max_images=8, compact_images=3)
                self.assertEqual(
                    sum(
                        isinstance(block, ImageBlock)
                        for message in projected
                        for block in message.content
                    ),
                    expected,
                )
                self.assertEqual(
                    [
                        block.text
                        for message in projected
                        for block in message.content
                        if hasattr(block, "text")
                    ],
                    [f"observation-{index}" for index in range(total)],
                )
                self.assertTrue(
                    all(
                        any(isinstance(block, ImageBlock) for block in message.content)
                        for message in messages
                    )
                )

    async def test_tool_result_limit_only_changes_model_replay(self):
        agent = GeneralSubagent(
            GeneralSubagentConfig(enabled=True, tool_result_max_chars=100), self.desktop
        )
        self.executor.return_value = {
            "ok": True,
            "stdout": "x" * 2000,
            "stderr": "",
            "returncode": 0,
            "timed_out": False,
        }
        runtime = self.runtime(
            [
                tool("run_command", {"command": "produce-output"}),
                tool("finish_task", {"status": "success", "answer": "inspected"}),
            ]
        )
        result = await agent.run(self.request, runtime)
        replayed = next(
            block
            for message in self.prompts[-1]
            for block in message.content
            if isinstance(block, ToolResultBlock)
        )
        payload = json.loads(replayed.content)
        self.assertTrue(payload["stdout_truncated"])
        self.assertIn("tool_result_max_chars=100", payload["stdout"])
        summary = json.loads(result.summary)
        self.assertEqual(len(summary["tool_results"][0]["result"]["stdout"]), 2000)

    async def test_coding_mode_has_no_images_or_internal_observation(self):
        agent = GeneralSubagent(GeneralSubagentConfig(enabled=True, mode="coding"), self.desktop)
        self.request.contract.allowed_tools = ["run_command", "wait_for_state"]
        self.request.contract.required_capabilities = ["shell"]
        self.picture.write_text("not an image; coding must not read it")
        runtime = self.runtime(
            [
                tool("run_command", {"command": "printf coding"}, "command"),
                tool("finish_task", {"status": "success", "answer": "computed"}, "finish"),
            ]
        )

        result = await agent.run(self.request, runtime)

        self.assertEqual(result.outcome, "achieved")
        self.assertEqual(result.last_observation, {})
        self.assertEqual(result.evidence_refs, ["before"])
        self.assertTrue(json.loads(result.summary)["no_internal_observation"])
        self.observer.assert_not_awaited()
        self.assertEqual(self.surfaces[0], {"run_command", "wait_for_state", "finish_task"})
        self.assertFalse(
            any(
                isinstance(block, ImageBlock)
                for messages in self.prompts
                for message in messages
                for block in message.content
            )
        )
        system = self.prompts[0][0].content[0].text
        self.assertNotIn("PyAutoGUI", system)
        self.assertNotIn("screenshot", system.casefold())
        payload = json.loads(self.prompts[0][1].content[0].text)
        self.assertNotIn("screenshot_path", payload["observation"])
        self.assertEqual(agent.spec.capabilities, ("shell", "filesystem", "coding"))
        self.assertEqual(agent.spec.required_tools, ("run_command",))
        self.assertEqual(agent.spec.optional_tools, ("wait_for_state",))
        self.assertFalse(agent.spec.retain_history)

    async def test_coding_mode_rejects_visual_tools_without_execution(self):
        agent = GeneralSubagent(GeneralSubagentConfig(enabled=True, mode="coding"), self.desktop)
        self.request.contract.allowed_tools = ["run_command"]
        runtime = self.runtime(
            [
                tool("take_screenshot", {}, "visual"),
                tool("finish_task", {"status": "failure", "answer": "not available"}, "finish"),
            ]
        )

        result = await agent.run(self.request, runtime)

        self.assertEqual(result.outcome, "blocked")
        self.executor.assert_not_awaited()
        self.observer.assert_not_awaited()
        receipt = next(
            block
            for message in self.prompts[-1]
            for block in message.content
            if isinstance(block, ToolResultBlock)
        )
        self.assertEqual(json.loads(receipt.content)["delivery"], "not_sent")

    async def test_coding_mode_does_not_accept_an_appended_capture(self):
        agent = GeneralSubagent(GeneralSubagentConfig(enabled=True, mode="coding"), self.desktop)
        self.request.contract.allowed_tools = ["run_command"]
        runtime = self.runtime(
            [
                Message(
                    role=Role.ASSISTANT,
                    content=[
                        ToolUseBlock(id="action", name="run_command", input={"command": "printf no"}),
                        ToolUseBlock(id="capture", name="take_screenshot", input={}),
                    ],
                ),
                tool("finish_task", {"status": "failure", "answer": "protocol corrected"}, "finish"),
            ]
        )

        await agent.run(self.request, runtime)

        self.executor.assert_not_awaited()
        self.observer.assert_not_awaited()
        receipts = [
            block
            for message in self.prompts[-1]
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual([block.tool_use_id for block in receipts], ["action", "capture"])
        self.assertTrue(all(json.loads(block.content)["delivery"] == "not_sent" for block in receipts))

    async def test_coding_finish_only_turn_retains_latest_receipt_and_handoff(self):
        agent = GeneralSubagent(
            GeneralSubagentConfig(
                enabled=True,
                mode="coding",
                max_history_length=1,
                history_slide_chunk=10,
            ),
            self.desktop,
        )
        self.request.contract.allowed_tools = ["run_command"]
        self.request.contract.budget.max_model_calls = 3
        runtime = self.runtime(
            [
                tool("run_command", {"command": "printf first"}, "first"),
                tool("run_command", {"command": "printf second"}, "second"),
                tool("finish_task", {"status": "success", "answer": "done"}, "finish"),
            ]
        )

        result = await agent.run(self.request, runtime)

        self.assertEqual(result.outcome, "achieved")
        self.assertEqual(self.surfaces[-1], {"finish_task"})
        final_prompt = json.dumps(
            [
                message.model_dump(mode="json")
                for message in self.prompts[-1]
            ],
            ensure_ascii=False,
        )
        self.assertIn("printf second", final_prompt)
        self.assertIn('"tool_use_id": "second"', final_prompt)
        self.assertIn("Your execution budget is ending", final_prompt)
        self.assertNotIn('"tool_use_id": "first"', final_prompt)
        self.observer.assert_not_awaited()

    def test_coding_history_projection_uses_the_real_prefix(self):
        agent = GeneralSubagent(
            GeneralSubagentConfig(
                enabled=True,
                mode="coding",
                max_history_length=2,
                history_slide_chunk=1,
                history_type="screenshot_history",
                num_max_images=10,
            ),
            self.desktop,
        )
        messages = [Message(role=Role.SYSTEM, content=[]), Message(role=Role.USER, content=[])]
        for index in range(4):
            messages.extend(
                [
                    tool("run_command", {"command": "pwd"}, str(index)),
                    Message(
                        role=Role.TOOL,
                        content=[ToolResultBlock(tool_use_id=str(index), content="actual")],
                    ),
                ]
            )

        projected = agent._model_messages(messages)

        self.assertEqual(projected[:2], messages[:2])
        assistant_ids = [
            block.id
            for message in projected
            if message.role == Role.ASSISTANT
            for block in message.content
            if isinstance(block, ToolUseBlock)
        ]
        result_ids = [
            block.tool_use_id
            for message in projected
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual(assistant_ids, ["2", "3"])
        self.assertEqual(result_ids, assistant_ids)
        agent.config.history_slide_chunk = 10
        coarse = agent._model_messages(messages)
        self.assertEqual(
            [
                block.id
                for message in coarse
                for block in message.content
                if isinstance(block, ToolUseBlock)
            ],
            ["3"],
        )
        agent.config.max_history_length = 1
        agent.config.history_slide_chunk = 10
        messages.append(Message(role=Role.USER, content=[TextBlock(text="Call finish_task now")]))
        projected = agent._model_messages(messages)
        self.assertEqual(projected[:2], messages[:2])
        self.assertEqual(
            [
                block.id
                for message in projected
                for block in message.content
                if isinstance(block, ToolUseBlock)
            ],
            ["3"],
        )
        self.assertEqual(
            [
                block.tool_use_id
                for message in projected
                for block in message.content
                if isinstance(block, ToolResultBlock)
            ],
            ["3"],
        )
        self.assertEqual(projected[-1].content[0].text, "Call finish_task now")

    def test_request_projection_keeps_only_recent_compact_attempts(self):
        self.request.history = [{"large": "full internal history"}]
        self.request.intent = SubgoalIntent(
            subgoal_id="goal",
            goal="Apply exact values",
            success_criteria=["Done"],
            budget=self.request.contract.budget,
            application="Editor",
            text=["exact"],
        )
        self.request.contract.subgoal_id = "goal/attempt-4"
        self.request.prior_attempts = []
        for index, outcome in enumerate(("achieved", "yielded", "blocked"), start=1):
            contract = self.request.contract.model_copy(deep=True)
            contract.subgoal_id = f"goal/attempt-{index}"
            self.request.prior_attempts.append(
                SubgoalAttempt(
                    contract=contract,
                    result=SubagentResult(
                        subgoal_id=contract.subgoal_id,
                        attempt_id=f"a-{index}",
                        outcome=outcome,
                        exit_reason=f"reason-{index}",
                        summary=json.dumps(
                            {
                                "message": f"summary-{index}",
                                "unresolved_delivery": outcome == "blocked",
                                "tool_results": [{"secret": "not projected"}],
                            }
                        ),
                    ),
                )
            )

        original = self.request.model_dump(mode="json")
        strict_slots = json.loads(render_subagent_request(self.request, include_text_slots=True))
        self.assertNotIn("text_slots", strict_slots)
        projected = json.loads(
            render_subagent_request(
                self.request, include_text_slots=True, include_intent_text=True
            )
        )

        self.assertEqual(self.request.model_dump(mode="json"), original)
        self.assertNotIn("history", projected)
        self.assertNotIn("intent", projected)
        self.assertEqual(projected["application"], "Editor")
        self.assertEqual(projected["text_slots"], [{"slot_id": 0, "text": "exact"}])
        self.assertEqual(len(projected["prior_attempts"]), 2)
        self.assertEqual(
            [json.loads(item["summary"])["message"] for item in projected["prior_attempts"]],
            ["summary-2", "summary-3"],
        )
        self.assertNotIn("secret", json.dumps(projected))
        self.assertTrue(json.loads(projected["prior_attempts"][-1]["summary"])["unresolved_delivery"])

    def test_internal_pr494_config_is_not_exposed_as_slow_budget(self):
        config = GeneralSubagentConfig(
            max_steps=300,
            coordinate_type="qwen25",
            max_history_length=100,
            num_max_images=100,
            num_compact_images=10,
        )
        self.assertEqual(config.model_dump(), {"enabled": False, "mode": "hybrid"})
        self.assertEqual(
            (GeneralSubagentConfig().num_max_images, GeneralSubagentConfig().num_compact_images),
            (8, 3),
        )
        with self.assertRaises(ValueError):
            GeneralSubagentConfig(num_max_images=2, num_compact_images=3)
        with self.assertRaises(ValueError):
            GeneralSubagentConfig(num_max_images=3, num_compact_images=3)

    def test_desktop_control_guard_is_opt_in_coding_only_and_stays_out_of_the_schema(self):
        self.assertFalse(GeneralSubagentConfig().forbid_desktop_control)
        guarded = GeneralSubagentConfig(enabled=True, mode="coding", forbid_desktop_control=True)
        # exclude=True keeps the guard out of the serialized budget the Slow model sees.
        self.assertEqual(guarded.model_dump(), {"enabled": True, "mode": "coding"})
        self.assertNotIn("forbid_desktop_control", guarded.model_dump_json())
        for mode in ("hybrid", "gui"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "mode=coding"):
                GeneralSubagentConfig(mode=mode, forbid_desktop_control=True)


class GeneralEnvironmentTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.environment = GeneralEnvironment(
            DesktopPolicyConfig(
                backend="osworld",
                osworld={"vm_ip": "current-task-vm", "server_port": 5050},
            )
        )
        self.requests = []
        self.client = httpx.AsyncClient

    def response(self, request):
        self.requests.append(request)
        return httpx.Response(
            200,
            json={
                "returncode": 0,
                "output": json.dumps(
                    {
                        "stdout": "actual",
                        "stderr": "failure detail",
                        "returncode": 3,
                        "timed_out": False,
                        "stdout_truncated": False,
                        "stderr_truncated": False,
                    }
                ),
            },
        )

    def mock_http(self, handler):
        return patch(
            "httpx.AsyncClient",
            side_effect=lambda **kwargs: self.client(
                **kwargs,
                transport=httpx.MockTransport(handler),
            ),
        )

    async def test_gui_execution_endpoint_refuses_shell_without_posting(self):
        self.environment.mode = "gui"
        with self.mock_http(self.response), self.assertRaisesRegex(ValueError, "GUI mode"):
            await self.environment.execute("run_command", {"command": "forbidden"})
        self.assertEqual(self.requests, [])

    async def test_coding_environment_allows_shell_and_rejects_gui_before_posting(self):
        self.environment.mode = "coding"
        with self.mock_http(self.response):
            await self.environment.execute("run_command", {"command": "printf coding"})
        self.assertEqual(len(self.requests), 1)
        with self.assertRaisesRegex(ValueError, "coding mode"):
            await self.environment.execute(
                "execute_pyautogui_code", {"code": "pyautogui.click(1, 2)"}
            )
        self.assertEqual(len(self.requests), 1)

    async def test_uds_failure_preserves_diagnostics_and_uncertainty(self):
        for reply, error_type, message in (
            (OSError("UDS peer disconnected"), "OSError", "UDS peer disconnected"),
            (ValueError("Invalid tool response frame"), "ValueError", "Invalid tool response frame"),
            ({"status": "delivery_uncertain", "error": "VM exec timed out"},
             "ToolServiceError", "VM exec timed out"),
        ):
            with (
                self.subTest(reply=reply),
                patch.dict(os.environ, {"JEVDUO_TOOL_API": "{}"}),
                patch("jevduo.execution.tool_api.call", **(
                    {"side_effect": reply} if isinstance(reply, Exception) else {"return_value": reply}
                )) as delivery,
            ):
                result = await self.environment.execute(
                    "run_command", {"command": "one write"}, max_seconds=1.01
                )
            self.assertEqual(result["error"], "REMOTE_EXECUTION_UNCONFIRMED")
            self.assertEqual(result["error_type"], error_type)
            self.assertIn(message, result["error_message"])
            self.assertEqual(result["delivery"], "unknown")
            self.assertTrue(result["unsafe_to_replay"])
            self.assertEqual(delivery.call_count, 1)
            if isinstance(reply, dict):
                self.assertEqual(result["tool_api_status"], reply["status"])

    async def test_confirmed_command_timeout_retains_partial_effects_and_replay_warning(self):
        envelope = {
            "returncode": 0,
            "output": json.dumps({
                "stdout": "partial artifact written", "stderr": "", "returncode": -9, "timed_out": True,
            }),
        }
        with (
            patch.dict(os.environ, {"JEVDUO_TOOL_API": "{}"}),
            patch("jevduo.execution.tool_api.call", return_value={"status": "ok", "result": envelope}),
        ):
            result = await self.environment.execute("run_command", {"command": "long write"})
        self.assertEqual(result["delivery"], "confirmed")
        self.assertFalse(result["ok"])
        self.assertTrue(result["unsafe_to_replay"])
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["stdout"], "partial artifact written")

    async def test_current_vm_routing_and_nonzero_result_preserve_real_diagnostics(self):
        with self.mock_http(self.response):
            result = await self.environment.execute("run_command", {"command": "command", "cwd": "/tmp"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["stderr"], "failure detail")
        self.assertEqual(result["returncode"], 3)
        self.assertEqual(str(self.requests[0].url), "http://current-task-vm:5050/execute")
        payload = json.loads(self.requests[0].content)
        self.assertFalse(payload["shell"])
        spec = json.loads(payload["command"][-1])
        self.assertEqual(spec["argv"], ["bash", "-lc", "command"])
        self.assertEqual(spec["cwd"], "/tmp")

    async def test_post_transport_failure_is_unknown_and_not_retried(self):
        def lost(request):
            self.requests.append(request)
            raise httpx.ReadTimeout("lost reply", request=request)

        with self.mock_http(lost):
            result = await self.environment.execute("run_command", {"command": "one write"}, max_seconds=1.01)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(result["delivery"], "unknown")
        self.assertTrue(result["unsafe_to_replay"])

    async def test_cancel_joins_post_before_returning_and_does_not_replay(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def blocked(request):
            entered.set()
            await release.wait()
            return self.response(request)

        with self.mock_http(blocked):
            task = asyncio.create_task(self.environment.execute("run_command", {"command": "one write"}))
            await asyncio.wait_for(entered.wait(), 2)
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        self.assertEqual(len(self.requests), 1)

    async def test_guest_timeout_is_bounded_by_remaining_subgoal_time(self):
        with self.mock_http(self.response):
            await self.environment.execute("run_command", {"command": "one", "timeout": 90}, max_seconds=3)
        spec = json.loads(json.loads(self.requests[0].content)["command"][-1])
        self.assertLessEqual(spec["timeout"], 2)

    async def test_default_coding_delivery_keeps_the_display_environment_intact(self):
        self.environment.mode = "coding"
        with self.mock_http(self.response):
            await self.environment.execute("run_command", {"command": "printf coding"})
        spec = json.loads(json.loads(self.requests[0].content)["command"][-1])
        self.assertEqual(spec["argv"], ["bash", "-lc", "printf coding"])

    async def test_forbidden_desktop_control_strips_display_from_every_guest_command(self):
        environment = GeneralEnvironment(
            DesktopPolicyConfig(
                backend="osworld", osworld={"vm_ip": "current-task-vm", "server_port": 5050}
            ),
            mode="coding",
            forbid_desktop_control=True,
        )
        with self.mock_http(self.response):
            await environment.execute("run_command", {"command": "xdotool key Return"})
        spec = json.loads(json.loads(self.requests[0].content)["command"][-1])
        self.assertEqual(
            spec["argv"],
            ["env", "-u", "DISPLAY", "-u", "XAUTHORITY", "-u", "WAYLAND_DISPLAY",
             "bash", "-lc", "xdotool key Return"],
        )

    def test_display_stripped_argv_actually_hides_the_display_from_the_child(self):
        environment = GeneralEnvironment(
            DesktopPolicyConfig(
                backend="osworld", osworld={"vm_ip": "current-task-vm", "server_port": 5050}
            ),
            mode="coding",
            forbid_desktop_control=True,
        )
        unset = [token for name in DISPLAY_VARIABLES for token in ("-u", name)]
        parent = {**os.environ, "DISPLAY": ":0", "XAUTHORITY": "/tmp/xauth", "WAYLAND_DISPLAY": "wl-0"}
        command = 'printf "%s|%s|%s" "$DISPLAY" "$XAUTHORITY" "$WAYLAND_DISPLAY"'
        with tempfile.TemporaryDirectory() as cwd:
            for argv, expected in (
                (["bash", "-lc", command], ":0|/tmp/xauth|wl-0"),
                (["env", *unset, "bash", "-lc", command], "||"),
            ):
                with self.subTest(argv=argv[0]):
                    spec = {"argv": argv, "cwd": cwd, "timeout": 5}
                    response = subprocess.run(
                        [sys.executable, "-c", _WRAPPER, json.dumps(spec)],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=10,
                        env=parent,
                    )
                    self.assertEqual(json.loads(response.stdout)["stdout"], expected)
        self.assertTrue(environment.forbid_desktop_control)

    def test_guest_wrapper_output_truncation_and_timeout_with_isolated_children(self):
        with tempfile.TemporaryDirectory() as cwd:
            for argv, timed_out in ((["/usr/bin/printf", "x" * 40000], False), (["/bin/sleep", "5"], True)):
                with self.subTest(timed_out=timed_out):
                    spec = {"argv": argv, "cwd": cwd, "timeout": 1}
                    response = subprocess.run(
                        [sys.executable, "-c", _WRAPPER, json.dumps(spec)],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=3,
                    )
                    result = json.loads(response.stdout)
                    self.assertEqual(result["timed_out"], timed_out)
                    if not timed_out:
                        self.assertTrue(result["stdout_truncated"])
                        self.assertEqual(len(result["stdout"]), 32768)


class GeneralIntegrationTest(unittest.IsolatedAsyncioTestCase):
    async def test_all_general_tools_survive_runtime_build_and_reject_inline_execution(self):
        harness = fixtures.OrchestrationTest()
        await harness.asyncSetUp()
        self.addCleanup(harness.doCleanups)
        config = harness.service.agent_config.model_copy(deep=True)
        definitions = [
            {"name": name, "description": description, "parameters": model.model_json_schema()}
            for name, (model, description) in TOOL_MODELS.items()
        ]
        configure_tools(config, definitions)
        builder = RuntimeAgentConfigBuilder()
        config = await builder.build(agent_config=config)
        config = await builder.build(agent_config=config)
        self.assertEqual([item.name for item in config.tools], list(TOOL_MODELS))
        arguments = {
            "execute_pyautogui_code": {"code": "pyautogui.click(1, 2)"},
            "run_command": {"command": "echo test"},
            "take_screenshot": {},
            "wait_for_state": {"seconds": 1},
            "finish_task": {"status": "success", "answer": "done"},
        }
        for item, definition in zip(config.tools, definitions, strict=True):
            self.assertEqual(item.input_schema, definition["parameters"])
            with self.assertRaisesRegex(RuntimeError, "scoped runtime"):
                await item.implementation(**arguments[item.name])
        # The runtime still rejects projections that were modified after authoring.
        config.tools[0].description = "stale declaration"
        with self.assertRaises(MCPRegistryError):
            await builder.build(agent_config=config)

    async def test_interrupted_delivery_signal_survives_checkpoint_recovery(self):
        harness = fixtures.OrchestrationTest()
        await harness.asyncSetUp()
        self.addCleanup(harness.doCleanups)
        runtime = harness.factory.build_round_runtime(options=DesktopRuntimeOptions())
        await runtime.session_runtime.hydrate()
        ports = runtime.step_runtime.step_executor
        ports.state.pending = SubagentRequest(
            session_id="test",
            round_num=1,
            attempt_id="cancelled-attempt",
            task="test",
            contract=fixtures.contract(),
            observation={},
        )
        ports.state.previous_result = SubagentResult(
            subgoal_id="open-dialog",
            attempt_id="cancelled-attempt",
            outcome="blocked",
            exit_reason="unsafe_to_replay",
            summary='{"unresolved_delivery": true}',
        )
        ports.journal.write("dispatch_cancelled", ports.state)
        await runtime.session_runtime.hydrate()
        await ports.collect(SimpleNamespace(cursor=SimpleNamespace(session_step=1)))
        self.assertIsNone(ports.state.pending)
        self.assertEqual(ports.state.previous_result.exit_reason, "unsafe_to_replay")
        self.assertTrue(json.loads(ports.state.previous_result.summary)["unresolved_delivery"])

    async def test_nested_dispatch_deadline_preserves_unknown_delivery_and_never_replays(self):
        harness = fixtures.OrchestrationTest()
        await harness.asyncSetUp()
        self.addCleanup(harness.doCleanups)
        harness.config.desktop.backend = "osworld"
        harness.config.orchestration.subagents["general"] = {"enabled": True}
        picture = harness.root / "screen.png"
        Image.new("RGB", (16, 16)).save(picture)
        original_collect = harness.observer.collect

        async def collect(*args, **kwargs):
            context = await original_collect(*args, **kwargs)
            context.current_clean_screenshot_path = str(picture)
            return context

        harness.observer.collect = collect
        original_step = fixtures.ScriptedModel.run_step
        posts = []
        native_calls = []

        async def infer(model, **kwargs):
            if not kwargs.get("configure_agent"):
                return await original_step(model, **kwargs)
            kwargs["before_provider_call"]()
            native_calls.append("requested")
            return SimpleNamespace(
                response_text="",
                trace_state=fixtures.TraceCaptureState(
                    assistant_tool_calls=[
                        AssistantToolCallRecord(
                            id="write",
                            name="run_command",
                            arguments=json.dumps({"command": "one write"}),
                        )
                    ],
                ),
            )

        async def hanging_post(request):
            posts.append(request)
            await asyncio.Event().wait()

        client = httpx.AsyncClient
        request_contract = fixtures.contract(
            agent_id="general",
            allowed_tools=["execute_pyautogui_code", "run_command"],
            budget={"max_model_calls": 2, "max_tool_calls": 1, "max_seconds": 1.5},
        )
        with (
            patch.object(fixtures.ScriptedModel, "run_step", infer),
            patch(
                "httpx.AsyncClient",
                side_effect=lambda **kwargs: client(
                    **kwargs,
                    transport=httpx.MockTransport(hanging_post),
                ),
            ),
        ):
            await harness.run_script(
                [
                    {"action": "CONTINUE", "contract": request_contract.model_dump()},
                    {"action": "FAIL"},
                ]
            )
        previous = harness.model.contexts[-1]["previous_result"]
        self.assertEqual(previous["outcome"], "blocked")
        self.assertEqual(previous["exit_reason"], "unsafe_to_replay")
        self.assertTrue(json.loads(previous["summary"])["unresolved_delivery"])
        self.assertEqual((len(posts), len(native_calls)), (1, 1))

    async def test_real_model_executor_serializes_native_tools_images_and_result_history(self):
        harness = fixtures.OrchestrationTest()
        await harness.asyncSetUp()
        self.addCleanup(harness.doCleanups)
        picture = harness.root / "screen.png"
        Image.new("RGB", (16, 16)).save(picture)

        class NativeTransport:
            def __init__(self):
                self.prepared = []
                self.failure = None

            async def prepare_agent(self, *, agent_config, **kwargs):
                agent_config = await RuntimeAgentConfigBuilder().build(agent_config=agent_config)
                self.prepared.append(agent_config)
                return SimpleNamespace(
                    config=agent_config,
                    tool_call_payload=[item.to_structured_definition() for item in agent_config.tools],
                    global_storage={},
                    executor=SimpleNamespace(
                        update_structured_tools=lambda tools: None,
                        llm_caller=SimpleNamespace(
                            _call_with_retry=self.provider, _call_with_retry_async=self.provider_async
                        ),
                    ),
                )

            def provider(self, _params):
                if self.failure is not None:
                    raise self.failure
                return ModelResponse(
                    tool_calls=[
                        ModelToolCall(
                            call_id="native-call",
                            name="run_command",
                            arguments={"command": "inspect"},
                        )
                    ]
                )

            async def provider_async(self, params):
                return self.provider(params)

            async def run_local_round(self, *, messages, agent_config, agent, **kwargs):
                before = BeforeModelHookInput(
                    agent_state=SimpleNamespace(), messages=messages, max_iterations=1, current_iteration=0
                )
                for hook in agent_config.before_model_hooks:
                    hook(before)
                response = agent.executor.llm_caller._call_with_retry(
                    SimpleNamespace(messages=messages, api_params={})
                )
                after = AfterModelHookInput(
                    agent_state=SimpleNamespace(),
                    messages=messages,
                    max_iterations=1,
                    current_iteration=0,
                    model_response=response,
                )
                for hook in agent_config.after_model_hooks:
                    hook(after)
                return ("", {}), agent

        transport = NativeTransport()
        harness.service.execution_transport = transport
        runtime = harness.factory.build_round_runtime(options=DesktopRuntimeOptions())
        await runtime.session_runtime.hydrate()
        ports = runtime.step_runtime.step_executor
        context = SimpleNamespace(
            cursor=SimpleNamespace(session_id="test", session_step=1, round_num=1, round_step=1), query="test"
        )
        messages = [observation_message({"observation_id": "image", "screenshot_path": str(picture)})]
        definition = [
            {
                "name": "run_command",
                "description": "VM shell",
                "parameters": TOOL_MODELS["run_command"][0].model_json_schema(),
            }
        ]
        first = await ports._infer_step(
            messages,
            lambda: ports.budget.charge("model_calls"),
            context,
            "subagents/general/attempt",
            definition,
        )
        reply = assistant_message(first)
        self.assertEqual(reply.content[0].name, "run_command")
        messages.extend(
            [
                reply,
                Message(
                    role=Role.TOOL,
                    content=[
                        ToolResultBlock(tool_use_id="native-call", content='{"stdout":"actual"}'),
                    ],
                ),
            ]
        )
        await ports._infer_step(
            messages,
            lambda: ports.budget.charge("model_calls"),
            context,
            "subagents/general/attempt",
            definition,
        )
        self.assertEqual(ports.state.usage.model_calls, 2)
        self.assertEqual(transport.prepared[0].tool_call_mode, "structured")
        self.assertIs(transport.prepared[0].llm_config.extra_params.get("parallel_tool_calls"), False)
        self.assertEqual(len(harness.service.agent_config.tools), 0)
        traces = [json.loads(line) for line in harness.store.llm_trace_log_path.read_text().splitlines()]
        request = traces[-1]["llm_trace"]["request"]
        self.assertIs(request.get("parallel_tool_calls"), False)
        self.assertIn("messages", request, request)
        self.assertEqual([item["name"] for item in request["tools"]], ["run_command"])
        wire = build_provider_request_payload(
            llm_config=harness.service.agent_config.llm_config,
            messages=messages,
            provider_tools=first.trace_state.provider_tools,
        ).request_payload
        self.assertEqual([item["function"]["name"] for item in wire["tools"]], ["run_command"])
        self.assertIn("data:image/png;base64,", json.dumps(request))
        self.assertEqual(request["messages"][-1]["tool_call_id"], "native-call")
        self.assertIn("actual", request["messages"][-1]["content"])
        transport.failure = TimeoutError("scripted model timeout")
        with self.assertRaises(TimeoutError):
            await ports._infer_step(
                messages,
                lambda: ports.budget.charge("model_calls"),
                context,
                "subagents/general/attempt",
                definition,
            )
        failure_path = harness.store.root / "provider_failures.jsonl"
        failure = json.loads(failure_path.read_text().splitlines()[-1])
        self.assertIs(failure["request_snapshot"]["parallel_tool_calls"], False)
        self.assertIn("actual", failure["request_snapshot"]["messages"][-1]["content"])
        self.assertIsNone(failure["response"])
        self.assertIsNone(failure["usage"])
        self.assertEqual(failure["error_type"], "TimeoutError")
        self.assertEqual(failure_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(ports.state.usage.model_calls, 3)

    async def test_registered_fallback_runs_inside_parent_and_parent_verifies_new_observation(self):
        harness = fixtures.OrchestrationTest()
        await harness.asyncSetUp()
        self.addCleanup(harness.doCleanups)
        harness.config.desktop.backend = "osworld"
        harness.config.orchestration.subagents["general"] = {"enabled": True}
        picture = harness.root / "screen.png"
        Image.new("RGB", (16, 16)).save(picture)
        original_collect = harness.observer.collect

        async def collect(*args, **kwargs):
            context = await original_collect(*args, **kwargs)
            context.current_clean_screenshot_path = str(picture)
            return context

        harness.observer.collect = collect
        execute = AsyncMock(return_value={"ok": True, "stdout": "actual result"})
        original_step = fixtures.ScriptedModel.run_step
        seen = []

        async def infer(model, **kwargs):
            if not kwargs.get("configure_agent"):
                return await original_step(model, **kwargs)
            kwargs["before_provider_call"]()
            seen.append(kwargs["build_envelope"]([], None))
            name, arguments = (
                ("run_command", {"command": "inspect"})
                if len(seen) == 1
                else ("finish_task", {"status": "success", "answer": "done"})
            )
            state = fixtures.TraceCaptureState(
                assistant_tool_calls=[
                    AssistantToolCallRecord(
                        id=f"call-{len(seen)}", name=name, arguments=json.dumps(arguments)
                    ),
                ]
            )
            return SimpleNamespace(response_text="", trace_state=state)

        request_contract = fixtures.contract(
            agent_id="general",
            allowed_tools=["execute_pyautogui_code", "run_command"],
            budget={"max_model_calls": 3, "max_tool_calls": 2, "max_seconds": 5},
        )
        with (
            patch.object(fixtures.ScriptedModel, "run_step", infer),
            patch.object(GeneralEnvironment, "execute", execute),
        ):
            result = await harness.run_script(
                [
                    {"action": "CONTINUE", "contract": request_contract.model_dump()},
                    {"action": "SUCCESS"},
                ]
            )
        self.assertEqual(result.status.value, "success")
        self.assertEqual(harness.factory.subagents.descriptors()[0]["agent_id"], "general")
        self.assertEqual(harness.model.contexts[-1]["previous_result"]["outcome"], "achieved")
        before = harness.model.contexts[0]["observation"]["observation_id"]
        after = harness.model.contexts[1]["observation"]["observation_id"]
        self.assertNotEqual(before, after)
        self.assertEqual(harness.rounds.state.orchestration.usage.model_calls, 4)
        self.assertEqual(harness.rounds.state.orchestration.usage.tool_calls, 1)
        self.assertEqual(harness.device.calls, [])
        self.assertIn("subagents/general/", harness.store.llm_trace_log_path.read_text())
        self.assertTrue(
            any(
                isinstance(block, ToolResultBlock) and "actual result" in block.content
                for message in seen[-1]
                for block in message.content
            )
        )
        execute.assert_awaited_once()

    def test_native_backend_rejected_and_config_does_not_register_implicitly(self):
        with self.assertRaisesRegex(ValueError, "desktop.backend=osworld"):
            GeneralSubagent(GeneralSubagentConfig(), DesktopPolicyConfig())
        config = OrchestrationConfig()
        self.assertEqual(config.subagents, {})
        self.assertFalse(GeneralSubagentConfig.model_validate(config.subagent_config("general")).enabled)
        for model, _description in TOOL_MODELS.values():
            self.assertEqual(model.model_json_schema()["additionalProperties"], False)
