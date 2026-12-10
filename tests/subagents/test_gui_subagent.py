"""Non-text GUI plugin: DSL boundaries, native tools and delivery safety."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from nexau.core.messages import Message, Role, ToolResultBlock, ToolUseBlock
from PIL import Image

from jevduo.agentkit.local_execution.agent_config import RuntimeAgentConfigBuilder
from jevduo.agentkit.orchestration.runtime import Journal, RunBudget, ScopedRuntime
from jevduo.core.config import DesktopPolicyConfig
from jevduo.core.config_base import OrchestrationConfig
from jevduo.subagents.gui import environment as gui_environment
from jevduo.subagents.gui.config import GuiSubagentConfig
from jevduo.subagents.gui.environment import (
    TOOL_MODELS,
    GuiEnvironment,
    InputTextSlot,
    validate_non_text_gui_code,
)
from jevduo.subagents.gui.subagent import GuiInput, GuiSubagent
from jevduo.subagents.protocol import OrchestrationState, SubagentRequest
from tests import test_orchestration as fixtures


def tool(name, arguments, identity="call-1"):
    return Message(role=Role.ASSISTANT, content=[ToolUseBlock(id=identity, name=name, input=arguments)])


class GuiLanguageTest(unittest.IsolatedAsyncioTestCase):
    def test_pointer_and_non_text_keyboard_controls_are_allowed(self):
        validate_non_text_gui_code(
            """import pyautogui, time
pyautogui.click(100, 200)
pyautogui.dragTo(200, 300, duration=0.2)
pyautogui.scroll(-2)
pyautogui.press('enter')
pyautogui.press(['up', 'down', 'tab'])
pyautogui.hotkey('ctrl', 's')
pyautogui.hotkey('ctrl', 'shift', 's')
pyautogui.hotkey('alt', 'tab')
pyautogui.hotkey('alt', 'f4')
pyautogui.keyDown('shift')
pyautogui.keyUp('shift')
pyautogui.press('backspace')
pyautogui.press('delete')
time.sleep(0.1)
"""
        )

    def test_all_text_input_bypasses_are_rejected(self):
        cases = (
            "pyautogui.write('text')",
            "pyautogui.typewrite('text')",
            "pyperclip.copy('text')",
            "import pyperclip",
            "pyautogui.press('a')",
            "pyautogui.press(' ')",
            "pyautogui.press(['ctrl', 'v'])",
            "pyautogui.keyDown('v')",
            "pyautogui.keyUp('v')",
            "pyautogui.keyDown('insert')",
            "pyautogui.press('insert')",
            "pyautogui.hotkey('ctrl', 'v')",
            "pyautogui.hotkey('ctrl', 'shift', 'v')",
            "pyautogui.hotkey('ctrl', 'c')",
            "pyautogui.hotkey('ctrl', 'x')",
            "pyautogui.hotkey('ctrl', 'insert')",
            "pyautogui.hotkey('shift', 'insert')",
            "pyautogui.hotkey('shift', 'delete')",
            "pyautogui.hotkey('ctrl', 'backspace')",
            "pyautogui.hotkey('ctrl', 'delete')",
            "pyautogui.hotkey('ctrl', ' ')",
            "pyautogui.hotkey('shift', 'a')",
            "pyautogui.hotkey('a')",
        )
        for code in cases:
            with self.subTest(code=code), self.assertRaises((ValueError, SyntaxError)):
                validate_non_text_gui_code(code)

    async def test_atomic_mode_rejects_multiple_or_zero_actions_before_transport(self):
        validate_non_text_gui_code(
            "import pyautogui, time\npyautogui.click(1, 2)\ntime.sleep(0.1)",
            atomic=True,
        )
        validate_non_text_gui_code("pyautogui.press(['left'])", atomic=True)
        validate_non_text_gui_code("pyautogui.doubleClick(1, 2)", atomic=True)
        validate_non_text_gui_code("pyautogui.hotkey('ctrl', 's')", atomic=True)
        environment = GuiEnvironment(
            DesktopPolicyConfig(backend="osworld", osworld={"vm_ip": "current-task-vm"})
        )
        environment._post = AsyncMock()
        for code in (
            "pyautogui.click(1, 2)\npyautogui.press('enter')",
            "time.sleep(0.1)",
            "pyautogui.click(1, 2, clicks=4)",
            "pyautogui.click(1, 2, clicks=None)",
            "pyautogui.press(['left', 'right'])",
            "pyautogui.press('enter', presses=2)",
            "pyautogui.press('enter', presses=None)",
            "pyautogui.sleep(0.1)",
        ):
            with self.subTest(code=code), self.assertRaises((ValueError, SyntaxError)):
                await environment.execute("execute_pyautogui_code", {"code": code})
        environment._post.assert_not_awaited()

    async def test_invalid_text_action_never_reaches_guest_transport(self):
        environment = GuiEnvironment(
            DesktopPolicyConfig(backend="osworld", osworld={"vm_ip": "current-task-vm"})
        )
        environment._post = AsyncMock()
        with self.assertRaises(ValueError):
            await environment.execute("execute_pyautogui_code", {"code": "pyautogui.write('text')"})
        environment._post.assert_not_awaited()


class GuiSubagentTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.picture = self.root / "screen.png"
        Image.new("RGB", (64, 48), "white").save(self.picture)
        self.desktop = DesktopPolicyConfig(backend="osworld", osworld={"vm_ip": "current-task-vm"})
        self.agent = GuiSubagent(GuiSubagentConfig(enabled=True), self.desktop)
        contract = fixtures.contract(
            agent_id="gui",
            allowed_tools=["execute_pyautogui_code", "wait_for_state"],
            budget={"max_model_calls": 5, "max_tool_calls": 3, "max_seconds": 10},
        )
        self.request = SubagentRequest(
            session_id="session",
            round_num=1,
            attempt_id="attempt",
            task="Manipulate the visible canvas",
            contract=contract,
            observation={"observation_id": "before", "screenshot_path": str(self.picture)},
        )
        self.state = OrchestrationState(round_num=1, started_at=time.time())
        self.budget = RunBudget(
            OrchestrationConfig(max_model_calls=10), self.state, Journal(self.root / "log.jsonl")
        )
        self.prompts, self.surfaces = [], []
        self.observer = AsyncMock(
            return_value={"observation_id": "after", "screenshot_path": str(self.picture)}
        )
        self.executor = AsyncMock(
            return_value={
                "ok": True, "delivery": "confirmed", "stdout": "", "stderr": "",
                "returncode": 0, "timed_out": False,
            }
        )

    def runtime(self, responses):
        replies = iter(responses)

        async def infer(messages, tools, charge):
            charge()
            self.prompts.append(messages)
            self.surfaces.append({item["name"] for item in tools})
            return next(replies)

        runtime = ScopedRuntime(
            self.request,
            self.budget,
            self.observer,
            self.executor,
            AsyncMock(),
            reserve_model_calls=1,
            infer_tools=infer,
            guarded_writes=self.agent.spec.guarded_writes,
        )
        self.addAsyncCleanup(runtime.close)
        return runtime

    async def test_gui_mode_prompt_tools_and_real_result_replay(self):
        runtime = self.runtime(
            [
                tool("execute_pyautogui_code", {"code": "pyautogui.click(10, 20)"}, "click"),
                tool("finish_task", {"status": "success", "answer": "clicked"}, "finish"),
            ]
        )
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.outcome, "achieved")
        self.assertEqual(
            self.surfaces[0],
            {"execute_pyautogui_code", "wait_for_state", "take_screenshot", "finish_task"},
        )
        self.assertNotIn("run_command", self.surfaces[0])
        system = self.prompts[0][0].content[0].text
        self.assertIn("FREE-FORM TEXT INPUT IS DISABLED", system)
        self.assertIn("input_text_slot", system)
        self.assertIn("straight-line pyautogui", system)
        outputs = [
            block
            for message in self.prompts[-1]
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual([block.tool_use_id for block in outputs], ["click"])
        records = [json.loads(line) for line in (self.root / "log.jsonl").read_text().splitlines()]
        finished = next(record for record in records if record["event"] == "tool_finished")
        self.assertEqual(finished["tool_call_id"], "click")
        started = next(record for record in records if record["event"] == "tool_started")
        self.assertEqual(started["tool_call_id"], "click")

    async def test_multiple_actions_execute_nothing(self):
        runtime = self.runtime(
            [
                Message(
                    role=Role.ASSISTANT,
                    content=[
                        ToolUseBlock(
                            id="one",
                            name="execute_pyautogui_code",
                            input={"code": "pyautogui.click(1, 1)"},
                        ),
                        ToolUseBlock(
                            id="two",
                            name="execute_pyautogui_code",
                            input={"code": "pyautogui.click(2, 2)"},
                        ),
                    ],
                ),
                tool("finish_task", {"status": "failure", "answer": "protocol corrected"}),
            ]
        )
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.outcome, "blocked")
        self.executor.assert_not_awaited()
        self.assertEqual(runtime.usage.tool_calls, 0)

    async def test_unknown_delivery_stops_without_another_model_or_action(self):
        self.executor.return_value = {"ok": False, "delivery": "unknown", "unsafe_to_replay": True}
        runtime = self.runtime([tool("execute_pyautogui_code", {"code": "pyautogui.click(1, 1)"})])
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.outcome, "blocked")
        self.assertEqual(result.exit_reason, "unsafe_to_replay")
        self.assertTrue(json.loads(result.summary)["unresolved_delivery"])
        self.assertEqual((len(self.prompts), self.executor.await_count), (1, 1))

    async def test_unknown_click_blocks_new_attempt_but_local_rejection_does_not(self):
        post = AsyncMock(return_value={"ok": False, "delivery": "unknown", "unsafe_to_replay": True})
        self.agent.environment._post = post

        async def execute(name, arguments):
            return await self.agent.execute_tool(name, arguments, max_seconds=5, request=self.request)

        self.executor.side_effect = execute
        name = "execute_pyautogui_code"
        click = {"code": "pyautogui.click(1, 1)"}
        first = self.runtime([
            tool(name, {"code": "pyautogui.write('text')"}, "invalid"),
            tool(name, click, "first"),
        ])
        result = await self.agent.run(self.request, first)
        self.assertEqual(result.exit_reason, "unsafe_to_replay")
        self.assertEqual(json.loads(result.summary)["tool_results"][0]["result"]["delivery"], "not_sent")
        self.assertEqual(self.state.pending_write.tool_call_id, "first")

        self.request = self.request.model_copy(deep=True)
        self.request.attempt_id = "second-attempt"
        self.request.contract.subgoal_id = "new-subgoal"
        second = self.runtime([
            tool(name, click, "repeat"),
            tool("finish_task", {"status": "failure", "answer": "pending delivery"}, "finish"),
        ])
        result = await self.agent.run(self.request, second)
        receipt = json.loads(result.summary)["tool_results"][0]["result"]
        self.assertEqual(receipt["error"], "delivery_verification_required")
        self.assertEqual(receipt["delivery"], "not_sent")
        self.assertEqual(second.usage.tool_calls, 0)
        post.assert_awaited_once()

    async def test_failed_gui_process_stops_before_another_model_or_action(self):
        self.executor.return_value = {
            "ok": False,
            "delivery": "confirmed",
            "returncode": 1,
            "timed_out": False,
            "unsafe_to_replay": True,
        }
        runtime = self.runtime([tool("execute_pyautogui_code", {"code": "pyautogui.click(1, 1)"})])
        result = await self.agent.run(self.request, runtime)
        self.assertEqual(result.outcome, "blocked")
        self.assertEqual(result.exit_reason, "unsafe_to_replay")
        self.assertEqual((len(self.prompts), self.executor.await_count), (1, 1))

    async def test_normalized_coordinates_and_local_step_limit(self):
        agent = GuiSubagent(
            GuiSubagentConfig(enabled=True, coordinate_type="relative", max_steps=1),
            self.desktop,
        )
        runtime = self.runtime(
            [tool("execute_pyautogui_code", {"code": "pyautogui.click(0.5, 0.5)"})]
        )
        result = await agent.run(self.request, runtime)
        self.assertEqual(result.outcome, "yielded")
        self.assertEqual(result.exit_reason, "max_steps_exhausted")
        self.assertEqual(self.executor.await_args_list[0].args[1]["code"], "pyautogui.click(32, 24)")
        records = [json.loads(line) for line in (self.root / "log.jsonl").read_text().splitlines()]
        started = next(record for record in records if record["event"] == "tool_started")
        self.assertEqual(
            started["coordinate_projection"], {"coordinate_type": "relative", "screen_size": [64, 48]}
        )

    async def test_fail_on_max_steps_prevents_a_nonterminal_action(self):
        agent = GuiSubagent(
            GuiSubagentConfig(enabled=True, max_steps=1, fail_on_max_steps=True),
            self.desktop,
        )
        runtime = self.runtime([tool("wait_for_state", {"seconds": 1})])
        result = await agent.run(self.request, runtime)
        self.assertEqual(result.outcome, "blocked")
        self.assertEqual(result.exit_reason, "max_steps_exhausted")
        self.executor.assert_not_awaited()

    async def test_controlled_text_slot_replay_and_appended_screenshot(self):
        texts = ["  CS-204\n中文  ", "jane.doe@example.com"]
        self.request.contract.agent_input = {"text": texts}
        self.request.contract.allowed_tools.append("input_text_slot")
        runtime = self.runtime(
            [
                Message(
                    role=Role.ASSISTANT,
                    content=[
                        ToolUseBlock(
                            id="input",
                            name="input_text_slot",
                            input={"slot_id": 0, "replace": True},
                        ),
                        ToolUseBlock(id="capture", name="take_screenshot", input={}),
                    ],
                ),
                tool("finish_task", {"status": "success", "answer": "entered"}, "finish"),
            ]
        )

        result = await self.agent.run(self.request, runtime)

        self.assertEqual(result.outcome, "achieved")
        self.assertIn("input_text_slot", self.surfaces[0])
        payload = json.loads(self.prompts[0][1].content[0].text)
        self.assertEqual(
            payload["text_slots"],
            [{"slot_id": 0, "text": texts[0]}, {"slot_id": 1, "text": texts[1]}],
        )
        self.assertNotIn("history", payload)
        self.assertNotIn("intent", payload)
        self.assertNotIn("screenshot_path", payload["observation"])
        self.assertEqual(self.executor.await_count, 1)
        self.assertEqual(self.observer.await_count, 1)
        receipts = [
            block
            for message in self.prompts[-1]
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual([block.tool_use_id for block in receipts], ["input", "capture"])

    async def test_slot_lookup_is_authoritative_and_never_uses_model_text(self):
        exact = "  中文\n\"quoted\"\\value  "
        self.request.contract.agent_input = {"text": [exact]}
        self.agent.environment.execute = AsyncMock(return_value={"ok": True, "delivery": "confirmed"})

        output = await self.agent.execute_tool(
            "input_text_slot",
            {"slot_id": 0, "replace": True, "press_enter": True},
            max_seconds=10,
            request=self.request,
        )

        self.assertTrue(output["ok"])
        call = self.agent.environment.execute.await_args
        self.assertEqual(call.args[1], {"slot_id": 0, "replace": True, "press_enter": True})
        self.assertEqual(call.kwargs["resolved_text"], exact)
        self.assertNotIn("resolved_text", call.args[1])
        with self.assertRaises(ValueError):
            await self.agent.execute_tool(
                "input_text_slot",
                {"slot_id": 0, "text": "attacker controlled"},
                max_seconds=10,
                request=self.request,
            )
        self.assertEqual(self.agent.environment.execute.await_count, 1)

    async def test_invalid_or_empty_slots_never_reach_the_environment(self):
        self.agent.environment.execute = AsyncMock()
        for texts, slot_id in ((["known"], 1), (["known"], -1), ([], 0)):
            with self.subTest(texts=texts, slot_id=slot_id):
                self.request.contract.agent_input = {"text": texts}
                output = await self.agent.execute_tool(
                    "input_text_slot",
                    {"slot_id": slot_id},
                    max_seconds=10,
                    request=self.request,
                )
                self.assertEqual(output["delivery"], "not_sent")
                self.assertEqual(output["error"], "invalid_slot_id")
                self.assertEqual(output["slot_count"], len(texts))
        self.agent.environment.execute.assert_not_awaited()

    async def test_slot_guest_transport_separates_exact_text_from_code(self):
        exact = "  --中文\nquotes \"' \\  "
        environment = GuiEnvironment(self.desktop)
        environment._post = AsyncMock(return_value={"ok": True, "delivery": "confirmed"})

        await environment.execute(
            "input_text_slot",
            {"slot_id": 0, "replace": True, "press_enter": True},
            max_seconds=7,
            resolved_text=exact,
        )

        spec = environment._post.await_args.args[0]
        script = spec["argv"][2]
        self.assertNotIn(exact, script)
        clear_index = script.index("pyautogui.hotkey('ctrl', 'a')")
        self.assertLess(script.index("pyperclip.copy(exact_text)"), clear_index)
        self.assertLess(script.index("subprocess.run("), clear_index)
        self.assertEqual(json.loads(spec["argv"][3]), exact)
        self.assertEqual(
            json.loads(spec["argv"][4]), {"replace": True, "press_enter": True}
        )
        self.assertEqual(spec["timeout"], 6)
        self.assertTrue(environment._post.await_args.kwargs["unsafe_on_error"])

    def test_clipboard_readback_precedes_any_field_modification(self):
        for confirmed in (False, True):
            with self.subTest(confirmed=confirmed):
                clipboard = b"old content"
                exact_text = "new 中文\r\nsecond line\r"
                actions = []
                fake_gui = SimpleNamespace(
                    hotkey=lambda *keys, actions=actions: actions.append(("hotkey", keys)),
                    press=lambda key, actions=actions: actions.append(("press", key)),
                )
                fake_clipboard = SimpleNamespace(
                    copy=lambda _text: None,
                    paste=lambda: "old content",
                )

                def run(argv, _confirmed=confirmed, **kwargs):
                    nonlocal clipboard
                    self.assertNotIn("encoding", kwargs)
                    if "-out" in argv:
                        return SimpleNamespace(stdout=clipboard)
                    if _confirmed:
                        clipboard = kwargs["input"]
                    return SimpleNamespace(stdout=b"")

                with (
                    patch.dict(
                        sys.modules,
                        {"pyautogui": fake_gui, "pyperclip": fake_clipboard},
                    ),
                    patch.object(
                        sys,
                        "argv",
                        [
                            "guest",
                            json.dumps(exact_text),
                            json.dumps({"replace": True, "press_enter": True}),
                        ],
                    ),
                    patch("subprocess.run", side_effect=run),
                    patch("time.sleep"),
                ):
                    if confirmed:
                        exec(gui_environment._INPUT_TEXT_SLOT, {})
                    else:
                        with self.assertRaisesRegex(RuntimeError, "readback mismatch"):
                            exec(gui_environment._INPUT_TEXT_SLOT, {})
                if confirmed:
                    self.assertEqual(clipboard, exact_text.encode("utf-8"))
                    self.assertEqual(
                        actions,
                        [
                            ("hotkey", ("ctrl", "a")),
                            ("press", "backspace"),
                            ("hotkey", ("ctrl", "v")),
                            ("press", "enter"),
                        ],
                    )
                else:
                    self.assertEqual(actions, [])

    async def test_slot_guest_failure_is_confirmed_but_unsafe_to_replay(self):
        environment = GuiEnvironment(self.desktop)
        envelope = {
            "returncode": 0,
            "output": json.dumps(
                {
                    "stdout": "",
                    "stderr": "paste failed after focus changed",
                    "returncode": 1,
                    "timed_out": False,
                }
            ),
        }
        with (
            patch.dict(os.environ, {"JEVDUO_TOOL_API": "{}"}),
            patch("jevduo.execution.tool_api.call", return_value={"status": "ok", "result": envelope})
            as delivery,
        ):
            output = await environment.execute(
                "input_text_slot",
                {"slot_id": 0},
                max_seconds=5,
                resolved_text="exact",
            )

        self.assertFalse(output["ok"])
        self.assertEqual(output["delivery"], "confirmed")
        self.assertTrue(output["unsafe_to_replay"])
        self.assertEqual(delivery.call_count, 1)
        with (
            patch.dict(os.environ, {"JEVDUO_TOOL_API": "{}"}),
            patch("jevduo.execution.tool_api.call", return_value={"status": "ok", "result": envelope})
            as delivery,
        ):
            output = await environment.execute(
                "execute_pyautogui_code",
                {"code": "pyautogui.click(1, 2)"},
                max_seconds=5,
            )
        self.assertFalse(output["ok"])
        self.assertEqual(output["delivery"], "confirmed")
        self.assertTrue(output["unsafe_to_replay"])
        self.assertEqual(delivery.call_count, 1)

    async def test_cancelled_slot_delivery_joins_once_and_returns_blocked_partial(self):
        self.request.contract.agent_input = {"text": ["exact"]}
        environment = GuiEnvironment(self.desktop)
        self.agent.environment = environment
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def blocked_post(spec, timeout, *, unsafe_on_error):
            calls.append({"spec": spec, "unsafe_on_error": unsafe_on_error})
            entered.set()
            await release.wait()
            return {"ok": False, "delivery": "unknown", "unsafe_to_replay": True}

        environment._post = blocked_post
        task = asyncio.create_task(
            self.agent.execute_tool(
                "input_text_slot",
                {"slot_id": 0},
                max_seconds=10,
                request=self.request,
            )
        )
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        release.set()
        with self.assertRaises(asyncio.CancelledError) as caught:
            await asyncio.wait_for(task, 2)

        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["unsafe_on_error"])
        partial = caught.exception.subagent_result
        self.assertEqual(partial.outcome, "blocked")
        self.assertEqual(partial.exit_reason, "unsafe_to_replay")
        self.assertEqual(partial.attempt_id, self.request.attempt_id)
        self.assertTrue(json.loads(partial.summary)["unresolved_delivery"])

    def test_strict_slot_schema_and_fast_router_binding(self):
        for invalid in (
            {"slot_id": True},
            {"slot_id": "0"},
            {"slot_id": 0, "replace": 1},
            {"slot_id": 0, "press_enter": "true"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                InputTextSlot.model_validate(invalid)
        intent = SimpleNamespace(text=["one", "two"])
        bound = self.agent.spec.bind_input(intent)
        self.assertEqual(bound, {"text": ["one", "two"]})
        self.assertIsNot(bound["text"], intent.text)
        self.assertIs(self.agent.spec.input_model, GuiInput)
        self.assertIn("slot_text_input", self.agent.spec.capabilities)
        self.assertIn("input_text_slot", self.agent.spec.optional_tools)
        self.assertFalse(self.agent.spec.retain_history)
        slot_contract = self.request.contract.model_copy(deep=True)
        self.assertNotIn("slot_text_input", self.agent.spec.capabilities_for(slot_contract))
        slot_contract.agent_input = {"text": ["one"]}
        slot_contract.allowed_tools.append("input_text_slot")
        self.assertIn("slot_text_input", self.agent.spec.capabilities_for(slot_contract))
        slot_contract.allowed_tools.remove("input_text_slot")
        self.assertNotIn("slot_text_input", self.agent.spec.capabilities_for(slot_contract))

    def test_gui_model_trace_explicitly_declares_teacher_eligibility(self):
        context = SimpleNamespace(model_trace_path="trace.jsonl", model_agent_path="subagents/gui/attempt")
        with self.agent.open_trajectory(context) as opened:
            self.assertEqual(len(opened.sources), 1)
            self.assertTrue(opened.sources[0].teacher_eligible)

    async def test_all_gui_tools_survive_runtime_build_and_reject_inline_execution(self):
        from jevduo.subagents.helpers import configure_tools

        harness = fixtures.OrchestrationTest()
        await harness.asyncSetUp()
        self.addCleanup(harness.doCleanups)
        config = harness.service.agent_config.model_copy(deep=True)
        definitions = [
            {"name": name, "description": description, "parameters": model.model_json_schema()}
            for name, (model, description) in TOOL_MODELS.items()
        ]
        configure_tools(config, definitions, agent_id="gui")
        builder = RuntimeAgentConfigBuilder()
        config = await builder.build(agent_config=config)
        config = await builder.build(agent_config=config)
        self.assertEqual([item.name for item in config.tools], list(TOOL_MODELS))
        arguments = {
            "execute_pyautogui_code": {"code": "pyautogui.click(1, 2)"},
            "input_text_slot": {"slot_id": 0},
            "take_screenshot": {},
            "wait_for_state": {"seconds": 1},
            "finish_task": {"status": "success", "answer": "done"},
        }
        for item in config.tools:
            with self.assertRaisesRegex(RuntimeError, "scoped runtime"):
                await item.implementation(**arguments[item.name])

    def test_tool_projection_uses_gui_identity_without_renaming_public_tools(self):
        from jevduo.subagents.helpers import configure_tools

        config = SimpleNamespace(llm_config=SimpleNamespace(extra_params={}))
        configure_tools(
            config,
            [{"name": "execute_pyautogui_code", "description": "GUI", "parameters": {"type": "object"}}],
            agent_id="gui",
        )
        self.assertEqual(config.tools[0].name, "execute_pyautogui_code")
        self.assertEqual(config.tools[0]._jevduo_contract_id, "gui.execute_pyautogui_code")
        self.assertFalse(config.llm_config.extra_params["parallel_tool_calls"])

    def test_builtin_registration_and_contract(self):
        from jevduo.subagents import BUILTIN_PLUGINS
        from jevduo.subagents.registry import SubagentRegistry

        self.assertIn("gui", {plugin.name for plugin in BUILTIN_PLUGINS})
        registry = SubagentRegistry()
        config = OrchestrationConfig.model_validate(
            {"subagents": {"gui": {"enabled": True, "max_steps": 300}}}
        )
        registry.register_configured(config, self.desktop)
        resolved = registry.resolve(self.request.contract)
        self.assertIsInstance(resolved, GuiSubagent)
        self.assertEqual(resolved.spec.agent_id, "gui")
        self.assertEqual(resolved.spec.required_tools, ("execute_pyautogui_code",))
        self.assertEqual(
            (GuiSubagentConfig().num_max_images, GuiSubagentConfig().num_compact_images),
            (8, 3),
        )
        self.assertTrue(GuiSubagentConfig().atomic_actions)
        with self.assertRaises(ValueError):
            GuiSubagentConfig(num_max_images=8, num_compact_images=8)
        direct = self.request.contract.model_copy(deep=True)
        direct.agent_input = {"text": ["direct exact text"]}
        direct.required_capabilities = ["slot_text_input"]
        with self.assertRaisesRegex(ValueError, "subagent_capability_mismatch"):
            registry.resolve(direct)
        direct.allowed_tools.append("input_text_slot")
        self.assertIs(registry.resolve(direct), resolved)
        direct.agent_input = {"text": []}
        with self.assertRaisesRegex(ValueError, "subagent_capability_mismatch"):
            registry.resolve(direct)
        direct.agent_input = {"text": ["direct exact text"], "extra": True}
        with self.assertRaises(ValueError):
            registry.resolve(direct)
        self.assertNotIn("subagents", OrchestrationConfig().model_budget())
        disabled = OrchestrationConfig.model_validate({"subagents": {"gui": {"enabled": False}}})
        self.assertNotIn("subagents", disabled.model_budget())
        self.assertEqual(config.model_budget()["subagents"], {"gui": {"enabled": True}})


if __name__ == "__main__":
    unittest.main()
