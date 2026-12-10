"""New plugins run through the existing factory without core-specific branches."""

import base64
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nexau.core.messages import ImageBlock, Message, Role, TextBlock
from PIL import Image
from pydantic import BaseModel

from jevduo.core.config_base import OrchestrationConfig
from jevduo.subagents.protocol import BaseSubagent, BaseSubagentPlugin, SubagentResult, SubagentSpec
from jevduo.subagents.registry import SubagentRegistry
from tests import test_orchestration as fixtures


class DummyConfig(BaseModel):
    enabled: bool = True
    with_tool: bool = False


class DummySubagent(BaseSubagent):
    def __init__(self, config):
        self.with_tool = config.with_tool
        self.spec = SubagentSpec(
            "dummy", "Observe and answer", required_tools=("echo",) if self.with_tool else ()
        )

    async def execute_tool(self, name, arguments, *, max_seconds, request):
        if name != "echo":
            raise ValueError("Unknown dummy tool")
        return {"answer": arguments["text"]}

    async def run(self, request, runtime):
        if self.with_tool:
            answer = await runtime.execute("echo", {"text": "fixture answer"})
        else:
            image = io.BytesIO()
            Image.new("RGB", (2, 2), "white").save(image, format="PNG")
            encoded = base64.b64encode(image.getvalue()).decode("ascii")
            reply = await runtime.infer_messages(
                [
                    Message(
                        role=Role.USER,
                        content=[
                            TextBlock(text="What is visible?"),
                            ImageBlock(url=f"data:image/png;base64,{encoded}"),
                        ],
                    ),
                ]
            )
            answer = {"answer": reply.content[0].text}
        return SubagentResult(
            subgoal_id=request.contract.subgoal_id,
            attempt_id=request.attempt_id,
            outcome="achieved",
            exit_reason="answered",
            summary=answer["answer"],
            evidence_refs=[request.observation["observation_id"]],
        )


class DummyPlugin(BaseSubagentPlugin):
    name = "dummy"
    config_model = DummyConfig

    def build(self, config, ctx):
        return DummySubagent(config)


class PluginTest(unittest.IsolatedAsyncioTestCase):
    async def test_factory_extends_to_visual_and_tool_plugins(self):
        from jevduo.subagents import BUILTIN_PLUGINS

        for with_tool in (False, True):
            with self.subTest(with_tool=with_tool):
                harness = fixtures.OrchestrationTest()
                await harness.asyncSetUp()
                self.addCleanup(harness.doCleanups)
                harness.config.orchestration.subagents = {"dummy": {"with_tool": with_tool}}
                original = fixtures.ScriptedModel.run_step
                child_messages = []

                async def infer(model, original=original, child_messages=child_messages, **kwargs):
                    if kwargs["context"]["logical_agent_path"].startswith("subagents/dummy/"):
                        kwargs["before_provider_call"]()
                        messages = kwargs["build_envelope"]([], None)
                        child_messages.extend(messages)
                        return SimpleNamespace(
                            response_text="fixture answer",
                            trace_state=fixtures.TraceCaptureState(assistant_text="fixture answer"),
                        )
                    return await original(model, **kwargs)

                contract = fixtures.contract(agent_id="dummy", allowed_tools=["echo"] if with_tool else [])
                with (
                    patch("jevduo.subagents.BUILTIN_PLUGINS", (*BUILTIN_PLUGINS, DummyPlugin())),
                    patch.object(fixtures.ScriptedModel, "run_step", infer),
                ):
                    result = await harness.run_script(
                        [
                            {"action": "CONTINUE", "contract": contract.model_dump()},
                            {"action": "SUCCESS"},
                        ]
                    )
                self.assertEqual(result.status.value, "success")
                usage = harness.rounds.state.orchestration.usage
                self.assertEqual(usage.tool_calls, int(with_tool))
                self.assertEqual(usage.model_calls, 2 if with_tool else 3)
                self.assertEqual(harness.device.calls, [])
                if not with_tool:
                    self.assertTrue(any(isinstance(b, ImageBlock) for m in child_messages for b in m.content))

    def test_tools_require_an_explicit_handler(self):
        class Invalid(BaseSubagent):
            spec = SubagentSpec("invalid", "Invalid", required_tools=("write",))

            async def run(self, request, runtime):
                raise AssertionError("Never called")

        with self.assertRaisesRegex(ValueError, "override execute_tool"):
            SubagentRegistry().register(Invalid())

    def test_namespaced_config_and_unchanged_model_payload(self):
        config = OrchestrationConfig()
        self.assertNotIn("subagents", config.model_budget())
        self.assertEqual(config.subagent_config("general"), {})
        self.assertEqual(config.model_budget()["general"], {"enabled": False, "mode": "hybrid"})
        for name in ("general", "gui", "gui_jev"):
            configured = OrchestrationConfig.model_validate({"subagents": {name: {"enabled": True}}})
            serialized = configured.model_dump(mode="json")
            self.assertNotIn(name, serialized)
            restored = OrchestrationConfig.model_validate(serialized)
            self.assertEqual(restored.subagent_config(name), {"enabled": True})
        from jevduo.subagents.registry import plugin_configs

        for name in ("general", "gui", "gui_jev"):
            for nested in ({}, {name: {}}):
                with self.subTest(name=name, nested=nested):
                    with self.assertRaisesRegex(ValueError, "Extra inputs"):
                        OrchestrationConfig.model_validate({name: {}, "subagents": nested})
                    with self.assertRaisesRegex(ValueError, "orchestration.subagents"):
                        list(plugin_configs({"orchestration": {name: {}, "subagents": nested}}))
        descriptor = DummySubagent(DummyConfig()).spec.descriptor()
        self.assertEqual(
            set(descriptor),
            {
                "agent_id",
                "description",
                "capabilities",
                "required_tools",
                "protocol_version",
                "input_schema",
            },
        )
