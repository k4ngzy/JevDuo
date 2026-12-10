import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cua_contracts.protocol import read

from jevduo.execution.requests import create_request


class StandaloneRequestTest(unittest.TestCase):
    def test_injected_slow_endpoint_preserves_native_jev_backend(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {}, clear=True):
            root = Path(temporary) / "invocation"
            endpoint = {"default": {"base_url": "http://gateway.test/v1/sessions/example",
                                    "route": "test-route", "api_key": ""}}
            path = create_request(root, endpoint="http://127.0.0.1:5000", desktop_instance_id="desktop",
                                  query="fixture", model_endpoint=endpoint)
            request = read(path, "request")
            config = json.loads(Path(request["config_path"]).read_text())
            credentials = json.loads(Path(request["credentials_path"]).read_text())
            self.assertEqual(request["protocol_version"], "1.1")
            self.assertEqual(request["model_endpoint"], endpoint)
            self.assertEqual(config["model"]["base_url"], endpoint["default"]["base_url"])
            self.assertEqual(config["model"]["model"], "test-route")
            self.assertEqual(credentials["JEVDUO_API_KEY"], "")
            self.assertNotIn("JEVDUO_JEV_CHAT_API_KEY", credentials)
            decision = config["harness"]["orchestration"]["subagents"]["gui_jev"]["decision"]
            self.assertEqual(decision["backend"], "typesafe")

    def test_gui_distillation_profile_is_self_contained_and_reproducible(self):
        profile_path = (
            Path(__file__).resolve().parents[1]
            / "src/jevduo/execution/gui_distillation_example.json"
        )
        profile = json.loads(profile_path.read_text())
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(os.environ, {"JEVDUO_KIMI_API_KEY": "fixture-private"}, clear=True),
        ):
            path = create_request(
                Path(temporary) / "invocation",
                endpoint="http://127.0.0.1:5000",
                desktop_instance_id="desktop",
                query="collect one GUI episode",
                config=profile,
                cycles=20,
                seconds=10800,
            )
            request = read(path, "request")
            config = json.loads(Path(request["config_path"]).read_text())

        orchestration = config["harness"]["orchestration"]
        router = orchestration["fast_router"]
        # Slow dispatches directly while gui and general(coding) are the only two
        # executors: blind capability scores plus fallback_agent: null discarded
        # whole cycles. The router settings stay recorded for re-enabling it.
        self.assertFalse(router["enabled"])
        self.assertEqual(router["model"], "jev-latest")
        self.assertEqual(router["preferred_agent"], "gui")
        self.assertIsNone(router["fallback_agent"])
        self.assertTrue(router["require_declared_capabilities"])
        self.assertEqual(router["attempt_model_calls"], 50)
        self.assertEqual(router["attempt_tool_calls"], 60)
        self.assertEqual(orchestration["subagent_steps_per_cycle"], 60)
        self.assertEqual(orchestration["slow_max_images"], 8)
        self.assertEqual(orchestration["slow_compact_images"], 3)
        self.assertEqual(orchestration["subagents"]["general"]["mode"], "coding")
        self.assertTrue(orchestration["subagents"]["general"]["forbid_desktop_control"])
        self.assertTrue(orchestration["subagents"]["gui"]["atomic_actions"])
        self.assertEqual(orchestration["subagents"]["gui"]["coordinate_type"], "qwen25")
        self.assertIsNone(orchestration["subagents"]["gui"]["max_history_length"])
        self.assertFalse(orchestration["subagents"]["gui_jev"]["enabled"])
        self.assertEqual(config["models"]["default"], "k3.1-pro-high")
        self.assertEqual(config["models"]["apis"]["k3.1-pro-high"]["reasoning_effort"], "high")
        self.assertEqual(config["model"]["model"], "k3.1-pro")
        self.assertEqual(request["remaining_budget"]["cycles"], 20)
        self.assertEqual(request["remaining_budget"]["seconds"], 10800)
        self.assertNotIn("fixture", json.dumps(config))
        self.assertNotIn("api_key", config["models"]["apis"]["k3.1-pro-high"])

    def test_default_registry_uses_private_environment_keys_and_clamps_budget(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(os.environ, {
                "JEVDUO_KIMI_API_KEY": "fixture-private-key",
                "TYPESAFE_API_KEY": "fixture-native-key",
            }, clear=True),
        ):
            root = Path(temporary) / "invocation"
            path = create_request(
                root,
                endpoint="http://127.0.0.1:5000",
                desktop_instance_id="desktop",
                query="fixture",
                cycles=2,
                seconds=90,
            )
            request = read(path, "request")
            config = json.loads(Path(request["config_path"]).read_text())
            credentials = Path(request["credentials_path"])
            private = json.loads(credentials.read_text())
            self.assertEqual(credentials.stat().st_mode & 0o777, 0o600)
            self.assertEqual(private["JEVDUO_API_KEY"], "fixture-private-key")
            self.assertNotIn("JEVDUO_JEV_CHAT_API_KEY", private)
            self.assertEqual(private["TYPESAFE_API_KEY"], "fixture-native-key")
            self.assertNotIn("fixture-private-key", json.dumps(config))
            self.assertNotIn("fixture-native-key", json.dumps(config))
            self.assertEqual(config["model"]["model"], "k3.1-pro")
            self.assertEqual(request["desktop"]["agent_desktop_path"],
                             "/opt/jev/agent-desktop/bin/agent-desktop")
            self.assertEqual(config["harness"]["orchestration"]["subagents"]["gui_jev"]["desktop"]["binary"],
                             request["desktop"]["agent_desktop_path"])
            self.assertEqual(request["remaining_budget"]["cycles"], 2)
            self.assertEqual(request["remaining_budget"]["seconds"], 90)
            self.assertFalse(config["harness"]["orchestration"]["fast_router"]["enabled"])
            with self.assertRaises(FileExistsError):
                create_request(
                    root, endpoint="http://127.0.0.1:5000", desktop_instance_id="desktop", query="other"
                )
