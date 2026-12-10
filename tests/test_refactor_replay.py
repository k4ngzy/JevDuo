"""Migration baseline through real HTTP, the actor entry and native subagents."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from cua_contracts import harness_client as launch

from jevduo.execution.configuration import public_profile
from tests.protocol_fixtures import limits, write_request
from tests.replay.server import ReplayServer
from tests.replay.transcript import normalize

ROOT = Path(__file__).resolve().parents[1]


def actor_runtime():
    return {
        "mode": "dev",
        "actor_command": [
            sys.executable,
            "-m",
            "jevduo",
            "run",
            "--request",
            "{request}",
            "--result",
            "{result}",
        ],
        "environment": {"PYTHONPATH": str(ROOT / "src")},
    }


class RefactorReplayTest(unittest.TestCase):
    def configuration(self, server):
        harness = yaml.safe_load((ROOT / "config.yaml").read_text())["harness"]
        harness["max_steps"] = 3
        orchestration = harness["orchestration"]
        orchestration.update(
            max_cycles=3, max_seconds=100, max_model_calls=50, max_tool_calls=200, subagent_steps_per_cycle=10
        )
        jev = orchestration["subagents"]["gui_jev"]
        jev["desktop"]["binary"] = "/vm/agent-desktop"
        jev["decision"].update(
            backend="chat_completions",
            model="replay-jev",
            base_url=server.url + "/v1",
            max_retries=0,
        )
        if server.fault == "model_timeout":
            jev["decision"]["timeout_seconds"] = 0.05
        if server.agent == "gui_jev":
            # Preserve Jev compatibility coverage independently of the new GUI-first baseline.
            orchestration["subagents"]["gui"]["enabled"] = False
            orchestration["fast_router"]["preferred_agent"] = "gui_jev"
            jev["enabled"] = True
        model = {
            "model": "replay-slow",
            "base_url": server.url + "/v1",
            "api_key": "fixture",
            "direct_api": True,
            "max_retries": 0,
            "timeout_seconds": 10,
        }
        harness.update(public_profile(harness))
        harness["runtime"] = actor_runtime()
        return harness, model

    def run_case(self, root, server, *, nullable_budget=False):
        harness, model = self.configuration(server)
        query = "Click the replay button" if server.agent == "gui" else "Fill Body with replay text"
        request_path = write_request(
            root,
            model=model,
            harness=harness,
            query=query,
            session_id="replay-session",
            log_dir=root / "agent",
            endpoint=server.url,
            desktop_instance_id="replay-desktop",
            budget=limits(harness),
            credentials={"JEVDUO_JEV_CHAT_API_KEY": "fixture"},
        )
        if nullable_budget:
            request = json.loads(request_path.read_text())
            request.update(
                protocol_version="1.1", remaining_budget=dict.fromkeys(request["remaining_budget"])
            )
            request_path.write_text(json.dumps(request))
        info = launch.run_agent(
            query=query,
            session_id="replay-session",
            app_config=request_path,
            request_path=request_path,
            log_dir=root / "agent",
            result_path=root / "result.json",
            stdout_path=root / "stdout.log",
            max_steps=3,
            timeout_seconds=100,
            runtime=harness["runtime"],
            api_key="fixture",
            direct_api=True,
            extra_env={"JEVDUO_JEV_CHAT_API_KEY": "fixture"},
        )
        (root / "http.json").write_text(json.dumps(server.requests, ensure_ascii=False, indent=2))

        if os.environ.get("JEVDUO_REPLAY_ARTIFACTS") or info.get("terminal_status") == "error":
            destination = (
                ROOT
                / Path(os.environ.get("JEVDUO_REPLAY_ARTIFACTS", "runs/refactor-replay-errors"))
                / (server.agent + "-" + str(server.fault))
            )
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "http.json").write_text(json.dumps(server.requests, ensure_ascii=False, indent=2))
            (destination / "result.json").write_text(json.dumps(info, indent=2))
            (destination / "stdout.log").write_text((root / "stdout.log").read_text())
            runtime_log = Path(info.get("runtime_log_path", root / "missing"))
            if runtime_log.is_file():
                (destination / "runtime.jsonl").write_text(runtime_log.read_text())
        self.assertEqual(server.errors, [])
        self.assertEqual(info["returncode"], 0, (info, (root / "stdout.log").read_text()[-6000:]))
        return info

    def assert_transcript(self, name, root, server):
        transcript = normalize(server.requests, root, server.url)
        path = ROOT / "tests/replay/golden" / (name + ".json")
        if os.environ.get("JEVDUO_REPLAY_RECORD") == "1":
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as stream:
                json.dump(transcript, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        else:
            expected = json.loads(path.read_text())
            difference = first_difference(transcript, expected)
            if difference:
                self.fail(f"{name}: {difference}")

    def test_general_http_baseline(self):
        with tempfile.TemporaryDirectory() as tmp, ReplayServer() as server:
            info = self.run_case(Path(tmp), server)
            self.assertEqual(info["stop_reason"], "completed", info)
            self.assertEqual(server.writes, 1)
            self.assertEqual(server.general_calls, 2)
            self.assert_transcript("general", Path(tmp), server)

    def test_v11_nullable_budget_uses_configured_limits_over_real_actor_http(self):
        with tempfile.TemporaryDirectory() as temporary, ReplayServer() as server:
            root = Path(temporary)
            info = self.run_case(root, server, nullable_budget=True)
            self.assertEqual(info["protocol_version"], "1.1")
            self.assertEqual(info["stop_reason"], "completed", info)
            self.assertEqual(server.writes, 1)
            self.assertEqual(server.general_calls, 2)
            self.assert_transcript("general", root, server)

    def test_gui_http_baseline(self):
        with tempfile.TemporaryDirectory() as tmp, ReplayServer("gui") as server:
            info = self.run_case(Path(tmp), server)
            self.assertEqual(info["stop_reason"], "completed", info)
            self.assertEqual(server.writes, 1)
            self.assertEqual(server.gui_calls, 2)
            self.assert_transcript("gui", Path(tmp), server)

    def test_gui_jev_http_baseline(self):
        with tempfile.TemporaryDirectory() as tmp, ReplayServer("gui_jev") as server:
            info = self.run_case(Path(tmp), server)
            self.assertEqual(info["stop_reason"], "completed", info)
            self.assertEqual(server.writes, 1)
            self.assertEqual(server.desktop.value, "replay text")
            self.assert_transcript("gui_jev", Path(tmp), server)

    def test_unknown_delivery_does_not_replay_write(self):
        with tempfile.TemporaryDirectory() as tmp, ReplayServer("gui_jev", "lost_response") as server:
            info = self.run_case(Path(tmp), server)
            self.assertEqual(server.writes, 1)
            self.assertIn("delivery_uncertain", json.dumps(server.requests))
            self.assertFalse(info["timed_out"])
            self.assert_transcript("lost_response", Path(tmp), server)

    def test_model_timeout_hands_control_back_without_any_write(self):
        with tempfile.TemporaryDirectory() as tmp, ReplayServer("gui_jev", "model_timeout") as server:
            info = self.run_case(Path(tmp), server)
            self.assertEqual(server.writes, 0)
            self.assertFalse(info["timed_out"])
            self.assertEqual(server.model_disconnects, 1)
            self.assertIn("Chat selection returned no valid Jev answer", json.dumps(server.requests))
            self.assert_transcript("model_timeout", Path(tmp), server)

    def test_explicit_tool_error_never_replays_an_uncertain_write(self):
        with tempfile.TemporaryDirectory() as tmp, ReplayServer("gui_jev", "tool_error") as server:
            info = self.run_case(Path(tmp), server)
            self.assertEqual(server.writes, 1)
            self.assertFalse(info["timed_out"])
            self.assertIn("post_action_verification", json.dumps(server.requests))
            self.assert_transcript("tool_error", Path(tmp), server)



def first_difference(actual, expected, path="$"):
    if type(actual) is not type(expected):
        return f"{path}: type {type(actual).__name__} != {type(expected).__name__}"
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            return f"{path}: keys {actual.keys()} != {expected.keys()}"
        for key in actual:
            difference = first_difference(actual[key], expected[key], f"{path}.{key}")
            if difference:
                return difference
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            return f"{path}: length {len(actual)} != {len(expected)}"
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            difference = first_difference(left, right, f"{path}[{index}]")
            if difference:
                return difference
    elif path.endswith(
        (".body.command[3].$json.timeout", ".body.messages[1].content.$json.budget.max_seconds")
    ) and isinstance(actual, (int, float)):
        # General's wrapper timeout is bounded by the subgoal's live deadline.
        # The task wall budget now also deducts launcher preparation before dispatch.
        if actual <= 0 or not math.isclose(actual, expected, rel_tol=0, abs_tol=0.5):
            return f"{path}: remaining tool deadline {actual} != {expected} (tolerance 0.5s)"
    elif actual != expected:
        return f"{path}: {str(actual)[:250]!r} != {str(expected)[:250]!r}"
    return None
