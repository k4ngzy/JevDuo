"""JevDuo archive protocol checks: phase order, trace joins, and evidence boundaries."""

import base64
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote

from jevduo.reporting import trajectories as exporter

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_jevduo_trajectories.py"

archived_path, collect, render = exporter.archived_path, exporter.collect, exporter.render


class JevDuoExportTest(unittest.TestCase):
    def durable_jev(self, *, finish=True):
        from jevduo.subagents.gui_jev.trajectory import JevTrajectory

        contract = {**self.contract, "agent_id": "gui_jev"}
        self.cycle2["orchestration"]["decision"]["contract"] = contract
        self.rows(self.ep / "traj.jsonl", [self.cycle1, self.cycle2])
        for event in self.events:
            pending = (event.get("state") or {}).get("pending") or {}
            if pending.get("attempt_id") == "a2":
                pending["contract"] = contract
        self.rows(self.trace, self.events)
        trace = JevTrajectory(
            self.agent / "query_0001/subagents/gui_jev/a2",
            {
                "attempt_id": "a2",
                "cycle_id": "c2",
                "agent_id": "gui_jev",
            },
        )
        trace.record("attempt_started", {"request": {"contract": contract}})
        trace.record(
            "decision_requested",
            {
                "decision_id": "d1",
                "request": {
                    "questions": {"target": {"type": "choice", "criteria": {"1": "Body"}}},
                },
            },
        )
        trace.record(
            "model_response",
            {
                "decision_id": "d1",
                "http_status": 200,
                "response_body": '{"choices": [{"message": {"content": "choice 1"}}]}',
            },
        )
        trace.record(
            "decision_returned",
            {
                "decision_id": "d1",
                "result": {
                    "answers": {"target": {"choice": "1", "confidence": 0.8, "probabilities": {"1": 1}}},
                },
            },
        )
        trace.record(
            "action_started",
            {
                "action_id": "act1",
                "operation": "TYPE_TEXT",
                "decision_ids": ["d1"],
                "arguments": {"text": "中文\nline"},
            },
        )
        for phase in ("before_action", "after_action") if finish else ("before_action",):
            image = self.image.with_name(f"jev-{phase}.png")
            image.write_bytes(self.image.read_bytes())
            trace.record(
                "screenshot",
                {
                    "action_id": "act1",
                    "phase": phase,
                    "policy_input": False,
                    "observation": {"screenshot_path": str(image), "observation_id": phase},
                },
            )
        if finish:
            trace.record(
                "action_finished",
                {
                    "action_id": "act1",
                    "operation": "TYPE_TEXT",
                    "result": {"ok": True, "delivery": "delivered_verified"},
                },
            )
            trace.record(
                "loop_event",
                {
                    "action_id": "act1",
                    "data": {
                        "turn": {
                            "step": 1,
                            "operation": "TYPE_TEXT",
                            "target": 'textfield "Body"',
                        }
                    },
                },
            )
        return trace

    def test_durable_jev_choices_and_action_images_are_joined_by_ids(self):
        self.durable_jev()
        data = collect(self.root, self.root / "viewer.html")
        entry = next(e for e in data["tasks"][0]["entries"] if e.get("cycle_id") == "c2")
        evidence = entry["jev"]
        criteria = evidence["decisions"][0]["request"]["questions"]["target"]["criteria"]
        self.assertEqual(criteria, {"1": "Body"})
        action = evidence["turns"][0]
        self.assertEqual(action["arguments"]["text"], "中文\nline")
        self.assertEqual(action["decisions"][0]["decision_id"], "d1")
        self.assertEqual(action["execution_record"], "receipt_recorded")
        shots = [f for f in entry["frames"] if f["label"].startswith("Jev ")]
        self.assertEqual(len(shots), 2)
        self.assertEqual(shots[0]["context"]["action_id"], "act1")

    def test_durable_jev_survives_missing_outer_journal_and_incomplete_action(self):
        self.durable_jev(finish=False)
        self.trace.unlink()
        data = collect(self.root, self.root / "viewer.html")
        entry = next(e for e in data["tasks"][0]["entries"] if e.get("cycle_id") == "c2")
        action = entry["jev"]["turns"][0]
        self.assertEqual(action["execution_record"], "start_without_receipt")
        self.assertNotIn("result", action)
        self.assertTrue(any("未推断" in note for note in entry["jev"]["notes"]))

    def test_durable_jev_torn_tail_keeps_prefix_but_conflicting_identity_does_not_join(self):
        trace = self.durable_jev()
        with trace.path.open("ab") as stream:
            stream.write(b'{"torn":')
        data = collect(self.root, self.root / "viewer.html")
        entry = next(e for e in data["tasks"][0]["entries"] if e.get("cycle_id") == "c2")
        self.assertEqual(len(entry["jev"]["turns"]), 1)
        self.assertTrue(any("前缀" in note for note in entry["jev"]["notes"]))
        rows = trace.path.read_text().splitlines()[:-1]
        conflict = json.loads(rows[-1])
        conflict["cycle_id"] = "other-cycle"
        conflict["sequence"] += 1
        trace.path.write_text("\n".join(rows) + "\n" + json.dumps(conflict) + "\n")
        data = collect(self.root, self.root / "viewer.html")
        self.assertTrue(any("身份/版本冲突" in warning for warning in data["tasks"][0]["warnings"]))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ep = self.root / "episodes" / "069"
        self.agent = self.ep / "agent" / "phase-01" / "renamed-session"
        self.agent.mkdir(parents=True)
        self.image = self.agent / "query_0001" / "observations" / "screen #1.png"
        self.image.parent.mkdir(parents=True)
        self.image.write_bytes(
            base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII="
            )
        )
        self.old = (
            "/old/run/episodes/069/agent/phase-01/renamed-session/query_0001/observations/screen #1.png"
        )
        self.write(
            self.ep / "episode.json",
            {
                "task_id": "069",
                "steps": 2,
                "score": 0.8,
                "status": "scored",
                "stop_reason": "phase_gate",
                "seconds": 9,
            },
        )
        self.write(self.ep / "evaluation.json", {"score": 0})
        self.write(
            self.ep / "task.json",
            {"instruction": "inspect </script><script>window.bad=true</script> & <title>"},
        )
        self.contract = {
            "agent_id": "general",
            "subgoal_id": "same-subgoal",
            "goal": "Inspect file",
            "success_criteria": ["read"],
            "constraints": ["preserve"],
        }
        self.cycle1 = self.cycle("c1", "a1", 1, 1)
        self.cycle2 = self.cycle("c2", "a2", 2, 1)
        self.rows(self.ep / "traj.jsonl", [self.cycle1, self.cycle2])
        self.rows(
            self.agent / "steps.jsonl",
            [{**self.cycle1, "session_step": 1, "llm_thinking": "extra reasoning"}],
        )
        self.trace = self.agent / "query_0001" / "orchestration.jsonl"
        self.events = [
            self.dispatch("c1", "a1"),
            self.start("a1", "run_command", {"command": "read"}),
            self.finish("a1", "run_command", {"ok": True, "stdout": "read result"}),
            {"event": "dispatch_finished", "cycle_id": "c1"},
            self.dispatch("c2", "a2"),
            self.start("a2", "agent_desktop", {"redacted": True}),
            self.finish("a2", "agent_desktop", {"redacted": True}),
        ]
        self.rows(self.trace, self.events)

    def write(self, path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding="utf-8")

    def rows(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def cycle(self, cid, aid, phase, number):
        return {
            "step": number,
            "phase_index": phase,
            "status": "continue",
            "screenshot": self.old,
            "orchestration": {
                "cycle_id": cid,
                "decision": {"contract": self.contract, "verification": "verification " + cid},
                "subagent_result": {
                    "attempt_id": aid,
                    "outcome": "achieved",
                    "summary": '{"message":"reported result"}',
                    "last_observation": {"screenshot_path": self.old},
                },
            },
        }

    def dispatch(self, cid, aid):
        return {
            "event": "dispatch_started",
            "cycle_id": cid,
            "state": {
                "pending": {
                    "attempt_id": aid,
                    "contract": self.contract,
                    "observation": {"screenshot_path": self.old},
                }
            },
        }

    def start(self, aid, tool, args):
        return {"event": "tool_started", "attempt_id": aid, "tool_name": tool, "arguments": args}

    def finish(self, aid, tool, result):
        return {"event": "tool_finished", "attempt_id": aid, "tool_name": tool, "result": result}

    def load(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return collect(self.root, self.root / "viewer.html", **kwargs)

    def test_phase_order_exact_cycle_join_and_full_step_enrichment(self):
        data = self.load()
        t = data["tasks"][0]
        self.assertEqual(t["cycle_count"], 2)
        self.assertEqual([s["phase"] for s in t["entries"]], [1, 2])
        self.assertEqual([s["number"] for s in t["entries"]], [1, 1])
        self.assertEqual(t["entries"][0]["reasoning"], "extra reasoning")
        self.assertEqual(t["entries"][1]["attempts"][0]["actions"][0]["name"], "agent_desktop")
        self.assertNotIn("next_verification", t["entries"][0])
        self.assertEqual(t["entries"][0]["summary"], {"message": "reported result"})
        self.assertEqual(t["tool_count"], 2)
        self.assertEqual(t["redacted_count"], 1)
        self.assertEqual(t["unmatched_start_count"], 0)

    def test_next_parent_verification_stays_in_phase(self):
        self.cycle2["phase_index"] = 1
        self.rows(self.ep / "traj.jsonl", [self.cycle1, self.cycle2])
        self.assertEqual(self.load()["tasks"][0]["entries"][0]["next_verification"], "verification c2")

    def test_fast_router_keeps_multiple_attempts_under_one_planned_goal(self):
        cycle = self.cycle1["orchestration"]
        cycle["decision"]["contract"] = {"subgoal_id": "goal", "goal": "Inspect file"}
        cycle["attempts"] = [
            {"contract": {**self.contract, "agent_id": agent}, "result": {"attempt_id": aid}}
            for agent, aid in (("gui_jev", "a1"), ("general", "a2"))
        ]
        cycle["subagent_result"]["attempt_id"] = "a2"
        cycle["routing"] = [{"agent_id": "gui_jev"}, {"agent_id": "general"}]
        self.rows(self.ep / "traj.jsonl", [self.cycle1])
        self.rows(self.trace, [self.dispatch("c1", "a1"), self.dispatch("c1", "a2")])
        entry = self.load()["tasks"][0]["entries"][0]
        self.assertEqual([a["id"] for a in entry["attempts"]], ["a1", "a2"])
        self.assertEqual(entry["routing"], cycle["routing"])
        self.assertEqual(entry["attempt_results"], cycle["attempts"])

    def test_conflicting_attempt_cycle_ids_do_not_override_cycle_identity(self):
        self.rows(self.trace, [self.dispatch("unknown-cycle", "a1"), self.start("a1", "x", {})])
        t = self.load()["tasks"][0]
        self.assertEqual(t["entries"][0]["attempts"], [])
        self.assertEqual(t["entries"][-1]["kind"], "trace_only")
        self.assertTrue(any("冲突" in w for w in t["warnings"]))

    def test_duplicate_cycle_ids_do_not_consume_tools_into_first_cycle(self):
        self.rows(self.ep / "traj.jsonl", [self.cycle1, self.cycle1])
        t = self.load()["tasks"][0]
        self.assertEqual(t["entries"][0]["attempts"], [])
        self.assertEqual(t["entries"][1]["attempts"], [])
        self.assertEqual(sum(s["kind"] == "trace_only" for s in t["entries"]), 2)

    def test_unpersisted_attempt_and_unfinished_tool_are_preserved(self):
        self.rows(
            self.trace,
            self.events + [self.dispatch("not-persisted", "a3"), self.start("a3", "run_command", None)],
        )
        t = self.load()["tasks"][0]
        self.assertEqual(t["cycle_count"], 2)
        self.assertEqual(len(t["entries"]), 3)
        self.assertEqual(t["entries"][-1]["kind"], "trace_only")
        self.assertEqual(t["unmatched_start_count"], 1)
        self.assertEqual(t["tool_count"], 3)

    def test_interleaved_attempts_and_null_arguments_pair_correctly(self):
        self.rows(
            self.trace,
            [
                self.dispatch("c1", "a1"),
                self.start("a1", "x", None),
                self.dispatch("c2", "a2"),
                self.start("a2", "x", {}),
                self.finish("a2", "x", "second"),
                self.finish("a1", "x", "first"),
            ],
        )
        t = self.load()["tasks"][0]
        self.assertEqual(t["entries"][0]["attempts"][0]["actions"][0]["result"], "first")
        self.assertEqual(t["unmatched_start_count"], 0)

    def test_ambiguous_concurrent_calls_do_not_get_guessed_results(self):
        self.rows(
            self.trace,
            [
                self.dispatch("c1", "a1"),
                self.start("a1", "x", {"n": 1}),
                self.start("a1", "x", {"n": 2}),
                self.finish("a1", "x", "ambiguous"),
            ],
        )
        t = self.load()["tasks"][0]
        self.assertEqual(t["tool_count"], 2)
        self.assertEqual(t["unmatched_start_count"], 2)
        self.assertEqual(t["unmatched_result_count"], 1)
        self.assertIsNone(t["entries"][0]["attempts"][0]["actions"][0]["result"])

    def test_moved_images_deduplicate_and_embed_with_safe_html(self):
        data = self.load()
        self.assertEqual(len(data["images"]), 1)
        self.assertEqual((self.root / unquote(data["images"][0]["src"])).resolve(), self.image)
        data = self.load(embed=True)
        self.assertTrue(data["images"][0]["src"].startswith("data:image/png;base64,"))
        document = render(data)
        self.assertNotIn("</script><script>window.bad", document)
        payload = document.split('<script id="trajectory-data" type="application/json">')[1].split(
            "</script>"
        )[0]
        self.assertEqual(json.loads(payload), data)

    def test_serial_calls_after_ambiguous_group_pair_independently(self):
        self.rows(
            self.trace,
            [
                self.dispatch("c1", "a1"),
                self.start("a1", "x", {"n": 1}),
                self.start("a1", "x", {"n": 2}),
                self.finish("a1", "x", "unknown1"),
                self.finish("a1", "x", "unknown2"),
                self.start("a1", "x", {"n": 3}),
                self.finish("a1", "x", "third"),
            ],
        )
        t = self.load()["tasks"][0]
        actions = t["entries"][0]["attempts"][0]["actions"]
        self.assertEqual(t["tool_count"], 3)
        self.assertEqual(t["unmatched_start_count"], 2)
        self.assertEqual(t["unmatched_result_count"], 2)
        self.assertEqual(actions[-1]["result"], "third")
        self.assertEqual(actions[-1]["status"], "finished")

    def test_tool_failed_closes_call_without_poisoning_later_pairs(self):
        self.rows(
            self.trace,
            [
                self.dispatch("c1", "a1"),
                self.start("a1", "x", {"n": 1}),
                {
                    "event": "tool_failed",
                    "attempt_id": "a1",
                    "tool_name": "x",
                    "error_type": "TimeoutError",
                    "elapsed_seconds": 2,
                },
                self.start("a1", "x", {"n": 2}),
                self.finish("a1", "x", "second"),
            ],
        )
        t = self.load()["tasks"][0]
        actions = t["entries"][0]["attempts"][0]["actions"]
        self.assertEqual([a["status"] for a in actions], ["failed", "finished"])
        self.assertEqual(actions[0]["result"]["error_type"], "TimeoutError")
        self.assertEqual(actions[1]["result"], "second")
        self.assertEqual(t["failed_tool_count"], 1)
        self.assertEqual(t["unmatched_start_count"], 0)

    def test_same_name_calls_pair_by_tool_call_id_even_when_overlapped(self):
        first_start = self.start("a1", "x", {"n": 1})
        first_start["tool_call_id"] = "call-1"
        second_start = self.start("a1", "x", {"n": 2})
        second_start["tool_call_id"] = "call-2"
        second_finish = self.finish("a1", "x", "second")
        second_finish["tool_call_id"] = "call-2"
        first_finish = self.finish("a1", "x", "first")
        first_finish["tool_call_id"] = "call-1"
        self.rows(
            self.trace,
            [self.dispatch("c1", "a1"), first_start, second_start, second_finish, first_finish],
        )

        actions = self.load()["tasks"][0]["entries"][0]["attempts"][0]["actions"]

        self.assertEqual([action["result"] for action in actions], ["first", "second"])
        self.assertEqual([action["tool_call_id"] for action in actions], ["call-1", "call-2"])
        self.assertTrue(all(action["status"] == "finished" for action in actions))

    def test_id_bearing_events_never_cross_pair_with_legacy_events(self):
        legacy_start = self.start("a1", "x", {"legacy": True})
        identified_finish = self.finish("a1", "x", "must-not-cross-pair")
        identified_finish["tool_call_id"] = "new-call"
        self.rows(self.trace, [self.dispatch("c1", "a1"), legacy_start, identified_finish])

        actions = self.load()["tasks"][0]["entries"][0]["attempts"][0]["actions"]

        self.assertEqual(actions[0]["status"], "start_without_matched_result")
        self.assertIsNone(actions[0]["result"])
        self.assertEqual(actions[1]["status"], "result_without_matched_start")
        self.assertEqual(actions[1]["tool_call_id"], "new-call")

    def test_duplicate_tool_call_id_is_not_reused_for_a_later_result(self):
        rows = [self.dispatch("c1", "a1")]
        for value in ("first", "duplicate"):
            start = self.start("a1", "x", {"value": value})
            start["tool_call_id"] = "same-call"
            finish = self.finish("a1", "x", value)
            finish["tool_call_id"] = "same-call"
            rows.extend([start, finish])
        self.rows(self.trace, rows)

        task = self.load()["tasks"][0]
        actions = task["entries"][0]["attempts"][0]["actions"]

        self.assertEqual(actions[-1]["status"], "result_without_matched_start")
        warnings = task["entries"][0]["attempts"][0]["warnings"]
        self.assertTrue(any("重复 tool_call_id" in warning for warning in warnings))

    def model_record(self, aid, observations):
        return {
            "agent_path": "subagents/general/" + aid,
            "llm_trace": {
                "request": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": json.dumps({"observation": o})},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "data:image/png;base64,DO_NOT_COPY_HISTORY"},
                                },
                            ],
                        }
                        for o in observations
                    ]
                },
                "assistant_text": "model proposal",
                "assistant_tool_calls": [
                    {"id": "proposal", "name": "run_command", "arguments": {"command": "inspect"}}
                ],
            },
        }

    def test_general_intermediate_frames_use_latest_explicit_observation_per_inference(self):
        second = self.image.with_name("second.png")
        second.write_bytes(self.image.read_bytes())
        first_obs = {"observation_id": "obs1", "screenshot_path": self.old}
        second_obs = {"observation_id": "obs2", "screenshot_path": str(second)}
        self.rows(
            self.agent / "llm_trace.jsonl",
            [
                self.model_record("a1", [first_obs]),
                self.model_record("a1", [first_obs, second_obs]),
                self.model_record("a2", [second_obs]),
            ],
        )
        data = self.load()
        t = data["tasks"][0]
        self.assertEqual(t["model_observation_count"], 3)
        contexts = [f["context"] for f in t["entries"][0]["frames"] if "context" in f]
        self.assertEqual([c["observation_id"] for c in contexts], ["obs1", "obs2"])
        self.assertTrue(contexts[1]["source"].endswith(":2"))
        self.assertEqual(contexts[0]["model_tool_proposals"][0]["id"], "proposal")
        self.assertEqual(len([f for f in t["entries"][1]["frames"] if "context" in f]), 1)
        self.assertNotIn("DO_NOT_COPY_HISTORY", render(data))
        self.assertEqual(len(data["images"]), 2)

    def test_model_observation_without_journal_joins_only_exact_result_attempt(self):
        self.trace.unlink()
        self.rows(
            self.agent / "llm_trace.jsonl",
            [self.model_record("a1", [{"observation_id": "obs1", "screenshot_path": self.old}])],
        )
        t = self.load()["tasks"][0]
        self.assertEqual(t["model_observation_count"], 1)
        self.assertEqual(t["entries"][0]["attempts"][0]["id"], "a1")
        self.assertEqual(t["tool_count"], 0)
        self.assertTrue(t["entries"][0]["attempts"][0]["warnings"])

    def test_skip_model_observations_and_unknown_attempt_do_not_guess(self):
        self.rows(
            self.agent / "llm_trace.jsonl",
            [self.model_record("unknown", [{"observation_id": "obs1", "screenshot_path": self.old}])],
        )
        t = self.load()["tasks"][0]
        self.assertEqual(t["model_observation_count"], 0)
        self.assertTrue(any("未唯一关联" in w for w in t["warnings"]))
        t = self.load(model_observations=False)["tasks"][0]
        self.assertTrue(any("跳过 llm_trace" in w for w in t["warnings"]))

    def test_jev_retained_turns_preserve_original_steps_and_truncation_limits(self):
        self.cycle1["orchestration"]["decision"]["contract"] = {"agent_id": "gui_jev"}
        turn = {
            "step": 9,
            "operation": "TYPE_TEXT",
            "target": "Search mail",
            "argv": ["set-value", "@ref", "[redacted]"],
            "ok": True,
        }
        self.cycle1["orchestration"]["subagent_result"]["summary"] = json.dumps(
            {"turns": [turn], "context_truncated": True}
        )
        self.cycle2["orchestration"]["decision"]["contract"] = {"agent_id": "gui_jev"}
        self.cycle2["orchestration"]["subagent_result"]["summary"] = json.dumps({"evidence_truncated": True})
        self.rows(self.ep / "traj.jsonl", [self.cycle1, self.cycle2])
        t = self.load()["tasks"][0]
        self.assertEqual(t["jev_turn_count"], 1)
        self.assertEqual(t["entries"][0]["jev"]["turns"], [turn])
        self.assertIn("context_truncated=true", " ".join(t["entries"][0]["jev"]["notes"]))
        self.assertEqual(t["entries"][1]["jev"]["turns"], [])
        self.assertIn("evidence_truncated=true", " ".join(t["entries"][1]["jev"]["notes"]))

    def test_missing_images_and_symlinks_cannot_escape_episode(self):
        outside = self.root / "outside.png"
        outside.write_bytes(self.image.read_bytes())
        (self.ep / "escape.png").symlink_to(outside)
        self.assertIsNone(archived_path(self.ep, "escape.png"))
        self.assertIsNone(archived_path(self.ep, "/old/episodes/069/../../outside.png"))
        self.image.unlink()
        self.assertTrue(self.load()["images"][0]["missing"])

    def test_official_zero_missing_score_and_fallback_provenance(self):
        t = self.load()["tasks"][0]
        self.assertEqual(t["score"], 0)
        self.assertEqual(t["score_source"], "evaluation.json:score")
        (self.ep / "evaluation.json").unlink()
        self.assertEqual(self.load()["tasks"][0]["score_source"], "episode.json:score")
        self.write(self.ep / "episode.json", {"task_id": "069"})
        self.assertIsNone(self.load()["tasks"][0]["score"])

    def test_missing_trace_and_missing_trajectory_keep_scored_task(self):
        self.trace.unlink()
        self.assertIn("trace", " ".join(self.load()["tasks"][0]["entries"][0]["warnings"]))
        (self.ep / "traj.jsonl").unlink()
        (self.agent / "steps.jsonl").unlink()
        t = self.load()["tasks"][0]
        self.assertEqual(t["score"], 0)
        self.assertEqual(t["entries"], [])

    def test_full_steps_fallback_and_task_selection(self):
        (self.ep / "traj.jsonl").unlink()
        t = self.load(task_ids=["069"])["tasks"][0]
        self.assertEqual(t["entries"][0]["cycle_id"], "c1")
        with self.assertRaisesRegex(ValueError, "Unknown task IDs"):
            self.load(task_ids=["069", "999"])

    def test_cli_requires_force_before_overwriting(self):
        output = self.root / "precious.html"
        output.write_text("keep", encoding="utf-8")
        script = Path(__file__).resolve().parents[1] / "scripts" / "export_jevduo_trajectories.py"
        run = subprocess.run(
            [sys.executable, str(script), str(self.root), "-o", str(output)], capture_output=True, text=True
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Output exists", run.stderr)
        self.assertEqual(output.read_text(), "keep")

    def test_native_run_and_job_roots_keep_archived_evidence(self):
        job = self.root / "jobs" / "job-00"
        job.mkdir(parents=True)
        shutil.move(str(self.ep.parent), job / "episodes")
        data = self.load(task_ids=["069"])
        task = data["tasks"][0]
        self.assertEqual(task["source"], "jobs/job-00/episodes/069")
        self.assertEqual(task["score"], 0)
        self.assertEqual(task["cycle_count"], 2)
        self.assertEqual(task["tool_count"], 2)
        self.assertFalse(data["images"][0]["missing"])
        self.assertEqual(task["entries"][1]["attempts"][0]["id"], "a2")
        with contextlib.redirect_stdout(io.StringIO()):
            job_data = collect(job, job / "viewer.html", embed=True)
        self.assertEqual(job_data["tasks"][0]["source"], "episodes/069")
        self.assertTrue(job_data["images"][0]["src"].startswith("data:image/png;base64,"))

    def test_repeated_tasks_keep_separate_sources_and_scores(self):
        for name, score in [("job-00", 0.5), ("job-01", None)]:
            episode = self.root / "jobs" / name / "episodes" / "069"
            self.write(
                episode / "episode.json",
                {
                    "task_id": "069",
                    "score": score,
                    "status": "scored" if score is not None else "failed_unscored",
                },
            )
            self.rows(episode / "traj.jsonl", [self.cycle(name, "same-attempt", 1, 1)])
        data = self.load(task_ids=["069"])
        tasks = data["tasks"]
        self.assertEqual([t["score"] for t in tasks], [0, 0.5, None])
        self.assertEqual(
            [t["source"] for t in tasks],
            [
                "episodes/069",
                "jobs/job-00/episodes/069",
                "jobs/job-01/episodes/069",
            ],
        )
        self.assertEqual([t["cycle_count"] for t in tasks], [2, 1, 1])
        self.assertEqual([t["tool_count"] for t in tasks], [2, 0, 0])
        self.assertTrue(all(any("多份执行记录" in w for w in t["warnings"]) for t in tasks))

    def test_cli_requires_input_and_exports_native_run_from_another_directory(self):
        missing = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("root", missing.stderr)
        job = self.root / "jobs" / "job-00"
        job.mkdir(parents=True)
        shutil.move(str(self.ep.parent), job / "episodes")
        output = self.root / "export" / "standalone.html"
        run = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(self.root),
                "--task",
                "069",
                "--embed-images",
                "--skip-model-observations",
                "-o",
                str(output),
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        document = output.read_text(encoding="utf-8")
        payload = document.split('<script id="trajectory-data" type="application/json">')[1].split(
            "</script>"
        )[0]
        data = json.loads(payload)
        self.assertEqual(data["tasks"][0]["source"], "jobs/job-00/episodes/069")
        self.assertTrue(data["images"][0]["src"].startswith("data:image/png;base64,"))
        self.assertNotIn("__TRAJECTORY_DATA__", document)
        self.assertFalse((self.root / "trajectories.html").exists())


if __name__ == "__main__":
    unittest.main()
