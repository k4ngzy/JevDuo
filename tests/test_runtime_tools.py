"""Tool attempt journals preserve failure and cancellation without payload leakage."""

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from jevduo.agentkit.orchestration.runtime import Journal, RunBudget, ScopedRuntime
from jevduo.core.config_base import OrchestrationConfig
from jevduo.subagents.protocol import OrchestrationState, SubagentRequest, SubgoalContract


class RuntimeToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.journal = Journal(Path(self.tmp.name) / "journal.jsonl")
        state = OrchestrationState(round_num=1, started_at=time.time())
        self.budget = RunBudget(OrchestrationConfig(max_seconds=30), state, self.journal)

    def runtime(self, execute, seconds=5, *, guarded_writes=(), attempt_id="a"):
        request = SubagentRequest(
            session_id="s",
            round_num=1,
            attempt_id=attempt_id,
            task="isolated test",
            contract=SubgoalContract(
                subgoal_id="one",
                agent_id="fixture",
                goal="one operation",
                success_criteria=["operation completed"],
                allowed_tools=["fixture"],
                budget={"max_model_calls": 1, "max_tool_calls": 1, "max_seconds": seconds},
            ),
            observation={"observation_id": "o1"},
        )
        runtime = ScopedRuntime(
            request, self.budget, AsyncMock(), execute, AsyncMock(), guarded_writes=guarded_writes
        )
        self.addAsyncCleanup(runtime.close)
        return runtime

    def records(self):
        return [json.loads(line) for line in self.journal.path.read_text().splitlines()]

    def assert_failed(self, error_type):
        records = self.records()
        self.assertEqual([r["event"] for r in records], ["call_started", "tool_started", "tool_failed"])
        failure = records[-1]
        self.assertEqual(failure["error_type"], error_type)
        self.assertEqual(failure["attempt_id"], "a")
        self.assertEqual(failure["tool_name"], "fixture")
        self.assertEqual(failure["tool_call_id"], "tool-1")
        self.assertEqual(records[-2]["tool_call_id"], "tool-1")
        self.assertGreaterEqual(failure["elapsed_seconds"], 0)
        self.assertEqual(self.budget.state.usage.tool_calls, 1)
        self.assertNotIn("private", self.journal.path.read_text())

    async def test_executor_exception_is_paired_with_a_failed_record_and_reraised(self):
        execute = AsyncMock(side_effect=OSError("private response"))
        runtime = self.runtime(execute)
        with self.assertRaises(OSError):
            await runtime.execute(
                "fixture", {"value": "private input"}, sensitive=True, tool_call_id="tool-1"
            )
        self.assert_failed("OSError")
        execute.assert_awaited_once()

    async def test_guarded_write_remains_blocked_after_journal_recovery(self):
        execute = AsyncMock(side_effect=OSError("lost receipt"))
        runtime = self.runtime(execute, guarded_writes=("fixture",))
        with self.assertRaises(OSError):
            await runtime.execute("fixture", {}, tool_call_id="tool-1")

        records = self.records()
        self.assertEqual(records[-2]["state"]["pending_write"]["tool_call_id"], "tool-1")
        self.budget.state = OrchestrationState.model_validate(records[-1]["state"])
        reader = AsyncMock(return_value={"ok": True})
        resumed = self.runtime(reader, attempt_id="b")
        blocked = await resumed.execute("fixture", {}, tool_call_id="different-id")
        self.assertEqual(blocked["error"], "delivery_verification_required")
        self.assertEqual(blocked["delivery"], "not_sent")
        await resumed.execute("fixture", {}, readonly=True)
        reader.assert_awaited_once()
        self.assertEqual(resumed.usage.tool_calls, 1)

    async def test_cancellation_records_failure_without_replaying_the_operation(self):
        entered = asyncio.Event()
        calls = []

        async def execute(*args):
            calls.append(args)
            entered.set()
            await asyncio.Event().wait()

        runtime = self.runtime(execute)
        task = asyncio.create_task(
            runtime.execute("fixture", {"value": "private input"}, sensitive=True, tool_call_id="tool-1")
        )
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_failed("CancelledError")
        self.assertEqual(len(calls), 1)

    async def test_parent_deadline_still_bounds_a_long_running_tool(self):
        calls = []

        async def execute(*args):
            calls.append(args)
            await asyncio.Event().wait()

        runtime = self.runtime(execute, seconds=0.5)
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(runtime.execute("fixture", {}, sensitive=True, tool_call_id="tool-1"), 2)
        self.assert_failed("TimeoutError")
        self.assertEqual(len(calls), 1)

    async def test_success_stays_redacted_and_records_its_duration(self):
        runtime = self.runtime(AsyncMock(return_value={"value": "private output"}))
        result = await runtime.execute(
            "fixture", {"value": "private input"}, sensitive=True, tool_call_id="tool-1"
        )
        self.assertEqual(result, {"value": "private output"})
        record = self.records()[-1]
        self.assertEqual(record["event"], "tool_finished")
        self.assertEqual(record["result"], {"redacted": True, "delivery": None, "unsafe_to_replay": False})
        self.assertEqual(record["tool_name"], "fixture")
        self.assertEqual(record["tool_call_id"], "tool-1")
        self.assertEqual(self.records()[-2]["tool_call_id"], "tool-1")
        self.assertGreaterEqual(record["elapsed_seconds"], 0)
        self.assertNotIn("private", self.journal.path.read_text())
