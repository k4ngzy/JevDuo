"""Fast decisions and shared-budget handoffs, without a hosted model or VM."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from nexau.core.serializers.openai_chat import serialize_ump_to_openai_chat_payload
from pydantic import ValidationError

from jevduo.agentkit.orchestration.decisions import DecisionClient
from jevduo.agentkit.orchestration.routing import (
    choose,
    compact_evidence,
    recent_method_failures,
)
from jevduo.agentkit.orchestration.runtime import read_records
from jevduo.agentkit.runtime import AgentRoundRuntimeSpec
from jevduo.core.budget import AgentStepBudget
from jevduo.core.config_base import FastRouterConfig
from jevduo.reporting import model_usage as summarize_model_usage
from jevduo.subagents.protocol import (
    BaseSubagent,
    CycleRecord,
    PlanningDecision,
    SubagentResult,
    SubagentSpec,
    SubgoalAttempt,
    SubgoalIntent,
)
from tests import test_orchestration as fixtures


def intent(**overrides):
    return SubgoalIntent.model_validate(
        {
            "subgoal_id": "open-dialog",
            "goal": "Open dialog",
            "success_criteria": ["Dialog visible"],
            "budget": {"max_model_calls": 12, "max_tool_calls": 12, "max_seconds": 60},
            **overrides,
        }
    )


def plan(**overrides):
    return PlanningDecision.model_validate(
        {
            "action": "CONTINUE",
            "summary": "Open the dialog",
            "observation_id": "current",
            "verification": "Dialog is not visible",
            "contract": intent().model_dump(),
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("agent_id", "gui_jev"),
        ("allowed_tools", ["agent_desktop"]),
        ("agent_input", {}),
    ],
)
def test_planner_cannot_select_executor(field, value):
    with pytest.raises(ValidationError):
        intent(**{field: value})


def test_planning_decision_round_trips_in_existing_cycle():
    record = CycleRecord(cycle_id="cycle", decision=plan())
    restored = CycleRecord.model_validate_json(record.model_dump_json())
    assert isinstance(restored.decision, PlanningDecision)
    assert restored.decision.contract.goal == "Open dialog"
    with pytest.raises(ValidationError):
        plan(action="SUCCESS", contract=None, evidence_refs=[])


@pytest.mark.parametrize("failure", [429, 500, 502, 503, 504, 529, "timeout"])
def test_decision_transport_meters_retries_and_preserves_response(failure):
    statuses, calls = iter([failure, 200]), []

    async def run():
        async def metered(model, invoke):
            calls.append(model)
            return await invoke()

        def transport(request):
            assert json.loads(request.content)["model"] == "test-jev"
            status = next(statuses)
            if status == "timeout":
                raise httpx.ReadTimeout("scripted timeout", request=request)
            return httpx.Response(
                status, json={"answers": {"ready": {"noul": 0.9}}, "usage": {"input_tokens": 12}}
            )

        real_client = httpx.AsyncClient
        with (
            patch.object(
                httpx,
                "AsyncClient",
                side_effect=lambda **kw: real_client(transport=httpx.MockTransport(transport), **kw),
            ),
            patch("jevduo.agentkit.orchestration.decisions.asyncio.sleep", new_callable=AsyncMock),
        ):
            client = DecisionClient(
                SimpleNamespace(endpoint="https://test/v1/systemone", api_key="test", model="test-jev")
            )
            return await client.ask({"state": "test", "questions": {}}, metered)

    response = asyncio.run(run())
    assert calls == ["test-jev", "test-jev"]
    assert response["usage"]["input_tokens"] == 12


@pytest.mark.parametrize("failure,attempts", [(401, 1), (500, 3), ("timeout", 3)])
def test_decision_failures_stop_within_the_metered_limit(failure, attempts):
    calls = []

    async def run():
        async def metered(model, invoke):
            calls.append(model)
            return await invoke()

        def transport(request):
            if failure == "timeout":
                raise httpx.ReadTimeout("private response", request=request)
            return httpx.Response(failure, text="private response")

        real_client = httpx.AsyncClient
        with (
            patch.object(
                httpx,
                "AsyncClient",
                side_effect=lambda **kw: real_client(transport=httpx.MockTransport(transport), **kw),
            ),
            patch("jevduo.agentkit.orchestration.decisions.asyncio.sleep", new_callable=AsyncMock),
        ):
            client = DecisionClient(
                SimpleNamespace(endpoint="https://test/v1/systemone", api_key="test", model="jev")
            )
            with pytest.raises(RuntimeError) as error:
                await client.ask({"state": "test", "questions": {}}, metered)
            assert "private response" not in str(error.value)

    asyncio.run(run())
    assert len(calls) == attempts


def signals(scores=(0.95, 0.9), progress="unknown"):
    return {
        "answers": {
            **{f"capable_{i}": {"noul": value} for i, value in enumerate(scores)},
            "needs_replan": {"noul": 0.01},
            "progress": {
                "choice": progress,
                "probabilities": {
                    key: float(key == progress) for key in ("done", "progressing", "blocked", "unknown")
                },
            },
        },
        "usage": {"input_tokens": 30, "output_tokens": 0},
    }


def fixtures_coding():
    return SubagentSpec(
        "general",
        "Coding only",
        capabilities=("shell", "filesystem", "coding"),
        required_tools=("run_command",),
    )


def test_gui_preference_requires_comparable_capability():
    specs = [SubagentSpec("gui_jev", "GUI"), SubagentSpec("general", "General")]
    config = FastRouterConfig()
    assert choose(signals((0.85, 0.9)), specs, [], "o", config).agent_id == "gui_jev"
    assert choose(signals((0.71, 0.99)), specs, [], "o", config).agent_id == "general"


def test_uncalibrated_scores_use_available_general_fallback():
    specs = [SubagentSpec("gui_jev", "GUI"), SubagentSpec("general", "General")]
    config = FastRouterConfig()
    decision = choose(signals((0.6, 0.67)), specs, [], "o", config)
    assert decision.agent_id == "general"
    assert decision.reason == "general_fallback_for_uncertainty"
    config.fallback_agent = None
    assert choose(signals((0.6, 0.67)), specs, [], "o", config).action == "return_to_slow"


def test_coding_only_general_is_never_a_blind_visual_fallback():
    coding = SubagentSpec(
        "general",
        "Coding only",
        capabilities=("shell", "filesystem", "coding"),
        required_tools=("run_command",),
    )
    decision = choose(signals((0.1,)), [coding], [], "o", FastRouterConfig())
    assert decision.action == "return_to_slow"
    visual = SubagentSpec("general", "Hybrid", capabilities=("screenshot_gui",))
    assert choose(signals((0.1,)), [visual], [], "o", FastRouterConfig()).agent_id == "general"


@pytest.mark.parametrize(
    "scores,expected",
    [
        ((0.68, 0.04), "gui"),  # UI-only subgoal, blind-rated visual candidate
        ((0.69, 0.07), "gui"),
        ((0.20, 0.65), "general"),  # shell-only subgoal just under the threshold
        ((0.34, 0.21), None),  # both below the floor: no candidate is admissible
        ((0.58, 0.45), None),  # no dominant candidate: the field stays ambiguous
    ],
)
def test_dominant_candidate_is_dispatched_inside_the_absolute_threshold_dead_zone(scores, expected):
    specs = [SubagentSpec("gui", "GUI", capabilities=("coordinate_actions",)), fixtures_coding()]
    config = FastRouterConfig(fallback_agent=None)
    decision = choose(signals(scores), specs, [], "o", config)
    if expected is None:
        assert decision.action == "return_to_slow"
        assert decision.reason == "no_reliable_candidate"
    else:
        assert decision.action == "dispatch"
        assert decision.reason == "relative_dominance_supported"
        assert decision.agent_id == expected


def test_relative_dominance_never_revives_a_failed_method():
    specs = [SubagentSpec("gui", "GUI", capabilities=("coordinate_actions",)), fixtures_coding()]
    attempt = SubgoalAttempt(
        contract=fixtures.contract(agent_id="gui", subgoal_id="open-dialog"),
        result=SubagentResult(
            subgoal_id="open-dialog",
            attempt_id="a",
            outcome="failed",
            exit_reason="action_failed",
            summary="{}",
        ),
    )
    config = FastRouterConfig(fallback_agent=None)
    decision = choose(signals((0.68, 0.04), progress="blocked"), specs, [attempt], "o", config)
    assert decision.action == "return_to_slow"
    assert decision.reason == "no_reliable_candidate"


def test_dominance_thresholds_are_configurable_without_naming_an_agent():
    specs = [SubagentSpec("gui", "GUI", capabilities=("coordinate_actions",)), fixtures_coding()]
    strict = FastRouterConfig(fallback_agent=None, min_capability_floor=0.7)
    assert choose(signals((0.68, 0.04)), specs, [], "o", strict).action == "return_to_slow"
    relaxed = FastRouterConfig(fallback_agent=None, min_capability_floor=0.3, dominance_margin=0.1)
    assert choose(signals((0.34, 0.21)), specs, [], "o", relaxed).agent_id == "gui"
    with pytest.raises(ValidationError):
        FastRouterConfig(min_capability_floor=0.8, capability_threshold=0.7)
    with pytest.raises(ValidationError):
        FastRouterConfig(dominance_margin=0)


@pytest.mark.parametrize("score", [True, float("nan"), float("inf"), -0.01, 1.01])
def test_invalid_model_scores_never_dispatch(score):
    with pytest.raises(ValueError):
        choose(signals((score,)), [SubagentSpec("gui_jev", "GUI")], [], "o", FastRouterConfig())


def test_long_tool_output_preserves_handoff_status_and_final_readback():
    result = SubagentResult(
        subgoal_id="s",
        attempt_id="a",
        outcome="yielded",
        exit_reason="local_limit",
        summary=json.dumps(
            {
                "message": "One field remains",
                "unresolved_delivery": False,
                "tool_results": [{"stdout": "x" * 20000 + "Final readback: saved"}],
            }
        ),
        criterion_claims=["First field saved"],
    )
    evidence = compact_evidence(result)
    assert evidence["criterion_claims"] == ["First field saved"]
    assert evidence["summary"]["message"] == "One field remains"
    assert "Final readback: saved" in evidence["summary"]["tool_results"][0]["stdout"]
    assert evidence["evidence_truncated"]


def test_method_failure_context_keeps_bounded_operational_evidence_across_goals():
    cycles = []
    for index in range(9):
        contract = fixtures.contract(agent_id="gui_jev", goal=f"Update form {index}")
        result = SubagentResult(
            subgoal_id=contract.subgoal_id,
            attempt_id=f"attempt-{index}",
            outcome="failed",
            exit_reason="action_failed",
            summary=json.dumps(
                {
                    "error": {
                        "code": "ACTION_NOT_SUPPORTED",
                        "message": "Editable field required",
                        "details": "x" * 20000,
                    },
                    "screen": {
                        "app": "chrome",
                        "window": "Form",
                        "window_id": "w1",
                        "visible_context": "x" * 20000,
                    },
                    "turns": [
                        {
                            "operation": "TYPE_TEXT",
                            "target": "combobox",
                            "delivery": "not_delivered",
                            "argv": "secret",
                        }
                    ],
                }
            ),
        )
        cycles.append(
            CycleRecord(
                cycle_id=str(index),
                attempts=[SubgoalAttempt(contract=contract, result=result)],
            )
        )
    evidence = recent_method_failures(cycles)
    assert len(evidence) == 6
    assert evidence[0]["goal"] == "Update form 3"
    assert evidence[-1]["agent"] == "gui_jev"
    assert evidence[-1]["error"]["code"] == "ACTION_NOT_SUPPORTED"
    assert evidence[-1]["last_action"] == {
        "operation": "TYPE_TEXT",
        "target": "combobox",
        "delivery": "not_delivered",
    }
    assert len(json.dumps(evidence)) < 4000
    assert "secret" not in json.dumps(evidence)


class ScriptedRouter:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    async def ask(self, request, call_model, *, model_usage=None):
        self.requests.append(request)

        async def reply():
            response = next(self.responses)
            if isinstance(response, BaseException):
                raise response
            return response

        return await call_model("scripted-jev", reply)


class RoutedAgent(BaseSubagent):
    def __init__(self, name, outcomes, *, calls=1, summary="Observed progress"):
        self.spec = SubagentSpec(name, name)
        self.outcomes = iter(outcomes)
        self.calls = calls
        self.requests = []
        self.summary = summary

    async def execute_tool(self, name, arguments, *, max_seconds, request):
        raise ValueError(f"No fixture tool handler for {name}")

    async def probe_observation(self, charge_tool, *, max_seconds):
        probe = getattr(self, "routing_observation", None)
        if probe is None:
            return None

        async def read(arguments):
            if not arguments.get("argv") or arguments["argv"][0] != "snapshot":
                raise ValueError("routing_observation_requires_read_only_snapshot")
            charge_tool()
            return await self.environment.execute(arguments)

        async with asyncio.timeout(min(8, max_seconds)):
            return await probe(read)

    async def run(self, request, runtime):
        self.requests.append(request)

        async def response():
            return {"answers": {}}

        for _ in range(self.calls):
            await runtime.call_model("scripted-child", response)
        observation = await runtime.observe()
        outcome = next(self.outcomes)
        if outcome == "cancel":
            raise asyncio.CancelledError()
        return SubagentResult(
            subgoal_id=request.contract.subgoal_id,
            attempt_id=request.attempt_id,
            outcome=outcome,
            exit_reason="scripted",
            summary=self.summary,
            evidence_refs=[observation["observation_id"]],
        )


class FastRoutingTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.f = fixtures.OrchestrationTest()
        await self.f.asyncSetUp()
        self.addCleanup(self.f.doCleanups)
        self.f.config.orchestration.fast_router = FastRouterConfig(
            enabled=True, verification_reserve_seconds=0
        )

    def register(self, gui, general=None):
        self.f.factory.subagents.register(gui)
        if general is not None:
            self.f.factory.subagents.register(general)

    async def test_new_goal_still_sees_gui_failure_before_successful_general_handoff(self):
        gui = RoutedAgent(
            "gui_jev",
            ["blocked", "achieved"],
            summary=json.dumps(
                {
                    "error": {"code": "ACTION_NOT_SUPPORTED", "message": "Editable field required"},
                    "turns": [{"operation": "TYPE_TEXT", "target": "combobox", "delivery": "not_delivered"}],
                }
            ),
        )
        self.register(gui, RoutedAgent("general", ["achieved"]))
        await self.run_plan(
            [signals(), signals(progress="blocked"), signals()],
            actions=[
                {"action": "CONTINUE", "contract": intent(subgoal_id="first").model_dump()},
                {"action": "CONTINUE", "contract": intent(subgoal_id="second").model_dump()},
                {"action": "SUCCESS"},
            ],
        )
        state = json.loads(self.router.requests[2]["state"])
        failure = state["planner_context"]["recent_method_failures"][0]
        self.assertEqual(failure["agent"], "gui_jev")
        self.assertEqual(failure["error"]["code"], "ACTION_NOT_SUPPORTED")

    async def run_plan(self, responses, *, planned=None, actions=None):
        actions = actions or [
            {"action": "CONTINUE", "contract": (planned or intent()).model_dump()},
            {"action": "SUCCESS"},
        ]
        self.runtime = self.f.make_runtime(actions)
        self.ports = self.runtime.step_runtime.step_executor
        self.router = self.ports.router_client = ScriptedRouter(responses) if responses is not None else None
        return await self.runtime.run(
            AgentRoundRuntimeSpec(
                query="open the dialog",
                budget=AgentStepBudget(max_round_steps=self.f.config.orchestration.max_cycles),
                fallback_round_steps=4,
                begin_new_round=False,
            )
        )

    async def test_switches_agent_without_an_intermediate_slow_call(self):
        gui = RoutedAgent("gui_jev", ["blocked"])
        general = RoutedAgent("general", ["achieved"])
        self.register(gui, general)
        result = await self.run_plan([signals(), signals(progress="unknown")])
        self.assertEqual(result.terminal_decision.action.value, "finish")
        self.assertEqual(len(self.f.model.contexts), 2)
        self.assertEqual(len(gui.requests), 1)
        self.assertEqual(len(general.requests), 1)
        cycle = result.steps[0].orchestration
        self.assertEqual([a.contract.agent_id for a in cycle.attempts], ["gui_jev", "general"])
        self.assertEqual(self.ports.state.usage.model_calls, 6)
        self.assertEqual(len(self.router.requests), 2)
        self.assertEqual(general.requests[0].history[-1]["subagent_result"]["outcome"], "blocked")
        for payload in self.f.model.contexts:
            self.assertNotIn("available_subagents", payload)
            self.assertNotIn('"agent_id"', json.dumps(payload))
        self.assertEqual(cycle.routing[-1].reason, "subgoal_completion_claim")
        self.assertEqual(self.f.model.contexts[-1]["history"][0]["execution_status"], "achieved")

    async def test_direct_general_dispatch_preserves_full_planner_intent(self):
        general = RoutedAgent("general", ["achieved"])
        self.register(general)
        planned = intent(application="LibreOffice Writer", text=["  Exact value\n中文  "])

        result = await self.run_plan([signals((0.95,))], planned=planned)

        self.assertEqual(result.status.value, "success")
        (request,) = general.requests
        self.assertEqual(request.intent, planned)
        self.assertEqual(request.contract.agent_input, {})

    async def test_usage_report_counts_router_http_responses_and_transport_retries(self):
        self.register(RoutedAgent("general", ["achieved"]))
        statuses = iter([503, "timeout", 200])
        real_client = httpx.AsyncClient
        client = DecisionClient(
            SimpleNamespace(
                endpoint="https://router.test/v1/systemone",
                api_key="private-fixture-key",
                model="router-model",
            )
        )

        def transport(request):
            status = next(statuses)
            if status == "timeout":
                raise httpx.ReadTimeout("scripted timeout", request=request)
            return httpx.Response(
                status, json=signals((0.95,)) if status == 200 else {"error": "unavailable"}
            )

        with (
            patch.object(DecisionClient, "from_env", return_value=client),
            patch.object(
                httpx,
                "AsyncClient",
                side_effect=lambda **kw: real_client(
                    transport=httpx.MockTransport(transport),
                    **kw,
                ),
            ),
            patch("jevduo.agentkit.orchestration.decisions.asyncio.sleep", new_callable=AsyncMock),
        ):
            result = await self.run_plan(None)

        self.assertEqual(result.status.value, "success")
        calls, warnings = summarize_model_usage.collect(self.f.root)
        self.assertEqual(warnings, [])
        self.assertEqual([call["attempt"] for call in calls], [1, 2, 3])
        self.assertEqual(
            {(call["agent_id"], call["purpose"]) for call in calls}, {("fast_router", "routing")}
        )
        self.assertEqual([call["http_status"] for call in calls], [503, None, 200])
        self.assertEqual([call["error_types"] for call in calls], [["HTTPStatusError"], ["ReadTimeout"], []])
        self.assertEqual(len({call["call_id"] for call in calls}), 3)
        self.assertEqual(
            summarize_model_usage.aggregate(calls)["tokens"]["input_tokens"],
            {
                "reported_sum": 30,
                "known_calls": 1,
                "missing_calls": 2,
                "complete": False,
            },
        )
        self.assertNotIn("private-fixture-key", (self.f.store.root / "model_usage.jsonl").read_text())

    async def test_attempts_share_fixed_allowance_without_reapplying_floor(self):
        config = self.f.config.orchestration
        config.min_subagent_steps = 30
        config.subagent_steps_per_cycle = 8
        config.fast_router.attempt_model_calls = 2
        gui = RoutedAgent("gui_jev", ["yielded", "achieved"], calls=2)
        self.register(gui)
        result = await self.run_plan(
            [
                signals((0.9,)),
                signals((0.9,), "progressing"),
                signals((0.9,), "done"),
            ]
        )
        cycle = result.steps[0].orchestration
        self.assertEqual(cycle.decision.contract.budget.max_model_calls, 8)
        self.assertEqual([r.contract.budget.max_model_calls for r in gui.requests], [2, 2])
        self.assertEqual(cycle.usage.model_calls, 7)
        self.assertEqual(len(self.router.requests), 2)
        self.assertNotEqual(gui.requests[0].attempt_id, gui.requests[1].attempt_id)
        self.assertEqual(len(gui.requests[1].history), 1)

    async def test_52_allowance_runs_50_child_calls_and_closing_router(self):
        config = self.f.config.orchestration
        config.subagent_steps_per_cycle = 52
        config.max_model_calls = 54
        gui = RoutedAgent("gui_jev", ["yielded"], calls=50)
        self.register(gui)

        result = await self.run_plan([signals((0.9,)), signals((0.9,), "done")])

        cycle = result.steps[0].orchestration
        self.assertEqual(len(gui.requests), 1)
        self.assertEqual(gui.requests[0].contract.budget.max_model_calls, 50)
        self.assertEqual(cycle.attempts[0].result.usage.model_calls, 50)
        self.assertEqual(len(self.router.requests), 2)
        self.assertEqual(cycle.routing[-1].reason, "subgoal_completion_claim")
        self.assertEqual(cycle.usage.model_calls, 53)
        self.assertEqual(self.ports.state.usage.model_calls, 54)

    async def test_attempt_limit_still_allows_closing_completion(self):
        self.f.config.orchestration.fast_router.max_attempts = 1
        gui = RoutedAgent("gui_jev", ["yielded"])
        self.register(gui)

        result = await self.run_plan([signals((0.9,)), signals((0.9,), "done")])

        self.assertEqual(result.status.value, "success")
        self.assertEqual(len(self.router.requests), 2)
        self.assertEqual(len(gui.requests), 1)
        self.assertEqual(
            result.steps[0].orchestration.routing[-1].reason, "subgoal_completion_claim"
        )

    async def test_attempt_limit_closing_evaluation_cannot_dispatch_again(self):
        self.f.config.orchestration.fast_router.max_attempts = 1
        gui = RoutedAgent("gui_jev", ["yielded"])
        self.register(gui)

        result = await self.run_plan([signals((0.9,)), signals((0.9,), "progressing")])

        routing = result.steps[0].orchestration.routing
        self.assertEqual(len(self.router.requests), 2)
        self.assertEqual(len(gui.requests), 1)
        self.assertEqual(routing[-2].action, "dispatch")
        self.assertEqual(routing[-1].reason, "goal_attempt_limit")

    async def test_zero_tool_budget_allows_read_only_closing_but_not_dispatch(self):
        class ToolUsingAgent(RoutedAgent):
            def __init__(self):
                super().__init__("gui_jev", ["yielded"])
                self.spec = SubagentSpec("gui_jev", "Tool fixture", required_tools=("fixture",))

            async def execute_tool(self, name, arguments, *, max_seconds, request):
                return {"ok": True, "delivery": "confirmed", "unsafe_to_replay": False}

            async def run(self, request, runtime):
                self.requests.append(request)
                await runtime.execute("fixture", {}, tool_call_id="fixture-call")
                observation = await runtime.observe()
                return SubagentResult(
                    subgoal_id=request.contract.subgoal_id,
                    attempt_id=request.attempt_id,
                    outcome="yielded",
                    exit_reason="scripted",
                    summary="One tool spent",
                    evidence_refs=[observation["observation_id"]],
                )

        self.f.config.orchestration.max_tool_calls = 1
        gui = ToolUsingAgent()
        self.register(gui)

        result = await self.run_plan([signals((0.9,)), signals((0.9,), "progressing")])

        self.assertEqual(len(self.router.requests), 2)
        self.assertEqual(len(gui.requests), 1)
        self.assertEqual(self.ports.state.usage.tool_calls, 1)
        closing = json.loads(self.router.requests[1]["state"])
        self.assertEqual(closing["remaining_budget"]["max_tool_calls"], 0)
        self.assertEqual(closing["attempts"][0]["result"]["outcome"], "yielded")
        self.assertEqual(
            result.steps[0].orchestration.routing[-1].reason, "goal_budget_exhausted"
        )

    async def test_uncertain_write_returns_to_slow_without_rerouting(self):
        gui = RoutedAgent("gui_jev", ["blocked"], summary='{"unresolved_delivery": true}')
        general = RoutedAgent("general", ["achieved"])
        self.register(gui, general)
        result = await self.run_plan([signals()])
        self.assertEqual(len(self.router.requests), 1)
        self.assertEqual(general.requests, [])
        self.assertEqual(
            result.steps[0].orchestration.routing[-1].reason, "unresolved_action_requires_verification"
        )

    async def test_uncertain_slot_blocks_cross_cycle_writes_until_explicit_readback(self):
        class SlotWriter(RoutedAgent):
            def __init__(self):
                super().__init__("gui", [])
                self.spec = SubagentSpec(
                    "gui", "fixture", required_tools=("input_text_slot", "read"),
                    guarded_writes=("input_text_slot",),
                )
                self.sent = []
                self.receipts = []

            async def execute_tool(self, name, arguments, *, max_seconds, request):
                self.sent.append(name)
                if self.sent == ["input_text_slot"]:
                    return {"ok": False, "delivery": "unknown", "unsafe_to_replay": True}
                return {"ok": True, "delivery": "confirmed"}

            async def run(self, request, runtime):
                if request.contract.subgoal_id.startswith("blocked/"):
                    await runtime.observe()
                    await runtime.execute("read", {}, readonly=True)
                receipt = await runtime.execute(
                    "input_text_slot", {"slot_id": 0}, tool_call_id="fixture-slot"
                )
                self.receipts.append(receipt)
                return SubagentResult(
                    subgoal_id=request.contract.subgoal_id,
                    attempt_id=request.attempt_id,
                    outcome="achieved" if receipt["ok"] else "blocked",
                    exit_reason="unsafe_to_replay" if receipt.get("unsafe_to_replay") else "fixture",
                    summary=json.dumps(receipt),
                )

        def plan_attempt(goal_id):
            return {"action": "CONTINUE", "contract": intent(subgoal_id=goal_id).model_dump()}

        def resolve_from_readback(payload):
            return {
                **plan_attempt("after-readback"),
                "verification": "The app's submission log confirms it received no new form submission",
                "evidence_refs": [
                    payload["observation"]["observation_id"],
                    payload["pending_write"]["delivery_refs"]["not_delivered"],
                ],
            }

        self.f.config.orchestration.max_cycles = 4
        gui = SlotWriter()
        self.register(gui)
        result = await self.run_plan(
            [signals((0.95,)), signals((0.95,)), signals((0.95,), "blocked"), signals((0.95,))],
            actions=[
                plan_attempt("first"), plan_attempt("blocked"), resolve_from_readback, {"action": "SUCCESS"},
            ],
        )
        self.assertEqual(result.status.value, "success")
        self.assertEqual(gui.sent, ["input_text_slot", "read", "input_text_slot"])
        self.assertEqual(gui.receipts[1], {
            "ok": False, "delivery": "not_sent", "error": "delivery_verification_required",
        })
        self.assertIsNone(self.ports.state.pending_write)

    async def test_declared_capabilities_do_not_filter_router_candidates(self):
        gui = RoutedAgent("gui", ["achieved"])
        gui.spec = SubagentSpec("gui", "visual", capabilities=("coordinate_actions",))
        general = RoutedAgent("general", ["achieved"])
        general.spec = SubagentSpec("general", "coding", capabilities=("shell", "filesystem", "coding"))
        self.f.config.orchestration.fast_router.require_declared_capabilities = True
        self.register(gui, general)
        result = await self.run_plan(
            [signals((0.95, 0.1))],
            actions=[
                {"action": "CONTINUE", "contract": intent().model_dump()},
                {
                    "action": "CONTINUE",
                    "contract": intent(required_capabilities=["shell", "filesystem"]).model_dump(),
                },
                {"action": "SUCCESS"},
            ],
        )
        self.assertEqual(result.status.value, "success")
        self.assertEqual(general.requests, [])
        self.assertEqual(gui.requests[0].contract.required_capabilities, [])
        self.assertEqual(gui.requests[0].intent.required_capabilities, ["shell", "filesystem"])
        candidates = json.loads(self.router.requests[0]["state"])["candidates"]
        self.assertEqual([item["agent_id"] for item in candidates], ["gui", "general"])

    async def test_progress_split_between_partial_and_complete_can_continue(self):
        gui = RoutedAgent("gui_jev", ["yielded", "achieved"])
        self.register(gui)
        progress = signals((0.9,), "progressing")
        progress["answers"]["progress"]["probabilities"] = {
            "done": 0.2,
            "progressing": 0.6,
            "unknown": 0.2,
            "blocked": 0.0,
        }
        result = await self.run_plan([signals((0.9,)), progress])
        self.assertEqual(len(gui.requests), 2)
        self.assertEqual(len(self.f.model.contexts), 2)
        self.assertEqual(result.steps[0].orchestration.routing[-1].reason, "subgoal_completion_claim")

    async def test_completion_claim_always_reaches_slow_acceptance(self):
        gui = RoutedAgent("gui_jev", ["achieved"])
        self.register(gui)
        result = await self.run_plan(
            [signals((0.9,))],
            actions=[
                {"action": "CONTINUE", "contract": intent().model_dump()},
                {"action": "FAIL"},
            ],
        )
        self.assertEqual(result.terminal_decision.action.value, "fail")
        self.assertEqual(len(self.router.requests), 1)
        payload = json.loads(self.router.requests[0]["state"])
        self.assertIn("verification", payload["planner_context"])
        self.assertNotIn("input_schema", payload["candidates"][0])

    async def test_native_probe_is_read_only_and_shares_the_goal_tool_budget(self):
        gui = RoutedAgent("gui_jev", ["achieved"])
        gui.environment = SimpleNamespace(execute=AsyncMock(return_value={"status": "observed"}))

        async def probe(read):
            return await read({"argv": ["snapshot"]})

        gui.routing_observation = probe
        self.register(gui)
        result = await self.run_plan([signals((0.9,))])
        self.assertEqual(result.steps[0].orchestration.usage.tool_calls, 1)
        self.assertEqual(gui.requests[0].contract.budget.max_tool_calls, 11)
        payload = json.loads(self.router.requests[0]["state"])
        self.assertEqual(payload["observation"]["native"]["gui_jev"]["status"], "observed")
        gui.environment.execute.assert_awaited_once()

    async def test_probe_failure_or_write_request_does_not_block_other_candidates(self):
        gui = RoutedAgent("gui_jev", [])
        gui.environment = SimpleNamespace(execute=AsyncMock())

        async def probe(read):
            return await read({"argv": ["click", "a"]})

        gui.routing_observation = probe
        general = RoutedAgent("general", ["achieved"])
        self.register(gui, general)
        result = await self.run_plan([signals((0.1, 0.9))])
        self.assertEqual(len(general.requests), 1)
        self.assertEqual(result.steps[0].orchestration.usage.tool_calls, 0)
        gui.environment.execute.assert_not_awaited()

    async def test_api_failure_is_accounted_and_returns_to_planner(self):
        gui = RoutedAgent("gui_jev", ["achieved"])
        self.register(gui)
        result = await self.run_plan([RuntimeError("service unavailable")])
        self.assertEqual(gui.requests, [])
        self.assertEqual(self.ports.state.usage.model_calls, 3)
        self.assertEqual(result.steps[0].orchestration.routing[-1].reason, "router_unavailable:RuntimeError")

    async def test_last_cycle_has_fresh_slow_verification(self):
        self.f.config.orchestration.max_cycles = 1
        self.f.config.orchestration.subagent_steps_per_cycle = 8
        gui = RoutedAgent("gui_jev", ["achieved"])
        self.register(gui)
        result = await self.run_plan([signals((0.9,)), signals((0.9,), "done")])
        self.assertEqual(len(result.steps), 1)
        cycle = result.steps[0].orchestration
        self.assertEqual(cycle.final_verification.action, "SUCCESS")
        self.assertNotEqual(cycle.final_verification.observation_id, cycle.decision.observation_id)
        first, final = self.f.model.prompts
        first_wire = serialize_ump_to_openai_chat_payload(first)
        final_wire = serialize_ump_to_openai_chat_payload(final)
        self.assertEqual(final_wire[: len(first_wire)], first_wire)
        self.assertEqual(final[0].content, first[0].content)
        terminal = json.loads(final[-1].content[0].text)
        self.assertIn("terminal verification", terminal["instruction"])

    async def test_planner_retry_keeps_current_observation_and_schema(self):
        runtime = self.f.make_runtime([])
        ports = runtime.step_runtime.step_executor
        prompts = []

        async def infer(messages, charge, context):
            charge()
            prompts.append(list(messages))
            observation_id = ports.observation_ref()["observation_id"]
            return plan(
                action="SUCCESS",
                contract=None,
                observation_id="stale" if len(prompts) == 1 else observation_id,
                evidence_refs=[observation_id],
            ).model_dump_json()

        ports.infer = infer
        result = await runtime.run(
            AgentRoundRuntimeSpec(
                query="open the dialog",
                budget=AgentStepBudget(max_round_steps=4),
                fallback_round_steps=4,
                begin_new_round=False,
            )
        )
        self.assertEqual(result.status.value, "success")
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1][:-2], prompts[0])
        self.assertIn("stale observation", prompts[1][-1].content[0].text)
        durable = ports._slow_conversation().snapshot()
        self.assertTrue(
            any(
                message.role.value == "assistant"
                and json.loads(message.content[0].text).get("observation_id") == "stale"
                for message in durable
            )
        )

    async def test_local_model_limit_yields_and_can_continue_with_shared_budget(self):
        config = self.f.config.orchestration.fast_router
        config.attempt_model_calls, config.max_attempts = 2, 2
        gui = RoutedAgent("gui_jev", [], calls=3)
        self.register(gui)
        result = await self.run_plan([signals((0.9,)), signals((0.9,), "progressing")])
        attempts = result.steps[0].orchestration.attempts
        self.assertEqual(len(attempts), 2)
        self.assertTrue(all(a.result.outcome == "yielded" for a in attempts))
        self.assertTrue(all(a.result.exit_reason == "subgoal_model_calls_limit" for a in attempts))
        # Two child calls and the attempt-limit closing evaluation are all metered.
        self.assertEqual(self.ports.state.usage.model_calls, 9)

    async def test_router_preserves_last_global_call_for_slow(self):
        self.f.config.orchestration.max_model_calls = 2
        gui = RoutedAgent("gui_jev", ["achieved"])
        self.register(gui)
        result = await self.run_plan([])
        self.assertEqual(result.terminal_decision.action.value, "finish")
        self.assertEqual(self.ports.state.usage.model_calls, 2)
        self.assertEqual(self.router.requests, [])
        self.assertEqual(gui.requests, [])

    async def test_tool_policy_also_removes_capabilities_backed_by_filtered_tools(self):
        gui = RoutedAgent("gui", ["achieved"])
        gui.spec = SubagentSpec(
            "gui",
            "GUI with controlled text when available",
            capabilities=("coordinate_actions", "slot_text_input"),
            required_tools=("execute_pyautogui_code",),
            optional_tools=("input_text_slot",),
            capability_tools=(("slot_text_input", "input_text_slot"),),
        )
        self.register(gui)
        self.f.config.orchestration.fast_router.allowed_tools = ["execute_pyautogui_code"]

        result = await self.run_plan([signals((0.9,))])

        self.assertEqual(result.status.value, "success")
        candidate = json.loads(self.router.requests[0]["state"])["candidates"][0]
        self.assertEqual(candidate["capabilities"], ["coordinate_actions"])
        self.assertEqual(gui.requests[0].contract.allowed_tools, ["execute_pyautogui_code"])

    async def test_slot_capability_requires_nonempty_bound_text(self):
        gui = RoutedAgent("gui", ["achieved"])
        gui.spec = SubagentSpec(
            "gui",
            "GUI with controlled text when available",
            capabilities=("coordinate_actions", "slot_text_input"),
            required_tools=("execute_pyautogui_code",),
            optional_tools=("input_text_slot",),
            capability_tools=(("slot_text_input", "input_text_slot"),),
            capability_inputs=(("slot_text_input", "text"),),
        )
        self.register(gui)
        self.f.config.orchestration.fast_router.allowed_tools = [
            "execute_pyautogui_code",
            "input_text_slot",
        ]

        result = await self.run_plan([signals((0.9,))])

        self.assertEqual(result.status.value, "success")
        candidate = json.loads(self.router.requests[0]["state"])["candidates"][0]
        self.assertEqual(candidate["capabilities"], ["coordinate_actions"])
        self.assertIn("input_text_slot", gui.requests[0].contract.allowed_tools)

    async def test_tool_policy_filters_candidates_before_model_or_execution(self):
        gui = RoutedAgent("gui_jev", ["achieved"])
        gui.spec = SubagentSpec("gui_jev", "GUI", required_tools=("agent_desktop",))
        self.register(gui)
        self.f.config.orchestration.fast_router.allowed_tools = []
        result = await self.run_plan([])
        self.assertEqual(result.terminal_decision.reason.value, "configuration_error")
        self.assertEqual(self.router.requests, [])
        self.assertEqual(gui.requests, [])

    async def test_cancelled_handoff_recovers_all_attempts_without_replay(self):
        gui = RoutedAgent("gui_jev", ["blocked"])
        general = RoutedAgent("general", ["cancel"])
        self.register(gui, general)
        with self.assertRaises(asyncio.CancelledError):
            await self.run_plan([signals(), signals(progress="blocked")])
        dispatch = next(
            row for row in read_records(self.ports.journal.path) if row["event"] == "dispatch_finished"
        )
        completed = dispatch["state"]["routing"]["attempts"]
        self.assertEqual([item["result"]["attempt_id"] for item in completed], [gui.requests[0].attempt_id])
        spent = self.ports.state.usage.model_calls
        result = await self.run_plan([], actions=[{"action": "SUCCESS"}])
        self.assertEqual(result.terminal_decision.action.value, "finish")
        history = self.f.model.contexts[0]["history"]
        self.assertEqual(len(history[0]["results"]), 2)
        self.assertEqual(history[0]["results"][-1]["exit_reason"], "interrupted")
        self.assertEqual(len(general.requests), 1)
        self.assertEqual(self.ports.state.usage.model_calls, spent + 1)
