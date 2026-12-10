"""Desktop ports for the shared AgentKit orchestration pipeline."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4
from types import SimpleNamespace

from nexau.core.messages import ImageBlock, Message, Role, TextBlock
from pydantic import ValidationError

from jevduo.agentinfra.nexau_compat.adapters.openai_chat import capture_chat_responses
from jevduo.agentinfra.providers.chat_response_capture import (
    ChatResponseCapture,
    _ChatResponseAbort,
    chat_finish_reason,
)
from jevduo.agentinfra.providers.token_usage import ModelUsageLedger
from jevduo.agentkernel.working_memory import WorkingMemoryStore
from jevduo.agentkit.agent_config import clone_agent_config_with_hooks
from jevduo.agentkit.model_step import (
    AgentKitModelStepComponents,
    AgentKitModelStepExecutor,
)
from jevduo.subagents.protocol import (
    CycleRecord,
    OrchestrationState,
    SlowDecision,
    SubagentRequest,
    SubagentResult,
    SubagentSpec,
    Usage,
    PlanningDecision,
    SubgoalAttempt,
    TrajectorySession,
)
from jevduo.subagents.registry import SubagentRegistry
from jevduo.agentkit.orchestration.conversation import Conversation, event_message
from jevduo.agentkit.orchestration.routing import execution_history
from jevduo.agentkit.orchestration.recovery import interrupted_delivery
from jevduo.agentkit.orchestration.runtime import (
    BudgetExceeded,
    Journal,
    RunBudget,
    ScopedRuntime,
    read_records,
)
from jevduo.agentkit.runtime import (
    AgentRuntimeStepContext,
    AgentRuntimeStepOutcome,
    AgentRuntimeTerminalProjection,
    PortStepPipelineExecutor,
)
from jevduo.core.coordinates import (
    CoordinateTarget,
    coordinate_policy_context_values,
    policy_from_config,
)
from jevduo.core.enums import TaskStatus
from jevduo.core.models import CommandRequestRecord, StepLogRecord
from jevduo.core.protocol import CommandRequestPayload
from jevduo.core.terminal import AgentTerminalDecision, AgentTerminalReason
from jevduo.agentkit.local_execution.local_step.single_model import ModelStepLLMTimeoutError
from jevduo.agentkit.local_execution.message_seed import SUPPRESS_RAW_AGENT_MCP_SERVERS_KEY

from ..prompt.orchestration import SLOW_ROUTER_PROMPT
from .observation import DesktopObservationProvider
from .slow_context import SlowContextEvents, pin_slow_references
from .state import DesktopRuntimeStateStore


class OrchestrationStateStore(DesktopRuntimeStateStore):
    """Recover durable usage/dispatch intent and reconcile appended main steps."""

    async def hydrate(self) -> None:
        await super().hydrate()
        state = self.round_coordinator.state
        self.artifact_store.set_query_index(state.round_num)
        for event in read_records(self.artifact_store.query_dir(state.round_num) / "orchestration.jsonl"):
            checkpoint = OrchestrationState.model_validate(event["state"])
            if checkpoint.round_num == state.round_num:
                state.orchestration = checkpoint
        records = {(s.round_num, s.session_step): s for s in state.step_logs}
        for payload in read_records(self.artifact_store.step_log_path):
            step = StepLogRecord.model_validate(payload)
            records[step.round_num, step.session_step] = step
        state.step_logs = sorted(records.values(), key=lambda s: (s.round_num, s.session_step))
        if any(step.orchestration is None for step in state.step_logs):
            raise ValueError("Legacy Desktop sessions cannot be resumed; use a new orchestration session")
        memory = WorkingMemoryStore(self.artifact_store.root)
        for step in state.step_logs:
            if step.orchestration is not None and step.orchestration.decision is not None:
                memory.record_notes(
                    step.orchestration.decision.notes,
                    round_num=step.round_num,
                    session_step=step.session_step,
                    source=step.orchestration.cycle_id,
                )
            if step.orchestration is not None and step.orchestration.synthetic:
                continue
            state.session_step = max(state.session_step, step.session_step + 1)
            if step.round_num == state.round_num:
                state.round_step = max(state.round_step, step.round_step + 1)
        if state.orchestration is None or state.orchestration.round_num != state.round_num:
            state.orchestration = OrchestrationState(round_num=state.round_num, started_at=time.time())
            Journal(self.artifact_store.query_dir() / "orchestration.jsonl").write(
                "run_started", state.orchestration
            )
        current_steps = [step for step in state.step_logs if step.round_num == state.round_num]
        if current_steps and current_steps[-1].status != TaskStatus.CONTINUE:
            state.orchestration.terminal = True
        if state.orchestration.terminal:
            raise ValueError("This task already terminated; start a new round instead of resuming")
        self._copy_round_state_to_counters()


@dataclass
class DispatchResult:
    terminal: AgentTerminalDecision
    result: SubagentResult | None = None
    verification: SlowDecision | None = None


class DesktopOrchestrationPorts:
    """A single bundle implements the existing Observation/Prompt/Model/Dispatch ports."""

    def __init__(self, service, store, coordinator, options, registry: SubagentRegistry) -> None:
        self.service, self.store, self.coordinator = service, store, coordinator
        self.options, self.registry = options, registry
        self.observer = DesktopObservationProvider(service.observation_service, service.platform_runtime)
        self.memory = WorkingMemoryStore(store.root)
        config = clone_agent_config_with_hooks(
            service.agent_config,
            before_model_hooks=[],
            after_model_hooks=[],
            after_tool_hooks=[],
        )
        config.tools, config.sub_agents, config.mcp_servers = [], {}, []
        config.middlewares = []
        config.before_model_hooks, config.after_model_hooks = [], []
        config.before_tool_hooks, config.after_tool_hooks = [], []
        config.global_storage = {
            **(config.global_storage or {}),
            SUPPRESS_RAW_AGENT_MCP_SERVERS_KEY: True,
        }
        self.model = AgentKitModelStepExecutor(
            AgentKitModelStepComponents(
                app_config=service.app_config,
                agent_config=config,
                execution_transport=service.execution_transport,
                user_id=service.user_id,
                transport_capabilities=service.transport_capabilities,
                tool_surface_service=service.tool_surface_service,
            )
        )
        self.pipeline = PortStepPipelineExecutor(
            self,
            self,
            self,
            self,
            self.build_result,
            lambda _c, _m, dispatched: dispatched.terminal,
        )
        self.observation = None
        self.cycle_id = ""
        self.router_client = None
        self._slow_conversations: dict[Path, Conversation] = {}

    def _slow_conversation(self) -> Conversation:
        path = self.store.query_dir() / "conversations" / "slow.sqlite3"
        if path not in self._slow_conversations:
            self._slow_conversations[path] = Conversation(path)
        return self._slow_conversations[path]

    @property
    def state(self) -> OrchestrationState:
        state = self.coordinator.state.orchestration
        if state is None:
            raise RuntimeError("Orchestration state must be hydrated before execution")
        return state

    @property
    def journal(self) -> Journal:
        return Journal(self.store.query_dir() / "orchestration.jsonl")

    @property
    def budget(self) -> RunBudget:
        return RunBudget(self.service.app_config.orchestration, self.state, self.journal)

    async def __call__(self, context):
        self.cycle_id, self.observation = uuid4().hex, None
        self.store.set_query_index(context.cursor.round_num)
        deadline = None
        try:
            self.budget.check()
            if self.state.usage.model_calls >= self.budget.config.max_model_calls:
                raise BudgetExceeded("global_model_calls_limit")
            deadline = asyncio.timeout(self.budget.seconds_left())
            async with deadline:
                return await self.pipeline(context)
        except asyncio.CancelledError:
            with suppress(Exception):
                self.journal.write("cycle_cancelled", self.state, cycle_id=self.cycle_id)
            raise
        except BudgetExceeded as exc:
            decision = AgentTerminalDecision.fail(
                reason=AgentTerminalReason.BUDGET_EXHAUSTED,
                final_answer=str(exc) or "wall_time_limit",
                metadata={"unverified": True},
            )
        except TimeoutError as exc:
            if deadline is not None and deadline.expired():
                decision = AgentTerminalDecision.fail(
                    reason=AgentTerminalReason.BUDGET_EXHAUSTED,
                    final_answer="wall_time_limit",
                    metadata={"unverified": True},
                )
            else:
                decision = AgentTerminalDecision.error(
                    final_answer=f"{type(exc).__name__}: {exc}",
                    retryable=False,
                )
        except Exception as exc:
            decision = AgentTerminalDecision.error(
                final_answer=f"{type(exc).__name__}: {exc}", retryable=False
            )
        self.journal.write("cycle_failed", self.state, cycle_id=self.cycle_id, reason=decision.final_answer)
        result = self.build_result(context, None, DispatchResult(decision))
        return AgentRuntimeStepOutcome(context.cursor, result, decision)

    async def collect(self, context):
        self.budget.check()
        # A previous attempt may have changed the environment before interruption.
        # Observe again before the Slow model considers any further dispatch.
        self.observation = await self.capture(context)
        pending = self.state.pending
        routing = self.state.routing
        if pending is not None:
            previous = self.state.previous_result
            if not (
                previous is not None
                and previous.attempt_id == pending.attempt_id
                and previous.subgoal_id == pending.contract.subgoal_id
            ):
                self.state.previous_result = SubagentResult(
                    subgoal_id=pending.contract.subgoal_id,
                    attempt_id=pending.attempt_id,
                    outcome="blocked",
                    exit_reason="interrupted",
                    summary=json.dumps(
                        interrupted_delivery(read_records(self.journal.path), pending.attempt_id)
                    ),
                    trace_ref=str(self.journal.path),
                    usage=self.state.pending_usage.model_copy(),
                )
            if routing is not None and all(
                a.result.attempt_id != pending.attempt_id for a in routing.attempts
            ):
                routing.attempts.append(
                    SubgoalAttempt(contract=pending.contract, result=self.state.previous_result)
                )
            if routing is None:
                # Router-off hard crashes have no persisted CycleRecord. Preserve
                # the exact pending contract/result in execution history as well
                # as previous_result, so changing subgoal IDs cannot lose the
                # unresolved delivery guard after the next observation.
                recovery = interrupted_delivery(read_records(self.journal.path), pending.attempt_id)
                interrupted = CycleRecord(
                    cycle_id=recovery.get("cycle_id") or pending.attempt_id,
                    synthetic=True,
                    subagent_result=self.state.previous_result,
                    attempts=[SubgoalAttempt(contract=pending.contract, result=self.state.previous_result)],
                    usage=self.state.usage.model_copy(),
                    exit_reason="interrupted",
                )
                previous_cycles = self.state.interrupted_cycles.setdefault(context.cursor.session_step, [])
                existing = next(
                    (cycle for cycle in previous_cycles if cycle.cycle_id == interrupted.cycle_id), None
                )
                if existing is None:
                    previous_cycles.append(interrupted)
                elif existing.subagent_result is None:
                    existing.subagent_result = self.state.previous_result
                    existing.attempts.append(
                        SubgoalAttempt(contract=pending.contract, result=self.state.previous_result)
                    )
            self.state.pending = None
            self.state.pending_usage = Usage()
            self.journal.write("dispatch_interrupted", self.state)
        if routing is not None:
            committed = any(
                step.orchestration and step.orchestration.cycle_id == routing.cycle_id
                for step in self.coordinator.state.step_logs
            )
            if not committed:
                interrupted = CycleRecord(
                    cycle_id=routing.cycle_id,
                    synthetic=True,
                    decision=routing.decision,
                    observation_id=routing.decision.observation_id,
                    subagent_result=routing.attempts[-1].result if routing.attempts else None,
                    attempts=routing.attempts,
                    routing=routing.decisions,
                    usage=self.state.usage.model_copy(),
                    exit_reason="interrupted",
                )
                previous = self.state.interrupted_cycles.setdefault(context.cursor.session_step, [])
                previous[:] = [cycle for cycle in previous if cycle.cycle_id != routing.cycle_id]
                previous.append(interrupted)
            self.state.routing = None
            self.journal.write("routing_recovered", self.state)
        return self.observation

    async def capture(self, context):
        from pathlib import Path

        # Screenshots are reads: a transient observation failure may be retried,
        # but never redispatch the action which preceded it or reuse an old image.
        for attempt in range(3):
            try:
                observation = await self.observer.collect(
                    session_step=context.cursor.session_step,
                    previous_steps=[],
                    options=self.options,
                )
                break
            except Exception as error:
                recoverable = any(
                    code in str(error)
                    for code in (
                        "COMMAND_TRANSPORT_FAILED",
                        "COMMAND_TIMED_OUT",
                        "COMMAND_DELIVERY_UNKNOWN",
                    )
                )
                if not recoverable or attempt == 2:
                    raise
                self.journal.write(
                    "observation_retry", self.state, attempt=attempt + 1, error_type=type(error).__name__
                )
                await asyncio.sleep(min(2**attempt, self.budget.seconds_left()))
        identity = uuid4().hex
        observation.context.observation_metadata["observation_id"] = identity
        # Probes reuse per-step filenames. Preserve evidence across observations
        # taken inside a single subagent attempt.
        original = Path(observation.snapshot.clean_screenshot_path)
        if original.is_file():
            destination = self.store.query_dir() / "observations" / f"{identity}{original.suffix}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, destination)
            observation.snapshot.clean_screenshot_path = str(destination)
            observation.context.current_clean_screenshot_path = str(destination)
        return observation

    def observation_ref(self) -> dict:
        if self.observation is None:
            return {}
        snapshot = self.observation.snapshot
        return {
            "observation_id": self.observation.context.observation_metadata["observation_id"],
            "screenshot_path": snapshot.clean_screenshot_path,
            "window": snapshot.current_window.model_dump(mode="json"),
            "platform": snapshot.platform_name,
        }

    def cycle_history(self, round_num: int) -> list[CycleRecord]:
        history = {
            step.session_step: [step.orchestration]
            for step in self.coordinator.state.step_logs
            if step.round_num == round_num and step.orchestration is not None
        }
        for session_step, interrupted in self.state.interrupted_cycles.items():
            history[session_step] = [*interrupted, *history.get(session_step, [])]
        return [cycle for session_step in sorted(history) for cycle in history[session_step]]

    def project(self, context, final_cycle=None):
        assert self.observation is not None
        planning = self.budget.config.fast_router.enabled
        decision_type = PlanningDecision if planning else SlowDecision
        if planning:
            from .planning import planning_initial, planning_system

            system = planning_system()
            initial = planning_initial(self, context)
        else:
            system = SLOW_ROUTER_PROMPT + "\nSchema: " + json.dumps(SlowDecision.model_json_schema())
            initial = {
                "task": context.query,
                "available_subagents": self.registry.descriptors(),
                "budget": self.service.app_config.orchestration.model_budget(),
            }
        system += (
            " Context is an append-only task conversation. Historical observations, budgets and notes "
            "describe their recorded time. Use the latest current_state event as current authority. "
            "Child results are claims requiring verification against fresh evidence."
        )
        if self.budget.config.subagent_steps_per_cycle is not None:
            system += (
                f" Fixed-cycle policy: at most {self.budget.config.max_cycles} cycles; every dispatched "
                f"subgoal receives exactly {self.budget.config.subagent_steps_per_cycle} model-call slots "
                "and the same tool-call cap, independently of previous subgoals. A slot includes a final "
                "handoff. A child reaching its cap is a yield to you, not task failure. Continue with a "
                "new concrete subgoal when recovery is supported by evidence; do not report FAIL just "
                "because an earlier child exhausted its local budget. You may finish early on verified "
                "success or a demonstrated unrecoverable blocker. The last cycle permits a dispatch "
                "and includes fresh terminal verification afterward, without another dispatch."
            )
        else:
            system += (
                " Give each subgoal at least budget.min_subagent_steps model calls and tool calls; "
                "larger subgoal budgets are allowed. Global quotas and deadlines take precedence. "
                "Reserve budget for a subsequent verification cycle."
            )
        conversation = self._slow_conversation()
        conversation.extend(
            [
                Message(role=Role.SYSTEM, content=[TextBlock(text=system)]),
                event_message(initial),
            ],
            event_id="initial",
        )
        events = SlowContextEvents(conversation, decision_type=decision_type)
        cycles = self.cycle_history(context.cursor.round_num)
        if final_cycle is not None:
            cycles.append(final_cycle)
        for cycle in cycles:
            events.append_cycle(cycle)
        payload = {
            "event": "current_state",
            "observation": self.observation_ref(),
            "usage": self.state.usage.model_dump(),
            "seconds_left": self.budget.seconds_left(),
        }
        if (pending_write := self.state.pending_write) is not None:
            payload["pending_write"] = {
                **pending_write.model_dump(mode="json"),
                "delivery_refs": {
                    status: pending_write.evidence_ref(status)
                    for status in ("delivered", "not_delivered")
                },
                "instruction": (
                    "Desktop writes are suspended until this delivery is resolved. Inspect the current screen "
                    "or use a read-only subgoal. Check the actual effect, including any submission. Only if "
                    "the evidence establishes whether the write occurred, "
                    "explain that evidence in verification and cite the current observation_id and exactly one "
                    "delivery_ref in evidence_refs. If delivery remains uncertain, keep inspecting or report FAIL."
                ),
            }
        if final_cycle is not None:
            payload["instruction"] = (
                "This is terminal verification of the final execution cycle. Inspect the fresh observation "
                "and the referenced previous result. Return SUCCESS or FAIL with current evidence. No further subgoal can "
                "be dispatched; do not claim success merely from a child claim."
            )
        user_message = events.current_state(
            payload,
            result=self.state.previous_result,
            notes=self.memory.active_entries(context.cursor.round_num),
        )
        image = self.observation.snapshot.clean_screenshot_url
        if image:
            user_message.content.append(ImageBlock(url=image))
        conversation.append(user_message, event_id=f"observation:{payload['observation']['observation_id']}")
        return conversation.snapshot()

    def clarification_spec(self) -> SubagentSpec | None:
        allowed = self.budget.config.fast_router.allowed_tools
        return next(
            (
                spec
                for spec in self.registry.specs()
                if spec.role == "clarification"
                and (allowed is None or set(spec.required_tools).issubset(allowed))
            ),
            None,
        )

    async def _infer_step(self, messages, charge, context, agent_path, tool_definitions=None):
        inference_id = uuid4().hex
        path_parts = agent_path.split("/")
        agent_id = path_parts[1] if path_parts[0] == "subagents" else "slow"
        messages, tool_definitions = deepcopy(messages), deepcopy(tool_definitions)
        empty_attempts = self.budget.config.empty_response_retries + 1
        timeout_attempts = self.budget.config.model_timeout_retries + 1
        # Both failure types share one bounded attempt pool. A mixed sequence
        # must not multiply retries or consume future child allocations.
        attempts = max(empty_attempts, timeout_attempts)
        for attempt in range(1, attempts + 1):
            capture = ChatResponseCapture(
                self.store.root / "provider_responses.jsonl",
                {
                    "session_id": context.cursor.session_id,
                    "session_step": context.cursor.session_step,
                    "round_num": context.cursor.round_num,
                    "round_step": context.cursor.round_step,
                    "cycle_id": self.cycle_id,
                    "agent_path": agent_path,
                    "inference_id": inference_id,
                },
                attempt,
                usage_metadata={
                    "agent_id": agent_id,
                    "purpose": next(
                        (spec.model_purpose for spec in self.registry.specs() if spec.agent_id == agent_id),
                        "routing",
                    ),
                    "attempt_id": path_parts[2] if len(path_parts) > 2 else None,
                },
            )
            try:
                with capture_chat_responses(capture):
                    result = await self._model_attempt(
                        deepcopy(messages), charge, context, agent_path, deepcopy(tool_definitions)
                    )
            except _ChatResponseAbort as abort:
                await asyncio.to_thread(
                    capture.record_failure,
                    abort.error,
                    getattr(abort, "model_step_trace_state", None),
                )
                if not abort.retryable or attempt >= empty_attempts:
                    raise abort.error from None
                self.journal.write(
                    "empty_response_retry",
                    self.state,
                    inference_id=inference_id,
                    attempt=attempt,
                    max_attempts=attempts,
                    agent_path=agent_path,
                    finish_reason=chat_finish_reason(capture.last_response),
                )
                # Re-enter the existing provider guard: each retry must charge and
                # respect global/local deadlines, call limits and verification reserve.
                continue
            except Exception as error:
                await asyncio.to_thread(
                    capture.record_failure,
                    error,
                    getattr(error, "model_step_trace_state", None),
                )
                if isinstance(error, ModelStepLLMTimeoutError) and attempt < timeout_attempts:
                    self.journal.write(
                        "model_timeout_retry",
                        self.state,
                        inference_id=inference_id,
                        attempt=attempt,
                        max_attempts=timeout_attempts,
                        agent_path=agent_path,
                    )
                    # Model execution is externalized: no environment tool has
                    # been dispatched by this failed inference. The next send
                    # re-enters charge(), including local/global/deadline guards.
                    continue
                raise
            final_api = (
                getattr(result.trace_state.llm_config, "api_type", None) or result.trace_state.provider_family
            )
            if capture.last_response and final_api == "openai_chat_completion":
                result.trace_state.stop_reason = chat_finish_reason(capture.last_response)
                result.trace_state.response_payload = {
                    **result.trace_state.response_payload,
                    "provider_response": capture.last_response,
                    "inference_id": inference_id,
                    "attempt": attempt,
                }
            trace = self.service.trace_capture_service.build_trace_record(result.trace_state)
            self.service.step_persister.persist_llm_trace(
                session_id=context.cursor.session_id,
                session_step=context.cursor.session_step,
                round_num=context.cursor.round_num,
                round_step=context.cursor.round_step,
                request=context.query,
                llm_trace=trace,
                agent_path=agent_path,
            )
            return result
        raise AssertionError("unreachable model retry state")

    async def _model_attempt(self, messages, charge, context, agent_path, tool_definitions):
        from jevduo.subagents.helpers import active_screenshots, configure_tools

        if agent_path == "orchestrator":
            decision_type = PlanningDecision if self.budget.config.fast_router.enabled else SlowDecision
            pin_slow_references(messages, decision_type=decision_type)
            messages = active_screenshots(
                messages,
                max_images=self.budget.config.slow_max_images,
                compact_images=self.budget.config.slow_compact_images,
            )
        return await self.model.run_step(
            agent_kind="orchestrator",
            session_id=context.cursor.session_id,
            step_index=context.cursor.session_step,
            build_envelope=lambda tools, _choice: (
                self._model_envelope(messages, tools) if tool_definitions is None else messages
            ),
            envelope_messages=lambda envelope: envelope,
            before_provider_call=charge,
            configure_agent=(
                lambda config: configure_tools(
                    config,
                    tool_definitions,
                    agent_id=agent_path.split("/")[1] if agent_path.startswith("subagents/") else "general",
                )
            )
            if tool_definitions
            else None,
            context={
                "task_id": f"round-{context.cursor.round_num}",
                "round_num": context.cursor.round_num,
                "logical_agent_path": agent_path,
                "context_artifact_root": str(self.store.root),
            },
        )

    async def infer(self, messages, charge, context, agent_path="orchestrator"):
        result = await self._infer_step(messages, charge, context, agent_path)
        if result.trace_state.assistant_tool_calls or result.trace_state.tool_executions:
            raise RuntimeError("Slow model attempted tool execution")
        return result.response_text

    @staticmethod
    def _model_envelope(messages, tools):
        if tools:
            raise RuntimeError("Slow model must have an empty provider tool surface")
        return messages

    async def run_model_step(self, context):
        messages = list(context.prompt)
        planning = self.budget.config.fast_router.enabled
        conversation = self._slow_conversation()
        decision_type = PlanningDecision if planning else SlowDecision
        current = self.observation_ref()
        for attempt in range(3):
            response = await self.infer(messages, lambda: self.budget.charge("model_calls"), context)
            reply = Message(role=Role.ASSISTANT, content=[TextBlock(text=response)])
            conversation.append(reply)
            try:
                decision = decision_type.model_validate_json(response)
                if decision.observation_id != current["observation_id"]:
                    raise ValueError("Slow decision references a stale observation")
                if (
                    isinstance(decision, PlanningDecision)
                    and decision.contract is not None
                    and decision.contract.user_question is not None
                    and self.clarification_spec() is None
                ):
                    raise ValueError("user_clarification_unavailable")
                if (
                    isinstance(decision, PlanningDecision)
                    and decision.contract is not None
                    and self.budget.config.fast_router.require_declared_capabilities
                    and not decision.contract.user_question
                    and not decision.contract.required_capabilities
                ):
                    raise ValueError("Declare the capabilities required for the next subgoal")
                if (
                    not planning
                    and decision.action == "CONTINUE"
                    and decision.contract.agent_id
                    in {spec["agent_id"] for spec in self.registry.descriptors()}
                ):
                    # A model-authored capability/tool/input mismatch is a rejected
                    # decision, not a failure of the registered runtime configuration.
                    # Resolve without dispatch so correction uses the existing bounded
                    # decision retries and shared model budget before any side effect.
                    self.registry.resolve(decision.contract)
                if decision.action == "SUCCESS" and decision.observation_id not in decision.evidence_refs:
                    # An exact reference to this observation's immutable image is
                    # the same evidence, not a reason to discard the entire task.
                    if current.get("screenshot_path") in decision.evidence_refs:
                        decision.evidence_refs.append(current["observation_id"])
                        self.journal.write(
                            "evidence_reference_normalized", self.state, cycle_id=self.cycle_id
                        )
                    else:
                        raise ValueError("SUCCESS must cite the current observation ID")
                if (pending_write := self.state.pending_write) is not None:
                    resolved = [
                        status for status in ("delivered", "not_delivered")
                        if pending_write.evidence_ref(status) in decision.evidence_refs
                    ]
                    if resolved:
                        if len(resolved) != 1 or current["observation_id"] not in decision.evidence_refs:
                            raise ValueError("Cite one delivery_ref and the current observation to resolve a write")
                        self.state.pending_write = None
                        self.journal.write(
                            "write_delivery_verified", self.state,
                            pending_write=pending_write.model_dump(mode="json"), delivery=resolved[0],
                            observation_id=current["observation_id"], verification=decision.verification,
                        )
                return decision
            except (ValidationError, ValueError) as error:
                if attempt == 2:
                    raise
                detail = (
                    json.dumps(error.errors(include_input=False, include_context=False), default=str)
                    if isinstance(error, ValidationError)
                    else str(error)
                )
                self.journal.write(
                    "decision_validation_retry",
                    self.state,
                    cycle_id=self.cycle_id,
                    attempt=attempt + 1,
                    detail=detail,
                )
                correction = Message(
                    role=Role.USER,
                    content=[
                        TextBlock(
                            text=(
                                "Your decision was rejected before execution. Correct only the decision JSON "
                                "using the supplied schema; do not invent progress or dispatch any tool. "
                                f"Validation: {detail}. Current observation_id: {current['observation_id']}. "
                                "For SUCCESS include that exact ID in evidence_refs."
                            )
                        )
                    ],
                )
                conversation.append(correction)
                messages = conversation.snapshot()
        raise AssertionError("unreachable decision recovery state")

    async def dispatch_tools(self, context, model_result, *, routed=False) -> DispatchResult:
        decision = model_result
        if decision.action == "SUCCESS":
            return DispatchResult(
                AgentTerminalDecision.finish(
                    final_answer=decision.summary,
                    metadata={"verification": decision.verification, "evidence_refs": decision.evidence_refs},
                )
            )
        if decision.action == "FAIL":
            if decision.reason == "no_subagent_available":
                return DispatchResult(
                    AgentTerminalDecision.error(
                        reason=AgentTerminalReason.CONFIGURATION_ERROR,
                        final_answer="no_subagent_available",
                        retryable=False,
                    )
                )
            return DispatchResult(
                AgentTerminalDecision.fail(
                    reason=AgentTerminalReason.MODEL_REPORTED_FAILURE,
                    final_answer=decision.summary,
                )
            )
        if isinstance(decision, PlanningDecision):
            from .fast_router import run_subgoal

            if context.metadata.get("step_budget", {}).get("remaining_round_steps", 2) <= 1 and (
                self.budget.config.subagent_steps_per_cycle is None
            ):
                raise BudgetExceeded("verification_cycle_required")
            return await run_subgoal(self, context, decision)
        contract = decision.contract
        try:
            agent = self.registry.resolve(contract)
        except ValueError as exc:
            return DispatchResult(
                AgentTerminalDecision.error(
                    reason=AgentTerminalReason.CONFIGURATION_ERROR,
                    final_answer=str(exc),
                    retryable=False,
                )
            )
        if self.state.usage.model_calls >= self.budget.config.max_model_calls:
            raise BudgetExceeded("verification_model_budget_required")
        step_budget = context.metadata.get("step_budget", {})
        fixed_steps = self.budget.config.subagent_steps_per_cycle
        last_cycle = step_budget.get("remaining_round_steps", 2) <= 1
        if last_cycle and fixed_steps is None:
            raise BudgetExceeded("verification_cycle_required")
        if contract.subgoal_id in self.state.attempted_subgoals:
            raise ValueError("subgoal_already_attempted; observe and use a new contract")
        minimum = self.budget.config.min_subagent_steps
        if not routed:
            contract.budget = contract.budget.model_copy(
                update={
                    "max_model_calls": fixed_steps or max(contract.budget.max_model_calls, minimum),
                    "max_tool_calls": fixed_steps or max(contract.budget.max_tool_calls, minimum),
                }
            )
        routing = self.state.routing if routed else None
        prior_attempts = list(routing.attempts) if routing is not None else []
        request = SubagentRequest(
            session_id=context.cursor.session_id,
            round_num=context.cursor.round_num,
            attempt_id=uuid4().hex,
            task=context.query,
            contract=contract,
            observation=self.observation_ref(),
            notes=self.memory.active_entries(context.cursor.round_num),
            history=(
                execution_history(self.cycle_history(context.cursor.round_num), prior_attempts)
                if agent.spec.retain_history
                else []
            ),
            prior_attempts=prior_attempts,
            intent=routing.decision.contract.model_copy(deep=True) if routing is not None else None,
        )

        async def observe():
            observation = await self.capture(context)
            return {
                "observation_id": observation.context.observation_metadata["observation_id"],
                "screenshot_path": observation.snapshot.clean_screenshot_path,
                "window": observation.snapshot.current_window.model_dump(mode="json"),
                "platform": observation.snapshot.platform_name,
            }

        interrupted_result = None

        async def execute(name, arguments):
            nonlocal interrupted_result
            try:
                return await agent.execute_tool(
                    name,
                    arguments,
                    request=request,
                    max_seconds=scoped.remaining_budget().max_seconds,
                )
            except asyncio.CancelledError as error:
                partial = getattr(error, "subagent_result", None)
                if (
                    isinstance(partial, SubagentResult)
                    and partial.subgoal_id == contract.subgoal_id
                    and partial.attempt_id == request.attempt_id
                ):
                    interrupted_result = partial
                    partial.usage = scoped.usage.model_copy()
                    partial.trace_ref = str(self.journal.path)
                    self.state.previous_result = partial
                    self.journal.write(getattr(error, "subagent_event", "subagent_interrupted"), self.state)
                raise

        async def infer(prompt, charge):
            return await self.infer(
                [Message(role=Role.USER, content=[TextBlock(text=prompt)])],
                charge,
                context,
                agent_path=f"subagents/{contract.agent_id}/{request.attempt_id}",
            )

        async def infer_tools(messages, tools, charge):
            from jevduo.subagents.helpers import assistant_message

            result = await self._infer_step(
                messages,
                charge,
                context,
                agent_path=f"subagents/{contract.agent_id}/{request.attempt_id}",
                tool_definitions=tools,
            )
            return assistant_message(result)

        async def cleanup(name, arguments):
            return await agent.cleanup_tool(name, arguments)

        primary_key = getattr(self.service.agent_config.llm_config, "api_key", None)
        if hasattr(primary_key, "get_secret_value"):
            primary_key = primary_key.get_secret_value()
        trajectory_context = SimpleNamespace(
            request=request,
            directory=self.store.query_dir() / "subagents" / contract.agent_id / request.attempt_id,
            metadata={
                "session_id": request.session_id,
                "round_num": request.round_num,
                "cycle_id": self.cycle_id,
                "attempt_id": request.attempt_id,
                "subgoal_id": contract.subgoal_id,
                "agent_id": contract.agent_id,
            },
            primary_api_key=primary_key,
            model_trace_path=self.store.llm_trace_log_path,
            model_agent_path=f"subagents/{contract.agent_id}/{request.attempt_id}",
        )
        with agent.open_trajectory(trajectory_context) as opened:
            if not isinstance(opened, TrajectorySession):
                raise TypeError("open_trajectory must yield a TrajectorySession")
            scoped = ScopedRuntime(
                request,
                self.budget,
                observe,
                execute,
                infer,
                cleanup,
                reserve_model_calls=2 if routed else 1,
                infer_tools=infer_tools,
                trajectory=opened.recorder,
                model_usage=ModelUsageLedger(
                    self.store.root / "model_usage.jsonl",
                    {
                        "session_id": request.session_id,
                        "round_num": request.round_num,
                        "cycle_id": self.cycle_id,
                        "attempt_id": request.attempt_id,
                        "subgoal_id": contract.subgoal_id,
                        "agent_id": contract.agent_id,
                        "purpose": "selection",
                    },
                ),
                guarded_writes=agent.spec.guarded_writes,
            )
            self.state.pending = request
            self.state.pending_usage = scoped.usage
            self.state.attempted_subgoals.append(contract.subgoal_id)
            self.journal.write(
                "dispatch_started", self.state, cycle_id=self.cycle_id,
                trajectory_sources=[source.model_dump(mode="json") for source in opened.sources],
            )

            def partial_result(error):
                partial = (
                    interrupted_result
                    or getattr(error, "subagent_result", None)
                    or getattr(error.__cause__, "subagent_result", None)
                )
                if (
                    isinstance(partial, SubagentResult)
                    and partial.subgoal_id == contract.subgoal_id
                    and partial.attempt_id == request.attempt_id
                ):
                    return partial
                return None

            cancelled = None
            try:
                async with asyncio.timeout(scoped.remaining_budget().max_seconds):
                    result = SubagentResult.model_validate(await agent.run(request, scoped))
                if result.subgoal_id != contract.subgoal_id or result.attempt_id != request.attempt_id:
                    raise ValueError("subagent_result_identity_mismatch")
            except asyncio.CancelledError as error:
                cancelled = error
                raise
            except Exception as exc:
                result = partial_result(exc) or SubagentResult(
                    subgoal_id=contract.subgoal_id,
                    attempt_id=request.attempt_id,
                    outcome="failed",
                    exit_reason=type(exc).__name__,
                    summary=str(exc),
                )
                if (
                    routed
                    and isinstance(exc, BudgetExceeded)
                    and str(exc)
                    in {
                        "subgoal_model_calls_limit",
                        "subgoal_tool_calls_limit",
                    }
                ):
                    result.outcome, result.exit_reason = "yielded", str(exc)
            finally:
                abandoned_operations = await scoped.close()
                if cancelled is not None:
                    partial = partial_result(cancelled)
                    if partial is not None:
                        partial = partial.model_copy(deep=True)
                        partial.usage = scoped.usage.model_copy()
                        partial.last_observation = scoped.last_observation
                        partial.trace_ref = str(self.journal.path)
                        self.state.previous_result = partial
                        if routing is None:
                            self.state.interrupted_cycles.setdefault(context.cursor.session_step, []).append(
                                CycleRecord(
                                    cycle_id=self.cycle_id,
                                    synthetic=True,
                                    observation_id=decision.observation_id,
                                    decision=decision,
                                    subagent_result=partial,
                                    usage=self.state.usage.model_copy(),
                                    exit_reason="cancelled",
                                )
                            )
                    with suppress(Exception):
                        self.journal.write("dispatch_cancelled", self.state, cycle_id=self.cycle_id)
            if abandoned_operations:
                result.outcome, result.exit_reason = "yielded", "background_operations_cancelled"
            result.usage = scoped.usage.model_copy()
            result.last_observation = scoped.last_observation
            result.trace_ref = str(self.journal.path)
            self.state.previous_result, self.state.pending = result, None
            self.state.pending_usage = Usage()
            if routing is not None:
                routing.attempts.append(SubgoalAttempt(contract=contract, result=result))
            self.journal.write("dispatch_finished", self.state, cycle_id=self.cycle_id)
            if routing is not None:
                return DispatchResult(AgentTerminalDecision.continue_(), result)
            return await self.finish_dispatch(context, decision, result)

    async def finish_dispatch(self, context, decision, result):
        last_cycle = context.metadata.get("step_budget", {}).get("remaining_round_steps", 2) <= 1
        if self.budget.config.subagent_steps_per_cycle is not None and last_cycle:
            # Verify within this transaction: twenty cycles can actually dispatch
            # twenty subgoals, without a hidden twenty-first action cycle.
            self.observation = await self.capture(context)
            attempts = self.state.routing.attempts if isinstance(decision, PlanningDecision) else []
            messages = self.project(
                context,
                final_cycle=CycleRecord(
                    cycle_id=self.cycle_id,
                    observation_id=decision.observation_id,
                    decision=decision,
                    subagent_result=result,
                    usage=self.state.usage.model_copy(),
                    attempts=attempts,
                ),
            )
            verification = await self.run_model_step(replace(context, prompt=messages))
            self.journal.write(
                "final_verification",
                self.state,
                cycle_id=self.cycle_id,
                decision=verification.model_dump(mode="json"),
            )
            if verification.action == "CONTINUE":
                terminal = AgentTerminalDecision.fail(
                    reason=AgentTerminalReason.BUDGET_EXHAUSTED,
                    final_answer="cycle_limit_after_final_verification",
                    metadata={"unverified": True},
                )
            else:
                terminal = (await self.dispatch_tools(context, verification)).terminal
            return DispatchResult(terminal, result, verification)
        return DispatchResult(AgentTerminalDecision.continue_(), result)

    def build_result(self, context, decision, dispatched):
        terminal = dispatched.terminal
        routing = self.state.routing
        current_routing = routing is not None and routing.cycle_id == self.cycle_id
        if decision is None and current_routing:
            decision = routing.decision
        record = CycleRecord(
            cycle_id=self.cycle_id,
            observation_id=decision.observation_id
            if decision
            else self.observation_ref().get("observation_id", ""),
            decision=decision,
            final_verification=dispatched.verification,
            subagent_result=dispatched.result,
            usage=self.state.usage.model_copy(),
            exit_reason=terminal.reason.value,
            attempts=routing.attempts if current_routing else [],
            routing=routing.decisions if current_routing else [],
        )
        snapshot = self.observation.snapshot if self.observation else self.coordinator.state.latest_snapshot
        return StepLogRecord(
            session_id=context.cursor.session_id,
            round_num=context.cursor.round_num,
            session_step=context.cursor.session_step,
            round_step=context.cursor.round_step,
            status=TaskStatus(terminal.action.value),
            request=context.query,
            result=terminal.final_answer,
            assistant_text=decision.summary if decision else terminal.final_answer,
            terminal_decision={
                **terminal.to_json(),
                "metadata": {
                    **terminal.metadata,
                    "step_unit": "orchestration_cycle",
                    "usage": record.usage.model_dump(),
                },
            },
            current_window=snapshot.current_window,
            platform_name=snapshot.platform_name,
            clean_screenshot_path=snapshot.clean_screenshot_path,
            llm_trace_path=str(self.store.llm_trace_log_path),
            orchestration=record,
        )

    async def persist_step(self, context, result):
        self.state.terminal = result.status != TaskStatus.CONTINUE
        await self.service.step_persister.persist_step(
            step_log=result,
            snapshot=self.observation.snapshot
            if self.observation
            else self.coordinator.state.latest_snapshot,
            duration_ms=0,
            terminal_summary=result.result,
            advance_counters=False,
            save_state=False,
        )
        # SQLite notes must not become durable before their source cycle.
        with self.store.step_log_path.open("rb") as committed_step:
            os.fsync(committed_step.fileno())
        notes = result.orchestration.decision.notes if result.orchestration.decision else []
        self.memory.record_notes(
            notes,
            round_num=context.cursor.round_num,
            session_step=context.cursor.session_step,
            source=result.orchestration.cycle_id,
        )
        self.journal.write("cycle_persisted", self.state, cycle_id=self.cycle_id)

    async def project_terminal(self, context):
        # Budget exhaustion rewrites the last cycle; it never dispatches another agent.
        steps = list(context.steps) or [
            step for step in self.coordinator.state.step_logs if step.round_num == self.state.round_num
        ]
        if not steps:
            if context.cursor is None:
                return None
            self.cycle_id = uuid4().hex
            step_context = AgentRuntimeStepContext(cursor=context.cursor, query=context.query)
            step = self.build_result(step_context, None, DispatchResult(context.decision))
            assert step.orchestration is not None
            step.orchestration.synthetic = True
            await self.persist_step(step_context, step)
            await self.service.state_store.save(self.coordinator.state)
            return AgentRuntimeTerminalProjection(step)
        step = steps[-1].model_copy(deep=True)
        step.status, step.result = TaskStatus.FAIL, context.decision.final_answer
        step.terminal_decision = {
            **context.decision.to_json(),
            "metadata": {
                **context.decision.metadata,
                "step_unit": "orchestration_cycle",
                "unverified": True,
                "usage": self.state.usage.model_dump(),
            },
        }
        self.coordinator.state.step_logs[-1] = step
        if step.orchestration is not None:
            step.orchestration.exit_reason = context.decision.reason.value
        self.state.terminal = True
        await self.service.step_persister.rewrite_step_logs_after_terminal_metadata(
            session_id=step.session_id,
            session_step=step.session_step,
        )
        self.journal.write("cycle_limit", self.state)
        await self.service.state_store.save(self.coordinator.state)
        return AgentRuntimeTerminalProjection(step)
