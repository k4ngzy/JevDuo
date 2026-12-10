"""Small, serializable contracts shared by the orchestrator and plugins."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self

from nexau.core.messages import Message
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from jevduo.core.json_types import JsonObject


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Usage(ContractModel):
    model_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    cleanup_tool_calls: int = Field(default=0, ge=0)


class SubgoalBudget(ContractModel):
    max_model_calls: int = Field(ge=0)
    max_tool_calls: int = Field(ge=0)
    max_seconds: float = Field(gt=0, allow_inf_nan=False)


class SubgoalContract(ContractModel):
    subgoal_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    success_criteria: list[str] = Field(min_length=1)
    constraints: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)
    budget: SubgoalBudget
    agent_input: JsonObject = Field(default_factory=dict)


class SubgoalIntent(ContractModel):
    subgoal_id: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    success_criteria: list[str] = Field(min_length=1)
    constraints: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)
    budget: SubgoalBudget
    application: str | None = None
    text: list[str] | None = None
    user_question: str | None = Field(default=None, min_length=1, max_length=16000, pattern=r"\S")


class Note(ContractModel):
    key: str = Field(min_length=1)
    text: str = Field(min_length=1)


class SubagentResult(ContractModel):
    subgoal_id: str
    attempt_id: str
    outcome: Literal["achieved", "yielded", "blocked", "failed"]
    exit_reason: str
    summary: str
    evidence_refs: list[str] = Field(default_factory=list)
    criterion_claims: list[str] = Field(default_factory=list)
    trace_ref: str = ""
    last_observation: JsonObject = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)
    proposed_notes: list[Note] = Field(default_factory=list)


class SlowDecision(ContractModel):
    action: Literal["SUCCESS", "FAIL", "CONTINUE"]
    reason: str = ""
    summary: str = Field(min_length=1)
    observation_id: str = Field(min_length=1)
    verification: str = Field(min_length=1)
    evidence_refs: list[str] = Field(default_factory=list)
    contract: SubgoalContract | None = None
    notes: list[Note] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        if (self.action == "CONTINUE") != (self.contract is not None):
            raise ValueError("Only CONTINUE must include a subgoal contract")
        if self.action == "SUCCESS" and not self.evidence_refs:
            raise ValueError("SUCCESS requires observation evidence")
        return self


class PlanningDecision(SlowDecision):
    contract: SubgoalIntent | None = None


class RouteDecision(ContractModel):
    observation_id: str
    action: Literal["dispatch", "return_to_slow"]
    agent_id: str | None = None
    reason: str
    signals: JsonObject = Field(default_factory=dict)


class SubgoalAttempt(ContractModel):
    contract: SubgoalContract
    result: SubagentResult


class RoutingState(ContractModel):
    cycle_id: str
    decision: PlanningDecision
    started_at: float
    usage_start: Usage
    attempts: list[SubgoalAttempt] = Field(default_factory=list)
    decisions: list[RouteDecision] = Field(default_factory=list)


class SubagentRequest(ContractModel):
    session_id: str
    round_num: int
    attempt_id: str
    task: str
    contract: SubgoalContract
    observation: JsonObject
    notes: list[dict[str, str]] = Field(default_factory=list)
    history: list[JsonObject] = Field(default_factory=list)
    prior_attempts: list[SubgoalAttempt] = Field(default_factory=list)
    intent: SubgoalIntent | None = None


class CycleRecord(ContractModel):
    cycle_id: str
    synthetic: bool = False
    observation_id: str = ""
    decision: SlowDecision | PlanningDecision | None = None
    final_verification: SlowDecision | PlanningDecision | None = None
    subagent_result: SubagentResult | None = None
    usage: Usage = Field(default_factory=Usage)
    exit_reason: str = ""
    attempts: list[SubgoalAttempt] = Field(default_factory=list)
    routing: list[RouteDecision] = Field(default_factory=list)


class PendingWrite(ContractModel):
    attempt_id: str
    tool_call_id: str
    tool_name: str

    def evidence_ref(self, delivery: str) -> str:
        return f"{delivery}:{self.attempt_id}:{self.tool_call_id}"


class OrchestrationState(ContractModel):
    round_num: int
    started_at: float
    usage: Usage = Field(default_factory=Usage)
    pending: SubagentRequest | None = None
    pending_usage: Usage = Field(default_factory=Usage)
    previous_result: SubagentResult | None = None
    pending_write: PendingWrite | None = None
    # Cancelled attempts precede the next completed cycle at this session step.
    interrupted_cycles: dict[int, list[CycleRecord]] = Field(default_factory=dict)
    attempted_subgoals: list[str] = Field(default_factory=list)
    terminal: bool = False
    routing: RoutingState | None = None


class SlowContext(ContractModel):
    task: str
    observation: JsonObject
    history: list[CycleRecord]
    notes: list[dict[str, str]]
    previous_result: SubagentResult | None
    usage: Usage
    budget: JsonObject
    seconds_left: float
    available_subagents: list[JsonObject]


class InputTextSlot(ContractModel):
    slot_id: StrictInt = Field(ge=0)
    replace: StrictBool = Field(
        default=False,
        description="If true, select all (Ctrl+A) and delete existing field content before pasting.",
    )
    press_enter: StrictBool = Field(
        default=False,
        description="If true, press Enter immediately after pasting the slot text.",
    )


class Wait(ContractModel):
    seconds: StrictInt = Field(default=1, ge=1, le=60)


ScreenExtent = Annotated[StrictInt, Field(ge=1)]


class CoordinateProjection(ContractModel):
    coordinate_type: Literal["relative", "qwen25"]
    screen_size: tuple[ScreenExtent, ScreenExtent]


class SubagentRuntime(Protocol):
    """The sole effectful interface supplied to a trusted plugin.

    execute targets the current task environment, including any terminal tools.
    Empty allowed_tools permits no tools. Cancellation propagates to the caller.
    """

    async def observe(self) -> JsonObject: ...
    async def observe_for_trajectory(self) -> JsonObject: ...
    async def execute(
        self,
        tool_name: str,
        arguments: JsonObject,
        *,
        sensitive: bool = False,
        readonly: bool = False,
        tool_call_id: str | None = None,
        coordinate_projection: CoordinateProjection | None = None,
    ) -> JsonObject: ...
    async def infer(self, prompt: str) -> str: ...
    async def infer_messages(self, messages: list[Message]) -> Message: ...
    async def infer_tools(self, messages: list[Message], tools: list[JsonObject]) -> Message: ...
    async def call_model(self, name: str, call: Callable[[], Awaitable[JsonObject]]) -> JsonObject: ...
    async def cleanup(self, tool_name: str, arguments: JsonObject) -> JsonObject: ...
    def remaining_budget(self) -> SubgoalBudget: ...


@dataclass(frozen=True)
class SubagentSpec:
    agent_id: str
    description: str
    capabilities: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    input_model: type[BaseModel] = ContractModel
    protocol_version: int = 1
    optional_tools: tuple[str, ...] = ()
    bind_input: Callable[[SubgoalIntent], JsonObject] = lambda _intent: {}
    role: Literal["executor", "clarification"] = "executor"
    model_purpose: str = "tools"
    retain_history: bool = True
    guarded_writes: tuple[str, ...] = ()
    capability_tools: tuple[tuple[str, str], ...] = ()
    capability_inputs: tuple[tuple[str, str], ...] = ()

    def capabilities_for(self, contract: SubgoalContract) -> tuple[str, ...]:
        """Project capabilities through the tools and inputs actually bound for an attempt."""
        available = set(contract.allowed_tools)
        required_tools = dict(self.capability_tools)
        required_inputs = dict(self.capability_inputs)
        return tuple(
            capability
            for capability in self.capabilities
            if (
                required_tools.get(capability) is None
                or required_tools[capability] in available
            )
            and (
                required_inputs.get(capability) is None
                or bool(contract.agent_input.get(required_inputs[capability]))
            )
        )

    def descriptor(self) -> JsonObject:
        return {
            "agent_id": self.agent_id,
            "description": self.description,
            "capabilities": list(self.capabilities),
            "required_tools": list(self.required_tools),
            "protocol_version": self.protocol_version,
            "input_schema": self.input_model.model_json_schema(),
        }


class Subagent(Protocol):
    spec: SubagentSpec

    async def run(self, request: SubagentRequest, runtime: SubagentRuntime) -> SubagentResult: ...

    def open_trajectory(self, ctx) -> AbstractContextManager[TrajectorySession]: ...


class TrajectorySource(ContractModel):
    """Explicit artifact location and shared decoder; never selected by agent name."""

    format: Literal["events-v1", "model-observations-v1"]
    path: str = Field(min_length=1)
    agent_path: str | None = None
    teacher_eligible: bool = False

    @model_validator(mode="after")
    def require_model_selector(self) -> Self:
        if self.format == "model-observations-v1" and not self.agent_path:
            raise ValueError("Model observation sources require an explicit agent_path")
        return self


@dataclass(frozen=True)
class TrajectorySession:
    """Recorder lifetime and declared sources returned by open_trajectory."""

    recorder: object | None = None
    sources: tuple[TrajectorySource, ...] = ()


class BaseSubagent:
    """Trusted plugin defaults; effects still pass through the scoped runtime."""

    teacher_eligible = False

    async def execute_tool(self, name, arguments, *, max_seconds, request):
        raise ValueError(f"tool_not_handled:{name}")

    async def cleanup_tool(self, name, arguments):
        raise ValueError("no_cleanup_handler")

    def open_trajectory(self, ctx) -> AbstractContextManager[TrajectorySession]:
        from contextlib import nullcontext

        sources = ()
        if getattr(ctx, "model_trace_path", None) is not None:
            sources = (TrajectorySource(
                format="model-observations-v1",
                path=str(Path(ctx.model_trace_path)),
                agent_path=ctx.model_agent_path,
                teacher_eligible=self.teacher_eligible,
            ),)
        return nullcontext(TrajectorySession(sources=sources))

    async def probe_observation(self, charge_tool, *, max_seconds):
        return None


class BaseSubagentPlugin:
    """Configuration and preparation hooks, independent of any benchmark."""

    name: str
    config_model: type[BaseModel]
    # Presentation only: this does not enable top-level configuration input.
    budget_key: str | None = None

    def is_enabled(self, config, ctx):
        return bool(getattr(config, "enabled", False))

    def build(self, config, ctx):
        raise NotImplementedError

    def desktop_tools(self, config):
        return ()

    def prepare_desktop(self, config, desktop):
        return config

    def prepare_models(self, config, *, registry, credentials, model_endpoint):
        return config, credentials, {}


class SubagentPlugin(Protocol):
    name: str
    config_model: type[BaseModel]

    def is_enabled(self, config, ctx) -> bool: ...
    def build(self, config, ctx) -> Subagent: ...
    def desktop_tools(self, config: dict) -> tuple[str, ...]: ...
    def prepare_desktop(self, config: dict, desktop: dict) -> dict: ...
    def prepare_models(self, config: dict, *, registry, credentials: dict, model_endpoint): ...
