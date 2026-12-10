"""Clarification through the injected official user capability only."""

import asyncio
import json

from cua_contracts.tools import call
from pydantic import Field

from jevduo.subagents.protocol import BaseSubagent, ContractModel, SubagentResult, SubagentSpec


class Question(ContractModel):
    question: str = Field(min_length=1, max_length=16000)


class UserClarificationSubagent(BaseSubagent):
    spec = SubagentSpec(
        agent_id="user",
        role="clarification",
        description=(
            "USER CLARIFICATION SERVICE, not a GUI executor. Ask the task's configured official simulated "
            "user when essential user information, corrected documents, or a decision is missing. "
            "Use before declaring failure for missing information that only the user can supply. "
            "Set allowed_tools=[ask_user], agent_input={question: the exact question}. "
            "It returns the user's real answer using the benchmark's original user-simulation implementation; "
            "it cannot execute GUI actions or complete the task. Do not ask unchanged questions repeatedly. "
            "An answer does not authorize replay of an unresolved write. Continue GUI work with gui_jev "
            "or the bounded general fallback after receiving the answer."
        ),
        capabilities=("user_clarification",),
        required_tools=("ask_user",),
        input_model=Question,
        bind_input=lambda intent: {"question": intent.user_question},
    )

    async def run(self, request, runtime):
        arguments = Question.model_validate(request.contract.agent_input).model_dump()
        reply = await runtime.execute("ask_user", arguments, sensitive=True, readonly=True)
        return SubagentResult(
            subgoal_id=request.contract.subgoal_id,
            attempt_id=request.attempt_id,
            outcome="achieved",
            exit_reason="user_answered",
            summary=json.dumps(
                {"question": arguments["question"], "answer": reply["answer"]}, ensure_ascii=False
            ),
            evidence_refs=[request.observation["observation_id"]],
        )

    def __init__(self, descriptor):
        self.descriptor = descriptor

    async def ask(self, arguments, *, request, max_seconds=180):
        if max_seconds <= 0:
            raise TimeoutError("User question expired before dispatch")
        task = asyncio.create_task(
            asyncio.to_thread(
                call,
                self.descriptor,
                "ask_user",
                Question.model_validate(arguments).model_dump(),
                timeout=min(180, max_seconds),
            )
        )
        try:
            reply = await asyncio.shield(task)
        except asyncio.CancelledError:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
            raise
        if reply["status"] != "ok":
            raise RuntimeError(reply.get("error") or "Official user service failed")
        return reply["result"]

    async def execute_tool(self, name, arguments, *, max_seconds, request):
        if name != "ask_user":
            raise ValueError("unknown_user_interaction_tool")
        return await self.ask(arguments, request=request, max_seconds=max_seconds)
