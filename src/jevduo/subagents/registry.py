"""Explicit plugin assembly and validated tool dispatch registration."""

from __future__ import annotations

from dataclasses import dataclass, field

from jevduo.core.json_types import JsonObject

from .protocol import BaseSubagent, Subagent, SubagentSpec, SubgoalContract


@dataclass
class SubagentRegistry:
    """Explicit registration only; production starts with an empty pool."""

    _agents: dict[str, Subagent] = field(default_factory=dict, init=False)

    def register(self, agent: Subagent) -> None:
        import inspect

        spec = agent.spec
        if (
            not spec.agent_id.strip()
            or spec.protocol_version != 1
            or not inspect.iscoroutinefunction(agent.run)
        ):
            raise ValueError("Subagent requires an ID, protocol version 1 and async run")
        if spec.agent_id in self._agents:
            raise ValueError(f"Duplicate subagent: {spec.agent_id}")
        if spec.role not in {"executor", "clarification"}:
            raise ValueError("Unknown subagent role")
        handler = getattr(type(agent), "execute_tool", None)
        if (spec.required_tools or spec.optional_tools) and handler in {None, BaseSubagent.execute_tool}:
            raise ValueError("Subagents declaring tools must override execute_tool")
        self._agents[spec.agent_id] = agent

    def descriptors(self) -> list[JsonObject]:
        return [agent.spec.descriptor() for agent in self._agents.values()]

    def specs(self) -> list[SubagentSpec]:
        return [agent.spec for agent in self._agents.values()]

    def resolve(self, contract: SubgoalContract) -> Subagent:
        if contract.agent_id not in self._agents:
            raise ValueError("no_subagent_available")
        agent = self._agents[contract.agent_id]
        if not set(agent.spec.required_tools) <= set(contract.allowed_tools):
            raise ValueError("subagent_tool_mismatch")
        agent.spec.input_model.model_validate(contract.agent_input)
        if not set(contract.required_capabilities) <= set(agent.spec.capabilities_for(contract)):
            raise ValueError("subagent_capability_mismatch")
        return agent

    def register_configured(self, config, desktop):
        from types import SimpleNamespace

        from jevduo.execution.tool_api import descriptor
        from jevduo.subagents import BUILTIN_PLUGINS

        unknown = set(config.subagents) - {plugin.name for plugin in BUILTIN_PLUGINS}
        if unknown:
            raise ValueError(f"Unknown subagents: {sorted(unknown)}")
        ctx = SimpleNamespace(desktop=desktop, tool_api=descriptor())
        for plugin in BUILTIN_PLUGINS:
            values = config.subagent_config(plugin.name)
            parsed = plugin.config_model.model_validate(values)
            if plugin.name not in self._agents and plugin.is_enabled(parsed, ctx):
                self.register(plugin.build(parsed, ctx))
        if not ctx.tool_api:
            import os

            if os.environ.get("JEVDUO_USER_SIMULATOR_SPEC"):
                raise ValueError(
                    "Use the injected ask_user capability; private benchmark runtime specs are unsupported"
                )


def plugin_configs(harness):
    """Read only namespaced plugin settings without mutating the config."""
    from jevduo.subagents import BUILTIN_PLUGINS

    orchestration = harness.get("orchestration", {})
    configured = orchestration.get("subagents", {})
    known = {plugin.name for plugin in BUILTIN_PLUGINS}
    if set(configured) - known:
        raise ValueError(f"Unknown subagents: {sorted(set(configured) - known)}")
    removed = known.intersection(orchestration)
    if removed:
        raise ValueError(f"Move removed top-level plugin keys to orchestration.subagents: {sorted(removed)}")
    for plugin in BUILTIN_PLUGINS:
        yield plugin, configured.get(plugin.name, {})


def model_budget(config):
    """Let plugins preserve their model-visible budget fields, independently of input syntax."""
    values = config.model_dump(exclude={"subagents"})
    nested = dict(config.subagents)
    for plugin, raw in plugin_configs({"orchestration": {"subagents": config.subagents}}):
        parsed = plugin.config_model.model_validate(raw)
        if plugin.budget_key is not None:
            if plugin.budget_key in values:
                raise ValueError(f"Duplicate model budget field: {plugin.budget_key}")
            values[plugin.budget_key] = parsed.model_dump()
            nested.pop(plugin.name, None)
        elif not getattr(parsed, "enabled", True):
            nested.pop(plugin.name, None)
        elif plugin.name in nested:
            nested[plugin.name] = parsed.model_dump()
    if nested:
        values["subagents"] = nested
    return values


def prepare_models(harness, *, registry=None, credentials=None, model_endpoint=None):
    from copy import deepcopy

    harness, credentials = deepcopy(harness), dict(credentials or {})
    exported = {}
    for plugin, values in list(plugin_configs(harness)):
        updated, credentials, roles = plugin.prepare_models(
            values, registry=registry, credentials=credentials, model_endpoint=model_endpoint
        )
        orchestration = harness.get("orchestration", {})
        if plugin.name in orchestration.get("subagents", {}):
            orchestration["subagents"][plugin.name] = updated
        exported.update(roles)
    return harness, credentials, exported


def prepare_desktop(harness, desktop):
    from copy import deepcopy

    harness = deepcopy(harness)
    for plugin, values in list(plugin_configs(harness)):
        updated = plugin.prepare_desktop(values, desktop)
        orchestration = harness.get("orchestration", {})
        if plugin.name in orchestration.get("subagents", {}):
            orchestration["subagents"][plugin.name] = updated
    return harness


def desktop_tools(harness):
    return list(
        dict.fromkeys(
            tool for plugin, values in plugin_configs(harness) for tool in plugin.desktop_tools(values)
        )
    )
