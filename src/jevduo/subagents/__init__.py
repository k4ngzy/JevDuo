"""Public subagent protocol and the explicit built-in plugin list."""

_PROTOCOL_EXPORTS = (
    "BaseSubagent",
    "BaseSubagentPlugin",
    "Subagent",
    "SubagentPlugin",
    "SubagentRequest",
    "SubagentResult",
    "SubagentRuntime",
    "SubagentSpec",
    "TrajectorySession",
    "TrajectorySource",
)
__all__ = [*_PROTOCOL_EXPORTS, "BUILTIN_PLUGINS"]


def __getattr__(name):
    if name in _PROTOCOL_EXPORTS:
        from . import protocol

        value = getattr(protocol, name)
        globals()[name] = value
        return value
    if name == "BUILTIN_PLUGINS":
        from .general import plugin as general
        from .gui import plugin as gui
        from .gui_jev import plugin as gui_jev
        from .user import plugin as user

        value = (general, gui, gui_jev, user)
        globals()[name] = value
        return value
    raise AttributeError(name)
