"""Non-text screenshot GUI executor plugin."""

from jevduo.subagents.protocol import BaseSubagentPlugin

from .config import GuiSubagentConfig


class GuiPlugin(BaseSubagentPlugin):
    name = "gui"
    config_model = GuiSubagentConfig

    def build(self, config, ctx):
        from .subagent import GuiSubagent

        return GuiSubagent(config, ctx.desktop)


plugin = GuiPlugin()
