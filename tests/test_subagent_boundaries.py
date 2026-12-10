"""Static boundaries for plugin independence and the shared choice backend."""

import ast
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"
PUBLIC = {"protocol", "registry", "helpers"}


class SubagentBoundariesTest(unittest.TestCase):
    def test_loading_core_config_does_not_load_concrete_plugin_configs(self):
        import subprocess
        import sys

        code = (
            "import sys; from jevduo.core.config_base import OrchestrationConfig; "
            "assert not any(n.startswith(('jevduo.subagents.gui_jev', 'jevduo.subagents.general', "
            "'jevduo.subagents.gui')) "
            "for n in sys.modules); "
            "assert OrchestrationConfig().subagents == {}"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_no_concrete_plugin_imports_from_core_or_sibling_plugins(self):
        failures = []
        for path in (ROOT / "jevduo").rglob("*.py"):
            module = ".".join(path.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
            package = module if path.name == "__init__.py" else module.rpartition(".")[0]
            owner = module.split(".")
            for node in ast.walk(ast.parse(path.read_text())):
                names = []
                if isinstance(node, ast.ImportFrom):
                    name = (
                        importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                        if node.level
                        else node.module or ""
                    )
                    names = [name, *[name + "." + alias.name for alias in node.names]]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                for name in names:
                    parts = name.split(".")
                    if name == "jev_desktop" or name.startswith("jev_desktop."):
                        failures.append((module, node.lineno, name))
                    if parts[:2] != ["jevduo", "subagents"]:
                        continue
                    if len(parts) < 3 or parts[2] in PUBLIC:
                        continue
                    if owner[1] in {"choice_model", "agents", "execution", "agentkit", "core"}:
                        failures.append((module, node.lineno, name))
                    if (
                        owner[1] == "subagents"
                        and len(owner) > 2
                        and owner[2] not in PUBLIC
                        and parts[2] != owner[2]
                    ):
                        failures.append((module, node.lineno, name))
        self.assertEqual(failures, [])

    def test_harness_source_and_tests_do_not_import_environment_or_runner(self):
        forbidden = {"jevduo_infra", "osworld21_env", "rjob_runner", "cua_harness_adapters"}
        failures = []
        for directory in (ROOT, ROOT.parent / "tests"):
            for path in directory.rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.Import):
                        names = [item.name for item in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        names = [node.module or ""]
                    else:
                        continue
                    failures.extend(
                        (str(path), node.lineno, name) for name in names if name.split(".")[0] in forbidden
                    )
        self.assertEqual(failures, [])

    def test_public_barrels_are_lazy_and_all_exports_resolve(self):
        import subprocess
        import sys
        code = (
            "import sys; import jevduo.core as core; import jevduo.agentkit as kit; "
            "assert 'jevduo.core.config' not in sys.modules; "
            "assert 'jevduo.agentkit.model_step' not in sys.modules; "
            "[getattr(module, name) for module in (core, kit) for name in module.__all__]"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
