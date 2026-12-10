"""Single-delivery GUI and controlled text-slot execution in the current OSWorld VM."""

from __future__ import annotations

import asyncio
import json
import textwrap
from typing import Literal

import httpx
from pydantic import Field

from jevduo.core.config import DesktopPolicyConfig
from jevduo.execution.tool_api import delivery_error_details, descriptor
from jevduo.execution.tool_api import execute as execute_tool
from jevduo.subagents.helpers import GUI_METHODS as GENERAL_GUI_METHODS
from jevduo.subagents.helpers import validate_non_text_gui_code
from jevduo.subagents.protocol import ContractModel, InputTextSlot, Wait


class GuiActionNotSent(ValueError):
    """The action was rejected before any guest dispatch."""


class GuiCode(ContractModel):
    code: str = Field(min_length=1, max_length=32768)


class Finish(ContractModel):
    status: Literal["success", "failure"]
    answer: str = Field(min_length=1)


class Screenshot(ContractModel):
    pass


TOOL_MODELS = {
    "execute_pyautogui_code": (
        GuiCode,
        "Execute non-text, straight-line PyAutoGUI calls using absolute screenshot pixels. "
        "Use pointer/scroll actions and allowlisted non-text keyboard controls with literal arguments. "
        "Text APIs, clipboard, character keys and paste are disabled.",
    ),
    "input_text_slot": (
        InputTextSlot,
        "Paste the exact read-only text identified by slot_id into the currently focused field. "
        "Never supply text in the arguments; slot_id selects authoritative text from the request.",
    ),
    "take_screenshot": (Screenshot, "Observe the current task desktop without changing it."),
    "wait_for_state": (Wait, "Wait briefly without interacting with the desktop."),
    "finish_task": (
        Finish,
        "Return a subgoal completion claim or failure to the parent for fresh verification.",
    ),
}

GUI_METHODS = GENERAL_GUI_METHODS - {"write", "typewrite"}
GUI_WRITE_TOOLS = ("execute_pyautogui_code", "input_text_slot")


# The guest wrapper kills the whole process group on timeout and bounds output.
_WRAPPER = textwrap.dedent("""\
    import json, os, signal, subprocess, sys, tempfile
    spec = json.loads(sys.argv[1])
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        process = subprocess.Popen(spec['argv'], cwd=spec['cwd'], stdout=out, stderr=err,
                                   start_new_session=True)
        timed_out = False
        try:
            process.wait(timeout=spec['timeout'])
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        def read(stream):
            size = stream.tell()
            stream.seek(0)
            return stream.read(32768).decode('utf-8', errors='replace'), size > 32768
        stdout, stdout_truncated = read(out)
        stderr, stderr_truncated = read(err)
        print(json.dumps(dict(stdout=stdout, stderr=stderr, returncode=process.returncode,
                              timed_out=timed_out, stdout_truncated=stdout_truncated,
                              stderr_truncated=stderr_truncated)))
    """)


_INPUT_TEXT_SLOT = textwrap.dedent("""\
    import json, subprocess, sys, time
    import pyautogui
    exact_text = json.loads(sys.argv[1])
    options = json.loads(sys.argv[2])
    try:
        import pyperclip
        pyperclip.copy(exact_text)
        if pyperclip.paste() != exact_text:
            raise RuntimeError('clipboard readback mismatch')
    except Exception:
        encoded = exact_text.encode('utf-8')
        subprocess.run(['xclip', '-selection', 'clipboard'], input=encoded, check=True)
        confirmed = subprocess.run(['xclip', '-selection', 'clipboard', '-out'],
                                   capture_output=True, check=True)
        if confirmed.stdout != encoded:
            raise RuntimeError('clipboard readback mismatch')
    if options['replace']:
        pyautogui.hotkey('ctrl', 'a')
        time.sleep(0.05)
        pyautogui.press('backspace')
        time.sleep(0.05)
    time.sleep(0.05)
    pyautogui.hotkey('ctrl', 'v')
    time.sleep(0.1)
    if options['press_enter']:
        pyautogui.press('enter')
        time.sleep(0.05)
    """)


class GuiEnvironment:
    def __init__(self, desktop: DesktopPolicyConfig, *, atomic_actions: bool = True):
        if desktop.backend != "osworld":
            raise ValueError("gui currently requires desktop.backend=osworld")
        self.endpoint = f"http://{desktop.osworld.vm_ip}:{desktop.osworld.server_port}/execute"
        self.atomic_actions = atomic_actions

    async def execute(
        self,
        name: str,
        arguments: dict,
        *,
        max_seconds: float = 100,
        resolved_text: str | None = None,
    ) -> dict:
        if name == "wait_for_state":
            await asyncio.sleep(Wait.model_validate(arguments).seconds)
            return {"ok": True, "waited": True}
        if name == "execute_pyautogui_code":
            try:
                code = GuiCode.model_validate(arguments).code
                validate_non_text_gui_code(code, atomic=self.atomic_actions)
            except (ValueError, SyntaxError) as error:
                raise GuiActionNotSent(str(error)) from error
            argv = ["python3", "-c", "import pyautogui, time\n" + code]
        elif name == "input_text_slot":
            slot = InputTextSlot.model_validate(arguments)
            if resolved_text is None:
                raise ValueError("resolved_text is required for input_text_slot")
            argv = [
                "python3",
                "-c",
                _INPUT_TEXT_SLOT,
                json.dumps(resolved_text, ensure_ascii=False),
                json.dumps({"replace": slot.replace, "press_enter": slot.press_enter}),
            ]
        else:
            raise ValueError("unknown_gui_tool")
        if max_seconds <= 1:
            raise GuiActionNotSent("Insufficient time to execute and collect a guest result")
        timeout = min(30, max_seconds - 1)
        spec = {"argv": argv, "cwd": "/home/user", "timeout": timeout}
        task = asyncio.create_task(
            self._post(
                spec,
                min(timeout + 5, max_seconds),
                unsafe_on_error=name in GUI_WRITE_TOOLS,
            )
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError as error:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
            error.gui_delivery_result = task.result()
            raise

    async def _post(self, spec: dict, timeout: float, *, unsafe_on_error: bool = False) -> dict:
        try:
            if descriptor() is not None:
                envelope = await execute_tool(["python3", "-c", _WRAPPER, json.dumps(spec)], timeout=timeout)
            else:
                async with (
                    asyncio.timeout(timeout),
                    httpx.AsyncClient(trust_env=False, follow_redirects=False) as client,
                ):
                    response = await client.post(
                        self.endpoint,
                        json={"command": ["python3", "-c", _WRAPPER, json.dumps(spec)], "shell": False},
                        timeout=timeout,
                    )
                    response.raise_for_status()
                envelope = response.json()
            if not isinstance(envelope, dict) or type(envelope.get("returncode")) is not int:
                raise ValueError("invalid guest execution envelope")
            if envelope["returncode"] != 0:
                raise ValueError("guest execution wrapper failed")
            result = json.loads(envelope["output"])
            if not isinstance(result, dict) or (
                type(result.get("returncode")) is not int
                or type(result.get("timed_out")) is not bool
                or not isinstance(result.get("stdout"), str)
                or not isinstance(result.get("stderr"), str)
            ):
                raise ValueError("invalid guest execution result")
            return {
                **result,
                "ok": result["returncode"] == 0 and not result["timed_out"],
                "delivery": "confirmed",
                "unsafe_to_replay": result["timed_out"] or (unsafe_on_error and result["returncode"] != 0),
            }
        except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            await asyncio.sleep(spec["timeout"] + 1)
            return {
                "ok": False,
                "delivery": "unknown",
                "unsafe_to_replay": True,
                "error_message": str(error)[:2000],
                **delivery_error_details(error),
                "error": "REMOTE_EXECUTION_UNCONFIRMED",
            }


__all__ = [
    "GUI_METHODS",
    "GuiEnvironment",
    "InputTextSlot",
    "TOOL_MODELS",
    "validate_non_text_gui_code",
]
