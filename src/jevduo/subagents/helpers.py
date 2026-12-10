"""Native tool inference through the existing model, without inline execution."""

from __future__ import annotations

import ast
import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from nexau.core.messages import ImageBlock, Message, ReasoningBlock, Role, TextBlock, ToolUseBlock
from PIL import Image

from jevduo.agentkernel.tools.projection import contract_to_nexau_tool
from jevduo.subagents.protocol import SubagentRequest
from jevduo_runtime_shared.tool_contracts import ToolContract, ToolPlacement

GUI_METHODS = frozenset(
    {
        "click",
        "doubleClick",
        "tripleClick",
        "rightClick",
        "middleClick",
        "moveTo",
        "moveRel",
        "dragTo",
        "dragRel",
        "mouseDown",
        "mouseUp",
        "scroll",
        "hscroll",
        "vscroll",
        "write",
        "typewrite",
        "press",
        "hotkey",
        "keyDown",
        "keyUp",
        "sleep",
    }
)


def active_screenshots(
    messages: list[Message],
    *,
    max_images: int = 3,
    compact_images: int | None = None,
) -> list[Message]:
    """Retain actual tool results while applying the configured image window."""
    image_messages = [
        index
        for index, message in enumerate(messages)
        if any(isinstance(block, ImageBlock) for block in message.content)
    ]
    if compact_images is None:
        remove = set(image_messages[:-max_images])
    else:
        total = len(image_messages)
        if total > max_images:
            chunk = max(1, max_images - compact_images)
            events = (total - max_images - 1) // chunk + 1
            compact_count = min(events * chunk + 1, total - 1)
            remove = set(image_messages[:compact_count])
        else:
            remove = set()
    return [
        message.model_copy(
            update={"content": [block for block in message.content if not isinstance(block, ImageBlock)]}
        )
        if index in remove
        else message
        for index, message in enumerate(messages)
    ]


def project_model_messages(messages: list[Message], config) -> list[Message]:
    """Apply PR494-style history, reasoning and image projection without mutating evidence."""
    projected = messages
    max_history = config.max_history_length
    if max_history is not None:
        assistants = [index for index, message in enumerate(messages) if message.role == Role.ASSISTANT]
        if len(assistants) > max_history:
            overflow = len(assistants) - max_history
            start = ((overflow - 1) // config.history_slide_chunk + 1) * config.history_slide_chunk
            prefix_end = assistants[0]
            # A coarse slide chunk must never discard the newest complete
            # transaction or a trailing observation/handoff instruction.
            start = min(start, len(assistants) - 1)
            projected = messages[:prefix_end] + messages[assistants[start] :]
    if "thought" not in config.history_type:
        projected = [
            message.model_copy(
                update={
                    "content": [block for block in message.content if not isinstance(block, ReasoningBlock)],
                    "metadata": {key: value for key, value in message.metadata.items() if key != "reasoning"},
                }
            )
            if message.role == Role.ASSISTANT
            else message
            for message in projected
        ]
    return active_screenshots(
        projected,
        max_images=config.num_max_images,
        compact_images=config.num_compact_images,
    )


def render_subagent_request(
    request: SubagentRequest,
    *,
    include_text_slots: bool = False,
    include_intent_text: bool = False,
) -> str:
    """Render only the current, high-signal context needed by an executor."""
    payload = {
        "task": request.task,
        "contract": request.contract.model_dump(
            mode="json",
            include={
                "subgoal_id",
                "goal",
                "success_criteria",
                "constraints",
                "budget",
                "allowed_tools",
            },
        ),
    }
    if request.intent is not None and request.intent.application:
        payload["application"] = request.intent.application
    slots = request.contract.agent_input.get("text") or []
    if include_intent_text and not slots and request.intent is not None:
        slots = request.intent.text or []
    if include_text_slots and isinstance(slots, list) and slots:
        payload["text_slots"] = [{"slot_id": index, "text": text} for index, text in enumerate(slots)]
    payload["notes"] = request.notes
    payload["observation"] = {
        key: request.observation[key]
        for key in ("observation_id", "window", "platform")
        if key in request.observation
    }
    subgoal_id = request.intent.subgoal_id if request.intent is not None else request.contract.subgoal_id
    attempts = [
        attempt
        for attempt in request.prior_attempts
        if attempt.contract.subgoal_id == subgoal_id
        or attempt.contract.subgoal_id.startswith(f"{subgoal_id}/attempt-")
    ][-2:]

    def bounded_summary(summary: str, limit: int = 1500) -> str:
        try:
            decoded = json.loads(summary)
        except (TypeError, ValueError):
            decoded = None
        if isinstance(decoded, dict):
            decoded.pop("tool_results", None)
            summary = json.dumps(decoded, ensure_ascii=False, separators=(",", ":"))
        if len(summary) <= limit:
            return summary
        marker = "\n...[truncated]...\n"
        available = limit - len(marker)
        prefix = available // 2
        return summary[:prefix] + marker + summary[-(available - prefix) :]

    payload["prior_attempts"] = [
        {
            "agent_id": attempt.contract.agent_id,
            "outcome": attempt.result.outcome,
            "exit_reason": attempt.result.exit_reason,
            "summary": bounded_summary(attempt.result.summary),
        }
        for attempt in attempts
    ]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _reject_inline(*args, **kwargs):
    raise RuntimeError("Subagent tools must execute through the scoped runtime")


def configure_tools(config, definitions: list[dict], *, agent_id="general") -> None:
    config.tools = [
        contract_to_nexau_tool(
            ToolContract(
                tool_id=f"{agent_id}.{item['name']}",
                public_name=item["name"],
                description=item["description"],
                json_schema=item["parameters"],
                namespace=f"desktop.{agent_id}",
                agent_kind=agent_id,
                placement=ToolPlacement.LOCAL_HANDLER,
                source=__name__,
            ),
            implementation=_reject_inline,
        )
        for item in definitions
    ]
    config.tool_call_mode = "structured"
    config.llm_config.extra_params["parallel_tool_calls"] = False
    config.max_iterations = 1
    config.before_tool_hooks = [_reject_inline]


def assistant_message(result) -> Message:
    state = result.trace_state
    if state.tool_executions:
        raise RuntimeError("Subagent model attempted inline tool execution")
    content = []
    metadata = {}
    if state.reasoning or state.reasoning_encrypted_content:
        item = {"type": "reasoning", "summary": []}
        if state.reasoning:
            item["summary"] = [{"type": "summary_text", "text": state.reasoning}]
        if state.reasoning_encrypted_content:
            item["encrypted_content"] = state.reasoning_encrypted_content
        metadata["reasoning"] = [item]
    if state.assistant_text or result.response_text:
        content.append(TextBlock(text=state.assistant_text or result.response_text))
    for call in state.assistant_tool_calls:
        arguments = json.loads(call.arguments)
        if not isinstance(arguments, dict) or not call.id:
            raise ValueError("Invalid subagent tool-call arguments or identity")
        content.append(ToolUseBlock(id=call.id, name=call.name, input=arguments, raw_input=call.arguments))
    return Message(role=Role.ASSISTANT, content=content, metadata=metadata)


def observation_message(observation: dict) -> Message:
    path = Path(observation["screenshot_path"])
    with Image.open(path) as image:
        width, height = image.size
        mime = Image.MIME[image.format]
        image.verify()
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return Message(
        role=Role.USER,
        content=[
            TextBlock(text=json.dumps({"observation": observation, "screen_size": [width, height]})),
            ImageBlock(url=f"data:{mime};base64,{encoded}"),
        ],
    )


def validate_gui_code(
    code: str,
    *,
    methods: frozenset[str] = GUI_METHODS,
    allow_clipboard: bool = True,
    key_policy: Callable[[str, ast.Call], None] | None = None,
) -> None:
    """Validate straight-line GUI calls; this is not a security sandbox."""
    tree = ast.parse(code)
    if not tree.body:
        raise ValueError("Empty GUI code")
    allowed_imports = {"pyautogui", "time"} | ({"pyperclip"} if allow_clipboard else set())
    for statement in tree.body:
        if isinstance(statement, ast.Import) and all(
            alias.name in allowed_imports and alias.asname is None for alias in statement.names
        ):
            continue
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            raise ValueError("Use only straight-line GUI calls with literal arguments")
        call = statement.value
        function = call.func
        if not isinstance(function, ast.Attribute) or not isinstance(function.value, ast.Name):
            raise ValueError("Use pyautogui methods, pyperclip.copy or time.sleep")
        module, method = function.value.id, function.attr
        allowed = (
            (module == "pyautogui" and method in methods)
            or (allow_clipboard and module == "pyperclip" and method == "copy")
            or (module == "time" and method == "sleep")
        )
        if not allowed or any(keyword.arg is None for keyword in call.keywords):
            raise ValueError("Unsupported GUI operation")
        for argument in [*call.args, *(keyword.value for keyword in call.keywords)]:
            ast.literal_eval(argument)
        if key_policy is not None and module == "pyautogui":
            key_policy(method, call)
    compile(tree, "<general-gui>", "exec")


_SHORTCUT_MODIFIERS = frozenset(
    {
        "ctrl",
        "ctrlleft",
        "ctrlright",
        "alt",
        "altleft",
        "altright",
        "option",
        "optionleft",
        "optionright",
        "win",
        "winleft",
        "winright",
        "command",
    }
)
_CONTROL_KEYS = frozenset(
    {
        "enter",
        "return",
        "tab",
        "esc",
        "escape",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "shift",
        "shiftleft",
        "shiftright",
        "capslock",
        "numlock",
        "scrolllock",
        "printscreen",
        "pause",
        "menu",
        "apps",
        "fn",
        "browserback",
        "browserforward",
        "browserrefresh",
        "browserstop",
        "browsersearch",
        "browserfavorites",
        "browserhome",
        "volumeup",
        "volumedown",
        "volumemute",
        "playpause",
        "nexttrack",
        "prevtrack",
        "backspace",
        "delete",
        *_SHORTCUT_MODIFIERS,
        *(f"f{number}" for number in range(1, 25)),
    }
)


def _keys(node: ast.expr) -> list[str]:
    value = ast.literal_eval(node)
    if isinstance(value, str):
        return [value]
    if isinstance(value, (tuple, list)) and value and all(isinstance(item, str) for item in value):
        return list(value)
    raise ValueError("Keyboard keys must be literal strings or a non-empty string list")


def _validate_keys(keys: list[str], *, shortcut: bool) -> None:
    normalized = [key.casefold() for key in keys]
    modifiers = bool(_SHORTCUT_MODIFIERS.intersection(normalized))
    clipboard_modifiers = bool(
        {"ctrl", "ctrlleft", "ctrlright", "command", "win", "winleft", "winright"}.intersection(normalized)
    )
    if (
        " " in normalized
        or (clipboard_modifiers and {"c", "v", "x", "insert"}.intersection(normalized))
        or ("shift" in normalized and {"insert", "delete"}.intersection(normalized))
        or (shortcut and len(normalized) > 1 and {"backspace", "delete"}.intersection(normalized))
    ):
        raise ValueError("Text input and clipboard operations are disabled")
    for key in normalized:
        if key in _CONTROL_KEYS:
            continue
        if shortcut and modifiers and len(key) == 1:
            continue
        raise ValueError(f"Keyboard key is not an allowed non-text control: {key!r}")


def _non_text_keyboard(method: str, call: ast.Call) -> None:
    if method not in {"press", "hotkey", "keyDown", "keyUp"}:
        return
    if method == "hotkey":
        if not call.args or call.keywords:
            raise ValueError("hotkey requires positional literal non-text keys")
        keys = [key for argument in call.args for key in _keys(argument)]
        _validate_keys(keys, shortcut=True)
        return
    keyword_name = "keys" if method == "press" else "key"
    node = call.args[0] if call.args else next(
        (keyword.value for keyword in call.keywords if keyword.arg == keyword_name), None
    )
    if node is None:
        raise ValueError(f"{method} requires a literal key")
    _validate_keys(_keys(node), shortcut=False)


def validate_atomic_gui_action(code: str) -> None:
    """Require one semantic GUI action, accounting for repeated-call arguments."""
    methods = GUI_METHODS - {"write", "typewrite", "sleep"}
    validate_gui_code(code, methods=methods, allow_clipboard=False)
    tree = ast.parse(code)
    missing = object()

    def literal_argument(call: ast.Call, name: str, position: int):
        if position < len(call.args):
            return ast.literal_eval(call.args[position])
        keyword = next((item for item in call.keywords if item.arg == name), None)
        return ast.literal_eval(keyword.value) if keyword is not None else missing

    actions = 0
    for statement in tree.body:
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            continue
        call = statement.value
        if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name):
            continue
        if call.func.value.id != "pyautogui":
            continue
        method = call.func.attr
        actions += 1
        if method in {"click", "rightClick", "middleClick"}:
            clicks = literal_argument(call, "clicks", 2)
            if clicks is not missing and (type(clicks) is not int or clicks != 1):
                raise ValueError("Atomic click actions require clicks=1")
        if method == "press":
            keys = literal_argument(call, "keys", 0)
            if not isinstance(keys, str) and not isinstance(keys, (list, tuple)):
                raise ValueError("Atomic press requires one literal key")
            if isinstance(keys, (list, tuple)) and len(keys) != 1:
                raise ValueError("Atomic press requires exactly one key")
            presses = literal_argument(call, "presses", 1)
            if presses is not missing and (type(presses) is not int or presses != 1):
                raise ValueError("Atomic press requires presses=1")
    if actions != 1:
        raise ValueError("Atomic GUI mode requires exactly one PyAutoGUI action per tool call")


def validate_non_text_gui_code(code: str, *, atomic: bool = False) -> None:
    """Canonical teacher/executor DSL: no free text, optionally one atomic action."""
    validate_gui_code(
        code,
        methods=GUI_METHODS - {"write", "typewrite"},
        allow_clipboard=False,
        key_policy=_non_text_keyboard,
    )
    if atomic:
        validate_atomic_gui_action(code)


CoordinateType = Literal["absolute", "relative", "qwen25"]

_SCROLL_SIGNATURES = {
    "scroll": ("clicks", "x", "y"),
    "hscroll": ("clicks", "x", "y"),
    "vscroll": ("clicks", "x", "y"),
}
_COORDINATE_POSITIONS = {
    name: (0, 1)
    for name in (
        "click",
        "rightClick",
        "middleClick",
        "doubleClick",
        "tripleClick",
        "moveTo",
        "dragTo",
        "mouseDown",
        "mouseUp",
    )
}
_COORDINATE_POSITIONS.update({name: (1, 2) for name in _SCROLL_SIGNATURES})


def project_coordinates(
    code: str,
    screen_size: tuple[int, int],
    coordinate_type: CoordinateType,
) -> str:
    """Project literal normalized coordinates to clamped screenshot pixels."""
    if coordinate_type not in {"absolute", "relative", "qwen25"}:
        raise ValueError(f"Unsupported coordinate_type: {coordinate_type!r}")
    if coordinate_type == "absolute":
        return code
    screen_width, screen_height = screen_size
    if screen_width < 1 or screen_height < 1:
        raise ValueError("Screen dimensions must be positive")
    scale = 1 if coordinate_type == "relative" else 1000

    def project(node: ast.expr, extent: int, *, allow_pair: bool = False) -> ast.expr:
        try:
            literal = ast.literal_eval(node)
        except (ValueError, TypeError):
            return node
        if allow_pair and isinstance(literal, (tuple, list)) and len(literal) == 2:
            elements = [
                project(ast.Constant(value=literal[0]), screen_width),
                project(ast.Constant(value=literal[1]), screen_height),
            ]
            container = ast.Tuple if isinstance(literal, tuple) else ast.List
            return ast.copy_location(container(elts=elements, ctx=ast.Load()), node)
        if isinstance(literal, (int, float)):
            pixel = max(0, min(extent - 1, int(round(literal * extent / scale))))
            return ast.copy_location(ast.Constant(value=pixel), node)
        return node

    class ProjectCoordinates(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if not (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "pyautogui"
                and node.func.attr in _COORDINATE_POSITIONS
            ):
                return node
            x_index, y_index = _COORDINATE_POSITIONS[node.func.attr]
            for index, extent in ((x_index, screen_width), (y_index, screen_height)):
                if index < len(node.args):
                    node.args[index] = project(node.args[index], extent, allow_pair=index == x_index)
            for keyword in node.keywords:
                if keyword.arg in {"x", "y"}:
                    extent = screen_width if keyword.arg == "x" else screen_height
                    keyword.value = project(keyword.value, extent, allow_pair=True)
            return node

    tree = ast.parse(code, mode="exec")
    transformed = ProjectCoordinates().visit(tree)
    return ast.unparse(ast.fix_missing_locations(transformed))


def replay_tool_output(output, limit: int | None):
    """Cap only model-visible output while retaining the original delivery evidence."""
    if limit is None:
        return output
    projected = dict(output)
    for key in ("stdout", "stderr", "output"):
        text = projected.get(key)
        if isinstance(text, str) and len(text) > limit:
            notice = (
                f"\n...[truncated: original {len(text)} chars exceeded "
                f"tool_result_max_chars={limit}]"
            )
            projected[key] = text[: max(0, limit - len(notice))] + notice
            projected[f"{key}_truncated"] = True
    return projected
