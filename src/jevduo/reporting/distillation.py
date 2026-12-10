"""Export verified GUI teacher actions from protocol episode archives.

Only public session views and their explicitly declared ``model-observations-v1``
sources are read.  In particular, this module never discovers private actor logs
or selects a decoder using an agent/plugin name.

The optional review sidecar is a JSON object with a ``reviews`` list (a JSONL file
with one review object per line is also accepted).  A review is keyed either by
``sample_id`` or by all of ``episode`` (the archive-relative episode path),
``attempt_id`` and ``inference_id``.  For example::

    {"schema_version": 1, "reviews": [
      {"episode": "episodes/001", "attempt_id": "a1",
       "inference_id": "inference-2", "text_verified": true}
    ]}

``text_verified`` must be the JSON boolean ``true``.  It only lifts the default
semantic-text quarantine; it does not bypass reward, execution, correlation,
screenshot, post-observation, or denoising checks.
For an episode below full reward, add a review with its archive-relative
``episode``, exact official ``score``, ``subcriteria_passed: true``, and a nonempty
``subcriteria_evidence`` object mapping each reviewed criterion to its evidence.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import copy
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

from jevduo.subagents.helpers import project_coordinates, validate_non_text_gui_code
from jevduo.subagents.protocol import CoordinateProjection, InputTextSlot, Wait

TARGET_TOOLS = frozenset({"execute_pyautogui_code", "input_text_slot", "wait_for_state", "finish_task"})
ACTION_TOOLS = TARGET_TOOLS - {"finish_task"}
SAFE_DELIVERIES = frozenset({"confirmed", "delivered_verified"})
PROTOCOL_VERSIONS = {1, "1.1"}


class _Reject(ValueError):
    def __init__(self, reason: str, detail: str = "", call: dict[str, Any] | None = None):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail or reason
        self.call = call


@dataclass
class _Asset:
    path: str
    data: bytes


@dataclass
class _Candidate:
    sample: dict[str, Any]
    assets: list[_Asset] = field(default_factory=list)
    pre_image: bytes | None = None
    post_image: bytes | None = None
    sequence: int = 0
    repeated_key: str | None = None
    no_effect: bool = False


@dataclass
class _EpisodeContext:
    path: Path
    source: str
    task_id: str
    info: dict[str, Any]
    evaluation: dict[str, Any]
    cycles: list[dict[str, Any]]
    attempts: list[dict[str, Any]]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _archived_path(episode: Path, raw: object) -> Path | None:
    """Remap an archived path into this episode and reject symlink escapes."""
    if not isinstance(raw, str) or not raw:
        return None
    marker = f"/episodes/{episode.name}/"
    if marker in raw:
        candidate = episode / raw.rsplit(marker, 1)[1]
    elif not Path(raw).is_absolute():
        candidate = episode / raw
    else:
        candidate = Path(raw)
    try:
        resolved = candidate.resolve()
        resolved.relative_to(episode.resolve())
    except (OSError, ValueError):
        return None
    return resolved


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _slug(value: object, limit: int = 72) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "unknown")).strip("-._")
    return (text or "unknown")[:limit]


def _json_key(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _discover(root: Path) -> list[Path]:
    candidates: list[Path] = []
    if (root / "agent_result.json").is_file():
        candidates.append(root)
    for pattern in ("episodes/*", "jobs/job-*/episodes/*", "batches/*/episodes/*"):
        candidates.extend(path for path in root.glob(pattern) if path.is_dir())
    unique = {path.resolve(): path for path in candidates}
    return [unique[key] for key in sorted(unique, key=lambda path: str(path))]


def _texts(message: dict[str, Any]) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return []
    return [
        block.get("text")
        for block in content
        if isinstance(block, dict)
        and block.get("type") in {"text", "input_text"}
        and isinstance(block.get("text"), str)
    ]


def _decoded_text(text: str) -> object | None:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _observation_metadata(message: dict[str, Any]) -> dict[str, Any] | None:
    for text in _texts(message):
        value = _decoded_text(text)
        if isinstance(value, dict) and isinstance(value.get("observation"), dict):
            return value["observation"]
    return None


def _image_blocks(message: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    found = []
    for index, block in enumerate(content):
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind in {"image", "image_url", "input_image"}:
            found.append((index, block))
    return found


def _is_observation(message: dict[str, Any]) -> bool:
    return message.get("role") == "user" and (
        _observation_metadata(message) is not None or bool(_image_blocks(message))
    )


def _initial_request(messages: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    for index, message in enumerate(messages):
        if message.get("role") != "user":
            continue
        for text in _texts(message):
            value = _decoded_text(text)
            if isinstance(value, dict) and isinstance(value.get("contract"), dict) and "task" in value:
                return index, value
    raise _Reject("missing_initial_request", "No exact render_subagent_request JSON was found")


def _image_location(block: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    """Return (data URL/base64, media type, file path) for common wire formats."""
    kind = block.get("type")
    if kind in {"image_url", "input_image"}:
        value = block.get("image_url", block.get("url"))
        url = value.get("url") if isinstance(value, dict) else value
        return (url if isinstance(url, str) else None, None, None)
    source = block.get("source")
    if isinstance(source, dict):
        if isinstance(source.get("data"), str):
            media_type = source.get("media_type") or "image/png"
            return f"data:{media_type};base64,{source['data']}", media_type, None
        for key in ("path", "file_path", "url"):
            if isinstance(source.get(key), str):
                return None, source.get("media_type"), source[key]
    for key in ("path", "file_path", "url"):
        if isinstance(block.get(key), str):
            return None, block.get("media_type"), block[key]
    return None, None, None


def _validate_image(data: bytes) -> str:
    from io import BytesIO

    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
            image_format = image.format
    except (OSError, ValueError) as error:
        raise _Reject("invalid_image", f"Image data cannot be decoded: {error}") from error
    if not image_format:
        raise _Reject("invalid_image", "Image format is unknown")
    suffix = {"JPEG": ".jpg"}.get(image_format, f".{image_format.lower()}")
    return suffix


def _decode_image(episode: Path, block: dict[str, Any]) -> tuple[bytes, str, str | None]:
    location, media_type, file_path = _image_location(block)
    data: bytes
    if location is not None:
        if location.startswith("data:"):
            header, separator, encoded = location.partition(",")
            if not separator or ";base64" not in header.lower():
                raise _Reject("invalid_image", "Only base64 data-image URLs are supported")
            media_type = header[5:].split(";", 1)[0] or media_type
            try:
                data = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as error:
                raise _Reject("invalid_image", "Malformed base64 image") from error
        elif file_path is None and not location.startswith(("http://", "https://")):
            file_path = location
            data = b""
        else:
            raise _Reject("invalid_image", "Remote or malformed image URLs are not archive evidence")
        if file_path is not None:
            path = _archived_path(episode, file_path)
            if path is None:
                raise _Reject("escaping_image_path", "Image path escapes this episode")
            try:
                data = path.read_bytes()
            except OSError as error:
                raise _Reject("missing_image", f"Cannot read declared image: {error}") from error
    elif file_path is not None:
        path = _archived_path(episode, file_path)
        if path is None:
            raise _Reject("escaping_image_path", "Image path escapes this episode")
        try:
            data = path.read_bytes()
        except OSError as error:
            raise _Reject("missing_image", f"Cannot read declared image: {error}") from error
    else:
        raise _Reject("invalid_image", "Image block has no decodable source")
    return data, _validate_image(data), media_type


def _public_observation(observation: dict[str, Any] | None) -> dict[str, Any]:
    if not observation:
        return {}
    return {
        key: copy.deepcopy(value)
        for key, value in observation.items()
        if key not in {"screenshot_path", "screenshot_url", "image", "image_url"}
    }


class _Exporter:
    def __init__(
        self,
        root: Path,
        output: Path,
        *,
        min_reward: float,
        episodes: tuple[str, ...],
        attempt_ids: tuple[str, ...],
        steps: tuple[int, ...],
        history_steps: int | None,
        screenshots: int | None,
        reviews: list[dict[str, Any]],
    ):
        self.root = root
        self.output = output
        self.min_reward = min_reward
        self.episode_filter = frozenset(episodes)
        self.attempt_filter = frozenset(attempt_ids)
        self.step_filter = frozenset(steps)
        self.history_steps = history_steps
        self.screenshots = screenshots
        self.reviews = reviews
        self.warnings: list[str] = []
        self.rejected: list[dict[str, Any]] = []
        self.candidates: list[_Candidate] = []
        self.known_attempts: set[str] = set()
        self.known_steps: set[int] = set()
        self.sample_ids: set[str] = set()
        self.episode_count = 0
        self.admitted_episode_count = 0

    def reject(
        self,
        context: _EpisodeContext,
        reason: str,
        detail: str,
        *,
        attempt_id: str | None = None,
        step: int | None = None,
        inference_id: str | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        sample_id: str | None = None,
    ) -> None:
        row: dict[str, Any] = {
            "episode": context.source,
            "episode_id": context.task_id,
            "reason": reason,
            "detail": detail,
        }
        for key, value in (
            ("attempt_id", attempt_id),
            ("step", step),
            ("inference_id", inference_id),
            ("tool_call_id", tool_call_id),
            ("tool_name", tool_name),
            ("sample_id", sample_id),
        ):
            if value is not None:
                row[key] = value
        self.rejected.append(row)

    def _asset(
        self,
        sample_id: str,
        role: str,
        observation: dict[str, Any] | None,
        message_index: int,
        block_index: int,
        data: bytes,
        suffix: str,
    ) -> _Asset:
        observation_id = _slug((observation or {}).get("observation_id"), 32)
        filename = f"{sample_id}-{role}-{observation_id}-m{message_index:03d}-b{block_index:02d}{suffix}"
        return _Asset(f"images/{filename}", data)

    def _convert_message(
        self,
        context: _EpisodeContext,
        message: dict[str, Any],
        message_index: int,
        sample_id: str,
        role: str,
    ) -> tuple[dict[str, Any], list[_Asset], list[tuple[str, bytes]]]:
        converted = copy.deepcopy(message)
        assets: list[_Asset] = []
        references: list[tuple[str, bytes]] = []
        observation = _observation_metadata(message)
        for block_index, original in _image_blocks(message):
            data, suffix, media_type = _decode_image(context.path, original)
            asset = self._asset(sample_id, role, observation, message_index, block_index, data, suffix)
            assets.append(asset)
            references.append((asset.path, data))
            block = converted["content"][block_index]
            if original.get("type") in {"image_url", "input_image"}:
                original_url = original.get("image_url", original.get("url"))
                if isinstance(original_url, dict):
                    block["image_url"] = {**block.get("image_url", {}), "url": asset.path}
                    block["image_url"].pop("data", None)
                else:
                    block["image_url"] = {"url": asset.path}
                    block.pop("url", None)
            elif isinstance(original.get("source"), dict):
                block["source"] = {
                    key: value
                    for key, value in block["source"].items()
                    if key not in {"data", "path", "file_path", "url"}
                }
                block["source"].update({"type": "path", "path": asset.path})
                if media_type:
                    block["source"]["media_type"] = media_type
            else:
                for key in ("data", "file_path", "url"):
                    block.pop(key, None)
                block["path"] = asset.path
        return converted, assets, references

    def _current_observation(self, messages: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        indexes = [index for index, message in enumerate(messages) if _is_observation(message)]
        if not indexes:
            raise _Reject("missing_current_screenshot", "No observation message with an image was retained")
        index = indexes[-1]
        if not _image_blocks(messages[index]):
            raise _Reject(
                "missing_current_screenshot",
                "The latest observation no longer contains an actual image block",
            )
        return index, messages[index]

    def _narrow_messages(
        self, messages: list[dict[str, Any]], initial_index: int, current_index: int
    ) -> list[tuple[int, dict[str, Any]]]:
        selected = set(range(initial_index + 1)) | {current_index}
        middle = [index for index in range(initial_index + 1, len(messages)) if index != current_index]
        if self.history_steps is not None:
            groups: list[list[int]] = []
            for index in middle:
                if messages[index].get("role") == "assistant":
                    groups.append([index])
                elif groups:
                    groups[-1].append(index)
            for group in groups[-self.history_steps :] if self.history_steps else []:
                selected.update(group)
        else:
            selected.update(middle)
        drop_images = set()
        if self.screenshots is not None:
            observations = [
                index
                for index in selected
                if (
                    index != current_index
                    and _is_observation(messages[index])
                    and _image_blocks(messages[index])
                )
            ]
            keep = set(observations[-self.screenshots :]) if self.screenshots else set()
            drop_images = set(observations) - keep
        narrowed = []
        for index in sorted(selected):
            message = messages[index]
            if index in drop_images:
                message = copy.deepcopy(message)
                message["content"] = [
                    block
                    for block in message.get("content") or []
                    if not isinstance(block, dict)
                    or block.get("type") not in {"image", "image_url", "input_image"}
                ]
            narrowed.append((index, message))
        return narrowed

    def _provenance(self, row: dict[str, Any]) -> dict[str, Any]:
        trace = row.get("llm_trace") if isinstance(row.get("llm_trace"), dict) else {}
        response = trace.get("response") if isinstance(trace.get("response"), dict) else {}
        provider = (
            response.get("provider_response") if isinstance(response.get("provider_response"), dict) else {}
        )

        def first(*values: object) -> object | None:
            return next((value for value in values if value not in (None, "")), None)

        return {
            "inference_id": first(
                row.get("inference_id"), response.get("inference_id"), provider.get("inference_id")
            ),
            "provider_attempt": first(row.get("attempt"), response.get("attempt"), provider.get("attempt")),
            "call_id": first(
                row.get("call_id"), response.get("call_id"), provider.get("call_id"), provider.get("id")
            ),
            "round_step": row.get("round_step"),
        }

    def _sample_id(self, context: _EpisodeContext, attempt_id: str, step: int, identity: object) -> str:
        return f"{_slug(context.source, 48)}--{_slug(attempt_id, 32)}--s{step:04d}--{_slug(identity, 32)}"

    def _post_from_next(
        self,
        context: _EpisodeContext,
        next_row: dict[str, Any],
        sample_id: str,
        *,
        pre_observation_id: str,
        tool_call_id: str,
    ) -> tuple[dict[str, Any], list[_Asset], bytes]:
        request = (next_row.get("llm_trace") or {}).get("request") or {}
        messages = request.get("messages")
        if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
            raise _Reject("invalid_next_request", "Next request has no valid message history")
        index, message = self._current_observation(messages)
        post_observation = _observation_metadata(message) or {}
        post_observation_id = post_observation.get("observation_id")
        if not isinstance(post_observation_id, str) or not post_observation_id:
            raise _Reject("missing_post_observation_id", "Post observation has no stable observation_id")
        if post_observation_id == pre_observation_id:
            raise _Reject("stale_post_observation", "Post observation reuses the pre-action observation_id")
        receipts = [
            message_index
            for message_index, candidate in enumerate(messages)
            if candidate.get("role") == "tool"
            and tool_call_id in {candidate.get("tool_call_id"), candidate.get("tool_use_id")}
        ]
        if len(receipts) != 1:
            raise _Reject(
                "unlinked_post_observation",
                "Next request does not contain exactly one exact tool receipt for the previous action",
            )
        if receipts[0] >= index:
            raise _Reject(
                "post_observation_before_receipt",
                "The selected post-action image does not follow the exact tool receipt",
            )
        converted, assets, references = self._convert_message(context, message, index, sample_id, "post")
        if not references:
            raise _Reject("missing_post_observation", "Next request has no current screenshot")
        observation = _public_observation(post_observation)
        observation.update({"images": [path for path, _ in references], "source": "next_request"})
        # Conversion validates every image.  The converted message itself is not duplicated in the sample.
        del converted
        return observation, assets, references[0][1]

    def _post_from_result(
        self,
        context: _EpisodeContext,
        result: dict[str, Any],
        sample_id: str,
        *,
        pre_observation_id: str,
    ) -> tuple[dict[str, Any], list[_Asset], bytes]:
        observation = result.get("last_observation")
        if not isinstance(observation, dict) or not isinstance(observation.get("screenshot_path"), str):
            raise _Reject("missing_post_observation", "Exact attempt result has no usable final observation")
        observation_id = observation.get("observation_id")
        if not isinstance(observation_id, str) or not observation_id:
            raise _Reject("missing_post_observation_id", "Final observation has no stable observation_id")
        if observation_id == pre_observation_id:
            raise _Reject("stale_post_observation", "Final observation is still the pre-action observation")
        path = _archived_path(context.path, observation.get("screenshot_path"))
        if path is None:
            raise _Reject("escaping_image_path", "Final observation path escapes this episode")
        try:
            data = path.read_bytes()
        except OSError as error:
            raise _Reject("missing_post_observation", f"Cannot read final observation: {error}") from error
        suffix = _validate_image(data)
        asset = self._asset(sample_id, "post", observation, 0, 0, data, suffix)
        public = _public_observation(observation)
        public.update({"images": [asset.path], "source": "attempt_last_observation"})
        return public, [asset], data

    def _contains_tool_call(self, value: object, tool_call_id: str, *, in_tool_calls: bool = False) -> bool:
        if isinstance(value, dict):
            for key, child in value.items():
                now_in_tools = in_tool_calls or key == "tool_calls"
                if key in {"tool_call_id", "tool_use_id"} and child == tool_call_id:
                    return True
                if in_tool_calls and key == "id" and child == tool_call_id:
                    return True
                if self._contains_tool_call(child, tool_call_id, in_tool_calls=now_in_tools):
                    return True
        elif isinstance(value, list):
            return any(
                self._contains_tool_call(item, tool_call_id, in_tool_calls=in_tool_calls) for item in value
            )
        return False

    def _tool_receipt(self, row: dict[str, Any], tool_call_id: str) -> dict[str, Any] | None:
        request = (row.get("llm_trace") or {}).get("request") or {}
        for message in request.get("messages") or []:
            if not isinstance(message, dict) or message.get("tool_call_id") != tool_call_id:
                continue
            for text in _texts(message) or (
                [message.get("content")] if isinstance(message.get("content"), str) else []
            ):
                decoded = _decoded_text(text)
                if isinstance(decoded, dict):
                    return decoded
        return None

    def _action(
        self, attempt: dict[str, Any], call: dict[str, Any], next_row: dict[str, Any] | None
    ) -> dict[str, Any]:
        tool_call_id = call["id"]
        matches = [
            action
            for action in attempt.get("actions") or []
            if isinstance(action, dict) and action.get("tool_call_id") == tool_call_id
        ]
        if not matches:
            receipt = self._tool_receipt(next_row, tool_call_id) if next_row is not None else None
            if receipt and receipt.get("delivery") == "not_sent":
                raise _Reject("action_not_sent", "Local validation or protocol handling prevented delivery")
            raise _Reject("missing_public_action", "No public action has the exact attempt and tool_call_id")
        if len(matches) != 1:
            raise _Reject("duplicate_public_action", "Multiple public actions share this tool_call_id")
        action = matches[0]
        result = action.get("result")
        if action.get("status") != "finished":
            raise _Reject("action_not_finished", "Public action is not a uniquely matched finished call")
        if action.get("failure") or not isinstance(result, dict) or result.get("ok") is not True:
            raise _Reject("action_failed", "Public action did not finish successfully")
        delivery = result.get("delivery", action.get("delivery"))
        if delivery in {"not_sent", "unknown", None} and call["name"] != "wait_for_state":
            raise _Reject("unsafe_delivery", "Delivery is absent, unknown, or not_sent")
        if call["name"] != "wait_for_state" and delivery not in SAFE_DELIVERIES:
            raise _Reject("unsafe_delivery", f"Unrecognized delivery state: {delivery}")
        if delivery in {"not_sent", "unknown"}:
            raise _Reject("unsafe_delivery", "Wait result was not safely completed")
        if action.get("unsafe_to_replay") or result.get("unsafe_to_replay"):
            raise _Reject("unsafe_to_replay", "The action is explicitly unsafe to replay")
        if action.get("name") != call["name"]:
            raise _Reject("conflicting_action_identity", "Public and teacher tool names differ")
        return action

    def _build_step(
        self,
        context: _EpisodeContext,
        attempt: dict[str, Any],
        result: dict[str, Any],
        rows: list[dict[str, Any]],
        index: int,
        source: str,
    ) -> None:
        row = rows[index]
        trace = row.get("llm_trace")
        if not isinstance(trace, dict) or not isinstance(trace.get("request"), dict):
            raise _Reject("invalid_model_trace", "Trace row has no full request")
        request = trace["request"]
        messages = request.get("messages")
        if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
            raise _Reject("invalid_model_trace", "Trace request messages are missing or malformed")
        calls = trace.get("assistant_tool_calls")
        if not isinstance(calls, list) or not all(isinstance(call, dict) for call in calls):
            raise _Reject("invalid_model_trace", "Assistant tool calls are missing or malformed")
        provenance = self._provenance(row)
        inference_id = provenance.get("inference_id")
        step = index + 1
        self.known_steps.add(step)
        primary = calls[0] if len(calls) == 1 else None
        identity = inference_id or provenance.get("call_id") or (primary or {}).get("id") or f"trace-{step}"
        sample_id = self._sample_id(context, attempt["id"], step, identity)

        def fail(error: _Reject, call: dict[str, Any] | None = None) -> None:
            rejected_call = error.call or call or primary or {}
            self.reject(
                context,
                error.reason,
                error.detail,
                attempt_id=attempt["id"],
                step=step,
                inference_id=inference_id,
                tool_call_id=rejected_call.get("id"),
                tool_name=rejected_call.get("name"),
                sample_id=sample_id,
            )

        try:
            if not calls:
                raise _Reject("no_tool_call", "Teacher response contains no tool call")
            if len(calls) == 1 and calls[0].get("name") == "take_screenshot":
                raise _Reject("standalone_take_screenshot", "A screenshot-only turn is not an action target")
            appended = None
            if len(calls) == 2:
                first, second = calls
                if (
                    first.get("name") not in ACTION_TOOLS
                    or second.get("name") != "take_screenshot"
                    or first.get("id") == second.get("id")
                ):
                    raise _Reject(
                        "invalid_multiple_calls", "Only an appended empty take_screenshot is allowed"
                    )
                if not isinstance(second.get("id"), str) or not second["id"]:
                    raise _Reject(
                        "missing_tool_call_id", "Appended screenshot has no stable tool_call_id", second
                    )
                appended = second
            elif len(calls) != 1:
                raise _Reject("invalid_multiple_calls", "Teacher response does not have one primary action")
            primary = calls[0]
            if not isinstance(primary.get("id"), str) or not primary["id"]:
                raise _Reject("missing_tool_call_id", "Teacher action has no stable tool_call_id", primary)
            name = primary.get("name")
            if name not in TARGET_TOOLS:
                raise _Reject("unsupported_tool", f"Tool is not a distillation target: {name}", primary)
            arguments = primary.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError as error:
                    raise _Reject(
                        "invalid_tool_arguments", "Tool arguments are not valid JSON", primary
                    ) from error
            if not isinstance(arguments, dict):
                raise _Reject("invalid_tool_arguments", "Tool arguments must be a JSON object", primary)
            if appended is not None:
                screenshot_arguments = appended.get("arguments", {})
                if isinstance(screenshot_arguments, str):
                    try:
                        screenshot_arguments = json.loads(screenshot_arguments)
                    except ValueError as error:
                        raise _Reject(
                            "invalid_multiple_calls", "Appended screenshot arguments are invalid"
                        ) from error
                if screenshot_arguments != {}:
                    raise _Reject("invalid_multiple_calls", "Appended take_screenshot must be empty")
            initial_index, initial = _initial_request(messages)
            current_index, current = self._current_observation(messages)
            pre_observation = _observation_metadata(current) or {}
            pre_observation_id = pre_observation.get("observation_id")
            if not isinstance(pre_observation_id, str) or not pre_observation_id:
                raise _Reject(
                    "missing_pre_observation_id", "Current observation has no stable observation_id"
                )
            retained = self._narrow_messages(messages, initial_index, current_index)
            converted_messages: list[dict[str, Any]] = []
            assets: list[_Asset] = []
            current_references: list[tuple[str, bytes]] = []
            for message_index, message in retained:
                role = "current" if message_index == current_index else "history"
                converted, new_assets, references = self._convert_message(
                    context, message, message_index, sample_id, role
                )
                converted_messages.append(converted)
                assets.extend(new_assets)
                if message_index == current_index:
                    current_references = references
            if not current_references:
                raise _Reject(
                    "missing_current_screenshot", "Current observation has no exportable screenshot"
                )
            action = None
            post = None
            post_image = None
            if name == "finish_task":
                if arguments.get("status") != "success" or result.get("outcome") != "achieved":
                    raise _Reject(
                        "finish_not_achieved",
                        "finish_task requires success and the exact achieved attempt result",
                    )
            else:
                if name == "execute_pyautogui_code":
                    _validate_atomic_code(arguments.get("code"))
                action = self._action(attempt, primary, rows[index + 1] if index + 1 < len(rows) else None)
                _verify_action_arguments(name, arguments, action, initial, attempt.get("contract"))
                next_row = rows[index + 1] if index + 1 < len(rows) else None
                next_messages = (
                    ((next_row or {}).get("llm_trace") or {}).get("request", {}).get("messages", [])
                )
                if next_row is not None and self._contains_tool_call(next_messages, primary["id"]):
                    post, post_assets, post_image = self._post_from_next(
                        context,
                        next_row,
                        sample_id,
                        pre_observation_id=pre_observation_id,
                        tool_call_id=primary["id"],
                    )
                    assets.extend(post_assets)
                elif next_row is None:
                    post, post_assets, post_image = self._post_from_result(
                        context,
                        result,
                        sample_id,
                        pre_observation_id=pre_observation_id,
                    )
                    assets.extend(post_assets)
                else:
                    raise _Reject(
                        "unlinked_post_observation",
                        "Next request history does not contain the previous tool_call_id; "
                        "newer images are not proof",
                    )
            system_messages = [
                copy.deepcopy(message) for message in messages if message.get("role") == "system"
            ]
            system = request.get("system")
            if system is None:
                system = "\n".join(
                    text for message in system_messages for text in _texts(message)
                )
            history = [
                copy.deepcopy(message)
                for position, (message_index, _) in enumerate(retained)
                if message_index > initial_index and message_index != current_index
                for message in [converted_messages[position]]
            ]
            sample: dict[str, Any] = {
                "sample_id": sample_id,
                "episode": context.source,
                "episode_id": context.task_id,
                "task": (context.info.get("task_id") or context.task_id),
                "attempt_id": attempt["id"],
                "cycle_id": attempt.get("cycle_id"),
                "step": step,
                "inference_id": inference_id,
                "provider_attempt": provenance.get("provider_attempt"),
                "call_id": provenance.get("call_id"),
                "provenance": {"trace_source": f"{source}:{row['_line']}", **provenance},
                "system": system,
                "initial_request": initial,
                "recent_history": history,
                "messages": converted_messages,
                "teacher_action": {
                    "name": name,
                    "arguments": arguments,
                    "tool_call_id": primary["id"],
                },
                "pre_observation": {
                    **_public_observation(_observation_metadata(current)),
                    "images": [path for path, _ in current_references],
                },
                "attempt_outcome": result.get("outcome"),
                "attempt_exit_reason": result.get("exit_reason"),
            }
            if appended is not None:
                sample["appended_take_screenshot"] = {"tool_call_id": appended.get("id")}
            if action is not None:
                sample["execution"] = {
                    "arguments": copy.deepcopy(action.get("arguments")),
                    "result": copy.deepcopy(action.get("result")),
                    "source": action.get("source"),
                    "result_source": action.get("result_source"),
                }
                if "coordinate_projection" in action:
                    sample["execution"]["coordinate_projection"] = action["coordinate_projection"]
            if post is not None:
                sample["post_observation"] = post
            if sample_id in self.sample_ids:
                raise _Reject("duplicate_sample_id", "Deterministic sample identity is not unique")
            self.sample_ids.add(sample_id)
            repeated_key = None
            no_effect = False
            if name == "execute_pyautogui_code":
                repeated_key = _json_key(arguments)
                no_effect = post_image is not None and _near_identical(current_references[0][1], post_image)
            self.candidates.append(
                _Candidate(
                    sample=sample,
                    assets=assets,
                    pre_image=current_references[0][1],
                    post_image=post_image,
                    sequence=step,
                    repeated_key=repeated_key,
                    no_effect=no_effect,
                )
            )
        except _Reject as error:
            fail(error, locals().get("primary"))

    def _trace_rows(
        self, context: _EpisodeContext, attempt: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], str]:
        declarations = set()
        ineligible = False
        for source in attempt.get("trajectory_sources") or []:
            if not isinstance(source, dict) or source.get("format") != "model-observations-v1":
                continue
            if source.get("teacher_eligible") is not True:
                ineligible = True
                continue
            path = _archived_path(context.path, source.get("path"))
            agent_path = source.get("agent_path")
            if path is None:
                raise _Reject("escaping_trace_path", "Declared model trace escapes this episode")
            if not isinstance(agent_path, str) or not agent_path:
                raise _Reject("missing_agent_path", "Declared model trace has no exact agent_path")
            declarations.add((path, agent_path))
        if not declarations:
            reason = "teacher_not_eligible" if ineligible else "missing_model_source"
            detail = (
                "The plugin did not explicitly declare this source as teacher eligible"
                if ineligible
                else "Attempt has no declared model-observations-v1 source"
            )
            raise _Reject(reason, detail)
        if len(declarations) != 1:
            raise _Reject("ambiguous_model_source", "Multiple model sources would require order guessing")
        path, agent_path = next(iter(declarations))
        if not path.is_file():
            raise _Reject("missing_model_trace", "Declared model trace does not exist")
        rows = []
        try:
            with path.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("trace row must be an object")
                    if record.get("agent_path") == agent_path:
                        record["_line"] = line_number
                        rows.append(record)
        except (OSError, UnicodeError, ValueError) as error:
            raise _Reject(
                "torn_model_trace", f"Declared trace is not completely readable: {error}"
            ) from error
        if not rows:
            raise _Reject("missing_model_trace", "No rows exactly match the declared agent_path")
        seen_tool_call_ids = set()
        for row in rows:
            calls = (row.get("llm_trace") or {}).get("assistant_tool_calls")
            if not isinstance(calls, list):
                continue
            for call in calls:
                if not isinstance(call, dict):
                    continue
                tool_call_id = call.get("id")
                if not isinstance(tool_call_id, str) or not tool_call_id:
                    continue
                if tool_call_id in seen_tool_call_ids:
                    raise _Reject(
                        "duplicate_model_tool_call_id",
                        f"Tool call ID is reused within this attempt: {tool_call_id}",
                    )
                seen_tool_call_ids.add(tool_call_id)
        return rows, str(path.relative_to(context.path))

    def _result_for(self, context: _EpisodeContext, attempt: dict[str, Any]) -> dict[str, Any]:
        attempt_id = attempt.get("id")
        if not isinstance(attempt_id, str) or not attempt_id:
            raise _Reject("missing_attempt_id", "Public attempt has no stable ID")
        candidates = []
        for cycle in context.cycles:
            orchestration = cycle.get("orchestration") or {}
            cycle_id = orchestration.get("cycle_id")
            for item in orchestration.get("attempts") or []:
                if not isinstance(item, dict):
                    continue
                result = item.get("result")
                if isinstance(result, dict) and result.get("attempt_id") == attempt_id:
                    candidates.append((cycle_id, item.get("contract"), result))
            result = orchestration.get("subagent_result")
            if isinstance(result, dict) and result.get("attempt_id") == attempt_id:
                candidates.append((cycle_id, None, result))
        if not candidates:
            raise _Reject(
                "missing_attempt_result", "No exact cycle attempt/subagent_result matches this attempt"
            )
        cycle_ids = {item[0] for item in candidates}
        public_cycle = attempt.get("cycle_id")
        if (
            len(cycle_ids) != 1
            or None in cycle_ids
            or not isinstance(public_cycle, str)
            or not public_cycle
        ):
            raise _Reject(
                "conflicting_attempt_identity", "Attempt result cycle IDs are missing or conflicting"
            )
        if public_cycle != next(iter(cycle_ids)):
            raise _Reject("conflicting_attempt_identity", "Public attempt and exact result cycle IDs differ")
        first_result = candidates[0][2]
        if any(result != first_result for _, _, result in candidates[1:]):
            raise _Reject("conflicting_attempt_result", "Exact attempt ID has conflicting results")
        public_contract = attempt.get("contract") or {}
        for _, contract, result in candidates:
            if contract is not None:
                for key in ("agent_id", "subgoal_id"):
                    if public_contract.get(key) and contract.get(key) != public_contract.get(key):
                        raise _Reject("conflicting_attempt_identity", f"Attempt contract {key} conflicts")
            if public_contract.get("subgoal_id") and result.get("subgoal_id") != public_contract.get(
                "subgoal_id"
            ):
                raise _Reject("conflicting_attempt_identity", "Attempt result subgoal_id conflicts")
        if first_result.get("outcome") in {"blocked", "failed"}:
            raise _Reject("attempt_not_admissible", f"Attempt outcome is {first_result.get('outcome')}")
        if first_result.get("outcome") not in {"achieved", "yielded"}:
            raise _Reject("attempt_not_admissible", "Attempt outcome is not achieved or yielded")
        if first_result.get("exit_reason") == "unsafe_to_replay" or first_result.get("unsafe_to_replay"):
            raise _Reject("unsafe_to_replay", "Attempt result is unsafe to replay")
        summary = (
            _decoded_text(first_result.get("summary"))
            if isinstance(first_result.get("summary"), str)
            else None
        )
        if isinstance(summary, dict) and (
            summary.get("unsafe_to_replay") or summary.get("unresolved_delivery")
        ):
            raise _Reject("unsafe_to_replay", "Attempt summary records unresolved unsafe actions")
        return first_result

    def _context(self, episode: Path) -> _EpisodeContext | None:
        source = episode.relative_to(self.root).as_posix() if episode != self.root else episode.name
        info = _read_json(episode / "episode.json") if (episode / "episode.json").is_file() else {}
        task_id = str(info.get("task_id") or episode.name)
        evaluation = (
            _read_json(episode / "evaluation.json") if (episode / "evaluation.json").is_file() else {}
        )
        placeholder = _EpisodeContext(episode, source, task_id, info, evaluation, [], [])
        result_path = episode / "agent_result.json"
        try:
            result = _read_json(result_path)
        except (OSError, ValueError) as error:
            self.reject(placeholder, "invalid_public_export", str(error))
            return None
        if result.get("protocol_version") not in PROTOCOL_VERSIONS:
            self.warnings.append(f"{source}: non-protocol episodes are not supported by this exporter")
            self.reject(
                placeholder, "unsupported_episode", "Only protocol episodes with public views are supported"
            )
            return None
        result_paths = sorted((episode / "phases").glob("*/agent_result.json")) or [result_path]
        cycles: list[dict[str, Any]] = []
        attempts: list[dict[str, Any]] = []
        try:
            for path in result_paths:
                actor_result = _read_json(path)
                raw_view = (actor_result.get("exports") or {}).get("view_path")
                view_path = _archived_path(episode, raw_view)
                if view_path is None:
                    raise _Reject("escaping_public_export", "Public view path escapes this episode")
                if not view_path.is_file():
                    raise _Reject("missing_public_export", "Declared public session view is missing")
                view = _read_json(view_path)
                if (
                    view.get("schema_version") != 1
                    or not isinstance(view.get("cycles"), list)
                    or not isinstance(view.get("attempts"), list)
                ):
                    raise _Reject("invalid_public_export", "Unsupported or malformed public session view")
                cycles.extend(view["cycles"])
                attempts.extend(view["attempts"])
                for warning in view.get("warnings") or []:
                    self.warnings.append(f"{source}: {warning}")
        except (_Reject, OSError, ValueError) as error:
            reason = error.reason if isinstance(error, _Reject) else "invalid_public_export"
            self.reject(placeholder, reason, str(error))
            return None
        context = _EpisodeContext(episode, source, task_id, info, evaluation, cycles, attempts)
        self.known_attempts.update(
            attempt.get("id")
            for attempt in attempts
            if isinstance(attempt, dict) and isinstance(attempt.get("id"), str)
        )
        return context

    def _episode_admitted(self, context: _EpisodeContext) -> bool:
        score = context.evaluation.get("score")
        score_rejected = not _finite(score) or not self.min_reward <= score <= 1.0
        if score_rejected:
            self.reject(
                context,
                "reward_not_admitted",
                "Authoritative evaluation.json must contain a finite score meeting the minimum reward",
            )
            return False
        if (context.path / "episode.json").is_file() and context.info.get("status") != "scored":
            self.reject(context, "episode_not_scored", "episode.json status must be scored when present")
            return False
        if score < 1.0 and not self._reviewed_subcriteria(context.source, score):
            self.reject(
                context, "subcriteria_unverified",
                "Partial reward requires an explicit passing subcriteria review bound to the official score",
            )
            return False
        return True

    def _reviewed_subcriteria(self, episode: str, score: float) -> bool:
        matching = [
            review for review in self.reviews
            if review.get("episode") == episode
            and _finite(review.get("score")) and review["score"] == score
            and "subcriteria_passed" in review
        ]
        if len(matching) != 1 or matching[0]["subcriteria_passed"] is not True:
            return False
        evidence = matching[0].get("subcriteria_evidence")
        return isinstance(evidence, dict) and bool(evidence) and all(
            criterion.strip() and isinstance(detail, str) and detail.strip()
            for criterion, detail in evidence.items()
        )

    def _reviewed(self, sample: dict[str, Any]) -> bool:
        for review in self.reviews:
            if review.get("text_verified") is not True:
                continue
            if review.get("sample_id") is not None:
                if review.get("sample_id") == sample["sample_id"]:
                    return True
                continue
            if (
                review.get("episode") == sample["episode"]
                and review.get("attempt_id") == sample["attempt_id"]
                and review.get("inference_id") is not None
                and review.get("inference_id") == sample.get("inference_id")
            ):
                return True
        return False

    def _denoise(self) -> None:
        quarantined: set[str] = set()
        groups: dict[tuple[str, str], list[_Candidate]] = {}
        for candidate in self.candidates:
            key = (candidate.sample["episode"], candidate.sample["attempt_id"])
            groups.setdefault(key, []).append(candidate)
        for candidates in groups.values():
            candidates.sort(key=lambda candidate: candidate.sequence)
            run: list[_Candidate] = []
            for candidate in [*candidates, None]:
                matches = bool(
                    run
                    and candidate is not None
                    and candidate.sequence == run[-1].sequence + 1
                    and candidate.repeated_key is not None
                    and candidate.repeated_key == run[-1].repeated_key
                    and candidate.no_effect
                    and run[-1].no_effect
                )
                if matches:
                    run.append(candidate)
                    continue
                if len(run) >= 3:
                    quarantined.update(item.sample["sample_id"] for item in run)
                run = [candidate] if candidate is not None and candidate.repeated_key is not None else []
        kept = []
        for candidate in self.candidates:
            sample = candidate.sample
            if sample["sample_id"] in quarantined:
                self.rejected.append(
                    {
                        "episode": sample["episode"],
                        "episode_id": sample["episode_id"],
                        "attempt_id": sample["attempt_id"],
                        "step": sample["step"],
                        "inference_id": sample.get("inference_id"),
                        "tool_call_id": sample["teacher_action"]["tool_call_id"],
                        "tool_name": sample["teacher_action"]["name"],
                        "sample_id": sample["sample_id"],
                        "reason": "repeated_no_effect",
                        "detail": (
                            "At least three consecutive identical GUI actions have equal or "
                            "near-identical pre/post pixels"
                        ),
                    }
                )
                continue
            if sample["teacher_action"]["name"] == "input_text_slot":
                if not self._reviewed(sample):
                    self.rejected.append(
                        {
                            "episode": sample["episode"],
                            "episode_id": sample["episode_id"],
                            "attempt_id": sample["attempt_id"],
                            "step": sample["step"],
                            "inference_id": sample.get("inference_id"),
                            "tool_call_id": sample["teacher_action"]["tool_call_id"],
                            "tool_name": "input_text_slot",
                            "sample_id": sample["sample_id"],
                            "reason": "text_unverified",
                            "detail": (
                                "Screenshot changes do not semantically verify text; "
                                "explicit review is required"
                            ),
                        }
                    )
                    continue
                sample["text_verified"] = True
            kept.append(candidate)
        self.candidates = kept

    def run(self) -> dict[str, Any]:
        discovered = _discover(self.root)
        if not discovered:
            raise ValueError(f"No episodes found under {self.root}")
        selected = []
        for episode in discovered:
            source = episode.relative_to(self.root).as_posix() if episode != self.root else episode.name
            info = _read_json(episode / "episode.json") if (episode / "episode.json").is_file() else {}
            identities = {source, episode.name, str(info.get("task_id") or episode.name)}
            if not self.episode_filter or self.episode_filter & identities:
                selected.append(episode)
        if self.episode_filter:
            available = set()
            for episode in discovered:
                source = episode.relative_to(self.root).as_posix() if episode != self.root else episode.name
                info = _read_json(episode / "episode.json") if (episode / "episode.json").is_file() else {}
                available.update({source, episode.name, str(info.get("task_id") or episode.name)})
            unknown = self.episode_filter - available
            if unknown:
                raise ValueError(f"Unknown episode filters: {', '.join(sorted(unknown))}")
        contexts = [context for episode in selected if (context := self._context(episode)) is not None]
        self.episode_count = len(selected)
        if self.attempt_filter:
            unknown = self.attempt_filter - self.known_attempts
            if unknown:
                raise ValueError(f"Unknown attempt-id filters: {', '.join(sorted(unknown))}")
        for context in contexts:
            if not self._episode_admitted(context):
                continue
            self.admitted_episode_count += 1
            public_id_counts = {}
            for attempt in context.attempts:
                if isinstance(attempt, dict):
                    attempt_id = attempt.get("id")
                    public_id_counts[attempt_id] = public_id_counts.get(attempt_id, 0) + 1
            duplicate_ids = {key for key, count in public_id_counts.items() if count > 1}
            for attempt_id in sorted(duplicate_ids, key=str):
                if not self.attempt_filter or attempt_id in self.attempt_filter:
                    self.reject(
                        context,
                        "duplicate_public_attempt",
                        "Attempt ID occurs in more than one public view; no copy is eligible",
                        attempt_id=attempt_id,
                    )
            for attempt in context.attempts:
                if not isinstance(attempt, dict):
                    continue
                attempt_id = attempt.get("id")
                if attempt_id in duplicate_ids:
                    continue
                if self.attempt_filter and attempt_id not in self.attempt_filter:
                    continue
                try:
                    result = self._result_for(context, attempt)
                    rows, source = self._trace_rows(context, attempt)
                except _Reject as error:
                    self.reject(context, error.reason, error.detail, attempt_id=attempt_id)
                    continue
                # Always inspect the complete attempt. Output selection happens only
                # after global correlation and denoising have reached a verdict.
                for index in range(len(rows)):
                    self._build_step(context, attempt, result, rows, index, source)
        if self.step_filter:
            unknown = self.step_filter - self.known_steps
            if unknown:
                raise ValueError(f"Unknown step filters: {', '.join(sorted(map(str, unknown)))}")
        self._denoise()
        if self.step_filter:
            self.candidates = [
                candidate
                for candidate in self.candidates
                if candidate.sample["step"] in self.step_filter
            ]
            self.rejected = [
                row
                for row in self.rejected
                if row.get("step") is None or row["step"] in self.step_filter
            ]
        self.candidates.sort(key=lambda item: item.sample["sample_id"])
        self.rejected.sort(
            key=lambda row: (
                row["episode"],
                row.get("attempt_id") or "",
                row.get("step") or 0,
                row.get("sample_id") or "",
                row["reason"],
            )
        )
        samples = [candidate.sample for candidate in self.candidates]
        manifest = {
            "schema_version": 1,
            "episodes_discovered": self.episode_count,
            "episodes_admitted": self.admitted_episode_count,
            "sample_count": len(samples),
            "rejected_count": len(self.rejected),
            "image_count": sum(len(candidate.assets) for candidate in self.candidates),
            "min_reward": self.min_reward,
            "filters": {
                "episodes": sorted(self.episode_filter),
                "attempt_ids": sorted(self.attempt_filter),
                "steps": sorted(self.step_filter),
                "history_steps": self.history_steps,
                "historical_screenshots": self.screenshots,
            },
            "warnings": self.warnings,
        }
        self._write(samples, manifest)
        return manifest

    def _write(self, samples: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
        if self.output.exists():
            if not self.output.is_dir() or any(self.output.iterdir()):
                raise FileExistsError(f"Output directory must not exist or be empty: {self.output}")
        else:
            self.output.mkdir(parents=True)
        (self.output / "images").mkdir()
        for candidate in self.candidates:
            for asset in candidate.assets:
                path = self.output / asset.path
                with path.open("xb") as stream:
                    stream.write(asset.data)
        _write_jsonl(self.output / "samples.jsonl", samples)
        _write_jsonl(self.output / "rejected.jsonl", self.rejected)
        _write_json(self.output / "manifest.json", manifest)


def _validate_atomic_code(code: object) -> None:
    try:
        validate_non_text_gui_code(code, atomic=True)
    except (TypeError, ValueError, SyntaxError) as error:
        raise _Reject("non_atomic_code", str(error)) from error


def _verify_action_arguments(
    name: str, proposed: dict, action: dict, initial: dict, contract: dict | None
) -> None:
    executed = action.get("arguments")
    if not isinstance(executed, dict):
        raise _Reject("missing_execution_arguments", "The matched action has no executed arguments")
    try:
        if name == "input_text_slot":
            model_slot = InputTextSlot.model_validate(proposed)
            executed_slot = InputTextSlot.model_validate(executed)
            if model_slot != executed_slot:
                raise _Reject(
                    "conflicting_action_arguments", "The proposed and executed slot arguments differ"
                )
            slots = initial.get("text_slots")
            if not isinstance(slots, list):
                raise _Reject("invalid_text_slot", "The teacher request has no text slot table")
            matching_slots = [
                slot for slot in slots
                if isinstance(slot, dict) and type(slot.get("slot_id")) is int
                and slot["slot_id"] == model_slot.slot_id and isinstance(slot.get("text"), str)
            ]
            if len(matching_slots) != 1:
                raise _Reject(
                    "invalid_text_slot", "The proposed slot has no unique value in the teacher request"
                )
            agent_input = (contract or {}).get("agent_input")
            execution_slots = agent_input.get("text") if isinstance(agent_input, dict) else None
            if not isinstance(execution_slots, list) or model_slot.slot_id >= len(execution_slots):
                raise _Reject(
                    "invalid_text_slot", "The matched contract has no authoritative value for the slot"
                )
            if matching_slots[0]["text"] != execution_slots[model_slot.slot_id]:
                raise _Reject(
                    "conflicting_text_slot", "The teacher slot text differs from the executed contract"
                )
            return
        elif name == "wait_for_state":
            match = Wait.model_validate(proposed) == Wait.model_validate(executed)
        else:
            if set(proposed) != {"code"}:
                raise _Reject("invalid_execution_arguments", "A GUI code proposal must contain only code")
            if "coordinate_projection" in action:
                projection = CoordinateProjection.model_validate(action["coordinate_projection"])
                proposed = {
                    "code": project_coordinates(
                        proposed["code"], projection.screen_size, projection.coordinate_type
                    )
                }
            match = proposed == executed
    except _Reject:
        raise
    except (ValueError, SyntaxError, TypeError, OverflowError) as error:
        raise _Reject("invalid_execution_arguments", str(error)) from error
    if not match:
        raise _Reject("conflicting_action_arguments", "The proposed and executed tool arguments differ")


def _near_identical(before: bytes, after: bytes) -> bool:
    """Conservative pixel comparison; decoding or geometry differences are not no-effect proof."""
    from io import BytesIO

    try:
        with Image.open(BytesIO(before)) as first, Image.open(BytesIO(after)) as second:
            left = first.convert("RGB")
            right = second.convert("RGB")
            if left.size != right.size:
                return False
            difference = ImageChops.difference(left, right)
            if difference.getbbox() is None:
                return True
            mean = sum(ImageStat.Stat(difference).mean) / 3
            changed = sum(1 for pixel in difference.get_flattened_data() if pixel != (0, 0, 0))
            fraction = changed / max(1, left.width * left.height)
            return mean <= 0.5 and fraction <= 0.001
    except (OSError, ValueError):
        return False


def _load_reviews(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    try:
        if path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8") as stream:
                value = [json.loads(line) for line in stream if line.strip()]
        else:
            value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read review sidecar: {error}") from error
    if isinstance(value, dict):
        value = value.get("reviews")
    if not isinstance(value, list) or not all(isinstance(review, dict) for review in value):
        raise ValueError("Review sidecar must be a reviews list or JSONL review objects")
    return value


def export_distillation(
    root: Path | str,
    output: Path | str,
    *,
    min_reward: float = 1.0,
    episodes: tuple[str, ...] | list[str] = (),
    attempt_ids: tuple[str, ...] | list[str] = (),
    steps: tuple[int, ...] | list[int] = (),
    history_steps: int | None = None,
    screenshots: int | None = None,
    review: Path | str | None = None,
) -> dict[str, Any]:
    """Export an archive without overwriting any existing output."""
    if not _finite(min_reward) or not 0 < min_reward <= 1:
        raise ValueError("min_reward must be within (0, 1]")
    if history_steps is not None and (type(history_steps) is not int or history_steps < 0):
        raise ValueError("history_steps must be a nonnegative integer")
    if screenshots is not None and (type(screenshots) is not int or screenshots < 0):
        raise ValueError("screenshots must be a nonnegative integer")
    if any(type(step) is not int or step < 1 for step in steps):
        raise ValueError("steps must contain positive integers")
    exporter = _Exporter(
        Path(root).resolve(),
        Path(output).resolve(),
        min_reward=float(min_reward),
        episodes=tuple(episodes),
        attempt_ids=tuple(attempt_ids),
        steps=tuple(steps),
        history_steps=history_steps,
        screenshots=screenshots,
        reviews=_load_reviews(Path(review) if review is not None else None),
    )
    return exporter.run()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", type=Path, help="Run root, batch root, job root, or one protocol episode")
    parser.add_argument("-o", "--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument(
        "--min-reward", type=float, default=1.0,
        help="Minimum official score (default: 1.0); partial scores require a subcriteria review",
    )
    parser.add_argument(
        "--episode", action="append", default=[], help="Episode task ID, name, or archive-relative path"
    )
    parser.add_argument(
        "--attempt-id", action="append", default=[], help="Attempt ID; repeat to select several"
    )
    parser.add_argument(
        "--step", action="append", type=int, default=[], help="One-based model step within an attempt"
    )
    parser.add_argument(
        "--history-steps",
        type=int,
        help="Keep only the last N retained assistant/tool steps; default keeps all",
    )
    parser.add_argument(
        "--screenshots",
        type=int,
        metavar="N",
        help="Keep at most N historical observation screenshots per request; current is always required",
    )
    parser.add_argument(
        "--review", type=Path, help="JSON/JSONL text_verified review sidecar; format is described above"
    )
    args = parser.parse_args(argv)
    try:
        manifest = export_distillation(
            args.root,
            args.output,
            min_reward=args.min_reward,
            episodes=args.episode,
            attempt_ids=args.attempt_id,
            steps=args.step,
            history_steps=args.history_steps,
            screenshots=args.screenshots,
            review=args.review,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Export failed: {error}\n")
    print(
        f"Exported {manifest['sample_count']} samples; rejected {manifest['rejected_count']} records "
        f"→ {args.output}"
    )


if __name__ == "__main__":
    main()
