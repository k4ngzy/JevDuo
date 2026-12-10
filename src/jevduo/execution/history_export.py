"""Harness-owned interpretation of historical cycles, tool receipts and model observations.

Ported from the baseline offline viewer. Infra consumes the resulting versioned view.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def read_json(path: Path, default=None):
    if not path.is_file():
        return {} if default is None else default
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def records(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("record must be an object")
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            yield number, value


def archived_path(episode: Path, raw) -> Path | None:
    """Remap historical paths within this episode; never follow an old checkout."""
    if not isinstance(raw, str) or not raw:
        return None
    marker = f"/episodes/{episode.name}/"
    if marker in raw:
        candidate = episode / raw.rsplit(marker, 1)[1]
    elif not Path(raw).is_absolute():
        candidate = episode / raw
    else:
        candidate = Path(raw)
    candidate = candidate.resolve()
    return candidate if candidate.is_relative_to(episode.resolve()) else None


def phase_of(path: Path, episode: Path):
    for part in path.relative_to(episode).parts:
        if part.startswith("phase-") and part[6:].isdigit():
            return int(part[6:])
    return None


def cycle_id(record: dict):
    return (record.get("orchestration") or {}).get("cycle_id")


def load_cycles(episode: Path, warnings: list, *, agent_root=None) -> list[dict]:
    """traj.jsonl defines episode order and phase; full steps enrich by exact cycle ID."""
    full = []
    by_cycle = defaultdict(list)
    for path in sorted((agent_root or (episode / "agent")).glob("**/steps.jsonl")):
        for line, record in records(path):
            item = dict(record)
            item["_source"] = f"{path.relative_to(episode)}:{line}"
            item["_phase"] = record.get("phase_index", phase_of(path, episode))
            full.append(item)
            if cycle_id(item):
                by_cycle[cycle_id(item)].append(item)
    trajectory = episode / "traj.jsonl"
    if not trajectory.is_file():
        if not full:
            warnings.append("缺少 traj.jsonl 和 agent/**/steps.jsonl；仅显示元数据。")
        else:
            warnings.append("缺少 traj.jsonl；按 agent 路径及文件记录顺序显示完整 steps。")
        return full
    cycles = []
    used = set()
    for line, record in records(trajectory):
        if isinstance(record.get("step"), dict):
            record = record["step"]
        matches = by_cycle.get(cycle_id(record), [])
        if len(matches) == 1:
            item = dict(matches[0])
            used.add(item["_source"])
            # Canonical fields from traj may contain phase/global numbering absent in full steps.
            item.update(record)
        else:
            item = dict(record)
            if len(matches) > 1:
                warnings.append(f"traj:{line} cycle_id 重复，未猜测完整 steps 的关联。")
        item["_source"] = f"traj.jsonl:{line}" + (f" + {matches[0]['_source']}" if len(matches) == 1 else "")
        item["_phase"] = record.get("phase_index", item.get("_phase"))
        cycles.append(item)
    extra = len(full) - len(used)
    if extra:
        warnings.append(f"有 {extra} 条完整 steps 未唯一匹配 traj；以 traj 的周期顺序为准。")
    if not cycles:
        warnings.append("traj.jsonl 为空。")
    return cycles


def load_attempts(episode: Path, cycles: list[dict], warnings: list, *, agent_root=None) -> list[dict]:
    """Stream traces once, dropping repeated state snapshots and retaining tool evidence."""
    paths = set((agent_root or (episode / "agent")).glob("**/orchestration.jsonl"))
    for cycle in cycles:
        result = (cycle.get("orchestration") or {}).get("subagent_result") or {}
        path = archived_path(episode, result.get("trace_ref"))
        if path and path.is_file():
            paths.add(path)
    attempts = []

    def attempt_for(record, line, path, by_attempt, active_cycle):
        pending = (record.get("state") or {}).get("pending") or {}
        aid = record.get("attempt_id") or pending.get("attempt_id")
        # No ID means no cross-record association can be established.
        key = aid or f"unidentified-line-{line}"
        if key not in by_attempt:
            item = {
                "id": aid,
                "cycle_id": record.get("cycle_id") or active_cycle,
                "phase": phase_of(path, episode),
                "contract": pending.get("contract"),
                "observation": pending.get("observation"),
                "actions": [],
                "source": str(path.relative_to(episode)),
                "warnings": [],
                "trajectory_sources": record.get("trajectory_sources", []),
            }
            by_attempt[key] = item
            attempts.append(item)
        return key, by_attempt[key]

    for path in sorted(paths):
        by_attempt = {}
        pending_tools = defaultdict(lambda: {"starts": [], "open": 0, "ambiguous": False})
        seen_tool_call_ids = set()
        active_cycle = None

        for line, record in records(path):
            event = record.get("event")
            if event == "dispatch_started":
                active_cycle = record.get("cycle_id")
                attempt_for(record, line, path, by_attempt, active_cycle)
            elif event in {"dispatch_finished", "cycle_persisted"}:
                active_cycle = None
            elif event in {"tool_started", "tool_finished", "tool_failed"}:
                key, attempt = attempt_for(record, line, path, by_attempt, active_cycle)
                name = record.get("tool_name", "unknown")
                tool_call_id = record.get("tool_call_id")
                pending = pending_tools[(key, name, tool_call_id) if tool_call_id else (key, name)]
                if event == "tool_started":
                    action = {
                        "name": name,
                        "tool_call_id": tool_call_id,
                        "arguments": record.get("arguments"),
                        "result": None,
                        "status": "start_without_matched_result",
                        "source": f"{path.relative_to(episode)}:{line}",
                    }
                    if "coordinate_projection" in record:
                        action["coordinate_projection"] = record["coordinate_projection"]
                    attempt["actions"].append(action)
                    pending["starts"].append(action)
                    pending["open"] += 1
                    if pending["open"] > 1:
                        pending["ambiguous"] = True
                    if tool_call_id:
                        identity = (key, tool_call_id)
                        if identity in seen_tool_call_ids:
                            pending["ambiguous"] = True
                            warning = f"重复 tool_call_id={tool_call_id}；未猜测配对。"
                            if warning not in attempt["warnings"]:
                                attempt["warnings"].append(warning)
                        seen_tool_call_ids.add(identity)
                else:
                    matched = pending["open"] == 1 and not pending["ambiguous"]
                    if matched:
                        action = pending["starts"][0]
                    else:
                        action = {
                            "name": name,
                            "tool_call_id": tool_call_id,
                            "arguments": None,
                            "source": f"{path.relative_to(episode)}:{line}",
                        }
                        attempt["actions"].append(action)
                        if pending["open"]:
                            warning = "同名工具开始事件重叠，结束记录未猜测配对；保留独立事件。"
                            if warning not in attempt["warnings"]:
                                attempt["warnings"].append(warning)
                    action["result"] = (
                        record.get("result")
                        if event == "tool_finished"
                        else {"trace_event": "tool_failed", "error_type": record.get("error_type")}
                    )
                    action["failure"] = event == "tool_failed"
                    action["elapsed_seconds"] = record.get("elapsed_seconds")
                    action["status"] = "finished" if matched else "result_without_matched_start"
                    if matched and event == "tool_failed":
                        action["status"] = "failed"
                    action["result_source"] = f"{path.relative_to(episode)}:{line}"
                    if pending["open"]:
                        pending["open"] -= 1
                    # A completed ambiguous group must not prevent later serial calls
                    # from pairing. This clears bookkeeping, never assigns its results.
                    if not pending["open"]:
                        pending["starts"].clear()
                        pending["ambiguous"] = False
    if not paths and any((c.get("orchestration") or {}).get("subagent_result") for c in cycles):
        warnings.append("缺少 orchestration.jsonl；子代理结果仍显示，工具明细不可用。")
    return attempts


def latest_observation(messages):
    """Read explicit observation metadata, never infer an image from time or filename."""
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        texts = (
            [content]
            if isinstance(content, str)
            else [
                block.get("text")
                for block in content or []
                if isinstance(block, dict) and block.get("type") == "text"
            ]
        )
        for text in texts:
            if not isinstance(text, str):
                continue
            value = decoded(text)
            observation = value.get("observation") if isinstance(value, dict) else None
            if isinstance(observation, dict) and isinstance(observation.get("screenshot_path"), str):
                return observation
    return None


def load_subagent_trajectories(episode: Path, attempts: list[dict], warnings: list):
    """Decode only explicitly declared sources, never infer a format from an agent ID."""
    from jevduo.subagents.protocol import TrajectorySource

    model_sources = defaultdict(dict)
    event_sources = []
    for attempt in attempts:
        attempt["observations"] = []
        seen = set()
        for raw in attempt.get("trajectory_sources", []):
            try:
                source = TrajectorySource.model_validate(raw)
            except ValueError as error:
                warnings.append(f"attempt={attempt['id']}: invalid trajectory declaration: {error}")
                continue
            path = archived_path(episode, source.path)
            if path is None:
                warnings.append(f"attempt={attempt['id']}: trajectory path is outside this episode")
                continue
            key = (source.format, path, source.agent_path)
            if key in seen:
                continue
            seen.add(key)
            if source.format == "events-v1":
                if path.is_file():
                    event_sources.append((path, attempt))
                else:
                    warnings.append(f"attempt={attempt['id']}: missing declared event trajectory")
            elif path.is_file():
                # A plugin can have no model calls, so this shared file is optional.
                model_sources[path].setdefault(source.agent_path, []).append(attempt)
    _load_model_observations(episode, model_sources, warnings)
    _load_event_trajectories(episode, event_sources, warnings)


def _load_model_observations(episode: Path, sources: dict, warnings: list):
    """Scan each shared trace once and match the exact declared logical agent path."""
    for path, selectors in sources.items():
        try:
            for line, record in records(path):
                matches = selectors.get(record.get("agent_path"), [])
                if not matches:
                    continue
                if len(matches) != 1:
                    warnings.append(
                        f"{path.relative_to(episode)}:{line}: ambiguous model trajectory selector"
                    )
                    continue
                trace = record.get("llm_trace") or {}
                observation = latest_observation((trace.get("request") or {}).get("messages") or [])
                if observation is None:
                    continue
                attempt = matches[0]
                attempt["observations"].append({
                    "observation": observation,
                    "model_round": len(attempt["observations"]) + 1,
                    "assistant_text": trace.get("assistant_text"),
                    "tool_calls": trace.get("assistant_tool_calls") or [],
                    "source": f"{path.relative_to(episode)}:{line}",
                })
        except (ValueError, OSError) as error:
            warnings.append(f"Model trajectory readable prefix retained: {error}")


def _load_event_trajectories(episode: Path, sources: list, warnings: list):
    """Shared events-v1 decoder; identities must match the declaring attempt."""
    for path, attempt in sources:
        metadata, decisions, actions, shots = None, {}, {}, []
        expected_sequence = 1
        diagnostics = []
        conflict = False
        try:
            for line, record in records(path):
                identity = (record.get("attempt_id"), record.get("cycle_id"), record.get("agent_id"))
                expected = (
                    attempt["id"], attempt["cycle_id"], (attempt.get("contract") or {}).get("agent_id")
                )
                if metadata is None:
                    metadata = identity
                if (
                    not all(expected) or identity != metadata or identity != expected
                    or type(record.get("schema_version")) is not int or record["schema_version"] != 1
                ):
                    conflict = True
                    break
                if type(record.get("sequence")) is not int or record["sequence"] != expected_sequence:
                    diagnostics.append(f"{path.relative_to(episode)}:{line}: 序号不连续，仅保留此前记录。")
                    break
                expected_sequence += 1
                source = f"{path.relative_to(episode)}:{line}"
                event = record.get("event")
                if event in {"decision_requested", "decision_returned", "decision_failed"}:
                    did = record.get("decision_id")
                    if not did:
                        diagnostics.append(f"{source}: 决策缺少 ID，未猜测关联。")
                        continue
                    item = decisions.setdefault(did, {"decision_id": did})
                    if event == "decision_requested":
                        item.update(request=record.get("request"), source=source)
                    elif event == "decision_returned":
                        item.update(result=record.get("result"), result_source=source)
                    else:
                        item.update(error_type=record.get("error_type"), error_source=source)
                elif event == "model_response" and record.get("decision_id"):
                    item = decisions.setdefault(record["decision_id"], {"decision_id": record["decision_id"]})
                    item.setdefault("http_attempts", []).append(
                        {
                            "http_status": record.get("http_status"),
                            "source": source,
                            "response_body": record.get("response_body"),
                        }
                    )
                elif event in {"action_started", "action_finished"}:
                    aid = record.get("action_id")
                    if not aid:
                        diagnostics.append(f"{source}: 动作缺少 ID，未猜测关联。")
                        continue
                    item = actions.setdefault(aid, {"action_id": aid})
                    item["operation"] = record.get("operation")
                    if event == "action_started":
                        item.update(
                            arguments=record.get("arguments"),
                            decision_ids=record.get("decision_ids", []),
                            source=source,
                        )
                    else:
                        item.update(
                            result=record.get("result"),
                            receipt=record.get("receipt"),
                            error_type=record.get("error_type"),
                            result_source=source,
                            dispatch_invoked=record.get("dispatch_invoked"),
                        )
                elif event == "loop_event" and "turn" in (record.get("data") or {}):
                    aid = record.get("action_id")
                    if aid in actions:
                        actions[aid]["turn"] = record["data"]["turn"]
                elif event == "screenshot":
                    shots.append(
                        {
                            "action_id": record.get("action_id"),
                            "phase": record.get("phase"),
                            "observation": record.get("observation", {}),
                            "source": source,
                        }
                    )
                elif event == "subgoal_observation" and record.get("image_available"):
                    shots.append(
                        {
                            "action_id": None,
                            "phase": "after_subgoal",
                            "observation": record.get("observation", {}),
                            "source": source,
                        }
                    )
                elif event == "screenshot_unavailable":
                    diagnostics.append(
                        f"{record.get('action_id')} {record.get('phase')}: "
                        f"截图不可用 ({record.get('reason')})"
                    )
        except (ValueError, OSError) as error:
            diagnostics.append(f"只保留可读取的轨迹前缀：{error}")
        if conflict or metadata is None:
            warnings.append(f"{path.relative_to(episode)}: 轨迹身份/版本冲突，未关联。")
            continue
        if "trajectory" in attempt:
            warnings.append(f"attempt={attempt['id']}: multiple event sources; existing evidence retained")
            continue
        for decision in decisions.values():
            if "result" in decision:
                for wire_attempt in decision.get("http_attempts", []):
                    wire_attempt.pop("response_body", None)
                    wire_attempt["raw_response_in_source_log"] = True
        for action in actions.values():
            action["execution_record"] = (
                "start_without_receipt"
                if "result_source" not in action
                else "not_dispatched"
                if action.get("dispatch_invoked") is False
                else "exception_without_receipt"
                if action.get("result") is None and action.get("receipt") is None
                else "receipt_recorded"
            )
            if "result_source" not in action:
                diagnostics.append(f"{action['action_id']}: 缺少动作结束回执，未推断交付或完成。")
            action["step"] = action.get("turn", {}).get("step")
            action["target"] = action.get("turn", {}).get("target")
            action["decisions"] = [decisions[d] for d in action.get("decision_ids", []) if d in decisions]
            action["screenshots"] = [s for s in shots if s["action_id"] == action["action_id"]]
        attempt["trajectory"] = {
            "turns": list(actions.values()),
            "decisions": list(decisions.values()),
            "screenshots": shots,
            "source": str(path.relative_to(episode)),
            "notes": diagnostics,
        }


def decoded(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value
