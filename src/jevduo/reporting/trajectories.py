#!/usr/bin/env python3
"""Export a JevDuo run or episode archive to an offline HTML browser (Python 3.10+)."""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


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


class Images:
    def __init__(self, output: Path, embed: bool):
        self.output = output
        self.embed = embed
        self.items = []
        self.index = {}

    def add(self, episode: Path, raw) -> int | None:
        if not isinstance(raw, str) or not raw:
            return None
        path = archived_path(episode, raw)
        key = str(path) if path else f"missing:{episode}:{raw}"
        if key in self.index:
            return self.index[key]
        src = ""
        if path and path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if self.embed:
                mime = mimetypes.guess_type(path.name)[0] or "image/png"
                src = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
            else:
                src = quote(os.path.relpath(path, self.output.parent), safe="/")
        index = len(self.items)
        self.index[key] = index
        self.items.append(
            {
                "src": src,
                "name": str(path.relative_to(episode.resolve())) if path else raw,
                "missing": not bool(src),
            }
        )
        return index


def phase_of(path: Path, episode: Path):
    for part in path.relative_to(episode).parts:
        if part.startswith("phase-") and part[6:].isdigit():
            return int(part[6:])
    return None


def cycle_id(record: dict):
    return (record.get("orchestration") or {}).get("cycle_id")


def load_public_views(episode: Path, warnings: list):
    """Protocol episodes use exported views, never actor-internal files."""
    result = read_json(episode / "agent_result.json")
    if result.get("protocol_version") not in (1, "1.1"):
        return None
    paths = sorted((episode / "phases").glob("*/agent_result.json")) or [episode / "agent_result.json"]
    cycles, attempts = [], []
    for path in paths:
        result = read_json(path)
        view_path = archived_path(episode, (result.get("exports") or {}).get("view_path"))
        if view_path is None or not view_path.is_file():
            warnings.append(f"{path.relative_to(episode)} 缺少公开 session view；未读取 Harness 内部日志。")
            continue
        view = read_json(view_path)
        if view.get("schema_version") != 1:
            raise ValueError("Unsupported session view version")
        cycles.extend(view["cycles"])
        attempts.extend(view["attempts"])
        warnings.extend(view["warnings"])
    return cycles, attempts


def load_cycles(episode: Path, warnings: list) -> list[dict]:
    """traj.jsonl defines episode order and phase; full steps enrich by exact cycle ID."""
    full = []
    by_cycle = defaultdict(list)
    for path in sorted((episode / "agent").glob("**/steps.jsonl")):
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


def load_attempts(episode: Path, cycles: list[dict], warnings: list) -> list[dict]:
    """Stream traces once, dropping repeated state snapshots and retaining tool evidence."""
    paths = set((episode / "agent").glob("**/orchestration.jsonl"))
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


def load_model_observations(episode: Path, cycles: list[dict], attempts: list[dict], warnings: list):
    """Extract only the latest observation per General inference, not repeated image history."""
    by_attempt = defaultdict(list)
    for attempt in attempts:
        if attempt["id"]:
            by_attempt[attempt["id"]].append(attempt)
        attempt["observations"] = []
    by_result = defaultdict(list)
    for cycle in cycles:
        result = (cycle.get("orchestration") or {}).get("subagent_result") or {}
        if result.get("attempt_id"):
            by_result[result["attempt_id"]].append(cycle)
    paths = sorted((episode / "agent").glob("**/llm_trace.jsonl"))
    if not paths and (episode / "llm_calls.jsonl").is_file():
        paths = [episode / "llm_calls.jsonl"]
    if not paths and any((a.get("contract") or {}).get("agent_id") == "general" for a in attempts):
        warnings.append("缺少 llm_trace.jsonl；未提取 General 周期内的模型观察截图。")
    missing_ids = set()
    for path in paths:
        print(
            f"    reading model observations: {path.relative_to(episode)} "
            f"({path.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
        for line, record in records(path):
            parts = str(record.get("agent_path", "")).split("/")
            if len(parts) != 3 or parts[:2] != ["subagents", "general"] or not parts[2]:
                continue
            aid = parts[2]
            trace = record.get("llm_trace") or {}
            observation = latest_observation((trace.get("request") or {}).get("messages") or [])
            if observation is None:
                continue
            matches = by_attempt.get(aid, [])
            if not matches and len(by_result.get(aid, [])) == 1:
                # An explicit attempt ID in both sources still works without a journal.
                cycle = by_result[aid][0]
                attempt = {
                    "id": aid,
                    "cycle_id": cycle_id(cycle),
                    "phase": cycle.get("_phase"),
                    "contract": ((cycle.get("orchestration") or {}).get("decision") or {}).get("contract"),
                    "observation": None,
                    "observations": [],
                    "actions": [],
                    "source": str(path.relative_to(episode)),
                    "warnings": ["缺少该尝试的工具事件；以下为模型观察和提议，不能证明工具已执行。"],
                }
                attempts.append(attempt)
                by_attempt[aid].append(attempt)
                matches = [attempt]
            if len(matches) != 1:
                missing_ids.add(aid)
                continue
            attempt = matches[0]
            attempt["observations"].append(
                {
                    "observation": observation,
                    "model_round": len(attempt["observations"]) + 1,
                    "assistant_text": trace.get("assistant_text"),
                    "tool_calls": trace.get("assistant_tool_calls") or [],
                    "source": f"{path.relative_to(episode)}:{line}",
                }
            )
    if missing_ids:
        warnings.append(f"有 {len(missing_ids)} 个模型尝试 ID 未唯一关联周期/trace；未按文件名或时间猜测。")


def load_jev_trajectories(episode: Path, attempts: list[dict], warnings: list):
    """Join explicit IDs, retain readable prefixes, and keep legacy summaries separate."""
    for path in sorted((episode / "agent").glob("**/query_*/subagents/gui_jev/*/trajectory.jsonl")):
        metadata, start, decisions, actions, shots = None, {}, {}, {}, []
        expected_sequence = 1
        diagnostics = []
        conflict = False
        try:
            for line, record in records(path):
                identity = (record.get("attempt_id"), record.get("cycle_id"))
                if metadata is None:
                    metadata = identity
                if identity != metadata or not identity[0] or record.get("schema_version") != 1:
                    conflict = True
                    break
                if type(record.get("sequence")) is not int or record["sequence"] != expected_sequence:
                    diagnostics.append(f"{path.relative_to(episode)}:{line}: 序号不连续，仅保留此前记录。")
                    break
                expected_sequence += 1
                source = f"{path.relative_to(episode)}:{line}"
                event = record.get("event")
                if event in {"attempt_started", "agent_started"}:
                    start = record.get("request") or start
                elif event in {"decision_requested", "decision_returned", "decision_failed"}:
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
        except ValueError as error:
            diagnostics.append(f"只保留可读取的轨迹前缀：{error}")
        if conflict or metadata is None:
            warnings.append(f"{path.relative_to(episode)}: 轨迹身份/版本冲突，未关联。")
            continue
        aid, cid = metadata
        matches = [
            a for a in attempts if a["id"] == aid and (not a["cycle_id"] or not cid or a["cycle_id"] == cid)
        ]
        if len(matches) > 1 or any(
            a["id"] == aid and cid and a["cycle_id"] and a["cycle_id"] != cid for a in attempts
        ):
            warnings.append(f"attempt={aid}: Jev 轨迹关联不唯一或 cycle_id 冲突，未关联。")
            continue
        if not matches:
            matches = [
                {
                    "id": aid,
                    "cycle_id": cid,
                    "phase": phase_of(path, episode),
                    "contract": start.get("contract"),
                    "observation": start.get("observation"),
                    "actions": [],
                    "observations": [],
                    "source": str(path.relative_to(episode)),
                    "warnings": ["仅有 Jev 独立轨迹；未推断父代理验证或任务完成。"],
                }
            ]
            attempts.extend(matches)
        attempt = matches[0]
        if (attempt.get("contract") or {}).get("agent_id") not in {None, "gui_jev"}:
            warnings.append(f"attempt={aid}: agent_id 与 Jev 轨迹冲突，未关联。")
            continue
        if "jev_trajectory" in attempt:
            warnings.append(f"attempt={aid}: 存在多个 Jev 独立轨迹，未覆盖已有记录。")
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
        attempt["jev_trajectory"] = {
            "turns": list(actions.values()),
            "decisions": list(decisions.values()),
            "screenshots": shots,
            "source": str(path.relative_to(episode)),
            "notes": diagnostics,
        }


def jev_evidence(summary, agent, attempts=()):
    durable = [a.get("trajectory") or a.get("jev_trajectory") for a in attempts]
    durable = [item for item in durable if item is not None]
    if durable:
        return {
            "turns": [turn for t in durable for turn in t["turns"]],
            "decisions": [d for t in durable for d in t["decisions"]],
            "notes": [
                "独立逐步日志；候选与回答通过 decision_id 关联动作，截图的输入用途以原始记录为准。",
                "完整原始 HTTP 回复、AX 和 CLI 明细保存在 source 指向的 JSONL。",
                *[note for t in durable for note in t["notes"]],
            ],
            "source": [t["source"] for t in durable],
        }
    if agent != "gui_jev":
        return None
    value = summary if isinstance(summary, dict) else {}
    notes = ["操作来自子代理返回摘要，不与脱敏的外层 CLI 事件按序强行配对；未记录逐动作 PNG 截图。"]
    if value.get("turns_truncated"):
        notes.append("turns_truncated=true：原记录只保留末尾最多 40 个动作。")
    if value.get("context_truncated"):
        notes.append("context_truncated=true：摘要经过压缩，动作列表可能只保留末尾 8 条。")
    if value.get("evidence_truncated"):
        notes.append("evidence_truncated=true：摘要进一步截断，动作列表已被省略。")
    turns = value.get("turns") if isinstance(value.get("turns"), list) else []
    if not turns:
        notes.append("此周期返回摘要未保留动作明细；仍可查看最后操作、诊断和返回结果。")
    return {"turns": turns, "notes": notes, "source": "subagent_result.summary.turns"}


def decoded(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def add_frames(episode: Path, record: dict, images: Images, attempts: list) -> list:
    frames = []
    seen = set()

    def add(label, raw, context=None):
        index = images.add(episode, raw)
        if index is not None and (index not in seen or context is not None):
            seen.add(index)
            frame = {"label": label, "image": index}
            if context is not None:
                frame["context"] = context
            frames.append(frame)

    orchestration = record.get("orchestration") or {}
    result = orchestration.get("subagent_result") or {}
    add("Slow 当前观察 / 派发前", record.get("clean_screenshot_path") or record.get("screenshot"))
    for artifact in record.get("observation_artifacts") or []:
        if artifact.get("role") == "current_clean":
            add("Slow 当前观察 / 派发前", artifact.get("path"))
    for attempt in attempts:
        observation = attempt.get("observation") or {}
        add("子代理输入观察", observation.get("screenshot_path"))
        trajectory = attempt.get("trajectory") or attempt.get("jev_trajectory") or {}
        label = (
            "Jev" if "jev_trajectory" in attempt
            else (attempt.get("contract") or {}).get("agent_id", "子代理")
        )
        for shot in trajectory.get("screenshots", []):
            add(
                f"{label} {shot['phase']} / {shot['action_id']}",
                shot["observation"].get("screenshot_path"),
                {
                    "attempt_id": attempt["id"],
                    "action_id": shot["action_id"],
                    "observation_id": shot["observation"].get("observation_id"),
                    "phase": shot["phase"],
                    "source": shot["source"],
                    "note": "归档截图；输入用途以原始记录为准，不证明操作成功。",
                },
            )
        for item in attempt.get("observations", []):
            add(
                f"子代理中间观察 {item['model_round']} / 模型决策前",
                item["observation"]["screenshot_path"],
                {
                    "attempt_id": attempt["id"],
                    "observation_id": item["observation"].get("observation_id"),
                    "source": item["source"],
                    "model_text": item["assistant_text"],
                    "model_tool_proposals": item["tool_calls"],
                    "note": "截图是该次模型调用的输入；下列调用是模型提议，执行结果请看工具 trace。",
                },
            )
    add("子代理返回观察（不代表父代理已验证）", (result.get("last_observation") or {}).get("screenshot_path"))
    for label, owner in [("Slow 证据引用", orchestration.get("decision") or {}), ("子代理证据引用", result)]:
        for ref in owner.get("evidence_refs") or []:
            if isinstance(ref, str) and Path(ref).suffix.lower() in IMAGE_SUFFIXES:
                add(label, ref)
    return frames


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def collect(root: Path, output: Path, embed=False, task_ids=(), model_observations=True) -> dict:
    root = root.resolve()
    images = Images(output.resolve(), embed)
    tasks = []
    episodes = sorted([*(root / "episodes").glob("*"), *(root / "jobs").glob("job-*/episodes/*")])
    for episode in episodes:
        if not episode.is_dir():
            continue
        info = read_json(episode / "episode.json")
        task_id = str(info.get("task_id", episode.name))
        if task_ids and task_id not in task_ids:
            continue
        warnings = []
        if not info:
            warnings.append("缺少 episode.json；停止原因、得分或耗时可能不完整。")
        public_view = load_public_views(episode, warnings)
        if public_view is None:
            # Compatibility for historical, pre-protocol archives only.
            cycles = load_cycles(episode, warnings)
            attempts = load_attempts(episode, cycles, warnings)
            load_jev_trajectories(episode, attempts, warnings)
            if model_observations:
                load_model_observations(episode, cycles, attempts, warnings)
            else:
                warnings.append("已跳过 llm_trace：未提取 General 周期内的模型观察截图。")
        else:
            cycles, attempts = public_view
            if not model_observations:
                for attempt in attempts:
                    attempt["observations"] = []
        cycle_counts = Counter(cycle_id(c) for c in cycles if cycle_id(c))
        duplicate_ids = {cid for cid, count in cycle_counts.items() if count > 1}
        if duplicate_ids:
            warnings.append("轨迹存在重复 cycle_id；对应工具 trace 单独保留，不猜测其周期归属。")
        used = set()
        entries = []
        for position, record in enumerate(cycles, 1):
            orchestration = record.get("orchestration") or {}
            result = orchestration.get("subagent_result") or {}
            cid = cycle_id(record)
            matches = []
            for i, attempt in enumerate(attempts):
                # Cycle IDs and attempt IDs are authoritative; don't join by subgoal text.
                same_cycle = cid and attempt["cycle_id"] == cid
                same_attempt = result.get("attempt_id") and attempt["id"] == result["attempt_id"]
                conflicting_cycle = same_attempt and cid and attempt["cycle_id"] and not same_cycle
                if conflicting_cycle:
                    warning = (
                        f"attempt={attempt['id']} 的 trace cycle_id 与周期记录冲突；"
                        "未按 attempt ID 强行关联。"
                    )
                    if warning not in warnings:
                        warnings.append(warning)
                ambiguous_cycle = cid in duplicate_ids or attempt["cycle_id"] in duplicate_ids
                if (
                    i not in used
                    and not conflicting_cycle
                    and not ambiguous_cycle
                    and (same_cycle or same_attempt)
                ):
                    matches.append(attempt)
                    used.add(i)
            decision = orchestration.get("decision") or {}
            summary = decoded(result.get("summary"))
            agent_id = (decision.get("contract") or {}).get("agent_id")
            for attempt in orchestration.get("attempts", []):
                if attempt["result"].get("attempt_id") == result.get("attempt_id"):
                    agent_id = attempt["contract"].get("agent_id")
            entries.append(
                {
                    "number": record.get("session_step", record.get("step", position)),
                    "phase": record.get("_phase"),
                    "kind": "cycle",
                    "cycle_id": cid,
                    "status": record.get("status"),
                    "decision": decision,
                    "text": record.get("assistant_text") or decision.get("summary") or record.get("result"),
                    "reasoning": "\n\n".join(
                        str(record[k]) for k in ("llm_reasoning", "llm_thinking") if record.get(k)
                    ),
                    "terminal": record.get("terminal_decision"),
                    "result": result,
                    "summary": summary,
                    "usage": orchestration.get("usage"),
                    "jev": jev_evidence(summary, agent_id, matches),
                    "routing": orchestration.get("routing", []),
                    "attempt_results": orchestration.get("attempts", []),
                    "exit_reason": orchestration.get("exit_reason"),
                    "attempts": matches,
                    "frames": add_frames(episode, record, images, matches),
                    "source": record["_source"],
                    "warnings": [],
                }
            )
            if result and not matches:
                entries[-1]["warnings"].append("未找到该子代理尝试的工具 trace；工具明细未知。")
            # Only a next cycle in the same phase can supply the next parent verification.
            next_record = cycles[position] if position < len(cycles) else None
            if next_record and next_record.get("_phase") == record.get("_phase"):
                entries[-1]["next_verification"] = (
                    (next_record.get("orchestration") or {}).get("decision") or {}
                ).get("verification")
        for i, attempt in enumerate(attempts):
            if i in used:
                continue
            warnings.append(f"尝试 {attempt['id'] or '无 ID'} 有 trace，但没有对应的已写入周期；单独保留。")
            record = {"orchestration": {}}
            entries.append(
                {
                    "kind": "trace_only",
                    "number": None,
                    "phase": attempt["phase"],
                    "cycle_id": attempt["cycle_id"],
                    "decision": {"contract": attempt["contract"]},
                    "jev": jev_evidence({}, (attempt.get("contract") or {}).get("agent_id"), [attempt]),
                    "attempts": [attempt],
                    "frames": add_frames(episode, record, images, [attempt]),
                    "source": attempt["source"],
                    "warnings": ["仅有执行 trace，未推断完成状态或父代理验证。"],
                }
            )
        task = read_json(episode / "task.json")
        evaluation = read_json(episode / "evaluation.json")
        score, score_source = None, None
        for value, source in [
            (evaluation.get("score"), "evaluation.json:score"),
            (evaluation.get("raw"), "evaluation.json:raw"),
            (info.get("score"), "episode.json:score"),
        ]:
            if finite_number(value):
                score, score_source = value, source
                break
        if score_source == "episode.json:score":
            warnings.append("evaluation.json 无可用数值得分，使用 episode.json 的记录得分。")
        if info.get("steps") is not None and info["steps"] != len(cycles):
            warnings.append(f"episode.steps={info['steps']}，轨迹周期记录={len(cycles)}。")
        phases = []
        for path in sorted((episode / "phases").glob("*/task.json")):
            phase = read_json(path)
            phases.append(
                {
                    "index": phase.get("phase_index", phase_of(path, episode)),
                    "instruction": phase.get("instruction", ""),
                }
            )
        actions = [a for attempt in attempts for a in attempt["actions"]]
        tasks.append(
            {
                "id": task_id,
                "source": str(episode.relative_to(root)),
                "instruction": task.get("instruction", ""),
                "score": score,
                "score_source": score_source,
                "evaluation": evaluation,
                "status": info.get("status", "unknown"),
                "stop": info.get("stop_reason", "unknown"),
                "seconds": info.get("seconds"),
                "model": info.get("model"),
                "reported_steps": info.get("steps"),
                "cycle_count": len(cycles),
                "attempt_count": len(attempts),
                "tool_count": sum(a["status"] != "result_without_matched_start" for a in actions),
                "unmatched_result_count": sum(a["status"] == "result_without_matched_start" for a in actions),
                "unmatched_start_count": sum(a["status"] == "start_without_matched_result" for a in actions),
                "failed_tool_count": sum(a.get("failure", False) for a in actions),
                "model_observation_count": sum(len(a.get("observations", [])) for a in attempts),
                "jev_turn_count": sum(len((s.get("jev") or {}).get("turns", [])) for s in entries),
                "redacted_count": sum(
                    isinstance(a.get("arguments"), dict) and a["arguments"].get("redacted") is True
                    for a in actions
                ),
                "phases": phases,
                "phase_results": read_json(episode / "phase_results.json", []),
                "warnings": warnings,
                "entries": entries,
            }
        )
        # Frame contexts already retain the compact model evidence. Avoid duplicating
        # every model proposal and historical screenshot path in the HTML payload.
        for attempt in attempts:
            attempt.pop("observations", None)
        print(
            f"  {task_id}: score={score}, cycles={len(cycles)}, attempts={len(attempts)}, "
            f"tool_starts={tasks[-1]['tool_count']}, "
            f"model_observations={tasks[-1]['model_observation_count']}, "
            f"jev_turns={tasks[-1]['jev_turn_count']}",
            flush=True,
        )
    if not tasks:
        raise ValueError(f"No matching episodes found under {root} (episodes/* or jobs/job-*/episodes/*)")
    missing = set(task_ids) - {t["id"] for t in tasks}
    if missing:
        raise ValueError(f"Unknown task IDs: {', '.join(sorted(missing))}")
    counts = Counter(task["id"] for task in tasks)
    for task in tasks:
        if counts[task["id"]] > 1:
            task["warnings"].append("同题存在多份执行记录，分别展示；汇总统计包含每份执行，未挑选最新结果。")
    return {
        "title": root.name,
        "tasks": tasks,
        "images": images.items,
        "count_note": (
            "周期来自 traj / steps；工具调用数为 trace 中 tool_started 事件数（含失败、观察和脱敏调用），"
            "不是 GUI 原子动作数或报告中的估算步数。"
        ),
    }


def render(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return (
        Path(__file__)
        .with_name("jevduo_trajectory_viewer.html")
        .read_text(encoding="utf-8")
        .replace("__TRAJECTORY_DATA__", payload)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        help="Run root with jobs/job-*/episodes/<task>, or archive/job root with episodes/<task>",
    )
    parser.add_argument("-o", "--output", type=Path, help="Default: ROOT/trajectories.html")
    parser.add_argument("--task", action="append", default=[], help="Task ID; repeat to select tasks")
    parser.add_argument("--embed-images", action="store_true", help="Embed screenshots in a standalone HTML")
    parser.add_argument(
        "--skip-model-observations",
        action="store_true",
        help="Skip potentially large llm_trace files; omit General intermediate observations",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing generated HTML")
    args = parser.parse_args()
    output = (args.output or args.root / "trajectories.html").resolve()
    if output.suffix.lower() != ".html":
        parser.error("Output must have an .html extension")
    if output.exists() and not args.force:
        parser.error(f"Output exists; choose another path or use --force: {output}")
    try:
        data = collect(
            args.root,
            output,
            args.embed_images,
            args.task,
            model_observations=not args.skip_model_observations,
        )
        document = render(data)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w" if args.force else "x", encoding="utf-8") as stream:
            stream.write(document)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Export failed: {error}\n")
    print(
        f"Exported {len(data['tasks'])} tasks, {len(data['images'])} unique images "
        f"({sum(i['missing'] for i in data['images'])} missing) → {output}"
    )
    if not args.embed_images:
        print("Images use relative paths; keep the HTML with the archive or use --embed-images.")


if __name__ == "__main__":
    main()
