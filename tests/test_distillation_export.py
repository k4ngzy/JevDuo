"""Focused synthetic fixtures for fail-closed public GUI distillation export."""

from __future__ import annotations

import base64
import copy
import json
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from jevduo.reporting.distillation import export_distillation


def png(color: str = "white") -> bytes:
    stream = BytesIO()
    Image.new("RGB", (3, 2), color).save(stream, format="PNG")
    return stream.getvalue()


def image_message(path: Path, observation_id: str, data: bytes) -> dict:
    encoded = base64.b64encode(data).decode("ascii")
    return {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {"observation": {"observation_id": observation_id, "screenshot_path": str(path)}}
                ),
            },
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ],
    }


def call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}


def click(call_id: str = "click-1", code: str = "pyautogui.click(0.5, 0.5)") -> dict:
    return call(call_id, "execute_pyautogui_code", {"code": code})


def action(call_id: str = "click-1", code: str = "pyautogui.click(50, 50)") -> dict:
    return {
        "name": "execute_pyautogui_code",
        "tool_call_id": call_id,
        "arguments": {"code": code},
        "coordinate_projection": {"coordinate_type": "relative", "screen_size": [100, 100]},
        "status": "finished",
        "failure": False,
        "result": {"ok": True, "delivery": "confirmed", "unsafe_to_replay": False},
        "source": "public:1",
        "result_source": "public:2",
    }


def trace_row(
    episode: Path,
    current: dict,
    calls: list[dict],
    inference_id: str,
    *,
    previous: str | None = None,
    receipt: dict | None = None,
    slots: list[str] | None = None,
) -> dict:
    initial = {
        "task": "Edit the document",
        "contract": {
            "subgoal_id": "goal",
            "agent_id": "gui",
            "goal": "Perform the requested edit",
            "success_criteria": ["The edit is visible"],
            "constraints": ["Preserve other content"],
        },
        "application": "Editor",
        "text_slots": [{"slot_id": index, "text": text} for index, text in enumerate(slots or [])],
        "notes": [{"key": "n", "text": "exact context"}],
        "prior_attempts": [],
    }
    messages: list[dict] = [
        {"role": "system", "content": "Teacher system prompt"},
        {"role": "user", "content": [{"type": "text", "text": json.dumps(initial, ensure_ascii=False)}]},
    ]
    if previous is not None:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": previous, "type": "function", "function": {"name": "previous"}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": previous,
                    "content": json.dumps(receipt or {"ok": True, "delivery": "confirmed"}),
                },
            ]
        )
    messages.append(current)
    return {
        "agent_path": "subagents/gui/a1",
        "llm_trace": {
            "request": {"messages": messages, "tools": []},
            "response": {
                "provider_response": {
                    "inference_id": inference_id,
                    "attempt": 1,
                    "id": f"provider-{inference_id}",
                }
            },
            "assistant_tool_calls": calls,
        },
    }


def make_episode(
    root: Path,
    rows: list[dict],
    actions: list[dict],
    *,
    outcome: str = "achieved",
    exit_reason: str = "criteria_claimed",
    last_observation: dict | None = None,
    score: float = 1.0,
    status: str = "scored",
    bound_text: list[str] | None = None,
) -> Path:
    episode = root / "episodes" / "001"
    episode.mkdir(parents=True)
    (episode / "before.png").write_bytes(png())
    (episode / "after.png").write_bytes(png("black"))
    result = {
        "attempt_id": "a1",
        "subgoal_id": "goal",
        "outcome": outcome,
        "exit_reason": exit_reason,
        "summary": "{}",
        "last_observation": last_observation
        or {"observation_id": "final", "screenshot_path": str(episode / "after.png")},
    }
    attempt = {
        "id": "a1",
        "cycle_id": "c1",
        "contract": {"agent_id": "gui", "subgoal_id": "goal"},
        "trajectory_sources": [
            {
                "format": "model-observations-v1",
                "path": "trace.jsonl",
                "agent_path": "subagents/gui/a1",
                "teacher_eligible": True,
            }
        ],
        "actions": actions,
    }
    if bound_text is not None:
        attempt["contract"]["agent_input"] = {"text": bound_text}
    cycle = {
        "orchestration": {
            "cycle_id": "c1",
            "decision": {"action": "SUCCESS"},
            "attempts": [{"contract": attempt["contract"], "result": result}],
            "subagent_result": result,
        }
    }
    view = {"schema_version": 1, "cycles": [cycle], "attempts": [attempt], "warnings": []}
    (episode / "view.json").write_text(json.dumps(view), encoding="utf-8")
    (episode / "trace.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    (episode / "agent_result.json").write_text(
        json.dumps({"protocol_version": 1, "exports": {"view_path": "view.json"}}), encoding="utf-8"
    )
    (episode / "episode.json").write_text(
        json.dumps({"task_id": "task-001", "status": status}), encoding="utf-8"
    )
    (episode / "evaluation.json").write_text(json.dumps({"score": score}), encoding="utf-8")
    return episode


def standard_fixture(root: Path) -> Path:
    episode = root / "episodes" / "001"
    before = image_message(episode / "before.png", "obs-1", png())
    after = image_message(episode / "after.png", "obs-2", png("black"))
    finish = call("finish-1", "finish_task", {"status": "success", "answer": "Done"})
    rows = [
        trace_row(episode, before, [click()], "inf-1"),
        trace_row(episode, after, [finish], "inf-2", previous="click-1"),
    ]
    return make_episode(root, rows, [action()])


def run_export(root: Path, output: Path, **kwargs) -> tuple[list[dict], list[dict], dict]:
    manifest = export_distillation(root, output, **kwargs)
    samples = [json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()]
    rejected = [json.loads(line) for line in (output / "rejected.jsonl").read_text().splitlines()]
    return samples, rejected, manifest


def single_action_fixture(
    root: Path, *, tool: dict | None = None, public_actions: list[dict] | None = None
) -> Path:
    episode = root / "episodes" / "001"
    row = trace_row(
        episode,
        image_message(episode / "before.png", "obs-1", png()),
        [tool or click()],
        "inf-1",
    )
    return make_episode(
        root, [row], [action()] if public_actions is None else public_actions, outcome="yielded"
    )


def test_teacher_eligibility_is_an_explicit_public_declaration(tmp_path):
    standard_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    view_path = episode / "view.json"
    view = json.loads(view_path.read_text())
    source = view["attempts"][0]["trajectory_sources"][0]
    source["teacher_eligible"] = False
    source["agent_path"] = "subagents/general/a1"
    view["attempts"][0]["contract"]["agent_id"] = "general"
    view["cycles"][0]["orchestration"]["attempts"][0]["contract"]["agent_id"] = "general"
    view_path.write_text(json.dumps(view))
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    for row in rows:
        row["agent_path"] = "subagents/general/a1"
    rows[0]["llm_trace"]["assistant_tool_calls"] = [
        call("write-1", "execute_pyautogui_code", {"code": "pyautogui.write('demo')"})
    ]
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")

    assert samples == []
    assert [row["reason"] for row in rejected] == ["teacher_not_eligible"]


def test_positive_click_and_finish_preserve_original_coordinates_and_provenance(tmp_path):
    standard_fixture(tmp_path)
    samples, rejected, manifest = run_export(tmp_path, tmp_path / "out")

    assert rejected == []
    assert [sample["teacher_action"]["name"] for sample in samples] == [
        "execute_pyautogui_code",
        "finish_task",
    ]
    click_sample = samples[0]
    assert click_sample["teacher_action"]["arguments"]["code"] == "pyautogui.click(0.5, 0.5)"
    assert click_sample["execution"]["arguments"]["code"] == "pyautogui.click(50, 50)"
    assert click_sample["inference_id"] == "inf-1"
    assert click_sample["system"] == "Teacher system prompt"
    assert click_sample["provider_attempt"] == 1
    assert click_sample["call_id"] == "provider-inf-1"
    assert click_sample["post_observation"]["observation_id"] == "obs-2"
    assert "execution" not in samples[1]
    assert manifest["sample_count"] == 2
    assert "base64" not in (tmp_path / "out" / "samples.jsonl").read_text()
    for sample in samples:
        for relative in sample["pre_observation"]["images"]:
            with Image.open(tmp_path / "out" / relative) as image:
                image.verify()


def test_unicode_text_is_quarantined_then_explicit_review_admits_with_exact_post(tmp_path):
    text = "你好, café\nline two"
    tool = call("text-1", "input_text_slot", {"slot_id": 0, "replace": True, "press_enter": False})
    episode = tmp_path / "episodes" / "001"
    row = trace_row(
        episode,
        image_message(episode / "before.png", "text-before", png()),
        [tool],
        "text-inf",
        slots=[text],
    )
    text_action = action("text-1")
    text_action.pop("coordinate_projection")
    text_action.update(
        name="input_text_slot", arguments={"slot_id": 0, "replace": True, "press_enter": False}
    )
    make_episode(tmp_path, [row], [text_action], outcome="yielded", bound_text=[text])

    samples, rejected, _ = run_export(tmp_path, tmp_path / "default")
    assert samples == []
    assert [row["reason"] for row in rejected] == ["text_unverified"]

    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "reviews": [
                    {
                        "episode": "episodes/001",
                        "attempt_id": "a1",
                        "inference_id": "text-inf",
                        "text_verified": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    samples, rejected, _ = run_export(tmp_path, tmp_path / "reviewed", review=review)
    assert rejected == []
    assert len(samples) == 1
    assert samples[0]["initial_request"]["text_slots"][0]["text"] == text
    assert samples[0]["post_observation"]["source"] == "attempt_last_observation"
    assert samples[0]["text_verified"] is True


@pytest.mark.parametrize(("arguments", "bound_text", "reason"), [
    ({"slot_id": 1}, ["Expected", "Different"], "conflicting_action_arguments"),
    ({"slot_id": 0, "press_enter": True}, ["Expected", "Different"], "conflicting_action_arguments"),
    ({"slot_id": 0}, ["Different", "Expected"], "conflicting_text_slot"),
])
def test_text_review_cannot_admit_mismatched_execution_arguments(tmp_path, arguments, bound_text, reason):
    episode = tmp_path / "episodes" / "001"
    rows = [trace_row(
        episode, image_message(episode / "before.png", "before", png()),
        [call("slot", "input_text_slot", {"slot_id": 0})], "inf-slot",
        slots=["Expected", "Different"],
    )]
    executed = action("slot")
    executed.pop("coordinate_projection")
    executed.update(name="input_text_slot", arguments=arguments)
    make_episode(tmp_path, rows, [executed], outcome="yielded", bound_text=bound_text)
    sidecar = tmp_path / "review.json"
    sidecar.write_text(json.dumps({"reviews": [{
        "episode": "episodes/001", "attempt_id": "a1", "inference_id": "inf-slot", "text_verified": True,
    }]}))
    samples, rejected, _ = run_export(tmp_path, tmp_path / "out", review=sidecar)
    assert samples == []
    assert [row["reason"] for row in rejected] == [reason]


def test_code_projection_must_reproduce_the_executed_pixel_coordinates(tmp_path):
    single_action_fixture(tmp_path, public_actions=[action(code="pyautogui.click(30, 30)")])
    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")
    assert samples == []
    assert [row["reason"] for row in rejected] == ["conflicting_action_arguments"]


def test_partial_score_requires_independent_subcriteria_review(tmp_path):
    episode = standard_fixture(tmp_path)
    (episode / "evaluation.json").write_text(json.dumps({"score": 0.75}))
    samples, rejected, _ = run_export(tmp_path, tmp_path / "unreviewed", min_reward=0.75)
    assert samples == []
    assert [row["reason"] for row in rejected] == ["subcriteria_unverified"]

    sidecar = tmp_path / "review.json"
    review = {
        "episode": "episodes/001", "score": 0.8, "subcriteria_passed": True,
        "subcriteria_evidence": {"required edit": "Official item check passed and matches the screenshot"},
    }
    sidecar.write_text(json.dumps({"reviews": [review]}))
    samples, rejected, _ = run_export(tmp_path, tmp_path / "stale", min_reward=0.75, review=sidecar)
    assert samples == []
    assert [row["reason"] for row in rejected] == ["subcriteria_unverified"]

    sidecar.write_text(json.dumps({"reviews": [{**review, "score": 0.75}]}))
    samples, rejected, _ = run_export(tmp_path, tmp_path / "reviewed", min_reward=0.75, review=sidecar)
    assert len(samples) == 2
    assert rejected == []


@pytest.mark.parametrize(
    ("score", "status", "reason"),
    [
        (0.5, "scored", "reward_not_admitted"),
        (1.5, "scored", "reward_not_admitted"),
        (1.0, "success", "episode_not_scored"),
    ],
)
def test_authoritative_reward_and_scored_status_are_required(tmp_path, score, status, reason):
    standard_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    evaluation = json.loads((episode / "evaluation.json").read_text())
    evaluation["score"] = score
    (episode / "evaluation.json").write_text(json.dumps(evaluation))
    info = json.loads((episode / "episode.json").read_text())
    info["status"] = status
    (episode / "episode.json").write_text(json.dumps(info))

    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")
    assert samples == []
    assert [row["reason"] for row in rejected] == [reason]


@pytest.mark.parametrize(
    ("outcome", "exit_reason", "reason"),
    [
        ("blocked", "model_reported_blocker", "attempt_not_admissible"),
        ("failed", "RuntimeError", "attempt_not_admissible"),
        ("yielded", "unsafe_to_replay", "unsafe_to_replay"),
    ],
)
def test_blocked_failed_and_unsafe_attempts_are_rejected(tmp_path, outcome, exit_reason, reason):
    single_action_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    view_path = episode / "view.json"
    view = json.loads(view_path.read_text())
    result = view["cycles"][0]["orchestration"]["subagent_result"]
    result["outcome"] = outcome
    result["exit_reason"] = exit_reason
    view["cycles"][0]["orchestration"]["attempts"][0]["result"] = result
    view_path.write_text(json.dumps(view))

    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")
    assert samples == []
    assert [row["reason"] for row in rejected] == [reason]


def test_not_sent_missing_and_duplicate_correlation_are_rejected(tmp_path):
    # A following request supplies the local not_sent receipt for the rejected action.
    standard_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    view_path = episode / "view.json"
    view = json.loads(view_path.read_text())
    view["attempts"][0]["actions"] = []
    view_path.write_text(json.dumps(view))
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    tool_message = rows[1]["llm_trace"]["request"]["messages"][-2]
    tool_message["content"] = json.dumps({"ok": False, "delivery": "not_sent"})
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    samples, rejected, _ = run_export(tmp_path, tmp_path / "not-sent")
    assert [sample["teacher_action"]["name"] for sample in samples] == ["finish_task"]
    assert [row["reason"] for row in rejected] == ["action_not_sent"]

    single_action_fixture(tmp_path / "missing", public_actions=[])
    _, rejected, _ = run_export(tmp_path / "missing", tmp_path / "missing-out")
    assert [row["reason"] for row in rejected] == ["missing_public_action"]

    single_action_fixture(tmp_path / "duplicate", public_actions=[action(), copy.deepcopy(action())])
    _, rejected, _ = run_export(tmp_path / "duplicate", tmp_path / "duplicate-out")
    assert [row["reason"] for row in rejected] == ["duplicate_public_action"]


def test_invalid_multiple_calls_and_standalone_screenshot_do_not_guess_order(tmp_path):
    two = [click(), call("wait-1", "wait_for_state", {"seconds": 1})]
    single_action_fixture(tmp_path / "multiple", tool=two[0])
    episode = tmp_path / "multiple" / "episodes" / "001"
    row = json.loads((episode / "trace.jsonl").read_text())
    row["llm_trace"]["assistant_tool_calls"] = two
    (episode / "trace.jsonl").write_text(json.dumps(row) + "\n")
    samples, rejected, _ = run_export(tmp_path / "multiple", tmp_path / "multiple-out")
    assert samples == []
    assert [row["reason"] for row in rejected] == ["invalid_multiple_calls"]

    screenshot = call("shot", "take_screenshot", {})
    single_action_fixture(tmp_path / "shot", tool=screenshot, public_actions=[])
    samples, rejected, _ = run_export(tmp_path / "shot", tmp_path / "shot-out")
    assert samples == []
    assert [row["reason"] for row in rejected] == ["standalone_take_screenshot"]


def test_appended_empty_screenshot_produces_only_the_primary_sample(tmp_path):
    standard_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    rows[0]["llm_trace"]["assistant_tool_calls"].append(call("shot-1", "take_screenshot", {}))
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")
    assert rejected == []
    assert len(samples) == 2
    assert samples[0]["teacher_action"]["tool_call_id"] == "click-1"
    assert samples[0]["appended_take_screenshot"] == {"tool_call_id": "shot-1"}


@pytest.mark.parametrize(
    "code",
    [
        "pyautogui.click(1, 2)\npyautogui.press('enter')",
        "pyautogui.click(1, 2, clicks=4)",
        "pyautogui.click(1, 2, clicks=None)",
        "pyautogui.press(['left', 'right'])",
        "pyautogui.press('enter', presses=2)",
        "pyautogui.press('enter', presses=None)",
        "pyautogui.press('a')",
        "pyautogui.keyDown('v')",
        "pyautogui.hotkey('ctrl', 'v')",
        "pyautogui.sleep(0.1)",
    ],
)
def test_non_atomic_execute_code_is_rejected(tmp_path, code):
    single_action_fixture(tmp_path, tool=click(code=code))
    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")
    assert samples == []
    assert [row["reason"] for row in rejected] == ["non_atomic_code"]


def test_missing_current_screenshot_is_rejected_even_with_older_image(tmp_path):
    standard_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    rows[1]["llm_trace"]["request"]["messages"][-1]["content"].pop()
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")
    assert samples == []
    assert [(row["step"], row["reason"]) for row in rejected] == [
        (1, "missing_current_screenshot"),
        (2, "missing_current_screenshot"),
    ]


def test_post_action_requires_previous_tool_call_id_in_next_history(tmp_path):
    standard_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    messages = rows[1]["llm_trace"]["request"]["messages"]
    messages[-2]["tool_call_id"] = "unrelated"
    messages[-3]["tool_calls"][0]["id"] = "unrelated"
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")
    assert [sample["teacher_action"]["name"] for sample in samples] == ["finish_task"]
    assert [row["reason"] for row in rejected] == ["unlinked_post_observation"]


def test_attempt_rejects_reused_primary_and_missing_appended_ids(tmp_path):
    standard_fixture(tmp_path / "duplicate")
    episode = tmp_path / "duplicate" / "episodes" / "001"
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    rows[1]["llm_trace"]["assistant_tool_calls"][0]["id"] = "click-1"
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    samples, rejected, _ = run_export(tmp_path / "duplicate", tmp_path / "duplicate-out")
    assert samples == []
    assert [row["reason"] for row in rejected] == ["duplicate_model_tool_call_id"]

    standard_fixture(tmp_path / "appended")
    episode = tmp_path / "appended" / "episodes" / "001"
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    rows[0]["llm_trace"]["assistant_tool_calls"].append(call("", "take_screenshot", {}))
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    samples, rejected, _ = run_export(tmp_path / "appended", tmp_path / "appended-out")
    assert [sample["teacher_action"]["name"] for sample in samples] == ["finish_task"]
    assert [row["reason"] for row in rejected] == ["missing_tool_call_id"]


def test_post_observation_must_have_a_new_identity_and_follow_exact_receipt(tmp_path):
    standard_fixture(tmp_path / "same")
    episode = tmp_path / "same" / "episodes" / "001"
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    current = rows[1]["llm_trace"]["request"]["messages"][-1]
    observation = json.loads(current["content"][0]["text"])
    observation["observation"]["observation_id"] = "obs-1"
    current["content"][0]["text"] = json.dumps(observation)
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    samples, rejected, _ = run_export(tmp_path / "same", tmp_path / "same-out")
    assert [sample["teacher_action"]["name"] for sample in samples] == ["finish_task"]
    assert [row["reason"] for row in rejected] == ["stale_post_observation"]

    standard_fixture(tmp_path / "ordered")
    episode = tmp_path / "ordered" / "episodes" / "001"
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    messages = rows[1]["llm_trace"]["request"]["messages"]
    current = messages.pop()
    messages.insert(2, current)
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    samples, rejected, _ = run_export(tmp_path / "ordered", tmp_path / "ordered-out")
    assert [sample["teacher_action"]["name"] for sample in samples] == ["finish_task"]
    assert [row["reason"] for row in rejected] == ["post_observation_before_receipt"]


def test_final_action_rejects_pre_action_last_observation_identity(tmp_path):
    single_action_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    view_path = episode / "view.json"
    view = json.loads(view_path.read_text())
    for cycle in view["cycles"]:
        results = [cycle["orchestration"]["subagent_result"]]
        results.append(cycle["orchestration"]["attempts"][0]["result"])
        for result in results:
            result["last_observation"]["observation_id"] = "obs-1"
    view_path.write_text(json.dumps(view))

    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")
    assert samples == []
    assert [row["reason"] for row in rejected] == ["stale_post_observation"]


def test_three_consecutive_identical_no_effect_actions_are_quarantined(tmp_path):
    root = tmp_path
    episode = root / "episodes" / "001"
    rows = []
    actions = []
    for index in range(3):
        call_id = f"click-{index + 1}"
        previous = f"click-{index}" if index else None
        rows.append(
            trace_row(
                episode,
                image_message(episode / "before.png", f"obs-{index + 1}", png()),
                [click(call_id)],
                f"inf-{index + 1}",
                previous=previous,
            )
        )
        actions.append(action(call_id))
    make_episode(
        root,
        rows,
        actions,
        outcome="yielded",
        last_observation={"observation_id": "obs-final", "screenshot_path": str(episode / "before.png")},
    )

    samples, rejected, _ = run_export(root, root / "out")
    assert samples == []
    assert [row["reason"] for row in rejected] == ["repeated_no_effect"] * 3
    samples, rejected, _ = run_export(root, root / "selected", steps=[2])
    assert samples == []
    assert [(row["step"], row["reason"]) for row in rejected] == [(2, "repeated_no_effect")]


def test_duplicate_public_attempt_disqualifies_every_copy(tmp_path):
    standard_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    view_path = episode / "view.json"
    view = json.loads(view_path.read_text())
    view["attempts"].append(copy.deepcopy(view["attempts"][0]))
    view_path.write_text(json.dumps(view))

    samples, rejected, _ = run_export(tmp_path, tmp_path / "out")

    assert samples == []
    assert [row["reason"] for row in rejected] == ["duplicate_public_attempt"]


def test_output_is_never_overwritten_and_empty_directory_is_allowed(tmp_path):
    standard_fixture(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    samples, _, _ = run_export(tmp_path, output)
    assert len(samples) == 2
    before = (output / "samples.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        export_distillation(tmp_path, output)
    assert (output / "samples.jsonl").read_bytes() == before


def test_default_preserves_history_while_optional_filters_narrow_it(tmp_path):
    standard_fixture(tmp_path)
    episode = tmp_path / "episodes" / "001"
    rows = [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
    historical = image_message(episode / "before.png", "historical", png("white"))
    rows[1]["llm_trace"]["request"]["messages"].insert(2, historical)
    compacted = {
        "role": "user",
        "content": json.dumps(
            {"observation": {"observation_id": "compacted-text", "screenshot_path": "removed.png"}}
        ),
    }
    rows[1]["llm_trace"]["request"]["messages"].insert(3, compacted)
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    samples, _, _ = run_export(tmp_path, tmp_path / "all")
    assert len(samples[1]["recent_history"]) == 4
    assert "compacted-text" in json.dumps(samples[1]["recent_history"])
    samples, _, _ = run_export(
        tmp_path, tmp_path / "narrow", history_steps=0, screenshots=0, attempt_ids=["a1"], steps=[2]
    )
    assert len(samples) == 1
    assert samples[0]["recent_history"] == []
    assert len(samples[0]["messages"][-1]["content"]) == 2
    samples, _, _ = run_export(tmp_path, tmp_path / "images-only", screenshots=0, steps=[2])
    assert "compacted-text" in json.dumps(samples[0]["recent_history"])
    historical_output = next(
        message
        for message in samples[0]["recent_history"]
        if "historical" in json.dumps(message)
    )
    assert len(historical_output["content"]) == 1
    with pytest.raises(ValueError, match="Unknown attempt-id"):
        export_distillation(tmp_path, tmp_path / "unknown", attempt_ids=["absent"])
