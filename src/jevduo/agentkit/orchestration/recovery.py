"""Conservative delivery recovery from durable, pre-dispatch tool intents."""
from __future__ import annotations

import json

KNOWN_DELIVERIES = frozenset({
    "not_delivered", "not_sent", "not_dispatched", "delivered_verified", "confirmed", "not_applicable",
})


def delivery_receipt(result: dict) -> dict:
    """Keep public delivery metadata even when the payload contains private text."""
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    error = result.get("error") if isinstance(result.get("error"), dict) else {}
    disposition = data.get("disposition", error.get("disposition", {}))
    if not isinstance(disposition, dict):
        disposition = {}
    return {"delivery": result.get("delivery", disposition.get("delivery")),
            "unsafe_to_replay": result.get("unsafe_to_replay", False)}


def interrupted_delivery(records, attempt_id: str) -> dict:
    active = None
    cycle_id = None
    unresolved = []
    for record in records:
        if (record.get("event") == "dispatch_started"
            and (record.get("state", {}).get("pending") or {}).get("attempt_id") == attempt_id):
            cycle_id = record.get("cycle_id")
        if record.get("attempt_id") != attempt_id:
            continue
        event = record.get("event")
        if event == "tool_started":
            if active is not None:
                unresolved.append(active)
            active = None if record.get("readonly") is True else {
                "tool": record.get("tool_name"), "delivery": "delivery_uncertain",
            }
        elif event in {"tool_finished", "tool_failed"}:
            if active is not None:
                result = record.get("result") or {}
                receipt = delivery_receipt(result if isinstance(result, dict) else {})
                confirmed = receipt["delivery"] in KNOWN_DELIVERIES
                if (not confirmed or receipt["unsafe_to_replay"]) and not (
                    event == "tool_failed" and record.get("error_type") == "BudgetExceeded"
                ):
                    unresolved.append(active)
            active = None
    if active is not None:
        unresolved.append(active)
    return {"message": "Prior attempt requires fresh verification", "unresolved_delivery": bool(unresolved),
            "cycle_id": cycle_id, "pending_tools": unresolved, "recovery": {"must_reobserve": True}}


def unresolved_history(history: list[dict]) -> bool:
    """Report explicit unresolved delivery, independently of plugin action lists."""
    for cycle in history:
        result = cycle.get("subagent_result") or {}
        try:
            summary = json.loads(result.get("summary", ""))
        except (ValueError, TypeError):
            continue
        if isinstance(summary, dict) and summary.get("unresolved_delivery") is True:
            return True
    return False
