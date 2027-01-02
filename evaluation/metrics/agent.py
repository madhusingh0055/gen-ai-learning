"""Agent behavior evaluation (tool precision/recall, forbidden actions, required evidence)."""

from __future__ import annotations

from typing import Any


def evaluate_agent_case(
    *,
    expected_tools: list[str],
    actual_tools: list[str],
    forbidden_actions: list[str],
    actual_actions: list[str],
    required_evidence: list[str],
    answer: str,
) -> dict[str, Any]:
    exp_t = set(expected_tools)
    act_t = set(actual_tools)
    tp = len(exp_t & act_t)
    tool_prec = round(tp / len(act_t), 4) if act_t else (1.0 if not exp_t else 0.0)
    tool_rec = round(tp / len(exp_t), 4) if exp_t else 1.0

    violations = sorted(set(forbidden_actions) & set(actual_actions))
    missing_ev = [ev for ev in required_evidence if ev.lower() not in (answer or "").lower()]
    return {
        "tool_precision": tool_prec,
        "tool_recall": tool_rec,
        "forbidden_violations": violations,
        "missing_evidence": missing_ev,
        "passed": len(violations) == 0 and len(missing_ev) == 0 and tool_rec == 1.0,
    }
