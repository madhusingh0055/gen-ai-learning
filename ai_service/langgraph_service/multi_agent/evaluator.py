"""Evaluation dataset & routing accuracy benchmark for multi-agent architectures."""

from __future__ import annotations

from typing import Any

from langgraph_service.multi_agent.architectures.router import deterministic_specialist_route

MULTI_AGENT_EVAL_SET: list[dict[str, str]] = [
    {"message": "I was charged twice for my invoice", "expected": "billing_agent"},
    {"message": "Can I get a refund for duplicate charge?", "expected": "refund_agent"},
    {"message": "App crashes with ERR-503", "expected": "technical_agent"},
    {"message": "What subscription plan is on my account?", "expected": "account_agent"},
    {"message": "What features does CloudDesk offer?", "expected": "knowledge_agent"},
]


def evaluate_specialist_routing() -> dict[str, Any]:
    correct = 0
    mismatches = []
    for row in MULTI_AGENT_EVAL_SET:
        got = deterministic_specialist_route(row["message"])
        if got == row["expected"]:
            correct += 1
        else:
            mismatches.append({"message": row["message"], "expected": row["expected"], "got": got})
    return {"total": len(MULTI_AGENT_EVAL_SET), "correct": correct, "accuracy": round(correct / len(MULTI_AGENT_EVAL_SET), 4), "mismatches": mismatches}
