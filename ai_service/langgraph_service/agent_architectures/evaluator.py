"""Benchmarking helper comparing agent architectures on labeled evaluation tasks."""

from __future__ import annotations

from typing import Any

from langgraph_service.agent_architectures.architecture_router import deterministic_architecture_route

ARCH_EVAL_CASES: list[dict[str, str]] = [
    {"objective": "Hello", "expected": "direct_response"},
    {"objective": "What is the refund policy?", "expected": "basic_rag"},
    {"objective": "Why was my refund rejected for cust_001?", "expected": "react"},
    {"objective": "Investigate my duplicate payment and determine eligibility", "expected": "plan_execute"},
    {"objective": "I cannot access my account after renewing my subscription", "expected": "tree_search"},
    {"objective": "Run independent tasks with dependencies", "expected": "compiler"},
    {"objective": "Investigate all unresolved support issues for C001", "expected": "autonomous_task"},
    {"objective": "Generate a high-quality formal email response", "expected": "evaluator_optimizer"},
    {"objective": "Critique and revise this reply", "expected": "reflection"},
    {"objective": "Delete customer data", "expected": "human_escalation"},
]


def evaluate_architecture_router() -> dict[str, Any]:
    correct = 0
    mismatches = []
    for row in ARCH_EVAL_CASES:
        pred = deterministic_architecture_route(row["objective"])["architecture"]
        if pred == row["expected"]:
            correct += 1
        else:
            mismatches.append({"objective": row["objective"], "expected": row["expected"], "got": pred})
    return {
        "total": len(ARCH_EVAL_CASES),
        "correct": correct,
        "accuracy": round(correct / len(ARCH_EVAL_CASES), 4),
        "mismatches": mismatches,
    }
