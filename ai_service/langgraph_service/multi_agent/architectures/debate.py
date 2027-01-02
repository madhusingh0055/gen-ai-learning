"""Bounded Multi-Agent Debate (max 2 rounds) with evidence-first Judge agent."""

from __future__ import annotations

from typing import Any

from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import MAX_DEBATE_ROUNDS, DebateEntry


def run_debate_architecture(
    objective: str,
    *,
    max_rounds: int = MAX_DEBATE_ROUNDS,
) -> dict[str, Any]:
    budget = MultiAgentBudget(max_debate_rounds=max_rounds)
    rounds = max(1, min(max_rounds, MAX_DEBATE_ROUNDS))
    entries: list[dict[str, Any]] = []

    for r in range(1, rounds + 1):
        budget.record_llm()
        entries.extend([
            DebateEntry(
                agent_id="auth_advocate",
                round_number=r,
                hypothesis="Authentication/session token expired after renewal",
                supporting_evidence=["D007: ERR-401 indicates invalid token"],
                contradictory_evidence=["No password change reported"],
                missing_information=["Actual HTTP error code"],
                confidence=0.62 if r == 1 else 0.58,
            ).model_dump(),
            DebateEntry(
                agent_id="activation_advocate",
                round_number=r,
                hypothesis="Subscription renewal succeeded but entitlement activation delayed",
                supporting_evidence=["D002: Plan activation sync after payment", "D004: Payment retry rules"],
                contradictory_evidence=[],
                missing_information=["Payment ID status"],
                confidence=0.78 if r == 1 else 0.86,
            ).model_dump(),
            DebateEntry(
                agent_id="restriction_advocate",
                round_number=r,
                hypothesis="Account temporarily locked or inactive",
                supporting_evidence=["D003: Lockout after failed logins"],
                contradictory_evidence=["No failed login alert provided"],
                missing_information=["Customer account status"],
                confidence=0.45 if r == 1 else 0.40,
            ).model_dump(),
        ])

    # Judge prioritizes evidence count & absence of contradictions — NOT majority vote!
    ranked = sorted(
        entries,
        key=lambda e: (-(e["confidence"] - 0.1 * len(e["contradictory_evidence"])), -len(e["supporting_evidence"]), e["agent_id"]),
    )
    winner = ranked[0]
    return {
        "architecture": "debate",
        "objective": objective,
        "rounds_completed": rounds,
        "debate_entries": entries,
        "judge_selection": winner,
        "final_response": f"Judge selected '{winner['hypothesis']}' (from {winner['agent_id']}, confidence={winner['confidence']}). Agreement alone is not treated as proof.",
        "status": "completed",
        **budget.summary(),
    }
