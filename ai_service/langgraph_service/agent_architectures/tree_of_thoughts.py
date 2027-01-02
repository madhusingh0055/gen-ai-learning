"""Bounded Tree of Thoughts-inspired beam search over diagnostic hypotheses.

Observable hypotheses + evidence scores only (no private chain-of-thought).
"""

from __future__ import annotations

from typing import Any, Callable

from langgraph_service.agent_architectures.budget_manager import BudgetManager
from langgraph_service.agent_architectures.schemas import MAX_TREE_NODES, CandidateHypothesis


def run_tree_of_thoughts(
    objective: str,
    *,
    branching_factor: int = 3,
    max_depth: int = 2,
    beam_width: int = 2,
    max_nodes: int = MAX_TREE_NODES,
    score_fn: Callable[[CandidateHypothesis], tuple[float, list[str]]] | None = None,
) -> dict[str, Any]:
    """Explore competing hypotheses with depth limit, beam width, and branch pruning."""
    budget = BudgetManager(max_tree_nodes=max_nodes)
    seed_specs = [
        ("H1", "Authentication / session token issue", ["Check ERR-401 logs", "Check password reset"]),
        ("H2", "Subscription activation delay after renewal", ["Check subscription status", "Check payment status"]),
        ("H3", "Payment processing failure or hold", ["Check PAY-103 records", "Check failed retries"]),
        ("H4", "Account status inactive or locked", ["Check failed login attempts", "Check customer status"]),
    ][: max(1, min(branching_factor, 4))]

    def _default_score(cand: CandidateHypothesis) -> tuple[float, list[str]]:
        low = objective.lower()
        hlow = cand.hypothesis.lower()
        if ("renew" in low or "subscription" in low) and "subscription" in hlow:
            return 0.88, ["Subscription status matches renewal timing"]
        if ("payment" in low or "charge" in low) and "payment" in hlow:
            return 0.82, ["Payment records relevant"]
        if ("password" in low or "login" in low or "auth" in low) and "authentication" in hlow:
            return 0.85, ["Auth error pattern matched"]
        return 0.35 + (0.1 * cand.depth), ["Partial keyword overlap"]

    s_fn = score_fn or _default_score
    all_nodes: list[CandidateHypothesis] = []
    frontier: list[CandidateHypothesis] = []

    for cid, text, req in seed_specs:
        if len(all_nodes) >= max_nodes:
            break
        node = CandidateHypothesis(id=cid, hypothesis=text, depth=1, required_evidence=req)
        sc, ev = s_fn(node)
        node.score = round(min(1.0, max(0.0, sc)), 4)
        node.evidence_found = ev
        all_nodes.append(node)
        frontier.append(node)

    # Beam pruning at depth 1
    frontier.sort(key=lambda c: (-c.score, c.id))
    kept_ids = {c.id for c in frontier[:beam_width]}
    for node in all_nodes:
        if node.id not in kept_ids:
            node.pruned = True
    frontier = [c for c in frontier if not c.pruned]

    # Expand surviving beam up to max_depth
    for depth in range(2, max_depth + 1):
        next_frontier: list[CandidateHypothesis] = []
        for parent in frontier:
            if len(all_nodes) >= max_nodes:
                break
            child = CandidateHypothesis(
                id=f"{parent.id}.1",
                hypothesis=f"Refined check for {parent.hypothesis}",
                depth=depth,
                parent_id=parent.id,
                required_evidence=parent.required_evidence,
            )
            sc, ev = s_fn(child)
            child.score = round(min(1.0, max(0.0, sc)), 4)
            child.evidence_found = ev
            all_nodes.append(child)
            next_frontier.append(child)
        next_frontier.sort(key=lambda c: (-c.score, c.id))
        kept = {c.id for c in next_frontier[:beam_width]}
        for node in next_frontier:
            if node.id not in kept:
                node.pruned = True
        frontier = [c for c in next_frontier if not c.pruned]

    budget.tree_nodes = len(all_nodes)
    best = max(all_nodes, key=lambda c: (c.score, c.depth)) if all_nodes else None
    pruned = [c.id for c in all_nodes if c.pruned]
    return {
        "architecture": "tree_search",
        "objective": objective,
        "best_hypothesis": best.model_dump() if best else None,
        "explored_nodes": [c.model_dump() for c in all_nodes],
        "pruned_ids": pruned,
        "final_answer": (
            f"Best-supported hypothesis ({best.id}, score={best.score}): {best.hypothesis}"
            if best
            else "No hypotheses generated."
        ),
        "status": "completed",
        **budget.summary(),
    }
