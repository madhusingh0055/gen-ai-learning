"""Collaborative parallel specialists using LangGraph `Send` + fault tolerance."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from langgraph_service.multi_agent.agents.supervisor import build_default_registry
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import MAX_PARALLEL_AGENTS


def run_collaborative_agents(
    objective: str,
    *,
    customer_id: str | None = None,
    specialists: list[str] | None = None,
    runner_overrides: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    budget = MultiAgentBudget()
    reg = build_default_registry()
    workers = (specialists or ["account_agent", "billing_agent", "technical_agent"])[:MAX_PARALLEL_AGENTS]
    overrides = runner_overrides or {}

    def _run_one(aid: str) -> tuple[str, dict[str, Any]]:
        if aid in overrides:
            return aid, overrides[aid](objective=objective, customer_id=customer_id, budget=budget)
        return aid, reg.invoke(aid, objective=objective, customer_id=customer_id, budget=budget)

    results: dict[str, Any] = {}
    errors: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        futs = [pool.submit(_run_one, aid) for aid in workers]
        for aid, fut in zip(workers, futs):
            try:
                k, res = fut.result()
                results[k] = res
                if res.get("status") == "failed":
                    errors.append({"agent": k, "error": str(res.get("error") or res.get("summary"))})
            except Exception as exc:
                errors.append({"agent": aid, "error": str(exc)})
                results[aid] = {"agent_id": aid, "status": "failed", "summary": str(exc), "error": str(exc)}

    refs = sorted({r for res in results.values() for r in res.get("evidence_refs", [])})
    final = " | ".join(f"[{k}] {v.get('summary', '')}" for k, v in results.items())
    return {
        "architecture": "collaborative",
        "objective": objective,
        "parallel_agents": workers,
        "agent_results": results,
        "evidence_refs": refs,
        "partial_failures": errors,
        "degraded": bool(errors),
        "final_response": final,
        "status": "degraded" if errors else "completed",
        **budget.summary(),
    }
