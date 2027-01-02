"""Dynamic replanning extending Plan-and-Execute (max 3 replans, no duplicate plans)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

from langgraph_service.agent_architectures.budget_manager import BudgetManager
from langgraph_service.agent_architectures.schemas import MAX_REPLANS, ExecutionPlan, PlanTask
from langgraph_service.agent_architectures.task_manager import validate_task_dag


def _plan_signature(tasks: list[PlanTask]) -> str:
    payload = [(t.id, t.tool, t.dependencies) for t in tasks]
    return hashlib.sha256(json.dumps(payload).encode("utf-8")).hexdigest()[:16]


def run_replanning_agent(
    objective: str,
    *,
    customer_id: str | None = None,
    executor_fn: Callable[[PlanTask], dict[str, Any]] | None = None,
    max_replans: int = MAX_REPLANS,
) -> dict[str, Any]:
    """Execute a plan and adapt remaining tasks when findings reveal new requirements."""
    budget = BudgetManager(max_replans=max_replans)
    cid = customer_id or "cust_001"
    tasks: list[PlanTask] = [
        PlanTask(id="T1", description="Retrieve payment history", tool="get_payment_history", arguments={"customer_id": cid}, dependencies=[]),
        PlanTask(id="T2", description="Propose new refund review", tool="hybrid_search", query="duplicate payment refund", dependencies=["T1"]),
    ]
    plan_versions = [{"version": 1, "tasks": [t.id for t in tasks]}]
    seen_sigs = {_plan_signature(tasks)}
    completed: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    version = 1

    e_fn = executor_fn or (lambda t: {"ok": True, "existing_refund": "ref_001" if t.id == "T1" else None})

    while True:
        nxt = next((t for t in tasks if t.status == "pending"), None)
        if nxt is None:
            break
        budget.record_tool()
        res = e_fn(nxt)
        nxt.status = "completed" if res.get("ok", True) else "failed"
        nxt.result = res
        completed.append(nxt.model_dump())
        trace.append({"step": "execute", "task_id": nxt.id, "status": nxt.status, "plan_version": version})

        # Dynamic adaptation: if payment history reveals an EXISTING refund, replan to check status!
        if nxt.id == "T1" and res.get("existing_refund") and budget.replans < max_replans:
            ref_id = str(res["existing_refund"])
            for pending in tasks:
                if pending.status == "pending" and pending.id == "T2":
                    pending.status = "skipped"
            new_task = PlanTask(
                id="T3_REF_STATUS",
                description=f"Retrieve status of existing refund {ref_id}",
                tool="get_refund_details",
                arguments={"refund_id": ref_id},
                dependencies=["T1"],
            )
            candidate = tasks + [new_task]
            sig = _plan_signature(candidate)
            if sig not in seen_sigs:
                validate_task_dag(ExecutionPlan(objective=objective, version=version + 1, tasks=candidate))
                seen_sigs.add(sig)
                tasks = candidate
                version += 1
                budget.replans += 1
                plan_versions.append({"version": version, "tasks": [t.id for t in tasks], "reason": f"Existing refund {ref_id} detected"})
                trace.append({"step": "replan", "new_version": version, "added": new_task.id, "skipped": ["T2"]})

    return {
        "architecture": "replan",
        "objective": objective,
        "plan_versions": plan_versions,
        "completed_tasks": completed,
        "skipped_tasks": [t.model_dump() for t in tasks if t.status == "skipped"],
        "final_answer": f"Completed after {version} plan version(s) ({budget.replans} replan(s)).",
        "status": "completed",
        "execution_trace": trace,
        **budget.summary(),
    }
