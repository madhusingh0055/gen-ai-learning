"""Bounded goal-oriented autonomous task agent with duplicate & budget guards.

Security rules:
- Never executes write actions directly (flags `pending_approvals` for HITL).
- Never runs indefinitely — capped by `max_plan_tasks`, `max_tool_calls`, and `max_iterations`.
"""

from __future__ import annotations

from typing import Any, Callable

from langgraph_service.agent_architectures.budget_manager import BudgetManager
from langgraph_service.agent_architectures.schemas import MAX_PLAN_TASKS, PlanTask


def run_autonomous_agent(
    objective: str,
    *,
    customer_id: str | None = None,
    max_tasks: int = MAX_PLAN_TASKS,
    executor_fn: Callable[[PlanTask], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    budget = BudgetManager(max_plan_tasks=max_tasks, max_tool_calls=max_tasks + 2)
    cid = customer_id or "cust_001"
    queue: list[PlanTask] = [
        PlanTask(id="A1", description="Inspect customer profile", tool="get_customer_details", arguments={"customer_id": cid}, priority=5),
        PlanTask(id="A2", description="Inspect unresolved support tickets", tool="get_customer_tickets", arguments={"customer_id": cid}, priority=4),
        PlanTask(id="A3", description="Inspect recent refunds and payments", tool="get_customer_refunds", arguments={"customer_id": cid}, priority=3),
    ]
    seen_descs = {t.description.lower() for t in queue}
    completed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    pending_approvals: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    e_fn = executor_fn or (lambda t: {"ok": True, "summary": f"Completed {t.description}", "needs_write": False})

    iterations = 0
    while True:
        pending = sorted([t for t in queue if t.status == "pending"], key=lambda x: (-x.priority, x.id))
        if not pending:
            break
        exceeded = budget.check_exceeded()
        if exceeded:
            trace.append({"step": "budget_stop", "reason": exceeded})
            break
        iterations += 1
        task = pending[0]
        task.status = "running"
        budget.record_tool()
        try:
            res = e_fn(task)
            if res.get("needs_write"):
                pending_approvals.append({"task_id": task.id, "description": task.description, "reason": "Requires HITL approval"})
                task.status = "skipped"
                trace.append({"step": "needs_hitl", "task_id": task.id})
            elif res.get("ok", True):
                task.status = "completed"
                task.result = res
                completed.append(task.model_dump())
                trace.append({"step": "completed", "task_id": task.id})
                # Optionally queue one bounded follow-up task without duplicates
                follow_up = res.get("follow_up_task")
                if isinstance(follow_up, str) and follow_up.strip() and follow_up.lower() not in seen_descs and len(queue) < max_tasks:
                    seen_descs.add(follow_up.lower())
                    queue.append(PlanTask(id=f"A{len(queue)+1}", description=follow_up.strip(), tool=None, priority=2))
            else:
                raise RuntimeError(str(res.get("error") or "task_failed"))
        except Exception as exc:
            task.status = "failed"
            task.error = str(exc)
            failed.append(task.model_dump())
            trace.append({"step": "failed", "task_id": task.id, "error": str(exc)})

    status = "needs_approval" if pending_approvals else ("degraded" if failed else "completed")
    return {
        "architecture": "autonomous_task",
        "objective": objective,
        "completed_tasks": completed,
        "failed_tasks": failed,
        "pending_approvals": pending_approvals,
        "final_answer": f"Goal report: {len(completed)} completed, {len(failed)} failed, {len(pending_approvals)} awaiting approval.",
        "iterations": iterations,
        "status": status,
        "execution_trace": trace,
        **budget.summary(),
    }
