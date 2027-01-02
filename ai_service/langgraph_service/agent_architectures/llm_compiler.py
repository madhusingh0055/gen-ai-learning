"""LLM Compiler-inspired dependency-aware DAG parallel task scheduler.

Educational note:
- Uses topological levels / ready-task detection + bounded `ThreadPoolExecutor`
  to run independent tasks concurrently while strictly respecting dependencies
  and propagating upstream failures cleanly.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from langgraph_service.agent_architectures.budget_manager import BudgetManager
from langgraph_service.agent_architectures.schemas import MAX_CONCURRENT_TASKS, ExecutionPlan, PlanTask
from langgraph_service.agent_architectures.task_manager import (
    compute_ready_tasks,
    propagate_blocked_tasks,
    validate_task_dag,
)


def default_compiler_plan(objective: str, *, customer_id: str | None = None) -> ExecutionPlan:
    cid = customer_id or "cust_001"
    return ExecutionPlan(
        objective=objective,
        tasks=[
            PlanTask(id="T1", description="Retrieve customer details", tool="get_customer_details", arguments={"customer_id": cid}, dependencies=[]),
            PlanTask(id="T2", description="Retrieve refund policy", tool="hybrid_search", query="refund policy", dependencies=[]),
            PlanTask(id="T3", description="Retrieve payment history", tool="get_payment_history", arguments={"customer_id": cid}, dependencies=["T1"]),
            PlanTask(id="T4", description="Retrieve refund history", tool="get_customer_refunds", arguments={"customer_id": cid}, dependencies=["T1"]),
            PlanTask(id="T5", description="Determine eligibility", tool=None, dependencies=["T2", "T3", "T4"]),
        ],
    )


def run_llm_compiler(
    objective: str,
    *,
    customer_id: str | None = None,
    plan: ExecutionPlan | None = None,
    executor_fn: Callable[[PlanTask], dict[str, Any]] | None = None,
    simulated_delay_ms: float = 0.0,
    max_workers: int = MAX_CONCURRENT_TASKS,
) -> dict[str, Any]:
    budget = BudgetManager(max_concurrent_tasks=max_workers)
    active_plan = plan or default_compiler_plan(objective, customer_id=customer_id)
    validation = validate_task_dag(active_plan)
    tasks = [PlanTask.model_validate(t.model_dump()) for t in active_plan.tasks]

    def _default_exec(t: PlanTask) -> dict[str, Any]:
        if simulated_delay_ms > 0:
            time.sleep(simulated_delay_ms / 1000.0)
        return {"ok": True, "task_id": t.id, "summary": f"Completed {t.description}"}

    e_fn = executor_fn or _default_exec
    waves: list[list[str]] = []
    trace: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    while True:
        ready = compute_ready_tasks(tasks)
        if not ready:
            break
        waves.append([t.id for t in ready])
        with ThreadPoolExecutor(max_workers=min(max_workers, len(ready))) as pool:
            futs = {pool.submit(e_fn, t): t for t in ready}
            for fut, task in futs.items():
                budget.record_tool()
                try:
                    res = fut.result()
                    if res.get("ok", True):
                        task.status = "completed"
                        task.result = res
                        trace.append({"step": "task_done", "task_id": task.id})
                    else:
                        raise RuntimeError(str(res.get("error") or "task_failed"))
                except Exception as exc:
                    task.status = "failed"
                    task.error = str(exc)
                    blocked = propagate_blocked_tasks(tasks)
                    trace.append({"step": "task_failed", "task_id": task.id, "blocked": blocked})

    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    completed = [t.model_dump() for t in tasks if t.status == "completed"]
    failed = [t.model_dump() for t in tasks if t.status in ("failed", "blocked")]
    return {
        "architecture": "compiler",
        "objective": objective,
        "execution_plan": {**active_plan.model_dump(), "topological_order": validation["topological_order"]},
        "execution_waves": waves,
        "completed_tasks": completed,
        "failed_tasks": failed,
        "final_answer": f"Scheduled {len(tasks)} task(s) across {len(waves)} parallel wave(s); {len(completed)} completed, {len(failed)} failed/blocked.",
        "status": "degraded" if failed else "completed",
        "execution_trace": trace,
        "scheduler_time_ms": total_ms,
        **budget.summary(),
    }
