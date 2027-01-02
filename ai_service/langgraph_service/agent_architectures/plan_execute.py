"""Plan-and-Execute agent with strict DAG validation and task tracking."""

from __future__ import annotations

import time
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from langgraph_service.agent_architectures.budget_manager import BudgetManager
from langgraph_service.agent_architectures.schemas import ExecutionPlan, PlanTask
from langgraph_service.agent_architectures.state import AgentArchitectureState
from langgraph_service.agent_architectures.task_manager import propagate_blocked_tasks, validate_task_dag
from langgraph_service.agentic_rag.nodes import invoke_read_tool_safe


def default_investigation_plan(objective: str, *, customer_id: str | None = None) -> ExecutionPlan:
    cid = customer_id or "cust_001"
    return ExecutionPlan(
        objective=objective,
        version=1,
        tasks=[
            PlanTask(id="T1", description="Retrieve customer details", tool="get_customer_details", arguments={"customer_id": cid}, dependencies=[]),
            PlanTask(id="T2", description="Retrieve payment history", tool="get_payment_history", arguments={"customer_id": cid}, dependencies=["T1"]),
            PlanTask(id="T3", description="Retrieve refund policy", tool="hybrid_search", query="duplicate payment refund policy", dependencies=[]),
            PlanTask(id="T4", description="Determine eligibility and summarize resolution", tool=None, dependencies=["T2", "T3"]),
        ],
    )


def build_plan_execute_graph(
    *,
    plan_fn: Callable[[str, str | None], ExecutionPlan] | None = None,
    executor_fn: Callable[[PlanTask], dict[str, Any]] | None = None,
):
    p_fn = plan_fn or (lambda obj, cid: default_investigation_plan(obj, customer_id=cid))

    def _default_exec(task: PlanTask) -> dict[str, Any]:
        if task.tool is None:
            return {"ok": True, "summary": f"Synthesized: {task.description}"}
        evs, meta = invoke_read_tool_safe(task.tool, query=task.query, arguments=task.arguments)
        return {"ok": bool(meta.get("ok", True)), "evidence": evs, "meta": meta}

    e_fn = executor_fn or _default_exec

    def plan_node(state: AgentArchitectureState) -> dict[str, Any]:
        plan = p_fn(state["objective"], state.get("customer_id"))
        validation = validate_task_dag(plan)
        return {
            "execution_plan": {**plan.model_dump(), "topological_order": validation["topological_order"]},
            "plan_versions": [{"version": plan.version, "tasks": [t.id for t in plan.tasks]}],
            "execution_trace": [{"step": "plan", "tasks": validation["topological_order"]}],
        }

    def execute_node(state: AgentArchitectureState) -> dict[str, Any]:
        plan_data = state["execution_plan"]
        order: list[str] = plan_data["topological_order"]
        tasks = [PlanTask.model_validate(t) for t in plan_data["tasks"]]
        task_map = {t.id: t for t in tasks}
        completed, failed, evs, trace = [], [], [], []
        for tid in order:
            t = task_map[tid]
            if t.status == "blocked":
                failed.append(t.model_dump())
                continue
            try:
                res = e_fn(t)
                if res.get("ok", True):
                    t.status = "completed"
                    t.result = res
                    completed.append(t.model_dump())
                    evs.extend(res.get("evidence") or [])
                    trace.append({"step": "exec_task", "task_id": tid, "status": "completed"})
                else:
                    raise RuntimeError(str(res.get("error") or "task_failed"))
            except Exception as exc:
                t.status = "failed"
                t.error = str(exc)
                failed.append(t.model_dump())
                blocked = propagate_blocked_tasks(tasks)
                trace.append({"step": "exec_task", "task_id": tid, "status": "failed", "blocked": blocked})

        summary = (
            f"Completed {len(completed)}/{len(tasks)} planned tasks"
            + (f" ({len(failed)} failed/blocked)." if failed else ".")
        )
        return {
            "completed_tasks": completed,
            "failed_tasks": failed,
            "evidence": evs,
            "final_answer": summary,
            "status": "degraded" if failed else "completed",
            "execution_trace": trace,
        }

    b = StateGraph(AgentArchitectureState)
    b.add_node("plan", plan_node)
    b.add_node("execute", execute_node)
    b.add_edge(START, "plan")
    b.add_edge("plan", "execute")
    b.add_edge("execute", END)
    return b.compile()


def run_plan_execute(objective: str, *, customer_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
    budget = BudgetManager()
    out = build_plan_execute_graph(**kwargs).invoke(
        {"original_request": objective, "objective": objective, "customer_id": customer_id, "messages": [], "execution_trace": [], "plan_versions": []}
    )
    return {
        "architecture": "plan_execute",
        "objective": objective,
        "execution_plan": out.get("execution_plan", {}),
        "completed_tasks": out.get("completed_tasks", []),
        "failed_tasks": out.get("failed_tasks", []),
        "final_answer": out.get("final_answer", ""),
        "status": out.get("status", "completed"),
        "execution_trace": out.get("execution_trace", []),
        **budget.summary(),
    }
