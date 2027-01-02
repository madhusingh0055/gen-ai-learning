"""Orchestrator-Worker architecture reusing Session 25 DAG task scheduling."""

from __future__ import annotations

from typing import Any

from langgraph_service.agent_architectures.llm_compiler import run_llm_compiler
from langgraph_service.agent_architectures.schemas import ExecutionPlan, PlanTask
from langgraph_service.multi_agent.agents.supervisor import build_default_registry
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget


def run_orchestrator_worker(objective: str, *, customer_id: str | None = None) -> dict[str, Any]:
    budget = MultiAgentBudget()
    reg = build_default_registry()
    cid = customer_id or "cust_001"
    plan = ExecutionPlan(
        objective=objective,
        tasks=[
            PlanTask(id="W1", description="Check customer account", tool="get_customer_details", arguments={"customer_id": cid}, dependencies=[]),
            PlanTask(id="W2", description="Check billing payments", tool="get_payment_history", arguments={"customer_id": cid}, dependencies=[]),
            PlanTask(id="W3", description="Check refund policy", tool="hybrid_search", query="refund policy", dependencies=[]),
            PlanTask(id="W4", description="Verify combined findings", tool=None, dependencies=["W1", "W2", "W3"]),
        ],
    )

    def _dispatch(task: PlanTask) -> dict[str, Any]:
        if task.id == "W1":
            return reg.invoke("account_agent", objective=task.description, customer_id=cid, budget=budget)
        if task.id == "W2":
            return reg.invoke("billing_agent", objective=task.description, customer_id=cid, budget=budget)
        if task.id == "W3":
            return reg.invoke("knowledge_agent", objective=task.description, customer_id=cid, budget=budget)
        return {"ok": True, "summary": "Synthesized all worker outputs."}

    sched = run_llm_compiler(objective, customer_id=cid, plan=plan, executor_fn=_dispatch)
    return {
        "architecture": "orchestrator",
        "objective": objective,
        "execution_waves": sched["execution_waves"],
        "completed_tasks": sched["completed_tasks"],
        "failed_tasks": sched["failed_tasks"],
        "final_response": sched["final_answer"],
        "status": sched["status"],
        **budget.summary(),
    }
