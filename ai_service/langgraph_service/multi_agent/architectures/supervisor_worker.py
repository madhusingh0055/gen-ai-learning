"""Supervisor-Worker architecture with duplicate-delegation guard & iteration cap."""

from __future__ import annotations

from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from langgraph_service.multi_agent.agents.supervisor import build_default_registry
from langgraph_service.multi_agent.agents.verification_agent import run_verification_agent
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.communication import make_agent_message
from langgraph_service.multi_agent.schemas import MAX_SUPERVISOR_ITERATIONS
from langgraph_service.multi_agent.state import MultiAgentState


def _plan_next_agent(objective: str, completed: set[str]) -> str | None:
    low = objective.lower()
    if any(k in low for k in ("twice", "duplicate", "charge", "payment", "billing")) and "billing_agent" not in completed:
        return "billing_agent"
    if any(k in low for k in ("refund", "money back", "duplicate")) and "refund_agent" not in completed:
        return "refund_agent"
    if any(k in low for k in ("access", "crash", "error", "err-")) and "technical_agent" not in completed:
        return "technical_agent"
    if any(k in low for k in ("account", "subscription", "plan")) and "account_agent" not in completed:
        return "account_agent"
    if "knowledge_agent" not in completed:
        return "knowledge_agent"
    if "verification_agent" not in completed:
        return "verification_agent"
    return None


def build_supervisor_worker_graph(*, budget: MultiAgentBudget | None = None, runner_overrides: dict[str, Callable[..., dict[str, Any]]] | None = None):
    b_mgr = budget or MultiAgentBudget()
    reg = build_default_registry()
    overrides = runner_overrides or {}

    def supervisor_node(state: MultiAgentState) -> dict[str, Any]:
        it = int(state.get("iteration", 0)) + 1
        done = set((state.get("agent_results") or {}).keys())
        if it > MAX_SUPERVISOR_ITERATIONS or b_mgr.check_global():
            return {"active_agent": "DONE", "iteration": it, "execution_trace": [{"step": "supervisor_stop", "iteration": it}]}
        nxt = _plan_next_agent(state["objective"], done)
        if nxt is None:
            return {"active_agent": "DONE", "iteration": it, "execution_trace": [{"step": "supervisor_done", "iteration": it}]}
        msg = make_agent_message(sender="supervisor", recipient=nxt, message_type="task_request", payload={"objective": state["objective"]})
        return {
            "active_agent": nxt,
            "iteration": it,
            "agent_messages": [msg],
            "execution_trace": [{"step": "delegate", "iteration": it, "to": nxt}],
        }

    def route_from_supervisor(state: MultiAgentState) -> str:
        active = state.get("active_agent", "DONE")
        return "synthesize" if active == "DONE" else "worker"

    def worker_node(state: MultiAgentState) -> dict[str, Any]:
        agent_id = state["active_agent"]
        if agent_id == "verification_agent":
            draft = " ".join(r.get("summary", "") for r in (state.get("agent_results") or {}).values())
            res = run_verification_agent(draft, state.get("evidence_refs", []), budget=b_mgr)
        elif agent_id in overrides:
            res = overrides[agent_id](objective=state["objective"], customer_id=state.get("customer_id"), budget=b_mgr)
        else:
            res = reg.invoke(agent_id, objective=state["objective"], customer_id=state.get("customer_id"), budget=b_mgr)
        pending = [res["proposed_action"]] if res.get("proposed_action") else []
        return {
            "agent_results": {agent_id: res},
            "evidence_refs": res.get("evidence_refs", []),
            "pending_approvals": pending,
            "execution_trace": [{"step": "worker_done", "agent": agent_id, "status": res["status"]}],
        }

    def synthesize_node(state: MultiAgentState) -> dict[str, Any]:
        results = state.get("agent_results") or {}
        summaries = [f"[{aid}] {res.get('summary', '')}" for aid, res in results.items() if aid != "verification_agent"]
        final = "\n".join(summaries) if summaries else "No specialist results collected."
        approvals = state.get("pending_approvals") or []
        status = "needs_approval" if approvals else "completed"
        return {
            "final_response": final,
            "verification_feedback": (results.get("verification_agent") or {}).get("data", {}),
            "status": status,
            "execution_trace": [{"step": "synthesize", "status": status}],
        }

    b = StateGraph(MultiAgentState)
    b.add_node("supervisor", supervisor_node)
    b.add_node("worker", worker_node)
    b.add_node("synthesize", synthesize_node)
    b.add_edge(START, "supervisor")
    b.add_conditional_edges("supervisor", route_from_supervisor, {"worker": "worker", "synthesize": "synthesize"})
    b.add_edge("worker", "supervisor")
    b.add_edge("synthesize", END)
    return b.compile()


def run_supervisor_worker(objective: str, *, customer_id: str | None = None, runner_overrides: dict[str, Callable[..., dict[str, Any]]] | None = None) -> dict[str, Any]:
    budget = MultiAgentBudget()
    out = build_supervisor_worker_graph(budget=budget, runner_overrides=runner_overrides).invoke(
        {"objective": objective, "customer_id": customer_id, "messages": [], "iteration": 0, "agent_results": {}, "evidence_refs": [], "pending_approvals": [], "execution_trace": []},
        config={"recursion_limit": 30},
    )
    return {
        "architecture": "supervisor",
        "objective": objective,
        "final_response": out.get("final_response", ""),
        "agent_results": out.get("agent_results", {}),
        "evidence_refs": out.get("evidence_refs", []),
        "verification_feedback": out.get("verification_feedback", {}),
        "pending_approvals": out.get("pending_approvals", []),
        "status": out.get("status", "completed"),
        "execution_trace": out.get("execution_trace", []),
        **budget.summary(),
    }
