"""Direct agent-to-agent handoffs using LangGraph `Command` (delegation vs handoff)."""

from __future__ import annotations

from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from langgraph_service.multi_agent.agents.billing_agent import run_billing_agent
from langgraph_service.multi_agent.agents.refund_agent import run_refund_agent
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.communication import make_agent_message
from langgraph_service.multi_agent.schemas import HandoffPayload
from langgraph_service.multi_agent.state import MultiAgentState


def build_handoff_graph(*, budget: MultiAgentBudget | None = None):
    b_mgr = budget or MultiAgentBudget()

    def billing_node(state: MultiAgentState) -> Command[Literal["refund_agent", "__end__"]]:
        res = run_billing_agent(state["objective"], customer_id=state.get("customer_id"), budget=b_mgr)
        needs_refund = "refund" in state["objective"].lower() or "duplicate" in state["objective"].lower() or "twice" in state["objective"].lower()
        if needs_refund and b_mgr.try_consume_handoff() is None:
            payload = HandoffPayload(
                source_agent="billing_agent",
                destination_agent="refund_agent",
                task_objective="Evaluate refund eligibility for verified billing records",
                evidence_refs=res.get("evidence_refs", []),
                completed_work=[res["summary"]],
                missing_information=["refund_eligibility"],
                remaining_handoffs=max(0, b_mgr.max_handoffs - b_mgr.handoffs),
            ).model_dump()
            msg = make_agent_message(sender="billing_agent", recipient="refund_agent", message_type="handoff", payload=payload)
            return Command(
                update={
                    "agent_results": {"billing_agent": res},
                    "evidence_refs": res.get("evidence_refs", []),
                    "agent_messages": [msg],
                    "handoff_history": ["billing_agent->refund_agent"],
                    "execution_trace": [{"step": "handoff", "from": "billing_agent", "to": "refund_agent"}],
                },
                goto="refund_agent",
            )
        return Command(
            update={
                "agent_results": {"billing_agent": res},
                "evidence_refs": res.get("evidence_refs", []),
                "final_response": res["summary"],
                "status": res["status"],
            },
            goto=END,
        )

    def refund_node(state: MultiAgentState) -> dict[str, Any]:
        res = run_refund_agent(state["objective"], customer_id=state.get("customer_id"), budget=b_mgr)
        bill_sum = ((state.get("agent_results") or {}).get("billing_agent") or {}).get("summary", "")
        approvals = [res["proposed_action"]] if res.get("proposed_action") else []
        return {
            "agent_results": {"refund_agent": res},
            "evidence_refs": res.get("evidence_refs", []),
            "pending_approvals": approvals,
            "final_response": f"{bill_sum} | {res['summary']}".strip(" |"),
            "status": "needs_approval" if approvals else res["status"],
            "execution_trace": [{"step": "refund_completed", "status": res["status"]}],
        }

    b = StateGraph(MultiAgentState)
    b.add_node("billing_agent", billing_node)
    b.add_node("refund_agent", refund_node)
    b.add_edge(START, "billing_agent")
    b.add_edge("refund_agent", END)
    return b.compile()


def run_handoff_architecture(objective: str, *, customer_id: str | None = None) -> dict[str, Any]:
    budget = MultiAgentBudget()
    out = build_handoff_graph(budget=budget).invoke(
        {"objective": objective, "customer_id": customer_id, "messages": [], "agent_results": {}, "evidence_refs": [], "agent_messages": [], "handoff_history": [], "pending_approvals": [], "execution_trace": []}
    )
    return {
        "architecture": "handoff",
        "objective": objective,
        "handoff_history": out.get("handoff_history", []),
        "agent_results": out.get("agent_results", {}),
        "evidence_refs": out.get("evidence_refs", []),
        "pending_approvals": out.get("pending_approvals", []),
        "final_response": out.get("final_response", ""),
        "status": out.get("status", "completed"),
        "execution_trace": out.get("execution_trace", []),
        "note": "Handoff transfers control directly via Command(goto=...); delegation returns control to a supervisor.",
        **budget.summary(),
    }
