"""ReAct agent built with LangGraph ToolNode + tools_condition + duplicate guard."""

from __future__ import annotations

import json
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_service.model import get_chat_model
from langgraph_service.agent_architectures.budget_manager import BudgetManager
from langgraph_service.agent_architectures.state import AgentArchitectureState
from langgraph_service.agentic_rag.retrieval_tools import ALL_AGENTIC_TOOLS


def build_react_graph(*, model: Any = None, max_iterations: int = 6):
    tool_node = ToolNode(ALL_AGENTIC_TOOLS)
    seen_calls: set[str] = set()

    def agent_decision(state: AgentArchitectureState) -> dict[str, Any]:
        it = int(state.get("iteration", 0)) + 1
        if it > max_iterations:
            return {
                "messages": [AIMessage(content="Stopped: reached ReAct max_iterations.")],
                "iteration": it,
                "status": "max_iterations_reached",
                "execution_trace": [{"step": "react_stop", "iteration": it}],
            }
        llm = model if model is not None else get_chat_model(temperature=0.0, max_tokens=512).bind_tools(ALL_AGENTIC_TOOLS)
        resp = llm.invoke(state["messages"])
        tcalls = getattr(resp, "tool_calls", None) or []
        fresh_calls = []
        dup_skipped = []
        for tc in tcalls:
            sig = f"{tc.get('name')}:{json.dumps(tc.get('args', {}), sort_keys=True)}"
            if sig in seen_calls:
                dup_skipped.append(tc.get("name"))
            else:
                seen_calls.add(sig)
                fresh_calls.append(tc)
        if tcalls and not fresh_calls:
            return {
                "messages": [AIMessage(content="Stopped duplicate tool loop and returning collected evidence.")],
                "iteration": it,
                "status": "duplicate_call_stopped",
                "execution_trace": [{"step": "react_dup_stop", "skipped": dup_skipped}],
            }
        return {
            "messages": [resp],
            "iteration": it,
            "execution_trace": [{"step": "react_agent", "iteration": it, "tools": [t.get("name") for t in fresh_calls], "dup_skipped": dup_skipped}],
        }

    b = StateGraph(AgentArchitectureState)
    b.add_node("agent", agent_decision)
    b.add_node("tools", tool_node)
    b.add_edge(START, "agent")
    b.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    b.add_edge("tools", "agent")
    return b.compile()


def run_react_agent(objective: str, *, customer_id: str | None = None, model: Any = None, max_iterations: int = 6) -> dict[str, Any]:
    budget = BudgetManager(max_iterations=max_iterations)
    graph = build_react_graph(model=model, max_iterations=max_iterations)
    prompt = f"{objective.strip()} (customer_id={customer_id})" if customer_id else objective.strip()
    out = graph.invoke(
        {"original_request": objective, "objective": objective, "customer_id": customer_id, "messages": [HumanMessage(content=prompt)], "iteration": 0, "execution_trace": []},
        config={"recursion_limit": 20},
    )
    last = out["messages"][-1]
    tools_used = [t for ev in out.get("execution_trace", []) for t in (ev.get("tools") or [])]
    return {
        "architecture": "react",
        "objective": objective,
        "final_answer": str(getattr(last, "content", "")),
        "tools_executed": tools_used,
        "iterations": out.get("iteration", 0),
        "status": out.get("status") or "completed",
        "execution_trace": out.get("execution_trace", []),
        **budget.summary(),
    }
