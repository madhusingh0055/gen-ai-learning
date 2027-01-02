"""Tool-calling retrieval agent (ToolNode + tools_condition) & complete Agentic RAG graph.

Key security rules:
- ONLY read-only retrieval and business lookup tools are bound (`ALL_AGENTIC_TOOLS`).
- Business write requests are NEVER executed autonomously — they emit
  `status="needs_approval"` and hand off to the Session 24 HITL approval workflow!
- Hard limits: `MAX_AGENT_ITERATIONS`, `MAX_TOOL_CALLS`, `MAX_CONCURRENT_WORKERS`,
  `MAX_SUBQUESTIONS`, and `recursion_limit`.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Send

from langchain_service.model import get_chat_model
from langgraph_service.agentic_rag.adaptive_graph import build_adaptive_rag_graph
from langgraph_service.agentic_rag.corrective_graph import build_corrective_rag_graph
from langgraph_service.agentic_rag.evidence_manager import (
    detect_simple_contradictions,
    evidence_summary_stats,
    normalize_evidence_items,
)
from langgraph_service.agentic_rag.nodes import (
    CLARIFICATION_MSG,
    OUT_OF_SCOPE_MSG,
    invoke_read_tool_safe,
    synthesize_grounded_answer,
)
from langgraph_service.agentic_rag.planner import create_retrieval_plan
from langgraph_service.agentic_rag.prompts import AGENT_RETRIEVAL_SYSTEM_PROMPT
from langgraph_service.agentic_rag.retrieval_tools import ALL_AGENTIC_TOOLS
from langgraph_service.agentic_rag.router import deterministic_strategy_route, is_write_action_request
from langgraph_service.agentic_rag.schemas import (
    MAX_AGENT_ITERATIONS,
    MAX_CONCURRENT_WORKERS,
    MAX_SUBQUESTIONS,
    MAX_TOOL_CALLS,
)
from langgraph_service.agentic_rag.self_rag_graph import build_self_rag_graph
from langgraph_service.agentic_rag.state import AgenticRAGState, initial_turn_state
from rag_service.intelligent_rag.hallucination_grader import validate_citations_deterministic


def build_tool_calling_agent_graph(*, model: Any = None, max_iterations: int = MAX_AGENT_ITERATIONS):
    """Minimal LangGraph ToolNode + tools_condition loop: START -> agent -> tools -> agent -> END."""
    tool_node = ToolNode(ALL_AGENTIC_TOOLS)

    def agent_node(state: AgenticRAGState) -> dict[str, Any]:
        it = int(state.get("iteration", 0)) + 1
        if it > max_iterations:
            stop_msg = AIMessage(content="Reached maximum tool-calling iterations before concluding.")
            return {
                "messages": [stop_msg],
                "iteration": it,
                "status": "max_iterations_reached",
                "execution_trace": [{"step": "agent_stop", "iteration": it}],
            }
        llm = model if model is not None else get_chat_model(temperature=0.0, max_tokens=512).bind_tools(ALL_AGENTIC_TOOLS)
        msgs = [SystemMessage(content=AGENT_RETRIEVAL_SYSTEM_PROMPT), *state["messages"]]
        response = llm.invoke(msgs)
        tcalls = getattr(response, "tool_calls", None) or []
        return {
            "messages": [response],
            "iteration": it,
            "llm_calls": 1,
            "execution_trace": [{"step": "agent", "iteration": it, "tool_calls": [tc.get("name") for tc in tcalls]}],
        }

    b = StateGraph(AgenticRAGState)
    b.add_node("agent", agent_node)
    b.add_node("tools", tool_node)
    b.add_edge(START, "agent")
    b.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    b.add_edge("tools", "agent")
    return b.compile()


def run_tool_calling_agent(query: str, *, model: Any = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    graph = build_tool_calling_agent_graph(model=model)
    init = initial_turn_state(query)
    init["messages"] = [HumanMessage(content=query.strip())]
    out = graph.invoke(init, config={"recursion_limit": 20})
    last = out["messages"][-1]
    tools_called = [
        tc
        for ev in out.get("execution_trace", [])
        for tc in (ev.get("tool_calls") or [])
    ]
    return {
        "workflow": "tool_calling_retrieval_agent",
        "final_answer": str(getattr(last, "content", "")),
        "tools_executed": tools_called,
        "iterations": out.get("iteration", 0),
        "llm_calls": out.get("llm_calls", 0),
        "status": out.get("status") if out.get("status") != "running" else "completed",
        "execution_trace": out.get("execution_trace", []),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def build_agentic_rag_graph(
    *,
    checkpointer: Any = None,
    tool_fn: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
    use_llm_planner: bool = False,
):
    """Complete Agentic RAG workflow with short-circuiting & dynamic Send retrieval."""
    t_fn = tool_fn or invoke_read_tool_safe

    def analyze_route(state: AgenticRAGState) -> dict[str, Any]:
        q = state["original_query"]
        if is_write_action_request(q):
            return {
                "route": "hitl_approval",
                "pending_action": {
                    "reason": "Write operation detected; transfer to POST /langgraph/hitl/chat for human approval.",
                    "original_query": q,
                    "customer_id": state.get("customer_id"),
                    "payment_id": state.get("payment_id"),
                },
                "execution_trace": [{"step": "route", "route": "hitl_approval"}],
            }
        dec = deterministic_strategy_route(q, customer_id=state.get("customer_id"), has_history=len(state.get("messages", [])) > 1)
        return {
            "route": dec["route"],
            "selected_strategies": [dec["selected_strategy"]],
            "execution_trace": [{"step": "route", "route": dec["route"], "strategy": dec["selected_strategy"]}],
        }

    def route_after_analyze(state: AgenticRAGState) -> str:
        r = state.get("route", "basic_rag")
        if r in ("direct_response", "clarification", "out_of_scope", "hitl_approval"):
            return r
        return "plan"

    def direct_node(state: AgenticRAGState) -> dict[str, Any]:
        ans = "Hello! I am CloudDesk Support. How can I assist you today?"
        return {"final_answer": ans, "messages": [AIMessage(content=ans)], "status": "completed_direct", "execution_trace": [{"step": "direct_response"}]}

    def clarify_node(state: AgenticRAGState) -> dict[str, Any]:
        return {"final_answer": CLARIFICATION_MSG, "messages": [AIMessage(content=CLARIFICATION_MSG)], "status": "needs_clarification", "execution_trace": [{"step": "clarification"}]}

    def oos_node(state: AgenticRAGState) -> dict[str, Any]:
        return {"final_answer": OUT_OF_SCOPE_MSG, "messages": [AIMessage(content=OUT_OF_SCOPE_MSG)], "status": "out_of_scope", "execution_trace": [{"step": "out_of_scope"}]}

    def hitl_handoff_node(state: AgenticRAGState) -> dict[str, Any]:
        ans = "This request involves modifying business records and requires human approval via the HITL workflow before any action is executed."
        return {"final_answer": ans, "messages": [AIMessage(content=ans)], "status": "needs_approval", "execution_trace": [{"step": "hitl_handoff"}]}

    def plan_node(state: AgenticRAGState) -> dict[str, Any]:
        plan = create_retrieval_plan(
            state["original_query"],
            customer_id=state.get("customer_id"),
            payment_id=state.get("payment_id"),
            use_llm=use_llm_planner,
        )
        return {
            "retrieval_plan": plan["steps"][:MAX_TOOL_CALLS],
            "subquestions": plan["subquestions"][:MAX_SUBQUESTIONS],
            "execution_trace": [{"step": "plan", "planner_type": plan["planner_type"], "steps": len(plan["steps"]), "subquestions": len(plan["subquestions"])}],
        }

    def execute_plan_node(state: AgenticRAGState) -> dict[str, Any]:
        steps = (state.get("retrieval_plan") or [])[:MAX_TOOL_CALLS]
        seen: set[str] = set()
        deduped_steps = []
        for s in steps:
            sig = f"{s['tool']}:{s.get('query') or ''}:{sorted((s.get('arguments') or {}).items())}"
            if sig not in seen:
                seen.add(sig)
                deduped_steps.append(s)

        all_ev: list[dict[str, Any]] = []
        all_tr: list[dict[str, Any]] = []
        strats: list[str] = []

        def _run_step(idx: int, step: dict[str, Any]):
            return t_fn(
                step["tool"],
                query=step.get("query"),
                arguments=step.get("arguments"),
                subquestion_id=f"SQ{idx:02d}",
            )

        with ThreadPoolExecutor(max_workers=min(MAX_CONCURRENT_WORKERS, max(1, len(deduped_steps)))) as pool:
            futs = [pool.submit(_run_step, i, st) for i, st in enumerate(deduped_steps, start=1)]
            for st, fut in zip(deduped_steps, futs):
                evs, meta = fut.result()
                all_ev.extend(evs)
                all_tr.append(meta)
                strats.append(st["tool"])

        return {
            "evidence": all_ev,
            "tool_results": all_tr,
            "selected_strategies": strats,
            "retrieval_attempts": 1,
            "execution_trace": [{"step": "execute_plan", "executed": len(deduped_steps), "evidence_found": len(all_ev)}],
        }

    def grade_and_synthesize_node(state: AgenticRAGState) -> dict[str, Any]:
        normalized = normalize_evidence_items(state.get("evidence", []))
        contradictions = detect_simple_contradictions(normalized)
        ev_stats = evidence_summary_stats(normalized)
        ev_grade = {
            "sufficient": len(normalized) > 0,
            "contradictions": contradictions,
            "stats": ev_stats,
        }
        syn = synthesize_grounded_answer({**state, "evidence": normalized}, llm_fn=llm_fn)
        cit_docs = [{"document_id": e["source_id"], "content": e["content"]} for e in normalized if e.get("source_type") == "knowledge"]
        cit = validate_citations_deterministic(syn.get("final_answer", ""), cit_docs)
        grd_grade = {
            "grounded": len(normalized) > 0 and not cit["invalid_citations"],
            "valid_citations": cit["valid_citations"],
            "invalid_citations": cit["invalid_citations"],
        }
        ans_grade = {
            "complete": len(syn.get("final_answer", "").strip()) >= 15 and not contradictions,
            "contradictions": contradictions,
        }
        return {
            **syn,
            "evidence_grade": ev_grade,
            "grounding_grade": grd_grade,
            "answer_grade": ans_grade,
            "status": "needs_human_review" if contradictions else syn.get("status", "completed"),
        }

    b = StateGraph(AgenticRAGState)
    b.add_node("analyze", analyze_route)
    b.add_node("direct_response", direct_node)
    b.add_node("clarification", clarify_node)
    b.add_node("out_of_scope", oos_node)
    b.add_node("hitl_approval", hitl_handoff_node)
    b.add_node("plan", plan_node)
    b.add_node("execute_plan", execute_plan_node)
    b.add_node("synthesize", grade_and_synthesize_node)

    b.add_edge(START, "analyze")
    b.add_conditional_edges(
        "analyze",
        route_after_analyze,
        {
            "direct_response": "direct_response",
            "clarification": "clarification",
            "out_of_scope": "out_of_scope",
            "hitl_approval": "hitl_approval",
            "plan": "plan",
        },
    )
    b.add_edge("direct_response", END)
    b.add_edge("clarification", END)
    b.add_edge("out_of_scope", END)
    b.add_edge("hitl_approval", END)
    b.add_edge("plan", "execute_plan")
    b.add_edge("execute_plan", "synthesize")
    b.add_edge("synthesize", END)
    return b.compile(checkpointer=checkpointer)


def run_agentic_rag(
    message: str,
    *,
    thread_id: str | None = None,
    customer_id: str | None = None,
    payment_id: str | None = None,
    checkpointer: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    graph = build_agentic_rag_graph(checkpointer=checkpointer, **kwargs)
    init = initial_turn_state(message, customer_id=customer_id, payment_id=payment_id)
    init["messages"] = [HumanMessage(content=message.strip())]
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20} if thread_id else {"recursion_limit": 20}
    out = graph.invoke(init, config=cfg)
    ev = normalize_evidence_items(out.get("evidence", []))
    return {
        "workflow": "agentic_rag",
        "thread_id": thread_id,
        "route": out.get("route"),
        "final_answer": out.get("final_answer", ""),
        "citations": (out.get("grounding_grade") or {}).get("valid_citations", []),
        "evidence": ev,
        "selected_strategies": out.get("selected_strategies", []),
        "tools_executed": [t.get("tool") for t in out.get("tool_results", [])],
        "retrieval_plan": out.get("retrieval_plan", []),
        "retrieval_attempts": out.get("retrieval_attempts", 0),
        "generation_attempts": out.get("generation_attempts", 0),
        "grounding_grade": out.get("grounding_grade", {}),
        "answer_grade": out.get("answer_grade", {}),
        "pending_action": out.get("pending_action"),
        "llm_calls": out.get("llm_calls", 0),
        "status": out.get("status", "completed"),
        "execution_trace": out.get("execution_trace", []),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


AGENTIC_GRAPH_BUILDERS = {
    "adaptive": build_adaptive_rag_graph,
    "corrective": build_corrective_rag_graph,
    "self_rag": build_self_rag_graph,
    "agent": build_tool_calling_agent_graph,
    "agentic": build_agentic_rag_graph,
}


def get_agentic_rag_mermaid(graph_name: str) -> str:
    key = graph_name.strip().lower()
    fn = AGENTIC_GRAPH_BUILDERS.get(key)
    if fn is None:
        raise ValueError(f"Unknown graph '{graph_name}'. Supported: {sorted(AGENTIC_GRAPH_BUILDERS)}.")
    return fn().get_graph().draw_mermaid()
