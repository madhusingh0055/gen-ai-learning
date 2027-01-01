"""Cyclic LangGraph: bounded Generate -> Evaluate -> (Accept | Retry) loop.

Key concepts for learning:
- Cyclic graphs:
  - Unlike DAGs, a node may transition back to an earlier node via a conditional
    edge to refine or self-correct its output.
- Infinite-loop prevention:
  - ALWAYS enforce BOTH an explicit business limit (`max_iterations`) AND
    LangGraph's `config={"recursion_limit": ...}`.
"""

from __future__ import annotations

import time
from operator import add
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from langgraph_service.advanced.error_handling import merge_token_usage
from langchain_service.model import get_chat_model
from rag_service.intelligent_rag.answer_grader import grade_answer
from rag_service.intelligent_rag.hallucination_grader import grade_grounding


class CyclicState(TypedDict, total=False):
    query: str
    documents: list[dict[str, Any]]
    answer: str
    evaluation: dict[str, Any]
    feedback: str
    passed: bool
    iteration: int
    max_iterations: int
    execution_trace: Annotated[list[str], add]
    token_usage: Annotated[dict[str, int], merge_token_usage]
    llm_calls: Annotated[int, add]
    status: str


def build_cyclic_graph(
    *,
    generate_fn: Callable[[str, str, int], tuple[str, dict[str, int] | None]] | None = None,
    evaluate_fn: Callable[[str, str, list[dict[str, Any]]], dict[str, Any]] | None = None,
):
    """Compile the bounded cyclic Generate -> Evaluate -> Accept/Retry graph."""

    def _default_generate(query: str, feedback: str, _iteration: int) -> tuple[str, dict[str, int] | None]:
        llm = get_chat_model(temperature=0.2, max_tokens=256)
        prompt = f"Answer concisely and accurately for CloudDesk support.\nQuestion: {query}"
        if feedback:
            prompt += f"\nAddress this feedback from the previous attempt: {feedback}"
        msg = llm.invoke(prompt)
        meta = getattr(msg, "usage_metadata", None)
        usage = (
            {
                "prompt_tokens": int(meta.get("input_tokens", 0)),
                "completion_tokens": int(meta.get("output_tokens", 0)),
                "total_tokens": int(meta.get("total_tokens", 0)),
            }
            if isinstance(meta, dict)
            else None
        )
        return str(msg.content).strip(), usage

    def _default_evaluate(query: str, answer: str, docs: list[dict[str, Any]]) -> dict[str, Any]:
        ans_grade = grade_answer(query, answer)
        if docs:
            grd = grade_grounding(answer, docs)
            passed = bool(grd["grounded"] and ans_grade["relevant"] and ans_grade["complete"])
            fb = "" if passed else (grd.get("explanation") or ans_grade.get("explanation") or "Improve grounding and completeness.")
            return {"passed": passed, "answer_grade": ans_grade, "grounding_grade": grd, "feedback": fb}
        passed = bool(ans_grade["relevant"] and ans_grade["complete"])
        fb = "" if passed else (ans_grade.get("explanation") or "Include all requested details clearly.")
        return {"passed": passed, "answer_grade": ans_grade, "grounding_grade": None, "feedback": fb}

    gen = generate_fn or _default_generate
    evl = evaluate_fn or _default_evaluate

    def generate_node(state: CyclicState) -> dict[str, Any]:
        it = int(state.get("iteration", 0)) + 1
        answer, usage = gen(state["query"], state.get("feedback", ""), it)
        return {
            "answer": answer,
            "iteration": it,
            "execution_trace": [f"generate(iter={it})"],
            "token_usage": usage or {},
            "llm_calls": 1,
        }

    def evaluate_node(state: CyclicState) -> dict[str, Any]:
        ev = evl(state["query"], state.get("answer", ""), state.get("documents", []))
        passed = bool(ev.get("passed", False))
        it = int(state.get("iteration", 1))
        max_it = int(state.get("max_iterations", 3))
        status = "accepted" if passed else ("max_iterations_reached" if it >= max_it else "retrying")
        return {
            "evaluation": ev,
            "passed": passed,
            "feedback": str(ev.get("feedback", "")),
            "status": status,
            "execution_trace": [f"evaluate(iter={it},passed={passed})"],
            "llm_calls": 1,
        }

    def route_after_eval(state: CyclicState) -> str:
        if state.get("passed"):
            return "accept"
        if int(state.get("iteration", 1)) >= int(state.get("max_iterations", 3)):
            return "stop"
        return "retry"

    builder = StateGraph(CyclicState)
    builder.add_node("generate", generate_node)
    builder.add_node("evaluate", evaluate_node)
    builder.add_edge(START, "generate")
    builder.add_edge("generate", "evaluate")
    builder.add_conditional_edges(
        "evaluate",
        route_after_eval,
        {"accept": END, "stop": END, "retry": "generate"},
    )
    return builder.compile()


def run_cyclic_graph(
    query: str,
    *,
    max_iterations: int = 3,
    documents: list[dict[str, Any]] | None = None,
    generate_fn: Callable[[str, str, int], tuple[str, dict[str, int] | None]] | None = None,
    evaluate_fn: Callable[[str, str, list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute the cyclic generate->evaluate loop with explicit + recursion limits."""
    clean = query.strip()
    if not clean:
        raise ValueError("query cannot be empty.")
    start = time.perf_counter()
    graph = build_cyclic_graph(generate_fn=generate_fn, evaluate_fn=evaluate_fn)
    out = graph.invoke(
        {
            "query": clean,
            "documents": documents or [],
            "feedback": "",
            "iteration": 0,
            "max_iterations": max(1, min(max_iterations, 5)),
            "execution_trace": [],
            "token_usage": {},
            "llm_calls": 0,
        },
        config={"recursion_limit": 15},
    )
    return {
        "workflow": "cyclic_graph",
        "query": clean,
        "answer": out.get("answer", ""),
        "passed": bool(out.get("passed", False)),
        "iterations": out.get("iteration", 0),
        "max_iterations": out.get("max_iterations", max_iterations),
        "evaluation": out.get("evaluation", {}),
        "feedback": out.get("feedback", ""),
        "status": out.get("status", "completed"),
        "execution_trace": out.get("execution_trace", []),
        "llm_calls": out.get("llm_calls", 0),
        "token_usage": out.get("token_usage", {}),
        "execution_time_ms": round((time.perf_counter() - start) * 1000, 2),
    }
