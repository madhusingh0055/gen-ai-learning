"""Integrated advanced CloudDesk customer support workflow.

Combines (where genuinely useful, without forcing unused features):
1. Normalize input (`normalize`)
2. Parallel analysis superstep: `classify`, `sentiment`, `urgency`
3. `Command` router selecting the right reusable subgraph (`billing`, `refund`, `technical`)
4. Subgraph execution (with `RetryPolicy` for transient failures + read-only lookups)
5. Cyclic verification (`evaluate` -> accept or regenerate up to `max_iterations`)
6. Hard `recursion_limit` + structured `errors` + explicit `degraded` status
"""

from __future__ import annotations

import time
from operator import add
from typing import Annotated, Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from langgraph_service.advanced.error_handling import merge_dicts, merge_errors
from langgraph_service.advanced.parallel_graph import _detect_sentiment
from langgraph_service.advanced.retry_policy import build_retry_policy
from langgraph_service.advanced.subgraphs import (
    build_billing_subgraph,
    build_refund_subgraph,
    build_technical_subgraph,
)
from langgraph_service.nodes import _heuristic_intent

SubgraphTarget = Literal["billing_subgraph", "refund_subgraph", "technical_subgraph"]


class IntegratedSupportState(TypedDict, total=False):
    message: str
    customer_id: str | None
    payment_id: str | None
    intent: str
    sentiment: str
    urgency: str
    selected_subgraph: str
    response: str
    policy_docs: list[dict[str, Any]]
    eval_passed: bool
    iteration: int
    max_iterations: int
    degraded: bool
    status: str
    errors: Annotated[list[dict[str, Any]], merge_errors]
    execution_trace: Annotated[list[str], add]
    node_latencies_ms: Annotated[dict[str, float], merge_dicts]


def _detect_urgency(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("urgent", "critical", "immediately", "hacked", "twice", "locked", "err-503")):
        return "high"
    if any(w in low for w in ("cannot", "failed", "crash", "refund")):
        return "medium"
    return "low"


def build_integrated_support_workflow(
    *,
    retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    payment_fn: Callable[[str], dict[str, Any]] | None = None,
):
    """Compile the integrated parent LangGraph workflow."""
    billing_sg = build_billing_subgraph(retrieve_fn=retrieve_fn)
    refund_sg = build_refund_subgraph(retrieve_fn=retrieve_fn, payment_fn=payment_fn)
    technical_sg = build_technical_subgraph(retrieve_fn=retrieve_fn)

    def normalize(state: IntegratedSupportState) -> dict[str, Any]:
        t0 = time.perf_counter()
        clean = " ".join(state["message"].strip().split())
        if not clean:
            raise ValueError("message cannot be empty.")
        return {
            "message": clean,
            "execution_trace": ["parent:normalize"],
            "node_latencies_ms": {"normalize": round((time.perf_counter() - t0) * 1000, 2)},
        }

    def classify(state: IntegratedSupportState) -> dict[str, Any]:
        t0 = time.perf_counter()
        return {
            "intent": _heuristic_intent(state["message"]),
            "execution_trace": ["parent:classify"],
            "node_latencies_ms": {"classify": round((time.perf_counter() - t0) * 1000, 2)},
        }

    def sentiment(state: IntegratedSupportState) -> dict[str, Any]:
        t0 = time.perf_counter()
        return {
            "sentiment": _detect_sentiment(state["message"]),
            "execution_trace": ["parent:sentiment"],
            "node_latencies_ms": {"sentiment": round((time.perf_counter() - t0) * 1000, 2)},
        }

    def urgency(state: IntegratedSupportState) -> dict[str, Any]:
        t0 = time.perf_counter()
        return {
            "urgency": _detect_urgency(state["message"]),
            "execution_trace": ["parent:urgency"],
            "node_latencies_ms": {"urgency": round((time.perf_counter() - t0) * 1000, 2)},
        }

    def route_command(state: IntegratedSupportState) -> Command[SubgraphTarget]:
        intent = state.get("intent", "general")
        if intent == "refund":
            dest: SubgraphTarget = "refund_subgraph"
        elif intent in ("technical", "account"):
            dest = "technical_subgraph"
        else:
            dest = "billing_subgraph"
        return Command(
            update={
                "selected_subgraph": dest,
                "execution_trace": [f"parent:route_command->{dest}"],
            },
            goto=dest,
        )

    def _run_sg(sg: Any, state: IntegratedSupportState, label: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = sg.invoke(
            {
                "message": state["message"],
                "customer_id": state.get("customer_id"),
                "payment_id": state.get("payment_id"),
                "errors": [],
                "execution_trace": [],
                "degraded": False,
            }
        )
        return {
            "response": out.get("response", ""),
            "policy_docs": out.get("policy_docs", []),
            "degraded": bool(out.get("degraded", False)),
            "errors": out.get("errors", []),
            "execution_trace": out.get("execution_trace", []),
            "node_latencies_ms": {label: round((time.perf_counter() - t0) * 1000, 2)},
        }

    def verify_node(state: IntegratedSupportState) -> dict[str, Any]:
        it = int(state.get("iteration", 0)) + 1
        resp = str(state.get("response", "")).strip()
        passed = len(resp) >= 15
        if passed:
            status = "degraded" if state.get("degraded") else "completed"
        elif it >= int(state.get("max_iterations", 2)):
            status = "degraded"
        else:
            status = "retrying"
        return {
            "iteration": it,
            "eval_passed": passed,
            "status": status,
            "execution_trace": [f"parent:verify(iter={it},passed={passed})"],
        }

    def refine_node(state: IntegratedSupportState) -> dict[str, Any]:
        refined = (
            f"{state.get('response', '')} "
            "If you need further help, please share your customer or payment ID."
        ).strip()
        return {"response": refined, "execution_trace": ["parent:refine"]}

    def after_verify(state: IntegratedSupportState) -> str:
        if state.get("eval_passed") or int(state.get("iteration", 1)) >= int(state.get("max_iterations", 2)):
            return "done"
        return "refine"

    rp = build_retry_policy(max_attempts=3, initial_interval=0.01)
    b = StateGraph(IntegratedSupportState)
    b.add_node("normalize", normalize)
    b.add_node("classify", classify)
    b.add_node("sentiment", sentiment)
    b.add_node("urgency", urgency)
    b.add_node("route_command", route_command)
    b.add_node("billing_subgraph", lambda s: _run_sg(billing_sg, s, "billing_subgraph"), retry_policy=rp)
    b.add_node("refund_subgraph", lambda s: _run_sg(refund_sg, s, "refund_subgraph"), retry_policy=rp)
    b.add_node("technical_subgraph", lambda s: _run_sg(technical_sg, s, "technical_subgraph"), retry_policy=rp)
    b.add_node("verify", verify_node)
    b.add_node("refine", refine_node)

    b.add_edge(START, "normalize")
    b.add_edge("normalize", "classify")
    b.add_edge("normalize", "sentiment")
    b.add_edge("normalize", "urgency")
    b.add_edge(["classify", "sentiment", "urgency"], "route_command")
    b.add_edge("billing_subgraph", "verify")
    b.add_edge("refund_subgraph", "verify")
    b.add_edge("technical_subgraph", "verify")
    b.add_conditional_edges("verify", after_verify, {"done": END, "refine": "refine"})
    b.add_edge("refine", "verify")
    return b.compile()


def run_integrated_support_workflow(
    message: str,
    *,
    customer_id: str | None = None,
    payment_id: str | None = None,
    max_iterations: int = 2,
    payment_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = build_integrated_support_workflow(payment_fn=payment_fn).invoke(
        {
            "message": message,
            "customer_id": customer_id,
            "payment_id": payment_id,
            "iteration": 0,
            "max_iterations": max(1, min(max_iterations, 3)),
            "degraded": False,
            "errors": [],
            "execution_trace": [],
            "node_latencies_ms": {},
        },
        config={"recursion_limit": 20},
    )
    return {
        "workflow": "integrated_support",
        "response": out.get("response", ""),
        "intent": out.get("intent"),
        "sentiment": out.get("sentiment"),
        "urgency": out.get("urgency"),
        "selected_subgraph": out.get("selected_subgraph"),
        "iterations": out.get("iteration", 0),
        "degraded": bool(out.get("degraded", False)),
        "errors": out.get("errors", []),
        "execution_trace": out.get("execution_trace", []),
        "node_latencies_ms": out.get("node_latencies_ms", {}),
        "status": out.get("status", "completed"),
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
