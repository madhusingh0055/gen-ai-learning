"""Reusable LangGraph subgraphs with shared & mapped parent-child schemas.

Key concepts for learning:
- Subgraphs let you compose large workflows out of focused, testable mini-graphs:
  - Billing support subgraph
  - Refund support subgraph (`retrieve_policy -> fetch_payment -> check_evidence -> generate`)
  - Technical support subgraph
  - Knowledge retrieval subgraph (demonstrates **different child schema** wrapped
    inside a parent node for explicit state mapping!)
- All business lookups remain strictly read-only.
"""

from __future__ import annotations

import re
import time
from operator import add
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from langgraph_service.advanced.error_handling import make_error_record, merge_errors
from tools import get_payment_details

_PAY_ID_RE = re.compile(r"\b(pay_\d+|p\d{3})\b", re.IGNORECASE)


class SubgraphSharedState(TypedDict, total=False):
    message: str
    customer_id: str | None
    payment_id: str | None
    policy_docs: list[dict[str, Any]]
    payment_details: dict[str, Any] | None
    evidence_ok: bool
    response: str
    subgraph_name: str
    degraded: bool
    errors: Annotated[list[dict[str, Any]], merge_errors]
    execution_trace: Annotated[list[str], add]


class RetrievalChildState(TypedDict, total=False):
    """Intentionally DIFFERENT child state schema demonstrating parent->child mapping."""

    search_text: str
    hits: list[dict[str, Any]]
    child_trace: Annotated[list[str], add]


def build_knowledge_retrieval_subgraph(
    *,
    retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None,
):
    """Child subgraph operating on `RetrievalChildState` (`search_text` -> `hits`)."""

    def run_lookup(state: RetrievalChildState) -> dict[str, Any]:
        fn = retrieve_fn or (
            lambda q: [
                {"document_id": "D001", "title": "CloudDesk Refund Policy", "content": "Duplicate charges and eligible requests within 30 days may receive refunds.", "score": 0.9}
            ]
            if "refund" in q.lower() or "duplicate" in q.lower()
            else [{"document_id": "D003", "title": "CloudDesk Troubleshooting", "content": "Clear cache and verify error code ERR-401/ERR-503.", "score": 0.8}]
        )
        hits = fn(state["search_text"])
        return {"hits": hits, "child_trace": [f"knowledge_subgraph:lookup(n={len(hits)})"]}

    b = StateGraph(RetrievalChildState)
    b.add_node("lookup", run_lookup)
    b.add_edge(START, "lookup")
    b.add_edge("lookup", END)
    return b.compile()


def _make_knowledge_wrapper_node(retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None):
    """Wrapper mapping parent `SubgraphSharedState` <-> child `RetrievalChildState`."""
    child_graph = build_knowledge_retrieval_subgraph(retrieve_fn=retrieve_fn)

    def wrapper(state: SubgraphSharedState) -> dict[str, Any]:
        child_out = child_graph.invoke({"search_text": state["message"], "child_trace": []})
        return {
            "policy_docs": child_out.get("hits", []),
            "execution_trace": child_out.get("child_trace", []),
        }

    return wrapper


def build_refund_subgraph(
    *,
    retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    payment_fn: Callable[[str], dict[str, Any]] | None = None,
):
    """START -> retrieve_policy -> fetch_payment_details -> check_evidence -> generate -> END."""
    p_fn = payment_fn or get_payment_details

    def fetch_payment_node(state: SubgraphSharedState) -> dict[str, Any]:
        pid = state.get("payment_id")
        if not pid:
            m = _PAY_ID_RE.search(state.get("message", ""))
            pid = m.group(1) if m else None
        if not pid:
            return {"payment_id": None, "payment_details": None, "execution_trace": ["refund:no_payment_id"]}
        try:
            details = p_fn(pid)
            return {"payment_id": pid, "payment_details": details, "execution_trace": [f"refund:fetch_payment({pid})"]}
        except Exception as exc:
            return {
                "payment_id": pid,
                "payment_details": None,
                "degraded": True,
                "errors": [make_error_record(component="fetch_payment_details", error_type=type(exc).__name__, message=str(exc), recoverable=True)],
                "execution_trace": [f"refund:fetch_payment_failed({pid})"],
            }

    def check_evidence_node(state: SubgraphSharedState) -> dict[str, Any]:
        ok = bool(state.get("policy_docs")) or bool(state.get("payment_details"))
        return {"evidence_ok": ok, "execution_trace": [f"refund:check_evidence(ok={ok})"]}

    def generate_node(state: SubgraphSharedState) -> dict[str, Any]:
        docs = state.get("policy_docs") or []
        pay = state.get("payment_details")
        parts: list[str] = []
        if docs:
            parts.append(f"Policy ({docs[0]['document_id']}): {docs[0]['content']}")
        if pay:
            parts.append(f"Payment {state.get('payment_id')}: status={pay.get('status')}, amount={pay.get('amount')}.")
        elif state.get("payment_id") and state.get("errors"):
            parts.append(f"Could not fetch live details for payment {state.get('payment_id')} (read-only lookup degraded).")
        if not parts:
            parts.append("Please provide your payment ID so I can review refund eligibility.")
        return {
            "subgraph_name": "refund",
            "response": " ".join(parts),
            "execution_trace": ["refund:generate"],
        }

    b = StateGraph(SubgraphSharedState)
    b.add_node("retrieve_policy", _make_knowledge_wrapper_node(retrieve_fn))
    b.add_node("fetch_payment_details", fetch_payment_node)
    b.add_node("check_evidence", check_evidence_node)
    b.add_node("generate_response", generate_node)

    b.add_edge(START, "retrieve_policy")
    b.add_edge("retrieve_policy", "fetch_payment_details")
    b.add_edge("fetch_payment_details", "check_evidence")
    b.add_edge("check_evidence", "generate_response")
    b.add_edge("generate_response", END)
    return b.compile()


def build_billing_subgraph(*, retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None):
    def generate_billing(state: SubgraphSharedState) -> dict[str, Any]:
        docs = state.get("policy_docs") or []
        doc_note = f" Ref [{docs[0]['document_id']}]: {docs[0]['content']}" if docs else ""
        return {
            "subgraph_name": "billing",
            "response": f"I can help review your CloudDesk billing or subscription inquiry.{doc_note}",
            "execution_trace": ["billing:generate"],
        }

    b = StateGraph(SubgraphSharedState)
    b.add_node("retrieve_policy", _make_knowledge_wrapper_node(retrieve_fn))
    b.add_node("generate_billing", generate_billing)
    b.add_edge(START, "retrieve_policy")
    b.add_edge("retrieve_policy", "generate_billing")
    b.add_edge("generate_billing", END)
    return b.compile()


def build_technical_subgraph(*, retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None):
    def generate_tech(state: SubgraphSharedState) -> dict[str, Any]:
        docs = state.get("policy_docs") or []
        doc_note = f" Ref [{docs[0]['document_id']}]: {docs[0]['content']}" if docs else ""
        return {
            "subgraph_name": "technical",
            "response": f"Here is CloudDesk technical troubleshooting guidance.{doc_note}",
            "execution_trace": ["technical:generate"],
        }

    b = StateGraph(SubgraphSharedState)
    b.add_node("retrieve_guide", _make_knowledge_wrapper_node(retrieve_fn))
    b.add_node("generate_tech", generate_tech)
    b.add_edge(START, "retrieve_guide")
    b.add_edge("retrieve_guide", "generate_tech")
    b.add_edge("generate_tech", END)
    return b.compile()


SUBGRAPH_BUILDERS: dict[str, Callable[..., Any]] = {
    "billing": build_billing_subgraph,
    "refund": build_refund_subgraph,
    "technical": build_technical_subgraph,
    "knowledge": build_knowledge_retrieval_subgraph,
}


def run_subgraph(
    subgraph_name: str,
    message: str,
    *,
    payment_id: str | None = None,
    customer_id: str | None = None,
    payment_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    key = subgraph_name.strip().lower()
    if key not in SUBGRAPH_BUILDERS:
        raise ValueError(f"Unknown subgraph '{subgraph_name}'. Supported: {sorted(SUBGRAPH_BUILDERS)}.")
    t0 = time.perf_counter()
    if key == "knowledge":
        out = build_knowledge_retrieval_subgraph().invoke({"search_text": message, "child_trace": []})
        return {
            "subgraph": "knowledge",
            "hits": out.get("hits", []),
            "execution_trace": out.get("child_trace", []),
            "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    graph = build_refund_subgraph(payment_fn=payment_fn) if key == "refund" else SUBGRAPH_BUILDERS[key]()
    out = graph.invoke(
        {
            "message": message,
            "customer_id": customer_id,
            "payment_id": payment_id,
            "errors": [],
            "execution_trace": [],
            "degraded": False,
        }
    )
    return {
        "subgraph": key,
        "response": out.get("response", ""),
        "policy_docs": out.get("policy_docs", []),
        "payment_details": out.get("payment_details"),
        "evidence_ok": out.get("evidence_ok"),
        "degraded": bool(out.get("degraded", False)),
        "errors": out.get("errors", []),
        "execution_trace": out.get("execution_trace", []),
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
