"""Reusable LangGraph nodes for evidence-backed synthesis and retrieval correction."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import AIMessage

from langgraph_service.agentic_rag.evidence_manager import (
    detect_simple_contradictions,
    format_evidence_context,
    make_evidence_item,
    normalize_evidence_items,
)
from langgraph_service.agentic_rag.prompts import SYNTHESIS_SYSTEM_PROMPT
from langgraph_service.agentic_rag.retrieval_tools import TOOL_MAP
from langgraph_service.agentic_rag.state import AgenticRAGState
from rag_service.intelligent_rag.hallucination_grader import validate_citations_deterministic
from rag_service.intelligent_rag.prompts import call_raw_llm

ABSTAIN_MSG = (
    "I do not have sufficient verified evidence in the CloudDesk knowledge base "
    "or live records to answer that reliably."
)
OUT_OF_SCOPE_MSG = (
    "I am a CloudDesk customer support assistant and can only help with CloudDesk "
    "account, billing, refund, subscription, and technical support questions."
)
CLARIFICATION_MSG = (
    "Could you please clarify your customer ID, payment ID, or specific CloudDesk "
    "issue so I can retrieve the right information?"
)

CORRECTION_STRATEGY_ORDER = (
    "bm25_search",
    "hybrid_search",
    "parent_document_search",
    "sentence_window_search",
    "multi_vector_search",
    "reranked_search",
)


def choose_correction_strategy(query: str, attempted_calls: list[str]) -> str:
    """Select an untried retrieval strategy matching query failure mode."""
    attempted_set = set(attempted_calls)
    low = query.lower()
    if any(tok in low for tok in ("err-", "pay-", "plan-", "v4.")):
        preferred = ["bm25_search", "hybrid_search", "reranked_search"]
    elif "exception" in low or "condition" in low:
        preferred = ["parent_document_search", "sentence_window_search", "hybrid_search"]
    else:
        preferred = list(CORRECTION_STRATEGY_ORDER)
    for strat in preferred + list(CORRECTION_STRATEGY_ORDER):
        sig = f"{strat}:{query.strip().lower()}"
        if sig not in attempted_set:
            return strat
    return "hybrid_search"


def invoke_read_tool_safe(
    tool_name: str,
    *,
    query: str | None = None,
    arguments: dict[str, Any] | None = None,
    subquestion_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Invoke one allowlisted read-only tool and normalize output into EvidenceItems."""
    tool = TOOL_MAP.get(tool_name)
    if tool is None:
        return [], {"tool": tool_name, "ok": False, "error": f"Tool '{tool_name}' is not allowlisted."}
    args = dict(arguments or {})
    if query is not None and tool_name.endswith("_search") and "query" not in args:
        args["query"] = query
    try:
        res = tool.invoke(args)
    except Exception as exc:
        return [], {"tool": tool_name, "ok": False, "error": str(exc)}

    if isinstance(res, dict) and "evidence" in res:
        items = [{**ev, "subquestion_id": subquestion_id} for ev in res.get("evidence", [])]
        return items, {"tool": tool_name, "ok": res.get("ok", True), "count": len(items), "latency_ms": res.get("latency_ms"), "error": res.get("error")}

    # Business API read tool output -> tagged as live business_api evidence
    ev = make_evidence_item(
        evidence_id="BIZ001",
        source_type="business_api",
        source_id=str(args.get("customer_id") or args.get("payment_id") or args.get("refund_id") or tool_name),
        content=str(res)[:1200],
        retrieval_strategy=tool_name,
        relevance_score=1.0,
        subquestion_id=subquestion_id,
    )
    return [ev], {"tool": tool_name, "ok": True, "count": 1}


def synthesize_grounded_answer(
    state: AgenticRAGState,
    *,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
) -> dict[str, Any]:
    """Generate an answer strictly from verified authoritative evidence."""
    normalized = normalize_evidence_items(state.get("evidence", []))
    contradictions = detect_simple_contradictions(normalized)
    if not normalized:
        return {
            "final_answer": ABSTAIN_MSG,
            "messages": [AIMessage(content=ABSTAIN_MSG)],
            "status": "abstained",
            "execution_trace": [{"step": "synthesize_abstained", "reason": "no_evidence"}],
        }

    ctx, included = format_evidence_context(normalized, max_chars=4500)
    conflict_note = f"\nNotice: Potential policy conflict detected: {'; '.join(contradictions)}" if contradictions else ""
    user_prompt = f"Evidence:\n{ctx}{conflict_note}\n\nCustomer question: {state['original_query']}"

    if llm_fn is not None:
        answer, _ = call_raw_llm(SYNTHESIS_SYSTEM_PROMPT, user_prompt, temperature=0.1, max_tokens=450, llm_fn=llm_fn)
    else:
        try:
            answer, _ = call_raw_llm(SYNTHESIS_SYSTEM_PROMPT, user_prompt, temperature=0.1, max_tokens=450)
        except Exception:
            # Explicit factual fallback listing retrieved sources without inventing policy.
            cites = ", ".join(f"[{e['source_id']}]" for e in included[:4])
            answer = f"Based on retrieved CloudDesk evidence ({cites}): {included[0]['content'][:300]}"

    cit_docs = [{"document_id": e["source_id"], "content": e["content"]} for e in included if e.get("source_type") == "knowledge"]
    cit = validate_citations_deterministic(answer, cit_docs)
    return {
        "final_answer": answer,
        "messages": [AIMessage(content=answer)],
        "generation_attempts": int(state.get("generation_attempts", 0)) + 1,
        "llm_calls": 1,
        "status": "completed_with_conflicts" if contradictions else "completed",
        "execution_trace": [{"step": "synthesize", "evidence_used": len(included), "invalid_citations": cit["invalid_citations"]}],
    }
