"""Adaptive RAG pipeline — route each query to the right strategy and cost tier.

Key concepts for learning:
- Adaptive RAG avoids wasting expensive retrieval/decomposition pipelines on
  greetings or out-of-scope prompts while routing complex questions to stronger
  hybrid/multi-query retrieval and customer lookups to read-only business APIs.
- Policy safety:
  - Company-specific policy questions ALWAYS go through verified retrieval —
    never answered from model memory alone.
"""

from __future__ import annotations

from typing import Any, Callable

from agent import run_agent
from rag_service.context_builder import build_context
from rag_service.hybrid_retrieval.retriever import HybridRetriever
from rag_service.intelligent_rag.hallucination_grader import validate_citations_deterministic
from rag_service.intelligent_rag.prompts import (
    DIRECT_RESPONSE_PROMPT,
    GROUNDED_GENERATION_PROMPT,
    call_raw_llm,
)
from rag_service.intelligent_rag.router import deterministic_route_query, route_query
from rag_service.intelligent_rag.state import BudgetTracker, RAGState
from rag_service.query_transformation.decomposition import decompose_query
from rag_service.retriever import retrieve_documents

ABSTAIN_ANSWER = (
    "I could not find sufficient verified information in the CloudDesk knowledge base "
    "to answer that question."
)
CLARIFICATION_ANSWER = (
    "Could you please clarify which CloudDesk account, subscription plan, or issue "
    "you are referring to so I can give you an accurate answer?"
)
OUT_OF_SCOPE_ANSWER = (
    "I am a CloudDesk customer support assistant and can only help with CloudDesk "
    "account, billing, refund, subscription, and technical support questions."
)


def _default_basic_retrieve(query: str, *, top_k: int = 4, backend: str = "qdrant") -> list[dict[str, Any]]:
    return retrieve_documents(query, top_k=top_k, backend=backend)


def _default_advanced_retrieve(query: str, *, top_k: int = 6, backend: str = "qdrant") -> list[dict[str, Any]]:
    """Hybrid retrieval + optional query decomposition for complex multi-part queries."""
    hr = HybridRetriever()
    seen: dict[str, dict[str, Any]] = {}
    try:
        sub_queries = decompose_query(query, max_subquestions=3)
    except Exception:
        sub_queries = [query]
    queries = [query] + [sq for sq in sub_queries if sq.lower() != query.lower()]
    for q in queries[:4]:
        res = hr.search(q, top_k=top_k, candidate_k=12, fusion_method="rrf", dense_backend=backend)
        for item in res.get("results", []):
            key = str(item.get("chunk_id") or item.get("document_id"))
            if key not in seen or float(item.get("fusion_score", 0.0)) > float(seen[key].get("score", 0.0)):
                seen[key] = {
                    "document_id": item["document_id"],
                    "chunk_id": item.get("chunk_id"),
                    "title": item.get("section") or item.get("chunk_id") or item["document_id"],
                    "category": item.get("category", ""),
                    "content": item["content"],
                    "score": float(item.get("fusion_score", 0.0)),
                }
    ranked = sorted(seen.values(), key=lambda d: -d["score"])
    return ranked[:top_k]


def _generate_grounded(
    query: str,
    documents: list[dict[str, Any]],
    *,
    budget: BudgetTracker,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None,
) -> str:
    context, included = build_context(documents, max_chars=4500)
    if not included:
        return ABSTAIN_ANSWER
    prompt = GROUNDED_GENERATION_PROMPT.format(context=context, question=query)
    answer, _ = call_raw_llm(prompt, query, temperature=0.1, max_tokens=450, budget=budget, llm_fn=llm_fn)
    return answer


class AdaptiveRAG:
    """Route incoming queries dynamically and execute the matched strategy."""

    def __init__(
        self,
        *,
        max_llm_calls: int = 8,
        max_tokens: int = 10000,
        timeout_seconds: float = 45.0,
        backend: str = "qdrant",
        llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
        basic_retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None,
        advanced_retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None,
        agent_fn: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self.max_llm_calls = max_llm_calls
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.backend = backend
        self.llm_fn = llm_fn
        self.basic_retrieve_fn = basic_retrieve_fn or (lambda q: _default_basic_retrieve(q, backend=backend))
        self.advanced_retrieve_fn = advanced_retrieve_fn or (lambda q: _default_advanced_retrieve(q, backend=backend))
        self.agent_fn = agent_fn or (lambda q: run_agent(q, include_trace=False))

    def run(
        self,
        query: str,
        *,
        chat_history: list[dict[str, str]] | None = None,
        use_deterministic_router: bool = False,
    ) -> dict[str, Any]:
        clean = query.strip()
        if not clean:
            raise ValueError("Query cannot be empty.")

        state = RAGState(original_query=clean, current_query=clean)
        budget = BudgetTracker(
            max_llm_calls=self.max_llm_calls,
            max_tokens=self.max_tokens,
            timeout_seconds=self.timeout_seconds,
        )
        state.register_query(clean)

        # Step 1: Route query (LLM-based or deterministic baseline)
        if use_deterministic_router:
            decision = deterministic_route_query(clean, chat_history=chat_history)
        else:
            decision = route_query(clean, chat_history=chat_history, budget=budget, llm_fn=self.llm_fn)
        state.route = decision["route"]
        state.record_event("route_query", route=state.route, complexity=decision["complexity"], router_type=decision["router_type"])

        # Step 2: Execute selected branch
        if state.route == "direct_response":
            state.answer, _ = call_raw_llm(DIRECT_RESPONSE_PROMPT, clean, temperature=0.3, max_tokens=180, budget=budget, llm_fn=self.llm_fn)
            state.record_event("direct_response")
        elif state.route == "clarification":
            state.answer = CLARIFICATION_ANSWER
            state.record_event("clarification")
        elif state.route == "out_of_scope":
            state.answer = OUT_OF_SCOPE_ANSWER
            state.record_event("out_of_scope")
        elif state.route == "business_api":
            agent_res = self.agent_fn(clean)
            state.answer = agent_res.get("response") or ABSTAIN_ANSWER
            state.record_event("business_api", tools_used=agent_res.get("tools_used", []), status=agent_res.get("status"))
        elif state.route == "basic_rag":
            state.documents = self.basic_retrieve_fn(clean)
            state.record_event("retrieve", strategy="basic_rag", documents_found=len(state.documents))
            state.answer = _generate_grounded(clean, state.documents, budget=budget, llm_fn=self.llm_fn) if state.documents else ABSTAIN_ANSWER
            state.record_event("generate_answer", grounded_inputs=len(state.documents))
        else:  # advanced_rag
            state.documents = self.advanced_retrieve_fn(clean)
            state.record_event("retrieve", strategy="advanced_rag", documents_found=len(state.documents))
            state.answer = _generate_grounded(clean, state.documents, budget=budget, llm_fn=self.llm_fn) if state.documents else ABSTAIN_ANSWER
            state.record_event("generate_answer", grounded_inputs=len(state.documents))

        cit = validate_citations_deterministic(state.answer or "", state.documents)
        state.status = "completed"
        return {
            "workflow": "adaptive_rag",
            "query": clean,
            "route": state.route,
            "route_decision": decision,
            "answer": state.answer,
            "sources": state.documents,
            "citations": cit,
            "status": state.status,
            "execution_trace": state.execution_trace,
            **budget.summary(),
        }
