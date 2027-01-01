"""Corrective RAG (CRAG-inspired) pipeline using the local CloudDesk knowledge base.

Key concepts for learning:
- CRAG focuses on fixing **retrieval failures** BEFORE answering:
  1. Retrieve initial candidates.
  2. Grade document relevance and drop irrelevant docs.
  3. Grade evidence sufficiency.
  4. If partial or insufficient, rewrite / expand the query and run alternative
     local retrieval strategies (hybrid, multi-query, parent-child, decomposition).
  5. Repeat up to `max_retries` while blocking duplicate queries and repeated states.
- Scope note:
  - Original CRAG also uses web search as an external fallback; this learning
    implementation intentionally stays strictly within the local knowledge base.
"""

from __future__ import annotations

from typing import Any, Callable

from rag_service.advanced_indexing.parent_child import parent_child_search
from rag_service.context_builder import build_context
from rag_service.hybrid_retrieval.retriever import HybridRetriever
from rag_service.intelligent_rag.adaptive_rag import ABSTAIN_ANSWER
from rag_service.intelligent_rag.document_grader import (
    filter_relevant_documents,
    grade_documents_batch,
    grade_evidence,
)
from rag_service.intelligent_rag.hallucination_grader import validate_citations_deterministic
from rag_service.intelligent_rag.prompts import GROUNDED_GENERATION_PROMPT, call_raw_llm
from rag_service.intelligent_rag.state import BudgetTracker, RAGState
from rag_service.query_transformation.query_rewriter import rewrite_query
from rag_service.retriever import retrieve_documents


def _merge_docs(existing: list[dict[str, Any]], incoming: list[dict[str, Any]], *, max_docs: int = 8) -> list[dict[str, Any]]:
    """Deduplicate merged documents keeping the highest score per doc/chunk key."""
    merged: dict[str, dict[str, Any]] = {}
    for doc in [*existing, *incoming]:
        key = str(doc.get("chunk_id") or doc.get("parent_id") or doc.get("document_id") or "")
        if not key:
            continue
        if key not in merged or float(doc.get("score", 0.0)) > float(merged[key].get("score", 0.0)):
            merged[key] = doc
    ordered = sorted(merged.values(), key=lambda d: -float(d.get("score", 0.0)))
    return ordered[:max_docs]


def _default_alt_retrieve(query: str, attempt: int, *, backend: str = "qdrant") -> tuple[str, list[dict[str, Any]]]:
    """Rotate alternative local retrieval strategies on corrective retries."""
    if attempt == 1:
        res = HybridRetriever().search(query, top_k=5, candidate_k=15, fusion_method="rrf", dense_backend=backend)
        docs = [
            {
                "document_id": it["document_id"],
                "chunk_id": it.get("chunk_id"),
                "title": it.get("section") or it.get("chunk_id") or it["document_id"],
                "category": it.get("category", ""),
                "content": it["content"],
                "score": float(it.get("fusion_score", 0.0)),
            }
            for it in res.get("results", [])
        ]
        return "hybrid_rrf", docs
    try:
        pc = parent_child_search(query, top_k=4, backend=backend)
        docs = [
            {
                "document_id": it["document_id"],
                "parent_id": it.get("parent_id"),
                "title": it.get("section") or it["document_id"],
                "category": it.get("category", ""),
                "content": it["content"],
                "score": float(it.get("score", 0.0)),
            }
            for it in pc.get("results", [])
        ]
        return "parent_child", docs
    except Exception:
        return "dense_fallback", retrieve_documents(query, top_k=5, backend=backend)


class CorrectiveRAG:
    """CRAG-inspired retrieval-correction loop with strict retry and budget controls."""

    def __init__(
        self,
        *,
        max_llm_calls: int = 16,
        max_tokens: int = 16000,
        timeout_seconds: float = 60.0,
        backend: str = "qdrant",
        llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
        retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None,
        alt_retrieve_fn: Callable[[str, int], tuple[str, list[dict[str, Any]]]] | None = None,
        rewrite_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.max_llm_calls = max_llm_calls
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.backend = backend
        self.llm_fn = llm_fn
        self.retrieve_fn = retrieve_fn or (lambda q: retrieve_documents(q, top_k=5, backend=backend))
        self.alt_retrieve_fn = alt_retrieve_fn or (lambda q, attempt: _default_alt_retrieve(q, attempt, backend=backend))
        self.rewrite_fn = rewrite_fn or rewrite_query

    def run(self, query: str, max_retries: int = 2) -> dict[str, Any]:
        clean = query.strip()
        if not clean:
            raise ValueError("Query cannot be empty.")

        state = RAGState(original_query=clean, current_query=clean, route="corrective_rag")
        budget = BudgetTracker(
            max_llm_calls=self.max_llm_calls,
            max_tokens=self.max_tokens,
            timeout_seconds=self.timeout_seconds,
        )
        state.register_query(clean)

        # Initial retrieval
        retained_docs: list[dict[str, Any]] = []
        current_docs = self.retrieve_fn(clean)
        state.documents = current_docs
        state.record_event("retrieve", strategy="initial", query=clean, documents_found=len(current_docs))

        termination_reason = "insufficient_evidence"
        for attempt in range(max_retries + 1):
            state.iteration = attempt + 1
            if not state.register_state_fingerprint() and attempt > 0:
                state.record_event("early_stop", reason="repeated_state")
                termination_reason = "repeated_state"
                break

            exceeded = budget.check_exceeded()
            if exceeded:
                state.record_event("early_stop", reason=exceeded)
                termination_reason = exceeded
                break

            # Grade relevance of current candidates and remove irrelevant docs
            grades = grade_documents_batch(clean, current_docs, budget=budget, llm_fn=self.llm_fn)
            state.document_grades = grades
            relevant = filter_relevant_documents(current_docs, grades)
            retained_docs = _merge_docs(retained_docs, relevant, max_docs=8)
            state.documents = retained_docs
            state.record_event(
                "grade_documents",
                attempt=attempt + 1,
                evaluated=len(current_docs),
                relevant_documents=len(relevant),
                retained_total=len(retained_docs),
            )

            # Evaluate evidence sufficiency over all retained useful docs
            ev = grade_evidence(clean, retained_docs, budget=budget, llm_fn=self.llm_fn)
            state.evidence_grade = ev
            state.record_event(
                "grade_evidence",
                attempt=attempt + 1,
                sufficient=ev["sufficient"],
                missing_count=len(ev.get("missing_info", [])),
                contradictions_count=len(ev.get("contradictions", [])),
            )

            if ev["sufficient"]:
                termination_reason = "evidence_sufficient"
                break

            if attempt >= max_retries:
                termination_reason = "max_retries_reached"
                break

            # Corrective rewrite / alternative retrieval
            candidate_query = (ev.get("suggested_query") or "").strip()
            if not candidate_query:
                try:
                    candidate_query = self.rewrite_fn(clean)
                except Exception:
                    candidate_query = clean
            state.record_event("rewrite_query", attempt=attempt + 1, rewritten_query=candidate_query)

            if not state.register_query(candidate_query):
                # Allow alternative retrieval strategy even if query text repeats once.
                state.record_event("duplicate_query_detected", query=candidate_query)

            state.current_query = candidate_query
            state.retrieval_retries += 1
            strat_name, alt_docs = self.alt_retrieve_fn(candidate_query, attempt + 1)
            current_docs = alt_docs
            state.record_event(
                "retrieve_again",
                attempt=attempt + 1,
                strategy=strat_name,
                documents_found=len(alt_docs),
            )

        # Generate grounded answer if we have retained relevant docs and sufficient (or partial) evidence
        if retained_docs and (state.evidence_grade or {}).get("sufficient"):
            context, included = build_context(retained_docs, max_chars=4500)
            prompt = GROUNDED_GENERATION_PROMPT.format(context=context, question=clean)
            state.answer, _ = call_raw_llm(prompt, clean, temperature=0.1, max_tokens=450, budget=budget, llm_fn=self.llm_fn)
            state.record_event("generate_answer", documents_used=len(included))
            state.status = "completed"
        elif retained_docs and not (budget.check_exceeded()):
            # Partial evidence fallback: explicitly disclose limitation via grounded prompt.
            context, included = build_context(retained_docs, max_chars=4500)
            prompt = GROUNDED_GENERATION_PROMPT.format(context=context, question=clean)
            state.answer, _ = call_raw_llm(prompt, clean, temperature=0.1, max_tokens=450, budget=budget, llm_fn=self.llm_fn)
            state.record_event("generate_partial_answer", documents_used=len(included))
            state.status = "completed_partial"
        else:
            state.answer = ABSTAIN_ANSWER
            state.record_event("abstain", reason=termination_reason)
            state.status = "abstained"

        cit = validate_citations_deterministic(state.answer or "", retained_docs)
        return {
            "workflow": "corrective_rag",
            "query": clean,
            "final_query": state.current_query,
            "answer": state.answer,
            "sources": retained_docs,
            "document_grades": state.document_grades,
            "evidence_grade": state.evidence_grade,
            "citations": cit,
            "retry_count": state.retrieval_retries,
            "corrected": state.retrieval_retries > 0 and bool((state.evidence_grade or {}).get("sufficient")),
            "status": state.status,
            "termination_reason": termination_reason,
            "execution_trace": state.execution_trace,
            **budget.summary(),
        }
