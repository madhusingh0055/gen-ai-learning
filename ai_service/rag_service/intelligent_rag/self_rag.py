"""Self-RAG-inspired workflow using explicit LLM grading and Python control flow.

Key concepts for learning:
- Difference from original Self-RAG research:
  - The original Self-RAG paper fine-tunes a model to emit special reflection
    tokens (`[Retrieve]`, `[IsRel]`, `[IsSup]`, `[IsUse]`).
  - This implementation simulates those exact reflection checkpoints with
    explicit Pydantic-validated LLM graders and bounded Python loops — zero
    fine-tuning required.
- Decision rules:
  - Grounded + complete/relevant -> **accept**.
  - Grounded but incomplete -> **retrieve missing evidence** and retry.
  - Unsupported claims / invalid citations -> **regenerate** from verified docs.
  - Irrelevant documents -> **rewrite query and retrieve again**.
  - Retry / budget limit reached -> **abstain** (or return clearly marked partial info).
"""

from __future__ import annotations

from typing import Any, Callable

from rag_service.context_builder import build_context
from rag_service.intelligent_rag.adaptive_rag import ABSTAIN_ANSWER
from rag_service.intelligent_rag.answer_grader import grade_answer
from rag_service.intelligent_rag.corrective_rag import _merge_docs
from rag_service.intelligent_rag.document_grader import filter_relevant_documents, grade_documents_batch
from rag_service.intelligent_rag.hallucination_grader import grade_grounding, validate_citations_deterministic
from rag_service.intelligent_rag.prompts import (
    DIRECT_RESPONSE_PROMPT,
    GROUNDED_GENERATION_PROMPT,
    SELF_RAG_RETRIEVAL_PROMPT,
    call_raw_llm,
    call_structured_judge,
)
from rag_service.intelligent_rag.schemas import SelfRAGDecision
from rag_service.intelligent_rag.state import BudgetTracker, RAGState
from rag_service.query_transformation.query_rewriter import rewrite_query
from rag_service.retriever import retrieve_documents


class SelfRAG:
    """Self-RAG-inspired loop verifying both retrieval relevance and answer grounding."""

    def __init__(
        self,
        *,
        max_llm_calls: int = 20,
        max_tokens: int = 20000,
        max_generation_retries: int = 2,
        timeout_seconds: float = 60.0,
        backend: str = "qdrant",
        llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
        retrieve_fn: Callable[[str], list[dict[str, Any]]] | None = None,
        rewrite_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.max_llm_calls = max_llm_calls
        self.max_tokens = max_tokens
        self.max_generation_retries = max_generation_retries
        self.timeout_seconds = timeout_seconds
        self.backend = backend
        self.llm_fn = llm_fn
        self.retrieve_fn = retrieve_fn or (lambda q: retrieve_documents(q, top_k=5, backend=backend))
        self.rewrite_fn = rewrite_fn or rewrite_query

    def run(self, query: str, max_iterations: int = 3) -> dict[str, Any]:
        clean = query.strip()
        if not clean:
            raise ValueError("Query cannot be empty.")

        state = RAGState(original_query=clean, current_query=clean, route="self_rag")
        budget = BudgetTracker(
            max_llm_calls=self.max_llm_calls,
            max_tokens=self.max_tokens,
            timeout_seconds=self.timeout_seconds,
        )
        state.register_query(clean)

        # Step 1: Self-reflect — is retrieval needed?
        decision = call_structured_judge(
            SELF_RAG_RETRIEVAL_PROMPT,
            f"User query: {clean}",
            SelfRAGDecision,
            budget=budget,
            llm_fn=self.llm_fn,
        )
        state.record_event("decide_retrieval", needs_retrieval=decision.needs_retrieval, reason=decision.explanation)

        if not decision.needs_retrieval:
            state.answer, _ = call_raw_llm(DIRECT_RESPONSE_PROMPT, clean, temperature=0.3, max_tokens=180, budget=budget, llm_fn=self.llm_fn)
            state.record_event("direct_response")
            state.status = "completed_direct"
            return {
                "workflow": "self_rag",
                "query": clean,
                "answer": state.answer,
                "sources": [],
                "document_grades": [],
                "grounding_grade": None,
                "answer_grade": None,
                "citations": validate_citations_deterministic(state.answer or "", []),
                "iterations": 1,
                "retry_count": 0,
                "status": state.status,
                "termination_reason": "no_retrieval_needed",
                "execution_trace": state.execution_trace,
                **budget.summary(),
            }

        best_grounded_answer: str | None = None
        best_grounded_score: float = -1.0
        retained_docs: list[dict[str, Any]] = []
        need_retrieve = True
        feedback_note = ""
        termination_reason = "retry_limit_reached"

        for it in range(1, max_iterations + 1):
            state.iteration = it
            exceeded = budget.check_exceeded()
            if exceeded:
                state.record_event("early_stop", reason=exceeded)
                termination_reason = exceeded
                break

            if need_retrieve:
                candidates = self.retrieve_fn(state.current_query)
                state.record_event("retrieve", iteration=it, query=state.current_query, documents_found=len(candidates))
                grades = grade_documents_batch(clean, candidates, budget=budget, llm_fn=self.llm_fn)
                state.document_grades = grades
                relevant = filter_relevant_documents(candidates, grades)
                retained_docs = _merge_docs(retained_docs, relevant, max_docs=8)
                state.documents = retained_docs
                state.record_event("grade_documents", iteration=it, relevant_documents=len(relevant), retained_total=len(retained_docs))

                if not retained_docs:
                    if it >= max_iterations:
                        termination_reason = "no_relevant_documents"
                        break
                    try:
                        rewritten = self.rewrite_fn(clean)
                    except Exception:
                        rewritten = clean
                    state.record_event("rewrite_query", iteration=it, rewritten_query=rewritten)
                    if not state.register_query(rewritten):
                        termination_reason = "duplicate_query_no_docs"
                        state.record_event("early_stop", reason=termination_reason)
                        break
                    state.current_query = rewritten
                    state.retrieval_retries += 1
                    continue

            # Generate grounded answer
            context, included = build_context(retained_docs, max_chars=4500)
            prompt = GROUNDED_GENERATION_PROMPT.format(context=context, question=clean)
            if feedback_note:
                prompt += f"\n\nCorrection feedback from previous attempt:\n{feedback_note}"
            state.answer, _ = call_raw_llm(prompt, clean, temperature=0.1, max_tokens=450, budget=budget, llm_fn=self.llm_fn)
            state.record_event("generate_answer", iteration=it, documents_used=len(included))

            # Verify factual grounding (deterministic citation check + LLM judge)
            grounding = grade_grounding(state.answer, retained_docs, budget=budget, llm_fn=self.llm_fn)
            state.grounding_grade = grounding
            state.record_event(
                "verify_grounding",
                iteration=it,
                grounded=grounding["grounded"],
                unsupported_count=len(grounding.get("unsupported_claims", [])),
                invalid_citations=grounding.get("invalid_citations", []),
            )

            # Evaluate answer relevance & completeness independently of grounding
            ans_grade = grade_answer(clean, state.answer, budget=budget, llm_fn=self.llm_fn)
            state.answer_grade = ans_grade
            state.record_event(
                "grade_answer",
                iteration=it,
                relevant=ans_grade["relevant"],
                complete=ans_grade["complete"],
                score=ans_grade["score"],
            )

            if grounding["grounded"] and ans_grade["score"] > best_grounded_score:
                best_grounded_answer = state.answer
                best_grounded_score = float(ans_grade["score"])

            # Decision matrix
            if grounding["grounded"] and ans_grade["relevant"] and ans_grade["complete"]:
                state.status = "completed_verified"
                termination_reason = "accepted_grounded_and_complete"
                state.record_event("decision", action="accept")
                break

            if it >= max_iterations:
                termination_reason = "max_iterations_reached"
                break

            if not grounding["grounded"]:
                if state.generation_retries >= self.max_generation_retries:
                    termination_reason = "max_generation_retries_reached"
                    break
                state.generation_retries += 1
                need_retrieve = False
                issues = grounding.get("unsupported_claims", []) + grounding.get("contradicted_claims", [])
                feedback_note = (
                    "Remove unsupported or contradicted claims and only cite retrieved IDs. "
                    f"Issues: {'; '.join(issues) or 'invalid citations'}."
                )
                state.record_event("decision", action="regenerate", reason="ungrounded_claims")
            else:
                # Grounded but incomplete -> retrieve missing evidence
                state.retrieval_retries += 1
                missing = ", ".join(ans_grade.get("missing_aspects", []))
                next_q = f"{clean} {missing}".strip() if missing else clean
                if not state.register_query(next_q):
                    termination_reason = "duplicate_query_incomplete"
                    state.record_event("early_stop", reason=termination_reason)
                    break
                state.current_query = next_q
                need_retrieve = True
                feedback_note = f"Address these missing aspects using ONLY verified context: {missing}"
                state.record_event("decision", action="retrieve_more", missing_aspects=ans_grade.get("missing_aspects", []))

        # Final answer selection: prefer best verified answer, otherwise abstain
        if state.status != "completed_verified":
            if best_grounded_answer is not None:
                state.answer = best_grounded_answer
                state.status = "completed_partial_verified"
            else:
                state.answer = ABSTAIN_ANSWER
                state.status = "abstained"
                state.record_event("abstain", reason=termination_reason)

        cit = validate_citations_deterministic(state.answer or "", retained_docs)
        return {
            "workflow": "self_rag",
            "query": clean,
            "final_query": state.current_query,
            "answer": state.answer,
            "sources": retained_docs,
            "document_grades": state.document_grades,
            "grounding_grade": state.grounding_grade,
            "answer_grade": state.answer_grade,
            "citations": cit,
            "iterations": state.iteration,
            "retry_count": state.retrieval_retries + state.generation_retries,
            "retrieval_retries": state.retrieval_retries,
            "generation_retries": state.generation_retries,
            "status": state.status,
            "termination_reason": termination_reason,
            "execution_trace": state.execution_trace,
            **budget.summary(),
        }
