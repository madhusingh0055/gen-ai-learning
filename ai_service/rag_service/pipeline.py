"""End-to-end RAG pipeline from scratch with source citation validation.

Key concepts for learning:
- What RAG is:
  - Retrieval-Augmented Generation combines information retrieval with LLM text
    generation so answers stay anchored in external documents.
- Citation validation:
  - Checking that every cited ID like `[D001]` actually existed in the
    retrieved context catches fabricated source references.
  - IMPORTANT: A valid citation ID does NOT guarantee the sentence next to it is
    factually faithful—semantic/faithfulness evaluation is still needed.
- Limitations of basic RAG:
  - Sensitive to poor retrieval, missing docs, conflicting policies, prompt
    injection embedded inside documents, and rigid top-K selection.
"""

from __future__ import annotations

import re
import time
from typing import Any

from rag_service.context_builder import DEFAULT_MAX_CONTEXT_CHARS, build_context
from rag_service.generator import generate_answer, generate_ungrounded_answer
from rag_service.retriever import RetrieverBackend, retrieve_documents

INSUFFICIENT_CONTEXT_ANSWER = (
    "I could not find sufficient information in the CloudDesk knowledge base "
    "to answer that question."
)

# Matches bracketed document citations like [D001], [D012], [D999].
_CITATION_PATTERN = re.compile(r"\[(D\d{3,})\]")


def extract_citations(answer: str) -> list[str]:
    """Extract unique cited document IDs in order of appearance."""
    seen: set[str] = set()
    citations: list[str] = []
    for doc_id in _CITATION_PATTERN.findall(answer):
        if doc_id not in seen:
            seen.add(doc_id)
            citations.append(doc_id)
    return citations


def validate_citations(
    answer: str,
    included_documents: list[dict[str, Any]],
) -> dict[str, Any]:
    """Split cited document IDs into valid sources and unsupported citations."""
    doc_map = {d["document_id"]: d for d in included_documents}
    cited_ids = extract_citations(answer)
    cited_sources = [doc_map[cid] for cid in cited_ids if cid in doc_map]
    unsupported = [cid for cid in cited_ids if cid not in doc_map]
    return {
        "cited_sources": cited_sources,
        "unsupported_citations": unsupported,
        "citation_note": (
            "Valid citation IDs confirm the ID was in retrieved context, "
            "not that every claim is factually faithful to the source."
        ),
    }


def _to_source_summary(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "document_id": doc["document_id"],
        "title": doc["title"],
        "category": doc.get("category", ""),
        "score": doc["score"],
    }


def rag_pipeline(
    question: str,
    top_k: int = 5,
    *,
    score_threshold: float | None = None,
    category: str | None = None,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    backend: RetrieverBackend = "qdrant",
    include_debug: bool = False,
) -> dict[str, Any]:
    """Run retrieve -> filter -> build context -> generate -> validate citations."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question cannot be empty.")

    total_start = time.perf_counter()

    # Step 1-4: Retrieve top-K and apply optional score threshold/category filter.
    ret_start = time.perf_counter()
    retrieved_docs = retrieve_documents(
        clean_question,
        top_k=top_k,
        score_threshold=score_threshold,
        category=category,
        backend=backend,
    )
    retrieval_time_ms = round((time.perf_counter() - ret_start) * 1000, 2)

    # Step 5: Format bounded context string while preserving document IDs.
    context, included_docs = build_context(retrieved_docs, max_chars=max_context_chars)

    if not included_docs:
        total_time_ms = round((time.perf_counter() - total_start) * 1000, 2)
        output: dict[str, Any] = {
            "answer": INSUFFICIENT_CONTEXT_ANSWER,
            "sources": [],
            "cited_sources": [],
            "unsupported_citations": [],
            "insufficient_context": True,
            "retrieval_time_ms": retrieval_time_ms,
            "generation_time_ms": 0.0,
            "total_time_ms": total_time_ms,
            "token_usage": None,
        }
        if include_debug:
            output.update(
                {
                    "query": clean_question,
                    "retrieved_documents": retrieved_docs,
                    "context": "",
                    "final_prompt": "",
                }
            )
        return output

    # Step 6-7: Inject context into prompt and generate grounded answer.
    answer, gen_meta = generate_answer(clean_question, context)
    total_time_ms = round((time.perf_counter() - total_start) * 1000, 2)

    # Step 8: Validate cited document IDs against retrieved context.
    citation_info = validate_citations(answer, included_docs)

    output = {
        "answer": answer,
        "sources": [_to_source_summary(d) for d in included_docs],
        "cited_sources": [_to_source_summary(d) for d in citation_info["cited_sources"]],
        "unsupported_citations": citation_info["unsupported_citations"],
        "insufficient_context": False,
        "retrieval_time_ms": retrieval_time_ms,
        "generation_time_ms": gen_meta["generation_time_ms"],
        "total_time_ms": total_time_ms,
        "token_usage": gen_meta["token_usage"],
    }
    if include_debug:
        output.update(
            {
                "query": clean_question,
                "retrieved_documents": retrieved_docs,
                "context": context,
                "final_prompt": gen_meta["final_prompt"],
            }
        )
    return output


def compare_normal_vs_rag(
    question: str,
    top_k: int = 5,
    *,
    score_threshold: float | None = None,
    category: str | None = None,
    backend: RetrieverBackend = "qdrant",
) -> dict[str, Any]:
    """Compare ungrounded normal LLM reply against grounded RAG reply."""
    normal_answer, normal_meta = generate_ungrounded_answer(question)
    rag_result = rag_pipeline(
        question,
        top_k=top_k,
        score_threshold=score_threshold,
        category=category,
        backend=backend,
    )
    return {
        "question": question.strip(),
        "normal_answer": normal_answer,
        "normal_token_usage": normal_meta["token_usage"],
        "rag_answer": rag_result["answer"],
        "rag_token_usage": rag_result["token_usage"],
        "sources": rag_result["sources"],
        "cited_sources": rag_result["cited_sources"],
        "unsupported_citations": rag_result["unsupported_citations"],
    }
