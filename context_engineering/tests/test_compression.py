"""Tests for context compression, retrieval optimization & citation preservation."""

from __future__ import annotations

from context_engineering.context_compressor import compress_text_extractive
from context_engineering.retrieval_optimizer import optimize_retrieved_docs


def test_compression_preserves_critical_ids() -> None:
    long_text = (
        "Thank you for contacting CloudDesk support today. " * 20
        + "Verified duplicate payment pay_004 for cust_001 under policy://refunds requires approval. "
        + "Have a great day ahead. " * 20
    )
    compressed = compress_text_extractive(long_text, max_tokens=60)
    assert "pay_004" in compressed
    assert "cust_001" in compressed
    assert "policy://refunds" in compressed


def test_retrieval_optimizer_deduplicates_and_preserves_citations() -> None:
    docs = [
        {"document_id": "D001", "score": 0.9, "content": "Duplicate payments are eligible for refund review within 30 days. " * 5},
        {"document_id": "D002", "score": 0.89, "content": "Duplicate payments are eligible for refund review within 30 days. " * 5},
        {"document_id": "D003", "score": 0.7, "content": "Approved refunds process in 5-7 business days back to the original payment method."},
    ]
    naive = optimize_retrieved_docs(docs, query="duplicate payment refund", top_k=3, mode="naive")
    reranked = optimize_retrieved_docs(docs, query="duplicate payment refund", top_k=3, mode="reranked")
    compressed = optimize_retrieved_docs(docs, query="duplicate payment refund", top_k=3, mode="compressed", per_doc_max_tokens=30)

    assert len(reranked["documents"]) == 2  # Deduplicated near-identical D002
    assert "D001" in compressed["citations"] and "D003" in compressed["citations"]
    assert compressed["tokens_after"] <= naive["tokens_before"]
