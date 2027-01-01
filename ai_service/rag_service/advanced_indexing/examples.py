"""Independently executable offline learning examples for Session 19.

Run directly:
    python -m rag_service.advanced_indexing.examples
"""

from __future__ import annotations

from rag_service.advanced_indexing.contextual_retrieval import validate_contextual_description
from rag_service.advanced_indexing.hierarchical import explain_raptor
from rag_service.advanced_indexing.multi_vector import aggregate_parent_hits
from rag_service.advanced_indexing.small_to_big import merge_index_ranges


def demo_range_merging() -> dict:
    raw = [(0, 2), (2, 4), (7, 9), (10, 11)]
    return {"raw_ranges": raw, "merged_ranges": merge_index_ranges(raw)}


def demo_contextual_guard() -> dict:
    source = "Standard refund requests must be submitted within 30 days of payment."
    good = "This CloudDesk refund policy states refund requests have a 30-day window."
    bad = "CloudDesk allows refunds within 90 days for code ERR-999."
    return {
        "good_warnings": validate_contextual_description(good, source),
        "bad_warnings": validate_contextual_description(bad, source),
    }


def demo_multi_vector_fairness() -> dict:
    """Show that a doc with 4 weak hits does NOT beat a doc with 1 stronger hit."""
    hits = [
        {"rank": 1, "score": 0.91, "payload": {"parent_id": "P_STRONG", "rep_id": "R1", "representation_type": "original", "verified": True, "text": "exact match"}},
        {"rank": 2, "score": 0.70, "payload": {"parent_id": "P_NOISY", "rep_id": "R2", "representation_type": "hypothetical_question", "verified": False, "text": "q1"}},
        {"rank": 3, "score": 0.69, "payload": {"parent_id": "P_NOISY", "rep_id": "R3", "representation_type": "hypothetical_question", "verified": False, "text": "q2"}},
        {"rank": 4, "score": 0.68, "payload": {"parent_id": "P_NOISY", "rep_id": "R4", "representation_type": "hypothetical_question", "verified": False, "text": "q3"}},
        {"rank": 5, "score": 0.67, "payload": {"parent_id": "P_NOISY", "rep_id": "R5", "representation_type": "summary", "verified": False, "text": "sum"}},
    ]
    return {
        "max_score_order": [r["parent_id"] for r in aggregate_parent_hits(hits, aggregation="max")],
        "best_rank_rrf_order": [r["parent_id"] for r in aggregate_parent_hits(hits, aggregation="rrf")],
    }


def architecture_cost_table() -> list[dict[str, str]]:
    return [
        {"strategy": "flat", "vectors_per_doc": "Low-Med", "llm_indexing_calls": "0", "precision_vs_context": "High precision, narrow context"},
        {"strategy": "parent_child", "vectors_per_doc": "Med (children)", "llm_indexing_calls": "0", "precision_vs_context": "High precision + fixed full parent"},
        {"strategy": "small_to_big", "vectors_per_doc": "Med (small chunks)", "llm_indexing_calls": "0", "precision_vs_context": "Dynamic merged neighbor context"},
        {"strategy": "sentence_window", "vectors_per_doc": "High (sentences)", "llm_indexing_calls": "0", "precision_vs_context": "Sharpest match + adjustable window"},
        {"strategy": "contextual", "vectors_per_doc": "Med (enriched)", "llm_indexing_calls": "1/chunk (cached)", "precision_vs_context": "Best lexical+semantic disambiguation"},
        {"strategy": "multi_vector", "vectors_per_doc": "High (up to 8/sec)", "llm_indexing_calls": "1/section (cached)", "precision_vs_context": "Multiple query lenses -> original doc"},
        {"strategy": "hierarchical", "vectors_per_doc": "Med+ (L1+L2+L3)", "llm_indexing_calls": "1/doc + 1/sec", "precision_vs_context": "Top-down routing (risk: L1 miss)"},
    ]


if __name__ == "__main__":
    print("Range Merging:", demo_range_merging())
    print("Contextual Guard:", demo_contextual_guard())
    print("Multi-Vector Fairness:", demo_multi_vector_fairness())
    print("RAPTOR Overview:", explain_raptor()["name"])
    print("Cost Table:")
    for row in architecture_cost_table():
        print(" ", row)
