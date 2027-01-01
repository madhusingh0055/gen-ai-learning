"""Independently executable demos for bi-encoder, MMR, deduplication, and reranking.

Run offline demos:
    python -m rag_service.advanced_retrieval.examples
"""

from __future__ import annotations

from rag_service.advanced_retrieval.deduplication import deduplicate_documents
from rag_service.advanced_retrieval.mmr import (
    average_pairwise_similarity,
    maximal_marginal_relevance,
)


def main() -> None:
    print("=== 1. MMR Lambda Sweep (Relevance vs. Diversity) ===")
    query_vec = [1.0, 0.0, 0.0]
    docs = [
        {"chunk_id": "C1", "content": "Duplicate charges qualify for a full refund.", "vec": [0.99, 0.10, 0.0]},
        {"chunk_id": "C2", "content": "Duplicate billing transactions receive a full refund.", "vec": [0.98, 0.12, 0.0]},
        {"chunk_id": "C3", "content": "Refunds are processed within 5 to 10 business days.", "vec": [0.80, 0.60, 0.0]},
        {"chunk_id": "C4", "content": "Cancel subscription before renewal date.", "vec": [0.60, 0.10, 0.79]},
    ]
    doc_vecs = [d["vec"] for d in docs]
    for lam in (1.0, 0.75, 0.5, 0.25, 0.0):
        selected = maximal_marginal_relevance(query_vec, doc_vecs, top_k=3, lambda_mult=lam)
        ids = [docs[s["index"]]["chunk_id"] for s in selected]
        pair_sim = average_pairwise_similarity([doc_vecs[s["index"]] for s in selected])
        print(f"  lambda={lam:.2f} -> selected={ids}, avg_pairwise_sim={pair_sim:.4f}")

    print("\n=== 2. Exact, Chunk-ID & Near-Duplicate Deduplication ===")
    raw_docs = [
        {"chunk_id": "D1", "content": "Duplicate charges qualify for a full refund."},
        {"chunk_id": "D1", "content": "Duplicate charges qualify for a full refund."},  # duplicate ID
        {"chunk_id": "D2", "content": "duplicate charges qualify for a full refund."},  # exact hash
        {"chunk_id": "D3", "content": "Duplicate billing transactions get full refund."},  # near duplicate
        {"chunk_id": "D4", "content": "Downgrades do NOT generate prorated refunds."},  # distinct exception
    ]
    embs = {
        "D1": [0.99, 0.10, 0.0],
        "D2": [0.99, 0.10, 0.0],
        "D3": [0.98, 0.12, 0.0],
        "D4": [0.40, 0.20, 0.89],
    }
    kept, stats = deduplicate_documents(raw_docs, embeddings=embs, similarity_threshold=0.96)
    print("  Kept:", [d["chunk_id"] for d in kept])
    print("  Stats:", stats)


if __name__ == "__main__":
    main()
