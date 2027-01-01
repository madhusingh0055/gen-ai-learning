"""Independently executable hybrid retrieval, normalization, and RRF demos.

Run offline demos:
    python -m rag_service.hybrid_retrieval.examples
"""

from __future__ import annotations

from rag_service.hybrid_retrieval.fusion import weighted_fusion
from rag_service.hybrid_retrieval.normalization import (
    l2_normalize,
    min_max_normalize,
    z_score_normalize,
)
from rag_service.hybrid_retrieval.rrf import reciprocal_rank_fusion, weighted_rrf


def main() -> None:
    print("=== 1. Score Normalization ===")
    raw = [2.0, 5.0, 10.0]
    print("min_max:", [round(x, 4) for x in min_max_normalize(raw)])
    print("z_score:", [round(x, 4) for x in z_score_normalize(raw)])
    print("l2:     ", [round(x, 4) for x in l2_normalize(raw)])
    print("identical min_max:", min_max_normalize([5.0, 5.0, 5.0]))
    print("zero-var z_score: ", z_score_normalize([5.0, 5.0, 5.0]))
    print("empty:            ", min_max_normalize([]))

    print("\n=== 2. Weighted Score Fusion (alpha sweep) ===")
    sparse = [
        {"chunk_id": "D007-C001", "document_id": "D007", "content": "PAY-102 duplicate", "score": 9.0},
        {"chunk_id": "D004-C001", "document_id": "D004", "content": "Duplicate charge", "score": 5.0},
        {"chunk_id": "D001-C001", "document_id": "D001", "content": "Refund policy", "score": 2.0},
    ]
    dense = [
        {"chunk_id": "D001-C001", "document_id": "D001", "content": "Refund policy", "score": 0.92},
        {"chunk_id": "D004-C001", "document_id": "D004", "content": "Duplicate charge", "score": 0.85},
        {"chunk_id": "D002-C001", "document_id": "D002", "content": "Subscription", "score": 0.60},
    ]
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        res = weighted_fusion(sparse, dense, alpha=alpha)
        print(f"  alpha={alpha:.2f} -> {[(r['chunk_id'], r['fusion_score']) for r in res]}")

    print("\n=== 3. Reciprocal Rank Fusion (with duplicates & conflicting ranks) ===")
    sparse_duped = sparse + [sparse[0]]  # duplicate D007-C001
    for k in (10, 20, 60, 100):
        rrf_res = reciprocal_rank_fusion([sparse_duped, dense], k=k)
        print(f"  RRF k={k:3d} -> {[(r['chunk_id'], r['fusion_score']) for r in rrf_res[:4]]}")

    print("\n=== 4. Weighted RRF (sparse weight=2.0, dense weight=1.0) ===")
    w_res = weighted_rrf([sparse, dense], weights=[2.0, 1.0], k=60)
    print("  weighted_rrf ->", [(r["chunk_id"], r["fusion_score"]) for r in w_res[:4]])


if __name__ == "__main__":
    main()
