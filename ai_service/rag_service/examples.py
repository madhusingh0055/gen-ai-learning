"""Independently executable embedding, similarity, and semantic search demos.

Run offline math & concept demos (no network needed):
    python -m rag_service.examples

Run live NVIDIA NIM embedding experiments:
    python -m rag_service.examples --live
"""

from __future__ import annotations

import math
import sys

from rag_service.embeddings import embed_text, print_embedding_summary
from rag_service.semantic_search import compare_search
from rag_service.similarity import (
    cosine_similarity,
    cosine_similarity_python,
    dot_product,
    dot_product_python,
    euclidean_distance,
    euclidean_distance_python,
    normalize_vector,
    normalize_vector_python,
    vector_magnitude,
)
from rag_service.vector_store import build_filter_spec, example_hnsw_config

EXPERIMENT_PAIRS = [
    ("I forgot my password.", "How can I reset my credentials?"),
    ("I was charged twice.", "Duplicate billing transaction."),
    ("I want my money back.", "Request a refund."),
    ("My application is crashing.", "Software keeps closing unexpectedly."),
    ("I forgot my password.", "What is the refund policy?"),
    # Additional comparison categories
    ("Reset my password now.", "Reset my password now."),  # identical
    ("I love sunny beaches.", "Enterprise SSO setup."),  # unrelated
    ("My money was deducted two times.", "I received a duplicate charge."),  # paraphrased
    ("I was charged twice.", "I was NOT charged twice."),  # negation
    ("Refund.", "I purchased a CloudDesk Pro subscription yesterday and would like my money refunded."),  # short vs long
]


def demo_math_offline() -> None:
    """Compare native Python and NumPy similarity implementations."""
    print("\n=== 1. Native Python vs. NumPy Similarity ===")
    v1 = [3.0, 4.0, 0.0]
    v2 = [6.0, 8.0, 0.0]
    v3 = [0.0, 0.0, 5.0]

    print("v1 & v2 (same direction, different scale):")
    print("  dot (py/np):      ", dot_product_python(v1, v2), "/", dot_product(v1, v2))
    print("  cosine (py/np):   ", round(cosine_similarity_python(v1, v2), 6), "/", round(cosine_similarity(v1, v2), 6))
    print("  euclidean (py/np):", round(euclidean_distance_python(v1, v2), 6), "/", round(euclidean_distance(v1, v2), 6))

    print("v1 & v3 (orthogonal):")
    print("  cosine (np):      ", round(cosine_similarity(v1, v3), 6))

    n1_py = normalize_vector_python(v1)
    n1_np = normalize_vector(v1)
    print("normalized v1 (py/np):", n1_py, "/", n1_np)
    print("magnitude of normalized v1:", round(vector_magnitude(n1_np), 6))

    assert math.isclose(cosine_similarity(v1, v2), 1.0, rel_tol=1e-9)
    assert math.isclose(cosine_similarity(v1, v3), 0.0, abs_tol=1e-9)

    print("\n=== 2. Edge Cases ===")
    for label, fn in [
        ("zero vector normalize", lambda: normalize_vector([0.0, 0.0])),
        ("mismatched dimensions", lambda: cosine_similarity([1.0, 2.0], [1.0])),
    ]:
        try:
            fn()
        except ValueError as exc:
            print(f"  {label} -> caught ValueError: {exc}")


def demo_qdrant_concepts_offline() -> None:
    """Explain HNSW, KNN vs ANN, vector DB vs traditional DB, and metadata filters."""
    print("\n=== 2b. Qdrant Filtering & HNSW Indexing Concepts ===")
    hnsw = example_hnsw_config()
    print(f"Educational HNSW config: m={hnsw['m']}, ef_construct={hnsw['ef_construct']}")
    print("Note: Local QdrantClient(path=...) uses exact brute-force scans, NOT server HNSW.")

    f_single = build_filter_spec(category="refund")
    f_multi = build_filter_spec(categories=["billing", "refund"], exclude_categories=["security"])
    print("Filter (MatchValue must):", f_single)
    print("Filter (MatchAny should + must_not):", f_multi)


def demo_live_experiments() -> None:
    """Run live NVIDIA NIM embedding experiments and keyword vs. semantic comparison."""
    print("\n=== 3. Single Embedding Preview ===")
    sample_vec = embed_text("I was charged twice.", input_type="query")
    print_embedding_summary("Query embedding", sample_vec)

    print("\n=== 4. Similarity Experiments ===")
    for text1, text2 in EXPERIMENT_PAIRS:
        v1 = embed_text(text1, input_type="query")
        v2 = embed_text(text2, input_type="query")
        print(f"\nA: {text1}\nB: {text2}")
        print(
            f"  cosine={cosine_similarity(v1, v2):.4f}, "
            f"euclidean={euclidean_distance(v1, v2):.4f}, "
            f"dot={dot_product(v1, v2):.4f}"
        )

    print("\n=== 5. Keyword vs. Semantic Search ===")
    query = "My money was deducted two times."
    comparison = compare_search(query, top_k=3, metric="cosine")
    print(f"Query: {query}")
    print("Keyword top 3:", [(r["id"], r["title"], r["score"]) for r in comparison["keyword_results"]])
    print("Semantic top 3:", [(r["id"], r["title"], r["score"]) for r in comparison["semantic_results"]])


if __name__ == "__main__":
    demo_math_offline()
    demo_qdrant_concepts_offline()
    if "--live" in sys.argv:
        demo_live_experiments()
    else:
        print("\nTip: Run with --live after setting NVIDIA_EMBEDDING_MODEL in .env.")
