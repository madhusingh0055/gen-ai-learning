"""Independently executable embedding, similarity, and semantic search demos.

Run offline math & concept demos (no network needed):
    python -m rag_service.examples

Run live NVIDIA NIM embedding experiments:
    python -m rag_service.examples --live
"""

from __future__ import annotations

import math
import sys

from rag_service.context_builder import build_context
from rag_service.embeddings import embed_text, print_embedding_summary
from rag_service.ingestion.cleaner import compare_cleaning
from rag_service.ingestion.loaders import load_document
from rag_service.ingestion.pipeline import (
    DOCUMENT_REGISTRY,
    KNOWLEDGE_DIR,
    chunk_document,
    compare_chunking_strategies,
)
from rag_service.pipeline import compare_normal_vs_rag, rag_pipeline, validate_citations
from rag_service.prompts import build_rag_prompt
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


def demo_rag_offline() -> None:
    """Demonstrate context building, size limiting, and citation validation offline."""
    print("\n=== 2c. RAG Context Builder & Citation Validation (Offline) ===")
    sample_docs = [
        {
            "document_id": "D001",
            "title": "Duplicate payment policy",
            "category": "refund",
            "content": "Customers charged twice may request a full refund for the duplicate transaction.",
            "score": 0.91,
        },
        {
            "document_id": "D003",
            "title": "Refund processing timeline",
            "category": "refund",
            "content": "Approved refunds are returned within 5 to 10 business days.",
            "score": 0.82,
        },
    ]
    ctx, included = build_context(sample_docs, max_chars=220)
    print(f"Context (max_chars=220) included {[d['document_id'] for d in included]}:\n{ctx}")
    print("\nRAG prompt preview:\n", build_rag_prompt("I was charged twice.", ctx)[:280], "...")
    val = validate_citations("You can request a refund [D001] within days [D999].", included)
    print("Citation validation:", {
        "cited": [s["document_id"] for s in val["cited_sources"]],
        "unsupported": val["unsupported_citations"],
    })


RAG_TEST_QUESTIONS = [
    "What is your refund policy?",
    "I was charged twice. Can I get my money back?",
    "How do I reset my password?",
    "How can I cancel my subscription?",
    "What is included in the Pro plan?",
    "My application keeps crashing. What should I do?",
    "Does CloudDesk offer cryptocurrency payments?",
    "Who is the president of France?",
]


def demo_ingestion_offline() -> None:
    """Demonstrate PDF/MD/TXT loading, cleaning, and chunk-size/overlap experiments."""
    print("\n=== 2d. Document Ingestion & Chunking Experiments (Offline) ===")
    pdf_records = load_document(KNOWLEDGE_DIR / DOCUMENT_REGISTRY["D001"], document_id="D001")
    print(f"Loaded refund_policy.pdf: {len(pdf_records)} pages, page1 chars={len(pdf_records[0]['content'])}")

    clean_stats = compare_cleaning("  Hello   world  \r\n\r\n\r\n  1. Rule   one.  ")
    print("Cleaning stats:", {k: clean_stats[k] for k in ("original_chars", "cleaned_chars", "chars_removed")})

    cmp_res = compare_chunking_strategies("D002", chunk_size=500, chunk_overlap=100)
    print("\nStrategy comparison on D002 (subscription_policy.md):")
    for row in cmp_res["comparisons"]:
        print(
            f"  {row['strategy']:10s} -> chunks={row['chunk_count']:2d}, "
            f"avg={row['avg_chunk_size']:6.1f}, min={row['min_chunk_size']:3d}, "
            f"max={row['max_chunk_size']:3d}, ms={row['latency_ms']}"
        )

    print("\nCharacter chunk_size / overlap grid on D004 (billing_policy.md, recursive):")
    for size in (100, 250, 500, 1000, 2000):
        for overlap in (0, 50, 100, 200):
            if overlap >= size:
                continue
            r = chunk_document("D004", strategy="recursive", chunk_size=size, chunk_overlap=overlap)
            print(
                f"  size={size:4d}, overlap={overlap:3d} -> "
                f"chunks={r['chunk_count']:2d}, avg={r['avg_chunk_size']:6.1f}, total={r['total_characters']}"
            )


def demo_live_rag() -> None:
    """Run all 8 RAG experiment questions (uses Qdrant by default)."""
    print("\n=== 6. Live RAG Experiments ===")
    for q in RAG_TEST_QUESTIONS:
        print(f"\nQ: {q}")
        res = rag_pipeline(q, top_k=3, score_threshold=0.3)
        print("A:", res["answer"])
        print("Sources:", [(s["document_id"], s["score"]) for s in res["sources"]])
        print("Unsupported citations:", res["unsupported_citations"])
    print("\nComparison (normal vs RAG):")
    print(compare_normal_vs_rag("Does CloudDesk offer cryptocurrency payments?", top_k=3))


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
    demo_rag_offline()
    demo_ingestion_offline()
    if "--live-rag" in sys.argv:
        demo_live_rag()
    elif "--live" in sys.argv:
        demo_live_experiments()
    else:
        print("\nTip: Run with --live after setting NVIDIA_EMBEDDING_MODEL in .env.")
