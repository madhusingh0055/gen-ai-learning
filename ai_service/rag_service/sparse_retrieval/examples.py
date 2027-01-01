"""Independently executable sparse retrieval demos (TF-IDF, BM25, inverted index, eval).

Run:
    python -m rag_service.sparse_retrieval.examples
"""

from __future__ import annotations

from rag_service.sparse_retrieval.benchmark import (
    run_all_benchmarks,
    run_bm25_parameter_sweep,
)
from rag_service.sparse_retrieval.bm25 import BM25Retriever, RankBM25Retriever
from rag_service.sparse_retrieval.inverted_index import InvertedIndex
from rag_service.sparse_retrieval.retriever import (
    ensure_sparse_indexes,
    get_term_info,
    get_vocabulary_stats,
    search_bm25,
    search_tfidf,
)
from rag_service.sparse_retrieval.tfidf import SklearnTFIDFRetriever, TFIDFRetriever
from rag_service.sparse_retrieval.tokenizer import term_frequency_variants, tokenize


def main() -> None:
    ensure_sparse_indexes()
    print("=== 1. Tokenizer (Preserving Identifiers) ===")
    sample = "Error ERR-401 occurred after PAY-102 for cust_001 on v4.2.1!"
    print("Default:", tokenize(sample))
    print("With stemming:", tokenize(sample, use_stemming=True))

    print("\n=== 2. TF Saturation Demo ===")
    for count in (1, 3, 10, 30):
        toks = ["refund"] * count + ["other"] * 50
        print(f"count={count:2d}:", term_frequency_variants("refund", toks))

    print("\n=== 3. Vocabulary & IDF Values ===")
    print("Stats:", get_vocabulary_stats())
    for term in ("the", "customer", "payment", "refund", "ERR-401"):
        info = get_term_info(term)
        print(f"  {term:10s} -> df={info['document_frequency']:2d}, std_idf={info['standard_idf']:.3f}, smooth_idf={info['smoothed_idf']:.3f}, bm25_idf={info['bm25_idf']:.3f}")

    print("\n=== 4. Inverted Index Lookup vs. Full Scan ===")
    sample_docs = {f"D{i}": tokenize(f"doc {i} refund payment" if i % 7 == 0 else f"doc {i} text") for i in range(200)}
    idx = InvertedIndex()
    idx.build(sample_docs)
    print(idx.compare_lookup_vs_scan("refund", sample_docs))

    print("\n=== 5. Scratch vs. Library Comparison (TF-IDF & BM25) ===")
    mini = {
        "A": "ERR-401 authentication failure invalid API key",
        "B": "PAY-102 duplicate transaction refund policy",
        "C": "CloudDesk Pro subscription features and pricing",
    }
    t_scratch = TFIDFRetriever(); t_scratch.fit(mini)
    print("TF-IDF scratch:", t_scratch.search("ERR-401", top_k=3))
    try:
        t_sklearn = SklearnTFIDFRetriever(); t_sklearn.fit(mini)
        print("TF-IDF sklearn:", t_sklearn.search("ERR-401", top_k=3))
    except ImportError as exc:
        print("TF-IDF sklearn skipped (Application Control DLL block):", exc)

    b_scratch = BM25Retriever(); b_scratch.fit(mini)
    b_lib = RankBM25Retriever(); b_lib.fit(mini)
    print("BM25 scratch:  ", b_scratch.search("PAY-102 refund", top_k=3))
    print("BM25 rank_bm25:", b_lib.search("PAY-102 refund", top_k=3))

    print("\n=== 6. Exact Identifier vs. Paraphrase Queries ===")
    for q in (
        "ERR-401",
        "PAY-102",
        "CloudDesk Pro subscription",
        "My money was deducted twice",
        "I cannot access my account",
        "The application is not opening",
        "How do I recover my credentials?",
    ):
        tf = search_tfidf(q, top_k=1)
        bm = search_bm25(q, top_k=1)
        print(f"Q: {q:35s} | TF-IDF: {tf[0]['document_id'] if tf else '-':4s} | BM25: {bm[0]['document_id'] if bm else '-':4s}")

    print("\n=== 7. BM25 k1 / b Parameter Sweep ===")
    sweep = run_bm25_parameter_sweep("ERR-401 duplicate payment")
    for row in sweep["k1_sweep"]:
        print(f"  k1={row['k1']:.1f}, b=0.75 -> {row['top']}")
    for row in sweep["b_sweep"]:
        print(f"  k1=1.5, b={row['b']:.2f} -> {row['top']}")

    print("\n=== 8. 20-Query Evaluation (K=3) ===")
    bench = run_all_benchmarks(k=3)
    print("Index build time (ms):", bench["index_build_ms"])
    for m in bench["metrics"]:
        print(" ", m)


if __name__ == "__main__":
    main()
