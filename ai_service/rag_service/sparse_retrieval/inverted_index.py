"""Inverted index implemented from scratch.

Key concepts for learning:
- Inverted index:
  - Maps each term -> posting list `{doc_id: term_frequency}`.
  - Lets search jump straight to candidate documents containing query terms
    instead of scanning every single document from scratch!
- Posting list & document frequency (DF):
  - DF(term) = `len(index[term])` (number of documents containing the term).
"""

from __future__ import annotations

import time
from typing import Any

from rag_service.sparse_retrieval.tokenizer import term_frequencies


class InvertedIndex:
    """In-memory inverted index storing posting lists and document lengths."""

    def __init__(self) -> None:
        self.index: dict[str, dict[str, int]] = {}
        self.doc_lengths: dict[str, int] = {}
        self.total_docs: int = 0
        self.avg_doc_length: float = 0.0

    def build(self, tokenized_docs: dict[str, list[str]]) -> None:
        """Build posting lists and corpus length statistics."""
        self.index = {}
        self.doc_lengths = {}
        for doc_id, tokens in tokenized_docs.items():
            self.doc_lengths[doc_id] = len(tokens)
            for term, tf in term_frequencies(tokens).items():
                self.index.setdefault(term, {})[doc_id] = tf

        self.total_docs = len(tokenized_docs)
        total_terms = sum(self.doc_lengths.values())
        self.avg_doc_length = total_terms / self.total_docs if self.total_docs > 0 else 0.0

    def lookup(self, term: str) -> dict[str, int]:
        """Return posting list {doc_id: tf} for a term."""
        return dict(self.index.get(term.lower(), {}))

    def document_frequency(self, term: str) -> int:
        """Number of documents containing `term`."""
        return len(self.index.get(term.lower(), {}))

    def candidate_documents(self, query_tokens: list[str]) -> set[str]:
        """Return union of document IDs containing at least one query term."""
        candidates: set[str] = set()
        for term in query_tokens:
            candidates.update(self.index.get(term, {}).keys())
        return candidates

    def vocabulary_stats(self) -> dict[str, Any]:
        return {
            "vocabulary_size": len(self.index),
            "document_count": self.total_docs,
            "avg_doc_length": round(self.avg_doc_length, 2),
        }

    def compare_lookup_vs_scan(
        self,
        term: str,
        tokenized_docs: dict[str, list[str]],
    ) -> dict[str, Any]:
        """Compare inverted-index lookup time against scanning every document."""
        t = term.lower()
        idx_start = time.perf_counter()
        idx_hits = set(self.lookup(t).keys())
        idx_us = round((time.perf_counter() - idx_start) * 1_000_000, 2)

        scan_start = time.perf_counter()
        scan_hits = {doc_id for doc_id, toks in tokenized_docs.items() if t in toks}
        scan_us = round((time.perf_counter() - scan_start) * 1_000_000, 2)

        return {
            "term": t,
            "matches": len(idx_hits),
            "same_result": idx_hits == scan_hits,
            "inverted_index_us": idx_us,
            "full_scan_us": scan_us,
        }
