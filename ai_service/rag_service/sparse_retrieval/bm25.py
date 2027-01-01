"""BM25 Okapi ranking implemented from scratch + rank_bm25 comparison wrapper.

Key concepts for learning:
- Why BM25 improves over TF-IDF:
  1. **Term frequency saturation (`k1`):** Repeating a term yields diminishing
     returns instead of growing linearly forever.
  2. **Document length normalization (`b`):** Prevents long documents from
     winning simply because they contain more words overall.
- BM25 IDF variant used here (Lucene-style positive BM25 IDF):
  `IDF(t) = log((N - df + 0.5) / (df + 0.5) + 1.0)`
  - Always >= 0 (unlike classic Okapi Robertson-Spärck Jones IDF, which can go
    negative when a term appears in more than half of all documents).
  - Note: `rank_bm25.BM25Okapi` uses Robertson-Spärck Jones IDF with an
    `epsilon` floor for negative values, so raw scores differ slightly.
"""

from __future__ import annotations

import math
from typing import Any

from rag_service.sparse_retrieval.inverted_index import InvertedIndex
from rag_service.sparse_retrieval.tokenizer import tokenize


class BM25Retriever:
    """BM25 Okapi retriever implemented from scratch using an inverted index."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        *,
        remove_stopwords: bool = True,
        use_stemming: bool = False,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 must be >= 0.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1.")
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        self.index = InvertedIndex()
        self.tokenized_docs: dict[str, list[str]] = {}

    def _tok(self, text: str) -> list[str]:
        return tokenize(
            text,
            remove_stopwords=self.remove_stopwords,
            use_stemming=self.use_stemming,
        )

    def fit(self, documents: dict[str, str]) -> None:
        """Tokenize documents and build the underlying inverted index."""
        self.tokenized_docs = {doc_id: self._tok(text) for doc_id, text in documents.items()}
        self.index.build(self.tokenized_docs)

    def idf(self, term: str) -> float:
        """Lucene-style non-negative BM25 IDF."""
        n = self.index.total_docs
        if n == 0:
            return 0.0
        df = self.index.document_frequency(term)
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def score(
        self,
        query: str,
        document_id: str,
        *,
        k1: float | None = None,
        b: float | None = None,
    ) -> float:
        """Compute BM25 Okapi score of `document_id` for `query`."""
        k1_val = self.k1 if k1 is None else k1
        b_val = self.b if b is None else b
        doc_len = self.index.doc_lengths.get(document_id, 0)
        avgdl = self.index.avg_doc_length or 1.0
        if doc_len == 0:
            return 0.0

        total = 0.0
        for term in self._tok(query):
            tf = self.index.index.get(term, {}).get(document_id, 0)
            if tf == 0:
                continue
            denom = tf + k1_val * (1.0 - b_val + b_val * (doc_len / avgdl))
            total += self.idf(term) * ((tf * (k1_val + 1.0)) / denom)
        return total

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        k1: float | None = None,
        b: float | None = None,
    ) -> list[tuple[str, float]]:
        """Retrieve top-K documents using inverted-index candidate lookup."""
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("Search query cannot be empty.")

        q_tokens = self._tok(clean_q)
        candidates = self.index.candidate_documents(q_tokens)
        scored: list[tuple[str, float]] = []
        for doc_id in candidates:
            s = self.score(clean_q, doc_id, k1=k1, b=b)
            if s > 0.0:
                scored.append((doc_id, round(s, 6)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class RankBM25Retriever:
    """Library comparison wrapper using `rank_bm25.BM25Okapi`."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.bm25: Any = None

    def fit(self, documents: dict[str, str]) -> None:
        from rank_bm25 import BM25Okapi

        self.doc_ids = list(documents.keys())
        corpus = [tokenize(text) for text in documents.values()]
        self.bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("Search query cannot be empty.")
        scores = self.bm25.get_scores(tokenize(clean_q))
        ranked = sorted(
            [(self.doc_ids[i], round(float(scores[i]), 6)) for i in range(len(self.doc_ids)) if scores[i] > 0.0],
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:top_k]
