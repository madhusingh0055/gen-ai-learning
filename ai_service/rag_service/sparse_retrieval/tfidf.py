"""TF-IDF implemented from scratch (NumPy) + scikit-learn comparison wrapper.

Key concepts for learning:
- TF (Term Frequency): measures how prominent a term is inside one document.
- IDF (Inverse Document Frequency):
  - Standard: `log(N / DF)` — rare terms score higher; common terms score lower.
  - Smoothed: `log((1 + N) / (1 + DF)) + 1` — avoids division by zero and keeps
    terms appearing in every document from dropping to exactly 0.
- Document-term matrix:
  - Rows = documents, Columns = vocabulary terms, Values = TF-IDF weights.
  - Most entries are zero -> **sparse vector** representation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rag_service.similarity import cosine_similarity
from rag_service.sparse_retrieval.tokenizer import (
    build_vocabulary,
    term_frequencies,
    tokenize,
)


def term_frequency(term: str, document: str) -> float:
    """Normalized term frequency of `term` in `document`."""
    tokens = tokenize(document, remove_stopwords=False)
    if not tokens:
        return 0.0
    t = term.lower()
    return sum(1 for tok in tokens if tok == t) / len(tokens)


def inverse_document_frequency(
    term: str,
    documents: list[str],
    *,
    smoothed: bool = True,
) -> float:
    """Compute standard or smoothed IDF of `term` across `documents`."""
    n = len(documents)
    if n == 0:
        return 0.0
    t = term.lower()
    df = sum(1 for doc in documents if t in set(tokenize(doc, remove_stopwords=False)))
    if smoothed:
        return math.log((1.0 + n) / (1.0 + df)) + 1.0
    if df == 0:
        return 0.0
    return math.log(n / df)


class TFIDFRetriever:
    """TF-IDF retriever implemented from scratch using NumPy."""

    def __init__(self, *, remove_stopwords: bool = True, use_stemming: bool = False) -> None:
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        self.doc_ids: list[str] = []
        self.vocab: list[str] = []
        self.vocab_index: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.doc_matrix: np.ndarray | None = None

    def _tok(self, text: str) -> list[str]:
        return tokenize(
            text,
            remove_stopwords=self.remove_stopwords,
            use_stemming=self.use_stemming,
        )

    def fit(self, documents: dict[str, str]) -> None:
        """Build vocabulary, smoothed IDF weights, and document-term matrix."""
        self.doc_ids = list(documents.keys())
        tokenized = {doc_id: self._tok(text) for doc_id, text in documents.items()}
        self.vocab = build_vocabulary(tokenized)
        self.vocab_index = {term: i for i, term in enumerate(self.vocab)}

        n_docs = len(self.doc_ids)
        n_vocab = len(self.vocab)

        # Document frequencies
        df: dict[str, int] = {}
        for toks in tokenized.values():
            for unique_term in set(toks):
                df[unique_term] = df.get(unique_term, 0) + 1

        # Smoothed IDF matches scikit-learn TfidfVectorizer(smooth_idf=True)
        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0
            for term in self.vocab
        }

        matrix = np.zeros((n_docs, n_vocab), dtype=np.float64)
        for row_idx, doc_id in enumerate(self.doc_ids):
            toks = tokenized[doc_id]
            doc_len = len(toks)
            if doc_len == 0:
                continue
            counts = term_frequencies(toks)
            for term, count in counts.items():
                col_idx = self.vocab_index[term]
                tf = count / doc_len
                matrix[row_idx, col_idx] = tf * self.idf[term]
        self.doc_matrix = matrix

    def transform(self, text: str) -> np.ndarray:
        """Convert arbitrary text into a TF-IDF vector (ignores unknown terms)."""
        if self.doc_matrix is None:
            raise RuntimeError("TFIDFRetriever must be fitted before transform().")
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        toks = self._tok(text)
        known = [t for t in toks if t in self.vocab_index]
        if not known:
            return vec
        counts = term_frequencies(known)
        for term, count in counts.items():
            col_idx = self.vocab_index[term]
            vec[col_idx] = (count / len(known)) * self.idf[term]
        return vec

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Rank documents by cosine similarity against the query TF-IDF vector."""
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("Search query cannot be empty.")
        if self.doc_matrix is None or len(self.doc_ids) == 0:
            return []

        q_vec = self.transform(clean_q)
        if float(np.linalg.norm(q_vec)) == 0.0:
            return []

        scored: list[tuple[str, float]] = []
        for row_idx, doc_id in enumerate(self.doc_ids):
            d_vec = self.doc_matrix[row_idx]
            if float(np.linalg.norm(d_vec)) == 0.0:
                continue
            score = cosine_similarity(q_vec, d_vec)
            if score > 0.0:
                scored.append((doc_id, round(score, 6)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class SklearnTFIDFRetriever:
    """Framework comparison wrapper using scikit-learn's TfidfVectorizer."""

    def __init__(self, *, remove_stopwords: bool = True, use_stemming: bool = False) -> None:
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        self.doc_ids: list[str] = []
        self.vectorizer: Any = None
        self.matrix: Any = None

    def fit(self, documents: dict[str, str]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.doc_ids = list(documents.keys())
        self.vectorizer = TfidfVectorizer(
            tokenizer=lambda s: tokenize(
                s,
                remove_stopwords=self.remove_stopwords,
                use_stemming=self.use_stemming,
            ),
            token_pattern=None,
            lowercase=False,
            smooth_idf=True,
        )
        self.matrix = self.vectorizer.fit_transform(list(documents.values()))

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        from sklearn.metrics.pairwise import linear_kernel

        clean_q = query.strip()
        if not clean_q:
            raise ValueError("Search query cannot be empty.")
        q_vec = self.vectorizer.transform([clean_q])
        sims = linear_kernel(q_vec, self.matrix).ravel()
        order = np.argsort(sims)[::-1]
        results = [
            (self.doc_ids[idx], round(float(sims[idx]), 6))
            for idx in order[:top_k]
            if sims[idx] > 0.0
        ]
        return results
