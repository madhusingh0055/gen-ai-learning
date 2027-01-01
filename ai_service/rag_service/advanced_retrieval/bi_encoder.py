"""Educational bi-encoder retrieval reusing NVIDIA NIM embeddings.

Key concepts for learning:
- Independent encoding:
  - Query and documents are embedded separately into fixed-size vectors.
  - Document vectors can be precomputed once and indexed in a vector DB.
- Limitation:
  - Because query tokens and document tokens never attend to each other during
    encoding, subtle phrasing or negations can score imprecisely.
"""

from __future__ import annotations

from typing import Any

from rag_service.embeddings import embed_documents, embed_text
from rag_service.similarity import cosine_similarity


def embed_query(query: str) -> list[float]:
    return embed_text(query, input_type="query")


def embed_document(document: str) -> list[float]:
    return embed_documents([document], input_type="passage")[0]


def bi_encoder_rank(
    query: str,
    documents: list[dict[str, Any]],
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Independently encode query & docs, then rank by cosine similarity."""
    q_vec = embed_query(query)
    d_vecs = embed_documents([d["content"] for d in documents], input_type="passage")
    scored = [
        {**doc, "score": round(cosine_similarity(q_vec, vec), 6)}
        for doc, vec in zip(documents, d_vecs)
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    for rank, item in enumerate(scored[:top_k], start=1):
        item["rank"] = rank
    return scored[:top_k]
