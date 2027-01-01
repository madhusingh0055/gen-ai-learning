"""NVIDIA NIM cross-encoder reranking client using HTTPX.

Key concepts for learning:
- Cross-encoder vs. bi-encoder:
  - A bi-encoder embeds query and document separately (fast, precomputable).
  - A cross-encoder jointly encodes `[query, passage]` together so every query
    token can interact directly with every passage token (slower, more accurate).
- Dedicated endpoint contract:
  - NVIDIA NIM reranking uses its own endpoint (configured via NVIDIA_RERANK_URL)
    — NOT `/v1/chat/completions` or `/v1/embeddings`.
- Honesty rule:
  - Never silently substitute cosine similarity and call it cross-encoder
    reranking. Raise a clear `RerankError` if the endpoint/model fails or is
    unconfigured so callers can explicitly report degraded fallback status.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

import config

RERANK_TIMEOUT_SECONDS = 20.0
MAX_PASSAGE_CHARS = 2000


class RerankError(RuntimeError):
    """Raised when the reranking API fails, times out, or is unsupported."""


def rerank_documents(
    query: str,
    documents: list[dict[str, Any]],
    top_k: int = 5,
    *,
    timeout: float = RERANK_TIMEOUT_SECONDS,
    max_passage_chars: int = MAX_PASSAGE_CHARS,
) -> tuple[list[dict[str, Any]], float]:
    """Jointly score `(query, doc)` pairs via NVIDIA NIM reranking API.

    Returns:
        (ranked_documents_with_rerank_score, reranking_latency_ms)
    """
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Query cannot be empty.")
    if not documents:
        return [], 0.0
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    config.validate_rerank_config()

    passages = [
        {"text": str(doc.get("content", ""))[:max_passage_chars]}
        for doc in documents
    ]
    payload = {
        "model": config.NVIDIA_RERANK_MODEL,
        "query": {"text": clean_query[:max_passage_chars]},
        "passages": passages,
    }
    headers = {
        "Authorization": f"Bearer {config.NVIDIA_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    start = time.perf_counter()
    try:
        response = httpx.post(
            config.NVIDIA_RERANK_URL,
            json=payload,
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
    except httpx.TimeoutException as exc:
        raise RerankError(f"Reranking request timed out after {timeout}s.") from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        detail = exc.response.text[:300]
        if status in (400, 404, 422):
            raise RerankError(
                f"Configured model/URL '{config.NVIDIA_RERANK_MODEL}' may not support "
                f"reranking (HTTP {status}): {detail}"
            ) from exc
        raise RerankError(f"NVIDIA reranking API error (HTTP {status}): {detail}") from exc
    except httpx.RequestError as exc:
        raise RerankError(f"Could not reach reranking endpoint: {exc}") from exc
    except ValueError as exc:
        raise RerankError("Reranking endpoint returned invalid JSON.") from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    rankings = data.get("rankings")
    if not isinstance(rankings, list) or not rankings:
        raise RerankError("Reranking API response did not contain 'rankings'.")

    reranked: list[dict[str, Any]] = []
    for entry in rankings:
        idx = entry.get("index")
        logit = entry.get("logit")
        if idx is None or not (0 <= idx < len(documents)):
            continue
        doc = documents[idx]
        reranked.append(
            {
                **doc,
                "original_rank": doc.get("final_rank") or doc.get("rank"),
                "original_score": doc.get("fusion_score", doc.get("score")),
                "rerank_score": round(float(logit), 6) if logit is not None else 0.0,
            }
        )

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    for rank, item in enumerate(reranked[:top_k], start=1):
        item["final_rank"] = rank
    return reranked[:top_k], latency_ms
