"""Embedding generation using NVIDIA NIM's OpenAI-compatible /embeddings API.

Key concepts for learning:
- Query vs. document (passage) embeddings:
  - Many asymmetric retrieval models (such as NVIDIA `nv-embedqa-*`) use
    `input_type="query"` for short search questions and `input_type="passage"`
    for stored knowledge documents so the model aligns questions with answers.
- Batch embedding:
  - Sending a list of documents in one API call reduces network round-trips
    compared to embedding each document separately.
- Never use a chat completion model for embeddings:
  - Always use a dedicated embedding model configured via NVIDIA_EMBEDDING_MODEL.
"""

from __future__ import annotations

from typing import Any

from openai import APIError, OpenAI

import config
from rag_service.similarity import vector_magnitude


def _get_embedding_client() -> OpenAI:
    config.validate_embedding_config()
    return OpenAI(
        base_url=config.NVIDIA_BASE_URL,
        api_key=config.NVIDIA_API_KEY,
    )


def _call_embeddings_api(
    texts: list[str],
    *,
    input_type: str | None = "passage",
) -> list[list[float]]:
    """Call POST /embeddings on NVIDIA NIM and return vectors in input order."""
    client = _get_embedding_client()
    body: dict[str, Any] = {
        "model": config.NVIDIA_EMBEDDING_MODEL,
        "input": texts,
    }
    if input_type is not None:
        # NVIDIA NIM asymmetric models expect "query" or "passage".
        body["input_type"] = input_type

    try:
        # Use client.post to avoid importing openai's streaming module (jiter).
        response = client.post("/embeddings", body=body, cast_to=dict)
    except APIError as exc:
        raise RuntimeError(
            f"NVIDIA NIM embeddings API error for model '{config.NVIDIA_EMBEDDING_MODEL}': {exc}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to generate embeddings: {exc}") from exc

    data = response.get("data")
    if not isinstance(data, list) or len(data) != len(texts):
        raise RuntimeError("NVIDIA NIM returned an unexpected embeddings response.")

    # Preserve input order using the 'index' field when present.
    ordered = sorted(data, key=lambda item: item.get("index", 0))
    vectors = [item["embedding"] for item in ordered]

    usage = response.get("usage")
    if isinstance(usage, dict):
        print(
            f"[Embeddings] model={config.NVIDIA_EMBEDDING_MODEL}, "
            f"count={len(vectors)}, dim={len(vectors[0])}, "
            f"tokens={usage.get('total_tokens')}"
        )
    return vectors


def embed_text(text: str, *, input_type: str | None = "query") -> list[float]:
    """Generate a single embedding vector (defaults to input_type='query')."""
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Text to embed cannot be empty.")
    return _call_embeddings_api([clean_text], input_type=input_type)[0]


def embed_documents(
    texts: list[str],
    *,
    input_type: str | None = "passage",
    batch_size: int = 16,
) -> list[list[float]]:
    """Generate embeddings for multiple documents in batches (input_type='passage')."""
    cleaned = [t.strip() for t in texts]
    if not cleaned:
        raise ValueError("Document list cannot be empty.")
    if any(not t for t in cleaned):
        raise ValueError("Documents cannot contain empty text.")

    all_vectors: list[list[float]] = []
    for start in range(0, len(cleaned), batch_size):
        batch = cleaned[start : start + batch_size]
        all_vectors.extend(_call_embeddings_api(batch, input_type=input_type))
    return all_vectors


def print_embedding_summary(label: str, vector: list[float]) -> None:
    """Print vector dimensions, magnitude, and the first 10 values."""
    preview = [round(v, 5) for v in vector[:10]]
    print(
        f"{label}: dim={len(vector)}, "
        f"magnitude={vector_magnitude(vector):.5f}, "
        f"first_10={preview}"
    )
