"""Text embeddings wrapper reusing existing text retrieval concepts."""

from __future__ import annotations

import os


def configured_text_embedding_model() -> str | None:
    return os.getenv("NVIDIA_EMBEDDING_MODEL", "").strip() or None
