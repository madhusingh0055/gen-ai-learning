"""Image embedding capability check (never sends images to text-only embedding models)."""

from __future__ import annotations

from multimodal_service.config import configured_multimodal_embedding_model


class ImageEmbeddingCapabilityError(Exception):
    pass


def embed_image(image_bytes: bytes) -> list[float]:
    model = configured_multimodal_embedding_model()
    if not model:
        raise ImageEmbeddingCapabilityError(
            "No multimodal embedding model configured (set NVIDIA_MULTIMODAL_EMBEDDING_MODEL). "
            "Text embedding models cannot directly encode images."
        )
    raise ImageEmbeddingCapabilityError(f"Live multimodal embedding call for '{model}' is not enabled in offline mode.")
