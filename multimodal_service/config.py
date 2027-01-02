"""Configurable limits and model capability settings for Multimodal Service."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
PRIVATE_STORAGE_DIR = Path(
    os.getenv("MULTIMODAL_STORAGE_DIR", str(REPO_ROOT / "multimodal_service" / "private_uploads"))
).resolve()


class MultimodalLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_file_bytes: int = Field(default=10 * 1024 * 1024, gt=0)  # 10 MB
    max_image_width: int = Field(default=4096, gt=0)
    max_image_height: int = Field(default=4096, gt=0)
    max_pdf_pages: int = Field(default=25, gt=0)
    max_audio_seconds: float = Field(default=120.0, gt=0)
    retention_seconds: float = Field(default=24 * 3600.0, gt=0)
    allowed_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".pdf", ".wav", ".mp3")
    allowed_mime_types: tuple[str, ...] = (
        "image/png",
        "image/jpeg",
        "application/pdf",
        "audio/wav",
        "audio/x-wav",
        "audio/mpeg",
    )


DEFAULT_LIMITS = MultimodalLimits()


def configured_vision_model() -> str | None:
    """Only return an explicitly configured vision-capable NVIDIA NIM model."""
    val = os.getenv("NVIDIA_VISION_MODEL", "").strip()
    return val or None


def configured_stt_endpoint() -> str | None:
    val = os.getenv("NVIDIA_STT_URL", "").strip()
    return val or None


def configured_tts_endpoint() -> str | None:
    val = os.getenv("NVIDIA_TTS_URL", "").strip()
    return val or None


def configured_multimodal_embedding_model() -> str | None:
    val = os.getenv("NVIDIA_MULTIMODAL_EMBEDDING_MODEL", "").strip()
    return val or None
