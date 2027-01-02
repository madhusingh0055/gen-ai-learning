"""Speech-to-text abstraction (never fabricates confidence values)."""

from __future__ import annotations

from typing import Callable

from multimodal_service.audio.audio_processor import inspect_wav
from multimodal_service.config import configured_stt_endpoint
from multimodal_service.schemas import TranscriptionResult


def transcribe_audio_bytes(
    data: bytes,
    *,
    mime_type: str = "audio/wav",
    stt_fn: Callable[[bytes], str] | None = None,
) -> TranscriptionResult:
    duration = None
    if mime_type == "audio/wav":
        try:
            duration = inspect_wav(data)["duration_seconds"]
        except Exception:
            duration = None

    if stt_fn is not None:
        text = stt_fn(data)
        return TranscriptionResult(
            transcript=text,
            duration_seconds=duration,
            confidence=None,  # Honest: provider did not return real confidence
            method="injected_stt_provider",
        )

    endpoint = configured_stt_endpoint()
    if endpoint:
        return TranscriptionResult(
            transcript="",
            duration_seconds=duration,
            confidence=None,
            method="nvidia_stt_configured_not_invoked_offline",
            warnings=[f"Live STT endpoint {endpoint} was not invoked in offline mode."],
        )

    return TranscriptionResult(
        transcript="",
        duration_seconds=duration,
        confidence=None,
        method="unavailable_no_stt_provider",
        warnings=["No STT provider configured (set NVIDIA_STT_URL). Transcript is empty — not fabricated."],
    )
