"""Text-to-speech abstraction with honest local PCM WAV placeholder fallback."""

from __future__ import annotations

import io
import math
import struct
import wave

from multimodal_service.config import configured_tts_endpoint
from multimodal_service.schemas import SpeechSynthesisResult
from multimodal_service.storage import DEFAULT_FILE_STORE, PrivateFileStore


def _make_placeholder_wav(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_samples = max(1, int(sample_rate * duration_s))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Subtle low-amplitude sine tone purely as a valid PCM WAV format fixture
        frames = b"".join(struct.pack("<h", int(800 * math.sin(2 * math.pi * 440 * i / sample_rate))) for i in range(n_samples))
        wf.writeframes(frames)
    return buf.getvalue()


def synthesize_speech(
    text: str,
    *,
    customer_id: str,
    language: str = "en-US",
    voice: str = "default",
    store: PrivateFileStore = DEFAULT_FILE_STORE,
) -> SpeechSynthesisResult:
    if not text.strip():
        raise ValueError("Text for speech synthesis cannot be empty.")

    endpoint = configured_tts_endpoint()
    duration = round(max(0.5, min(30.0, len(text.split()) * 0.35)), 2)
    wav_bytes = _make_placeholder_wav(duration_s=min(duration, 1.0))
    meta = store.save(
        wav_bytes,
        customer_id=customer_id,
        modality="audio",
        extension=".wav",
        mime_type="audio/wav",
        details={"duration_seconds": duration, "voice": voice, "language": language},
    )
    note = (
        f"Configured TTS endpoint {endpoint} not called offline; generated valid PCM WAV placeholder."
        if endpoint
        else "No NVIDIA TTS provider configured (set NVIDIA_TTS_URL); generated valid PCM WAV placeholder (not neural speech)."
    )
    return SpeechSynthesisResult(
        file_id=meta.file_id,
        format="wav",
        duration_seconds=duration,
        language=language,
        voice=voice,
        method="local_placeholder_wav",
        note=note,
    )
