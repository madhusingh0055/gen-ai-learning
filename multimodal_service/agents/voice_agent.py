"""Voice support workflow (audio -> STT -> intent -> grounded reply -> optional TTS)."""

from __future__ import annotations

from typing import Any, Callable

from multimodal_service.audio.speech_generation import synthesize_speech
from multimodal_service.audio.transcription import transcribe_audio_bytes
from multimodal_service.storage import DEFAULT_FILE_STORE, PrivateFileStore


def run_voice_support_flow(
    audio_bytes: bytes,
    *,
    customer_id: str,
    mime_type: str = "audio/wav",
    stt_fn: Callable[[bytes], str] | None = None,
    generate_tts: bool = False,
    store: PrivateFileStore = DEFAULT_FILE_STORE,
) -> dict[str, Any]:
    tr = transcribe_audio_bytes(audio_bytes, mime_type=mime_type, stt_fn=stt_fn)
    lower = tr.transcript.lower()
    if not tr.transcript:
        intent = "unknown"
        reply = "Could not transcribe audio (no STT provider configured)."
    elif "refund" in lower:
        intent = "refund"
        reply = "Your refund inquiry was received. No financial action is executed solely from an unverified voice instruction."
    elif "twice" in lower or "charged" in lower or "payment" in lower:
        intent = "billing"
        reply = "I will check your payment history after verifying your account scope."
    else:
        intent = "general"
        reply = f"Received your message regarding: {tr.transcript[:120]}"

    tts_res = synthesize_speech(reply, customer_id=customer_id, store=store).model_dump() if generate_tts else None
    return {
        "customer_id": customer_id,
        "transcript": tr.model_dump(),
        "intent": intent,
        "response_text": reply,
        "tts": tts_res,
        "sensitive_action_executed": False,
        "untrusted_data": True,
    }
