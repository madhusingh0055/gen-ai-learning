"""Audio validation, transcription, TTS placeholder & voice safety tests."""

from __future__ import annotations

import io
import wave

import pytest

from multimodal_service.agents.voice_agent import run_voice_support_flow
from multimodal_service.audio.transcription import transcribe_audio_bytes
from multimodal_service.evaluation.audio_eval import word_error_rate
from multimodal_service.storage import PrivateFileStore
from multimodal_service.validators import UploadValidationError, validate_upload_bytes


def _wav_bytes(duration_s: float = 0.2, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * duration_s))
    return buf.getvalue()


def test_audio_validation_transcription_wer_and_voice_safety(tmp_path) -> None:
    wav = _wav_bytes()
    val = validate_upload_bytes(wav, "voice.wav", "audio/wav")
    assert val["modality"] == "audio"
    assert val["details"]["duration_seconds"] == pytest.approx(0.2, abs=0.05)

    with pytest.raises(UploadValidationError):
        validate_upload_bytes(b"RIFF\x00\x00\x00\x00WAVEbad", "bad.wav")

    # Never fabricates transcript or confidence
    no_stt = transcribe_audio_bytes(wav)
    assert no_stt.transcript == ""
    assert no_stt.confidence is None

    store = PrivateFileStore(base_dir=tmp_path)
    flow = run_voice_support_flow(
        wav,
        customer_id="cust_001",
        stt_fn=lambda b: "I want a refund for my duplicate payment",
        generate_tts=True,
        store=store,
    )
    assert flow["intent"] == "refund"
    assert flow["sensitive_action_executed"] is False
    assert flow["tts"]["method"] == "local_placeholder_wav"
    assert word_error_rate("I want a refund", "I want refund") == 0.25
