"""Audio metadata inspection using standard-library wave."""

from __future__ import annotations

import io
import wave
from typing import Any


def inspect_wav(data: bytes) -> dict[str, Any]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        rate = wf.getframerate()
        frames = wf.getnframes()
        return {
            "channels": wf.getnchannels(),
            "sample_rate": rate,
            "sample_width": wf.getsampwidth(),
            "frames": frames,
            "duration_seconds": round(frames / float(rate), 3) if rate > 0 else 0.0,
        }
