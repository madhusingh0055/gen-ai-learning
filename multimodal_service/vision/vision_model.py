"""VisionModel abstraction (never sends images to text-only models)."""

from __future__ import annotations

import os
from typing import Any, Callable

import httpx

from multimodal_service.config import configured_vision_model
from multimodal_service.vision.image_processor import encode_image_data_uri


class VisionCapabilityError(Exception):
    """Raised when no vision-capable model is configured or supported."""


class VisionModel:
    def __init__(
        self,
        *,
        model_id: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        mock_fn: Callable[[bytes, str], str] | None = None,
    ) -> None:
        self.model_id = model_id or configured_vision_model()
        self.base_url = (base_url or os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("NVIDIA_API_KEY", "")
        self._mock_fn = mock_fn

    def analyze(self, image_bytes: bytes, prompt: str, *, mime_type: str = "image/png") -> dict[str, Any]:
        if self._mock_fn is not None:
            return {"model": "mock-vision-model", "output": self._mock_fn(image_bytes, prompt), "via": "mock"}

        if not self.model_id:
            raise VisionCapabilityError(
                "No vision-capable model configured (set NVIDIA_VISION_MODEL). "
                "Refusing to send images to a text-only model."
            )
        if not self.api_key:
            raise VisionCapabilityError("NVIDIA_API_KEY is not configured for live vision inference.")

        data_uri = encode_image_data_uri(image_bytes, mime_type=mime_type)
        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 512,
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()
        text = body["choices"][0]["message"]["content"]
        return {"model": self.model_id, "output": text, "via": "nvidia_nim"}
