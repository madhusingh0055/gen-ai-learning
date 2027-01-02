"""Image processing utilities using Pillow (resize, metadata, base64 data URI)."""

from __future__ import annotations

import base64
import io
from typing import Any

from PIL import Image


def inspect_image(data: bytes) -> dict[str, Any]:
    with Image.open(io.BytesIO(data)) as img:
        return {
            "format": img.format,
            "mode": img.mode,
            "width": img.size[0],
            "height": img.size[1],
        }


def encode_image_data_uri(data: bytes, mime_type: str = "image/png", *, max_dim: int = 1280) -> str:
    """Safely resize oversized images and encode as provider-compatible base64 data URI."""
    with Image.open(io.BytesIO(data)) as img:
        rgb = img.convert("RGB") if mime_type == "image/jpeg" else img.copy()
        rgb.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        fmt = "JPEG" if mime_type == "image/jpeg" else "PNG"
        rgb.save(buf, format=fmt)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:{mime_type};base64,{b64}"
