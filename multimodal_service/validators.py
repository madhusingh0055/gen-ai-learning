"""Strict content-based file upload validation (never trusts filename or Content-Type alone)."""

from __future__ import annotations

import io
import os
import wave
from pathlib import Path
from typing import Any

from multimodal_service.config import DEFAULT_LIMITS, MultimodalLimits
from multimodal_service.schemas import Modality


class UploadValidationError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _sniff_magic(data: bytes) -> tuple[str | None, Modality | None]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "image"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "image"
    if data.startswith(b"%PDF-"):
        return "application/pdf", "pdf"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav", "audio"
    if data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "audio/mpeg", "audio"
    return None, None


def validate_upload_bytes(
    data: bytes,
    filename: str = "upload",
    declared_content_type: str | None = None,
    *,
    limits: MultimodalLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Validate actual magic bytes, size, extension, dimensions, page count, or duration."""
    if not data:
        raise UploadValidationError("empty_file", "Uploaded file is empty.")
    if len(data) > limits.max_file_bytes:
        raise UploadValidationError("file_too_large", f"File size {len(data)} exceeds limit {limits.max_file_bytes} bytes.", 413)

    ext = Path(os.path.basename(filename or "")).suffix.lower()
    if ext and ext not in limits.allowed_extensions:
        raise UploadValidationError("unsupported_extension", f"Extension '{ext}' is not supported.")

    sniffed_mime, modality = _sniff_magic(data)
    if sniffed_mime is None or modality is None:
        raise UploadValidationError("invalid_content", "File content does not match any supported format (PNG, JPEG, PDF, WAV, MP3).")

    # Reject spoofed extension/MIME mismatches
    expected_exts = {
        "image/png": (".png",),
        "image/jpeg": (".jpg", ".jpeg"),
        "application/pdf": (".pdf",),
        "audio/wav": (".wav",),
        "audio/mpeg": (".mp3",),
    }[sniffed_mime]
    if ext and ext not in expected_exts:
        raise UploadValidationError("extension_mismatch", f"Extension '{ext}' does not match actual content '{sniffed_mime}'.")

    details: dict[str, Any] = {}
    if modality == "image":
        try:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as img:
                img.verify()
            with Image.open(io.BytesIO(data)) as img:
                w, h = img.size
                details = {"width": w, "height": h, "format": img.format, "mode": img.mode}
        except Exception as exc:
            raise UploadValidationError("corrupted_image", f"Malformed or corrupted image: {type(exc).__name__}.") from exc
        if details["width"] > limits.max_image_width or details["height"] > limits.max_image_height:
            raise UploadValidationError("image_too_large", f"Image dimensions {details['width']}x{details['height']} exceed limits.")

    elif modality == "pdf":
        details = _validate_pdf_bytes(data, limits)

    elif modality == "audio" and sniffed_mime == "audio/wav":
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                channels = wf.getnchannels()
                rate = wf.getframerate()
                frames = wf.getnframes()
                width = wf.getsampwidth()
                if rate <= 0:
                    raise ValueError("Invalid sample rate")
                duration = frames / float(rate)
                details = {"channels": channels, "sample_rate": rate, "sample_width": width, "duration_seconds": round(duration, 3), "codec": "pcm"}
        except Exception as exc:
            raise UploadValidationError("corrupted_audio", f"Malformed WAV audio: {type(exc).__name__}.") from exc
        if details["duration_seconds"] > limits.max_audio_seconds:
            raise UploadValidationError("audio_too_long", f"Audio duration {details['duration_seconds']}s exceeds {limits.max_audio_seconds}s.")

    elif modality == "audio" and sniffed_mime == "audio/mpeg":
        details = {"codec": "mp3", "duration_seconds": None, "note": "MP3 magic bytes verified; exact duration decoding requires external codec."}

    return {
        "modality": modality,
        "mime_type": sniffed_mime,
        "extension": expected_exts[0],
        "size_bytes": len(data),
        "details": details,
        "declared_content_type_ignored": declared_content_type,
    }


def _validate_pdf_bytes(data: bytes, limits: MultimodalLimits) -> dict[str, Any]:
    try:
        import fitz

        doc = fitz.open(stream=data, filetype="pdf")
        try:
            if doc.is_encrypted:
                raise UploadValidationError("encrypted_pdf", "Encrypted PDFs are rejected for automated processing.", 400)
            pages = doc.page_count
            if pages <= 0:
                raise UploadValidationError("corrupted_pdf", "PDF has zero pages.")
            if pages > limits.max_pdf_pages:
                raise UploadValidationError("pdf_too_many_pages", f"PDF page count {pages} exceeds limit {limits.max_pdf_pages}.")
            return {"page_count": pages, "parser": "pymupdf"}
        finally:
            doc.close()
    except UploadValidationError:
        raise
    except ImportError:
        # Clean pypdf fallback if PyMuPDF is unavailable
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise UploadValidationError("encrypted_pdf", "Encrypted PDFs are rejected for automated processing.", 400)
            pages = len(reader.pages)
            if pages <= 0:
                raise UploadValidationError("corrupted_pdf", "PDF has zero pages.")
            if pages > limits.max_pdf_pages:
                raise UploadValidationError("pdf_too_many_pages", f"PDF page count {pages} exceeds limit {limits.max_pdf_pages}.")
            return {"page_count": pages, "parser": "pypdf_fallback"}
        except UploadValidationError:
            raise
        except Exception as exc:
            raise UploadValidationError("corrupted_pdf", f"Malformed or corrupted PDF: {type(exc).__name__}.") from exc
    except Exception as exc:
        raise UploadValidationError("corrupted_pdf", f"Malformed or corrupted PDF: {type(exc).__name__}.") from exc
