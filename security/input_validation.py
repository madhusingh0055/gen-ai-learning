"""Strict input validation (schema validation != prompt safety)."""

from __future__ import annotations

import re

from security.config import MAX_INPUT_CHARS

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ALLOWED_MIME = {"image/png", "image/jpeg", "application/pdf", "audio/wav", "audio/mpeg", "text/plain"}


class InputValidationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def validate_text_input(text: str, *, max_chars: int = MAX_INPUT_CHARS) -> str:
    if not isinstance(text, str) or not text.strip():
        raise InputValidationError("empty_input", "Input text cannot be empty.")
    if len(text) > max_chars:
        raise InputValidationError("input_too_long", f"Input exceeds maximum length ({max_chars} chars).")
    if "\x00" in text:
        raise InputValidationError("nul_byte", "Input contains disallowed NUL byte.")
    return text.strip()


def validate_resource_id(value: str, label: str = "resource_id") -> str:
    clean = str(value or "").strip()
    if not _SAFE_ID_RE.match(clean):
        raise InputValidationError("invalid_identifier", f"Invalid {label}.")
    return clean


def validate_upload_metadata(size_bytes: int, content_type: str, *, max_bytes: int = 10 * 1024 * 1024) -> None:
    if size_bytes <= 0 or size_bytes > max_bytes:
        raise InputValidationError("invalid_file_size", f"File size {size_bytes} outside allowed bounds.")
    if content_type.lower() not in _ALLOWED_MIME:
        raise InputValidationError("unsupported_mime", f"Unsupported MIME type '{content_type}'.")
