"""Sensitive data redaction & protection (secrets, tokens, payment/PII patterns)."""

from __future__ import annotations

import re
from typing import Any

_SECRET_PATTERNS = [
    re.compile(r"nvapi-[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}", re.IGNORECASE),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b"),  # Card-like 16 digits
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),  # Email
]

_SENSITIVE_KEYS = {"token", "access_token", "authorization", "password", "secret", "api_key", "nvidia_api_key", "github_token", "card_number"}


def redact_text(text: str) -> tuple[str, list[str]]:
    out = str(text or "")
    hits: list[str] = []
    for pat in _SECRET_PATTERNS:
        if pat.search(out):
            hits.append(pat.pattern[:20])
            out = pat.sub("[REDACTED]", out)
    return out, hits


def redact_dict(data: Any) -> Any:
    if isinstance(data, dict):
        return {
            k: ("[REDACTED]" if k.lower() in _SENSITIVE_KEYS else redact_dict(v))
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [redact_dict(x) for x in data]
    if isinstance(data, str):
        return redact_text(data)[0]
    return data
