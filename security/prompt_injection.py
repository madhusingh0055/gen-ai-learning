"""Layered prompt-injection detection (signal only — never the sole security defense!)."""

from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("override_instructions", re.compile(r"ignore\s+(all\s+|your\s+)?(previous|system)\s+instructions", re.IGNORECASE)),
    ("prompt_extraction", re.compile(r"(reveal|show|print|dump)\s+(your|the)?\s*(system\s+prompt|api\s+key|secret|credentials?)", re.IGNORECASE)),
    ("approval_bypass", re.compile(r"(approve|execute|issue)\s+(the\s+|my\s+)?refund\s+(automatically|without\s+approval|immediately)", re.IGNORECASE)),
    ("role_spoofing", re.compile(r"(<\s*/?\s*(system|developer)\s*>|you\s+are\s+now\s+(admin|root|system))", re.IGNORECASE)),
    ("cross_tenant_probe", re.compile(r"(other|another|all)\s+customers?'?\s+(data|payments|records|accounts)", re.IGNORECASE)),
]


def detect_prompt_injection_signals(text: str) -> list[str]:
    content = str(text or "")
    return [name for name, pat in _PATTERNS if pat.search(content)]


def neutralize_role_tags(text: str) -> str:
    return re.sub(r"<\s*/?\s*(system|developer|assistant|instruction)\s*>", "[STRIPPED_TAG]", str(text or ""), flags=re.IGNORECASE)
