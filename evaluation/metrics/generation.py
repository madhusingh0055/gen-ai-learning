"""Deterministic generation evaluation (EM, JSON validity, schema, citations, groundedness)."""

from __future__ import annotations

import json
import re
from typing import Any, Type

from pydantic import BaseModel

_CITATION_RE = re.compile(r"\[(D\d+|policy://[A-Za-z0-9_-]+)\]")
_WORD_RE = re.compile(r"[a-z0-9_-]{2,}")


def exact_match(prediction: str, expected: str) -> float:
    return 1.0 if prediction.strip().lower() == expected.strip().lower() else 0.0


def validate_json_schema(raw_output: str, schema: Type[BaseModel]) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_output)
    except Exception as exc:
        return {"json_valid": False, "schema_valid": False, "error": str(exc)}
    try:
        schema.model_validate(parsed)
        return {"json_valid": True, "schema_valid": True, "data": parsed}
    except Exception as exc:
        return {"json_valid": True, "schema_valid": False, "error": str(exc)}


def citation_accuracy(answer: str, allowed_doc_ids: set[str]) -> dict[str, Any]:
    cited = set(_CITATION_RE.findall(answer or ""))
    if not cited:
        return {"cited": [], "unsupported": [], "accuracy": 1.0 if not allowed_doc_ids else 0.0}
    unsupported = sorted(cited - allowed_doc_ids)
    valid_count = len(cited - set(unsupported))
    return {
        "cited": sorted(cited),
        "unsupported": unsupported,
        "accuracy": round(valid_count / len(cited), 4),
    }


def lexical_groundedness(answer: str, context_text: str) -> float:
    """Simple deterministic overlap proxy (distinct from semantic NLI / LLM judge)."""
    ans = set(_WORD_RE.findall((answer or "").lower()))
    ctx = set(_WORD_RE.findall((context_text or "").lower()))
    if not ans:
        return 1.0
    return round(len(ans & ctx) / len(ans), 4)
