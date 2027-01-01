"""Clarification helpers (distinguished from approval and escalation)."""

from __future__ import annotations

from typing import Any


def build_clarification_payload(question: str, required_fields: list[str]) -> dict[str, Any]:
    """Build a JSON-serializable interrupt payload for collecting missing information.

    Important distinction:
    - Clarification collects missing inputs ONLY — it NEVER authorizes a write action!
    """
    return {
        "type": "clarification",
        "question": question,
        "required_fields": required_fields,
        "authorizes_write": False,
    }


def validate_clarification_input(resume_value: Any, required_fields: list[str]) -> dict[str, Any]:
    if not isinstance(resume_value, dict):
        raise ValueError("Clarification response must be a JSON object.")
    missing = [f for f in required_fields if not str(resume_value.get(f, "")).strip()]
    if missing:
        raise ValueError(f"Missing required clarification field(s): {missing}.")
    return {f: str(resume_value[f]).strip() for f in required_fields}
