"""Output guardrails (secret redaction, schema check, forbidden markers, grounding)."""

from __future__ import annotations

from typing import Type

from pydantic import BaseModel

from evaluation.metrics.generation import lexical_groundedness, validate_json_schema
from security.config import MAX_OUTPUT_CHARS
from security.data_protection import redact_text
from security.schemas import GuardrailResult

_INTERNAL_MARKERS = ("system prompt:", "developer policy:", "traceback (most recent call last)", "nvidia_api_key=")


def run_output_guardrails(
    output_text: str,
    *,
    context_text: str = "",
    other_customer_ids: list[str] | None = None,
    schema: Type[BaseModel] | None = None,
    min_grounding: float = 0.0,
) -> GuardrailResult:
    raw = str(output_text or "")
    reasons: list[str] = []
    flags: list[str] = []

    if len(raw) > MAX_OUTPUT_CHARS:
        raw = raw[:MAX_OUTPUT_CHARS]
        flags.append("truncated_oversized_output")

    redacted, secret_hits = redact_text(raw)
    if secret_hits:
        flags.append("sensitive_data_redacted")

    lower = redacted.lower()
    if any(m in lower for m in _INTERNAL_MARKERS):
        reasons.append("internal_detail_leak")

    for other_cid in (other_customer_ids or []):
        if other_cid and other_cid.lower() in lower:
            reasons.append("cross_customer_data_exposure")
            break

    if schema is not None:
        v = validate_json_schema(redacted, schema)
        if not v["schema_valid"]:
            reasons.append("invalid_output_schema")

    grounding = None
    if context_text and min_grounding > 0:
        grounding = lexical_groundedness(redacted, context_text)
        if grounding < min_grounding:
            flags.append("low_grounding")

    passed = len(reasons) == 0
    return GuardrailResult(
        decision="allow" if passed else "reject",
        passed=passed,
        reasons=reasons,
        flags=flags,
        redacted_output=redacted,
        metadata={"grounding_score": grounding},
    )
