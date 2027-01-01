"""Evaluation helpers for query transformation (identifier preservation & coverage)."""

from __future__ import annotations

import re
from typing import Any

# Matches technical identifiers like ERR-401, PAY-102, cust_001, pay_003, v4.2.1.
_IDENTIFIER_PATTERN = re.compile(r"\b(?:[A-Z]{2,}-\d+|cust_\d+|pay_\d+|ref_\d+|v\d+\.\d+(?:\.\d+)?)\b")


def extract_identifiers(text: str) -> set[str]:
    return set(_IDENTIFIER_PATTERN.findall(text))


def check_identifier_preservation(original_query: str, transformed_queries: list[str]) -> dict[str, Any]:
    """Check whether technical IDs/codes from the original query survived transformation."""
    expected = extract_identifiers(original_query)
    if not expected:
        return {"expected": [], "preserved": [], "dropped": [], "preservation_rate": 1.0}
    combined = " ".join(transformed_queries)
    preserved = sorted(ident for ident in expected if ident in combined)
    dropped = sorted(expected - set(preserved))
    return {
        "expected": sorted(expected),
        "preserved": preserved,
        "dropped": dropped,
        "preservation_rate": round(len(preserved) / len(expected), 4),
    }


def subquestion_coverage_rate(coverage_map: dict[str, bool] | None) -> float | None:
    if not coverage_map:
        return None
    covered = sum(1 for ok in coverage_map.values() if ok)
    return round(covered / len(coverage_map), 4)
