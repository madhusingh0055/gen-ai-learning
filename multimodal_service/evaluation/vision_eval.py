"""Vision extraction evaluator."""

from __future__ import annotations


def error_code_recall(extracted_codes: list[str], expected_codes: list[str]) -> float:
    exp = {c.upper() for c in expected_codes}
    if not exp:
        return 1.0
    got = {c.upper() for c in extracted_codes}
    return round(len(got & exp) / len(exp), 4)
