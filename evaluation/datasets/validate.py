"""Golden dataset schema & uniqueness validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation.schemas import GoldenCase


def load_cases(path: Path) -> list[GoldenCase]:
    out: list[GoldenCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(GoldenCase.model_validate(json.loads(line)))
    return out


def validate_cases(cases: list[GoldenCase]) -> dict[str, Any]:
    seen: set[str] = set()
    errors: list[str] = []
    for c in cases:
        if c.case_id in seen:
            errors.append(f"Duplicate case_id: {c.case_id}")
        seen.add(c.case_id)
    return {"valid": len(errors) == 0, "count": len(cases), "errors": errors}
