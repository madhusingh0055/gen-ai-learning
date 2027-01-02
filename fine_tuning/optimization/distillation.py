"""Knowledge distillation helper (teacher label validation; never exposes real customer data)."""

from __future__ import annotations

import json
from typing import Any

from fine_tuning.schemas import ClassificationLabel


def validate_teacher_label(raw_output: str) -> dict[str, Any]:
    """Validate teacher JSON output before using it as synthetic student training data."""
    try:
        parsed = json.loads(raw_output)
        label = ClassificationLabel.model_validate(parsed)
        return {
            "valid": True,
            "label": label.model_dump(),
            "warning": "Teacher-generated label is NOT unquestionable ground truth; spot-check before training student.",
        }
    except Exception as exc:
        return {"valid": False, "label": None, "error": f"{type(exc).__name__}: {exc}"}
