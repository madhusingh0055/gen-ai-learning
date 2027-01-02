"""Dataset validation, duplicate detection, class balance & split-leakage checks."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from fine_tuning.config import ALLOWED_CATEGORIES, ALLOWED_PRIORITIES
from fine_tuning.schemas import SupportExample


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def validate_dataset(
    train: list[SupportExample],
    validation: list[SupportExample],
    test: list[SupportExample],
) -> dict[str, Any]:
    errors: list[str] = []
    seen_texts: set[str] = set()
    dup_count = 0

    all_rows = train + validation + test
    for row in all_rows:
        if not row.text.strip():
            errors.append(f"Empty input in {row.example_id}")
        if row.category not in ALLOWED_CATEGORIES:
            errors.append(f"Invalid category '{row.category}' in {row.example_id}")
        if row.priority not in ALLOWED_PRIORITIES:
            errors.append(f"Invalid priority '{row.priority}' in {row.example_id}")
        norm = row.text.strip().lower()
        if norm in seen_texts:
            dup_count += 1
            errors.append(f"Duplicate text detected in {row.example_id}")
        seen_texts.add(norm)

    # Check template-group leakage across splits
    t_grp = {e.template_group for e in train}
    v_grp = {e.template_group for e in validation}
    x_grp = {e.template_group for e in test}
    leaks = sorted((t_grp & v_grp) | (t_grp & x_grp) | (v_grp & x_grp))
    if leaks:
        errors.append(f"Template-group split leakage detected: {leaks}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "duplicate_count": dup_count,
        "split_sizes": {"train": len(train), "validation": len(val := validation), "test": len(test)},
        "category_counts": dict(Counter(e.category for e in all_rows)),
        "priority_counts": dict(Counter(e.priority for e in all_rows)),
        "requires_human_counts": dict(Counter(str(e.requires_human) for e in all_rows)),
        "leaked_groups": leaks,
    }
