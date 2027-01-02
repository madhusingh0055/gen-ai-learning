"""Local JSON exporter for evaluation traces and reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def export_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
