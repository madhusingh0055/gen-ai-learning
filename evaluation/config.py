"""Configuration for CloudDesk Evaluation & Observability."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATASETS_DIR = ROOT_DIR / "datasets"
REPORTS_DIR = ROOT_DIR / "reports_output"

# Do NOT fabricate NVIDIA NIM pricing — only compute costs when explicit rates are configured.
def configured_pricing_per_1k() -> tuple[float | None, float | None]:
    pin = os.getenv("EVAL_PRICE_INPUT_PER_1K")
    pout = os.getenv("EVAL_PRICE_OUTPUT_PER_1K")
    return (float(pin) if pin else None, float(pout) if pout else None)
