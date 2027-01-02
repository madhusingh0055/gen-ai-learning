"""DeepEval adapter (honest availability check; never fabricates DeepEval scores)."""

from __future__ import annotations

import importlib.util
from typing import Any


def run_deepeval(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if importlib.util.find_spec("deepeval") is None:
        return {
            "framework": "deepeval",
            "status": "unavailable",
            "reason": "Package 'deepeval' is not installed in this environment. No DeepEval scores fabricated.",
            "sample_count": len(samples),
            "metrics": None,
        }
    return {
        "framework": "deepeval",
        "status": "requires_judge_config",
        "reason": "Configure explicit judge model before running live DeepEval metrics.",
        "sample_count": len(samples),
        "metrics": None,
    }
