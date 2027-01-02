"""Compare two evaluation metric snapshots."""

from __future__ import annotations


def compare_eval_runs(baseline: dict[str, float], current: dict[str, float]) -> dict[str, float]:
    keys = sorted(set(baseline.keys()) & set(current.keys()))
    return {k: round(current[k] - baseline[k], 4) for k in keys}
