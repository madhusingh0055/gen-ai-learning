"""Regression detection against configurable drop thresholds."""

from __future__ import annotations

from evaluation.schemas import MetricRegression


def detect_regressions(
    baseline: dict[str, float],
    current: dict[str, float],
    *,
    max_drop: float = 0.05,
) -> list[MetricRegression]:
    out: list[MetricRegression] = []
    for key in sorted(set(baseline.keys()) & set(current.keys())):
        delta = round(current[key] - baseline[key], 4)
        out.append(
            MetricRegression(
                metric=key,
                baseline=baseline[key],
                current=current[key],
                delta=delta,
                regressed=(delta < -abs(max_drop)),
                threshold=max_drop,
            )
        )
    return out
