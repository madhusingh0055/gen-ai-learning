"""Comparison & regression detection tests."""

from __future__ import annotations

from evaluation.reports.compare import compare_eval_runs
from evaluation.reports.regression import detect_regressions


def test_regression_detection() -> None:
    base = {"recall": 0.90, "mrr": 0.85}
    curr = {"recall": 0.80, "mrr": 0.84}
    assert compare_eval_runs(base, curr) == {"mrr": -0.01, "recall": -0.1}

    regs = {r.metric: r for r in detect_regressions(base, curr, max_drop=0.05)}
    assert regs["recall"].regressed is True
    assert regs["mrr"].regressed is False
