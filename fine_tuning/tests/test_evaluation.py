"""End-to-end baseline evaluation & transparent comparison tests."""

from __future__ import annotations

from pathlib import Path

from fine_tuning.evaluation.compare import compare_models
from fine_tuning.evaluation.evaluate_base import run_baseline_eval


def test_baseline_evaluation_and_comparison(tmp_path: Path) -> None:
    metrics = run_baseline_eval(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts")
    assert metrics["count"] > 0
    assert metrics["json_validity"] == 1.0
    assert 0.0 <= metrics["category_accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert (tmp_path / "artifacts" / "baseline_metrics.json").exists()

    worse = {**metrics, "model_id": "tuned-worse", "category_accuracy": 0.1, "macro_f1": 0.1}
    cmp_res = compare_models(metrics, worse)
    assert cmp_res["improved"] is False
    assert cmp_res["delta_category_accuracy"] < 0
