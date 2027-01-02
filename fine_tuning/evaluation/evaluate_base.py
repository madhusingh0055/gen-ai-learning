"""Run real baseline evaluation on held-out synthetic test.jsonl and save metrics."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fine_tuning.config import ARTIFACTS_DIR, DATA_DIR
from fine_tuning.datasets.generate_synthetic import generate_and_save_splits
from fine_tuning.datasets.validate_dataset import load_jsonl, validate_dataset
from fine_tuning.evaluation.metrics import compute_metrics
from fine_tuning.schemas import SupportExample
from fine_tuning.training.baseline import TinyCentroidBaseline


def run_baseline_eval(data_dir: Path = DATA_DIR, artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    if not (data_dir / "train.jsonl").exists():
        generate_and_save_splits(data_dir)
    train = [SupportExample.model_validate(r) for r in load_jsonl(data_dir / "train.jsonl")]
    val = [SupportExample.model_validate(r) for r in load_jsonl(data_dir / "validation.jsonl")]
    test = [SupportExample.model_validate(r) for r in load_jsonl(data_dir / "test.jsonl")]

    ds_report = validate_dataset(train, val, test)
    model = TinyCentroidBaseline()
    fit_info = model.fit(train)

    t0 = time.perf_counter()
    preds = [model.predict(e.text) for e in test]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    metrics = compute_metrics(test, preds)
    metrics["latency_total_ms"] = elapsed_ms
    metrics["model_id"] = "local-tfidf-linear-baseline"
    metrics["dataset_report"] = ds_report
    metrics["fit_info"] = fit_info

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_baseline_eval(), indent=2))
