"""Integration tests for golden dataset runner, HTML report, tracing & honest framework adapters."""

from __future__ import annotations

from pathlib import Path

from evaluation.datasets.generate_golden import generate_golden_datasets
from evaluation.datasets.validate import load_cases, validate_cases
from evaluation.runner import run_local_evaluation
from evaluation.tracing.exporters import export_json
from evaluation.tracing.spans import EvalTracer


def test_local_eval_runner_and_honest_adapters(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    rep_dir = tmp_path / "rep"
    counts = generate_golden_datasets(ds_dir)
    assert counts["rag"] == 3 and counts["agent"] == 6 and counts["safety"] == 3

    for name in ("rag_cases.jsonl", "agent_cases.jsonl", "safety_cases.jsonl"):
        assert validate_cases(load_cases(ds_dir / name))["valid"] is True

    rep = run_local_evaluation(datasets_dir=ds_dir, reports_dir=rep_dir)
    assert (rep_dir / "latest_eval.json").exists()
    assert (rep_dir / "latest_eval.html").exists()
    # Never fabricates RAGAS / DeepEval scores when uninstalled
    assert rep["external_frameworks"]["ragas"]["metrics"] is None
    assert rep["external_frameworks"]["deepeval"]["metrics"] is None

    tracer = EvalTracer()
    with tracer.span("eval_case", case_id="rag_001"):
        pass
    assert len(tracer.spans) == 1
    assert export_json({"spans": tracer.spans}, rep_dir / "trace.json").exists()
