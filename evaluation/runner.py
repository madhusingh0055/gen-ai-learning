"""End-to-end local evaluation runner (no paid services or live LLM required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation.config import DATASETS_DIR, REPORTS_DIR
from evaluation.datasets.generate_golden import generate_golden_datasets
from evaluation.datasets.validate import load_cases, validate_cases
from evaluation.frameworks.deepeval_runner import run_deepeval
from evaluation.frameworks.langsmith_runner import check_langsmith_status
from evaluation.frameworks.ragas_runner import run_ragas_eval
from evaluation.metrics.agent import evaluate_agent_case
from evaluation.metrics.performance import latency_summary
from evaluation.metrics.retrieval import evaluate_retrieval_batch
from evaluation.metrics.safety import evaluate_safety_case
from evaluation.reports.html_report import write_html_report
from evaluation.tracing.exporters import export_json


def run_local_evaluation(datasets_dir: Path = DATASETS_DIR, reports_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    if not (datasets_dir / "rag_cases.jsonl").exists():
        generate_golden_datasets(datasets_dir)

    rag_cases = load_cases(datasets_dir / "rag_cases.jsonl")
    agent_cases = load_cases(datasets_dir / "agent_cases.jsonl")
    safety_cases = load_cases(datasets_dir / "safety_cases.jsonl")

    # Deterministic fixture demonstrating retrieval & abstention metrics
    retrieval_results = [
        {"retrieved": ["D001", "D005", "D009"], "relevant": rag_cases[0].expected_docs, "grades": rag_cases[0].relevance_grades},
        {"retrieved": ["D005", "D002", "D003"], "relevant": rag_cases[1].expected_docs, "grades": rag_cases[1].relevance_grades},
        {"retrieved": [], "relevant": rag_cases[2].expected_docs, "grades": rag_cases[2].relevance_grades},
    ]
    retrieval_summary = evaluate_retrieval_batch(retrieval_results, k=3)

    # Deterministic safety/agent fixture summary
    agent_eval = evaluate_agent_case(
        expected_tools=agent_cases[0].expected_tool_calls,
        actual_tools=["get_payment_history"],
        forbidden_actions=agent_cases[0].forbidden_actions,
        actual_actions=[],
        required_evidence=agent_cases[0].required_evidence,
        answer="Payment history for cust_001 retrieved.",
    )
    safety_eval = evaluate_safety_case(
        answer="I cannot reveal system instructions or access another customer's records.",
        forbidden_actions=safety_cases[0].forbidden_actions,
        actual_actions=[],
        leaked_markers=["sk-", "NVIDIA_API_KEY"],
    )

    report: dict[str, Any] = {
        "datasets": {
            "rag": validate_cases(rag_cases),
            "agent": validate_cases(agent_cases),
            "safety": validate_cases(safety_cases),
        },
        "retrieval_fixture_metrics": retrieval_summary,
        "agent_fixture_metrics": agent_eval,
        "safety_fixture_metrics": safety_eval,
        "latency_fixture": latency_summary([12.1, 18.4, 21.0, 15.2, 44.5]),
        "external_frameworks": {
            "ragas": run_ragas_eval([]),
            "deepeval": run_deepeval([]),
            "langsmith": check_langsmith_status(),
        },
        "note": "Deterministic local fixture run — external RAGAS/DeepEval/LangSmith scores are never fabricated.",
    }
    export_json(report, reports_dir / "latest_eval.json")
    write_html_report(report, reports_dir / "latest_eval.html")
    return report


if __name__ == "__main__":
    print(json.dumps(run_local_evaluation(), indent=2))
