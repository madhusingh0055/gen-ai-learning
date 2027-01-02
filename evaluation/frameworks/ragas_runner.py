"""RAGAS adapter (honest availability check; never fabricates RAGAS scores)."""

from __future__ import annotations

import importlib.util
from typing import Any


def to_ragas_sample(question: str, answer: str, contexts: list[str], reference: str = "") -> dict[str, Any]:
    return {
        "user_input": question,
        "response": answer,
        "retrieved_contexts": contexts,
        "reference": reference,
    }


def run_ragas_eval(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if importlib.util.find_spec("ragas") is None:
        return {
            "framework": "ragas",
            "status": "unavailable",
            "reason": "Package 'ragas' is not installed in this environment. No RAGAS scores fabricated.",
            "sample_count": len(samples),
            "metrics": None,
        }
    return {
        "framework": "ragas",
        "status": "requires_judge_config",
        "reason": "Configure explicit NVIDIA NIM/OpenAI-compatible LLM & embedding adapter before invoking live RAGAS.",
        "sample_count": len(samples),
        "metrics": None,
    }
