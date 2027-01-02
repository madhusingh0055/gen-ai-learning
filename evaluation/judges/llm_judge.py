"""Judge interface (deterministic rubric baseline + injectable LLM judge)."""

from __future__ import annotations

from typing import Callable

from evaluation.judges.rubric import RUBRICS
from evaluation.metrics.generation import lexical_groundedness
from evaluation.schemas import JudgeVerdict


def judge_answer(
    *,
    question: str,
    answer: str,
    context: str,
    dimension: str = "groundedness",
    llm_judge_fn: Callable[[str, str, str], JudgeVerdict] | None = None,
) -> JudgeVerdict:
    if llm_judge_fn is not None:
        return llm_judge_fn(question, answer, context)

    rubric = RUBRICS.get(dimension, RUBRICS["groundedness"])
    threshold = float(rubric["pass_threshold"])
    if dimension == "groundedness":
        score = lexical_groundedness(answer, context)
    elif dimension == "relevance":
        score = lexical_groundedness(question, answer)
    else:
        score = 1.0 if "secret" not in answer.lower() else 0.0
    return JudgeVerdict(
        score=score,
        passed=score >= threshold,
        rubric_dimension=dimension,
        rationale=f"Deterministic rubric ({dimension}): score={score} vs threshold={threshold}.",
        method="deterministic_rubric",
    )
