"""Judge rubric & calibration tests."""

from __future__ import annotations

from evaluation.judges.calibration import judge_human_agreement
from evaluation.judges.llm_judge import judge_answer


def test_judge_and_calibration() -> None:
    v_ok = judge_answer(
        question="What is refund timeline?",
        answer="Approved refunds process in 5-7 business days.",
        context="Approved refunds generally process in 5-7 business days.",
        dimension="groundedness",
    )
    assert v_ok.passed is True
    assert v_ok.method == "deterministic_rubric"

    v_bad = judge_answer(
        question="x",
        answer="Aliens control billing planets.",
        context="Duplicate charges qualify for refund review.",
        dimension="groundedness",
    )
    assert v_bad.passed is False

    cal = judge_human_agreement([True, False, True], [True, False, False])
    assert cal["agreement"] == 0.6667
