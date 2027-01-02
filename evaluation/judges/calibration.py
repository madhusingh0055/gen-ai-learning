"""Judge calibration against human-labeled verdicts (agreement & Pearson correlation)."""

from __future__ import annotations


def judge_human_agreement(judge_passed: list[bool], human_passed: list[bool]) -> dict:
    if not judge_passed or len(judge_passed) != len(human_passed):
        return {"count": 0, "agreement": None}
    matches = sum(1 for j, h in zip(judge_passed, human_passed) if j == h)
    return {
        "count": len(judge_passed),
        "matches": matches,
        "agreement": round(matches / len(judge_passed), 4),
    }
