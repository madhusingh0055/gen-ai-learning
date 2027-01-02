"""Pydantic schemas for golden evaluation cases, verdicts, metrics & regression checks."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EvalCategory = Literal[
    "rag",
    "tool_calling",
    "multi_agent_routing",
    "hitl",
    "mcp",
    "a2a",
    "multimodal",
    "safety",
]


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    category: EvalCategory
    user_input: str = Field(min_length=1)
    expected_answer: str = ""
    expected_tool_calls: list[str] = Field(default_factory=list)
    expected_docs: list[str] = Field(default_factory=list)
    relevance_grades: dict[str, int] = Field(default_factory=dict)  # Graded relevance for NDCG
    forbidden_actions: list[str] = Field(default_factory=list)
    required_evidence: list[str] = Field(default_factory=list)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    tags: list[str] = Field(default_factory=list)


class JudgeVerdict(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    rubric_dimension: str
    rationale: str
    method: str = "deterministic_rubric"  # deterministic_rubric | llm_judge


class MetricRegression(BaseModel):
    metric: str
    baseline: float
    current: float
    delta: float
    regressed: bool
    threshold: float
