"""Pydantic structured-output schemas for Adaptive, Corrective, and Self-RAG.

Key concepts for learning:
- LLM-as-a-Judge:
  - Using an LLM to evaluate queries, retrieved documents, factual grounding,
    and answer quality turns subjective quality checks into explicit control flow.
- Structured outputs:
  - Every grader output uses `extra="forbid"` and strict enums/ranges so Python
    branches reliably instead of parsing fragile free-form text.
- Heuristic scores vs. calibrated probabilities:
  - Scores like `0.65` are heuristic LLM assessments, NOT statistically
    calibrated probabilities.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

RouteDestination = Literal[
    "direct_response",
    "basic_rag",
    "advanced_rag",
    "business_api",
    "clarification",
    "out_of_scope",
]

ComplexityLevel = Literal["low", "medium", "high"]
RelevanceLabel = Literal["relevant", "partially_relevant", "irrelevant"]


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: RouteDestination
    complexity: ComplexityLevel
    requires_retrieval: bool
    explanation: str = Field(min_length=1, max_length=240)


class DocumentGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relevance: RelevanceLabel
    score: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1, max_length=240)


class EvidenceGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sufficient: bool
    covered_info: list[str] = Field(default_factory=list)
    missing_info: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    suggested_query: Optional[str] = None
    explanation: str = Field(min_length=1, max_length=240)


class GroundingGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grounded: bool
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    contradicted_claims: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    omitted_conditions: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1, max_length=240)


class AnswerGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relevant: bool
    complete: bool
    clear: bool
    resolves_request: bool
    score: float = Field(ge=0.0, le=1.0)
    missing_aspects: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1, max_length=240)


class SelfRAGDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    needs_retrieval: bool
    explanation: str = Field(min_length=1, max_length=240)
