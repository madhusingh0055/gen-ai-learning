"""Pydantic schemas and configurable execution budgets for Agentic RAG."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

# Configurable hard execution budgets (prevent runaway autonomous loops)
MAX_AGENT_ITERATIONS = 8
MAX_RETRIEVAL_ATTEMPTS = 3
MAX_GENERATION_ATTEMPTS = 2
MAX_TOOL_CALLS = 10
MAX_SUBQUESTIONS = 5
MAX_CONCURRENT_WORKERS = 3
REQUEST_TIMEOUT_SECONDS = 60.0

RetrievalToolName = Literal[
    "semantic_search",
    "keyword_search",
    "bm25_search",
    "hybrid_search",
    "parent_document_search",
    "sentence_window_search",
    "multi_vector_search",
    "reranked_search",
    "get_customer_details",
    "get_payment_history",
    "get_payment_details",
    "get_customer_refunds",
    "get_refund_details",
    "get_customer_tickets",
]

AdaptiveRoute = Literal[
    "direct_response",
    "basic_rag",
    "advanced_rag",
    "business_api",
    "combined",
    "clarification",
    "out_of_scope",
]


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: RetrievalToolName
    query: Optional[str] = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    purpose: str = Field(min_length=1, max_length=200)
    depends_on: list[int] = Field(default_factory=list)


class RetrievalPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(min_length=1, max_length=240)
    subquestions: list[str] = Field(default_factory=list, max_length=MAX_SUBQUESTIONS)
    steps: list[PlanStep] = Field(default_factory=list, max_length=MAX_TOOL_CALLS)


class StrategyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: AdaptiveRoute
    selected_strategy: RetrievalToolName
    explanation: str = Field(min_length=1, max_length=240)


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    source_type: Literal["knowledge", "business_api"]
    source_id: str
    chunk_id: Optional[str] = None
    content: str
    retrieval_strategy: str
    relevance_score: float = 0.0
    subquestion_id: Optional[str] = None
    retrieved_at: str
    authoritative: bool = True
