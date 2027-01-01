"""Explicit Pydantic workflow state model (LangGraph-ready) and budget tracker.

Key concepts for learning:
- Workflow state:
  - Storing every input, intermediate artifact, grade, retry count, and trace
    event inside one typed `RAGState` object makes feedback loops easy to debug,
    test, and later migrate straight into LangGraph's `StateGraph`.
- Loop safety:
  - Tracking `seen_queries` and `state_fingerprints` stops duplicate queries and
    repeated-state loops before retry budgets are even exhausted.
- Execution trace:
  - Records observable actions and decisions only — never private chain-of-thought.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

from pydantic import BaseModel, Field


class BudgetTracker(BaseModel):
    """Hard execution budget preventing runaway LLM calls, tokens, or latency."""

    max_llm_calls: int = 12
    max_tokens: int = 12000
    timeout_seconds: float = 60.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    started_at: float = Field(default_factory=time.perf_counter)

    def record(self, token_usage: dict[str, int] | None) -> None:
        self.llm_calls += 1
        if isinstance(token_usage, dict):
            self.prompt_tokens += int(token_usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(token_usage.get("completion_tokens") or 0)
            self.total_tokens += int(token_usage.get("total_tokens") or 0)

    def remaining_calls(self) -> int:
        return max(0, self.max_llm_calls - self.llm_calls)

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started_at) * 1000, 2)

    def check_exceeded(self) -> str | None:
        if self.llm_calls >= self.max_llm_calls:
            return f"max_llm_calls_reached ({self.max_llm_calls})"
        if self.total_tokens >= self.max_tokens:
            return f"max_tokens_reached ({self.max_tokens})"
        if (time.perf_counter() - self.started_at) >= self.timeout_seconds:
            return f"timeout_reached ({self.timeout_seconds}s)"
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "max_llm_calls": self.max_llm_calls,
            "token_usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
            "latency_ms": self.elapsed_ms(),
        }


class RAGState(BaseModel):
    """Typed workflow state shared across Adaptive, Corrective, and Self-RAG steps."""

    original_query: str
    current_query: str
    route: str | None = None
    documents: list[dict[str, Any]] = Field(default_factory=list)
    document_grades: list[dict[str, Any]] = Field(default_factory=list)
    evidence_grade: dict[str, Any] | None = None
    answer: str | None = None
    grounding_grade: dict[str, Any] | None = None
    answer_grade: dict[str, Any] | None = None
    iteration: int = 0
    retrieval_retries: int = 0
    generation_retries: int = 0
    status: str = "running"
    seen_queries: list[str] = Field(default_factory=list)
    seen_state_hashes: list[str] = Field(default_factory=list)
    execution_trace: list[dict[str, Any]] = Field(default_factory=list)

    def record_event(self, step: str, **details: Any) -> None:
        """Append one observable workflow event to `execution_trace`."""
        self.execution_trace.append({"step": step, **details})

    def register_query(self, query: str) -> bool:
        """Record a query; return False if already attempted (case-insensitive)."""
        norm = " ".join(query.strip().lower().split())
        if not norm or norm in self.seen_queries:
            return False
        self.seen_queries.append(norm)
        return True

    def register_state_fingerprint(self) -> bool:
        """Detect repeated (query, document_ids) states to stop futile loops."""
        doc_ids = sorted(str(d.get("document_id") or d.get("chunk_id") or "") for d in self.documents)
        raw = f"{self.current_query.strip().lower()}|{'|'.join(doc_ids)}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        if digest in self.seen_state_hashes:
            return False
        self.seen_state_hashes.append(digest)
        return True
