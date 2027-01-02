"""Pydantic schemas for CloudDesk Context Engineering."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TrustLevel = Literal["system_trusted", "developer_trusted", "user_input", "untrusted_data"]
ContextSource = Literal["system", "developer", "conversation", "retrieval", "tools", "memory", "user", "summary", "offload_ref"]


class TokenCountResult(BaseModel):
    tokens: int = Field(ge=0)
    method: str  # provider | tokenizer | conservative_estimate
    is_estimated: bool
    characters: int = Field(ge=0)
    words: int = Field(ge=0)


class ContextItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str
    source: ContextSource
    content: str
    relevance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    estimated_tokens: int = Field(default=0, ge=0)
    priority: int = Field(default=5, ge=1, le=10)  # 10 = critical (never truncate)
    trust_level: TrustLevel = "untrusted_data"
    timestamp: float | None = Field(default_factory=time.time)
    citation_id: str | None = None
    customer_id: str | None = None
    tenant_id: str | None = None
    mandatory: bool = False
    injection_warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContextBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system: int = Field(ge=0)
    conversation: int = Field(ge=0)
    retrieval: int = Field(ge=0)
    tools: int = Field(ge=0)
    memory: int = Field(ge=0)
    output_reserve: int = Field(ge=0)
    safety_margin: int = Field(ge=0)

    def input_total(self) -> int:
        return self.system + self.conversation + self.retrieval + self.tools + self.memory

    def grand_total(self) -> int:
        return self.input_total() + self.output_reserve + self.safety_margin


class BudgetReport(BaseModel):
    total_allocated: int
    total_used: int
    remaining: int
    overflow: bool
    by_section: dict[str, dict[str, int]] = Field(default_factory=dict)
    dropped_item_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AssembledContext(BaseModel):
    """Structured context package keeping trusted instructions separate from untrusted data."""

    model_id: str
    agent_id: str
    task_objective: str
    customer_id: str | None = None
    trusted_system_blocks: list[ContextItem] = Field(default_factory=list)
    trusted_developer_blocks: list[ContextItem] = Field(default_factory=list)
    untrusted_data_blocks: list[ContextItem] = Field(default_factory=list)
    user_message: ContextItem | None = None
    budget_report: BudgetReport
    citations: list[str] = Field(default_factory=list)
    cache_layout: dict[str, Any] = Field(default_factory=dict)
    prompt_messages: list[dict[str, str]] = Field(default_factory=list)


class StructuredConversationSummary(BaseModel):
    """Versioned structured summary preserving verified facts and provenance."""

    version: int = Field(default=1, ge=1)
    customer_id: str | None = None
    user_objective: str = ""
    confirmed_facts: list[str] = Field(default_factory=list)
    unverified_claims: list[str] = Field(default_factory=list)
    completed_actions: list[str] = Field(default_factory=list)
    pending_actions: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    important_decisions: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    approval_status: str = "none"
    constraints: list[str] = Field(default_factory=list)
    source_message_count: int = 0
    provenance_note: str = "derived_summary_not_authoritative_state"


class MemoryRecord(BaseModel):
    memory_id: str
    customer_id: str
    memory_type: Literal["conversation", "episodic", "semantic", "procedural"]
    content: str
    tags: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    expires_at: float | None = None
    content_hash: str
    untrusted_data: bool = True


class OffloadReference(BaseModel):
    ref_id: str
    content_hash: str
    source: str
    customer_id: str
    created_at: float
    expires_at: float | None = None
    char_length: int
    preview: str
