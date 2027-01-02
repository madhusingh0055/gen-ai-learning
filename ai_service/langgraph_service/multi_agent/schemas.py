"""Pydantic schemas and global execution budget constants for Multi-Agent orchestration."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

MAX_SUPERVISOR_ITERATIONS = 8
MAX_AGENT_INVOCATIONS = 12
MAX_LLM_CALLS = 20
MAX_TOOL_CALLS = 15
MAX_HANDOFFS = 6
MAX_DELEGATION_DEPTH = 3
MAX_PARALLEL_AGENTS = 3
MAX_DEBATE_ROUNDS = 2
MAX_EXECUTION_SECONDS = 120.0

MessageType = Literal[
    "task_request",
    "task_result",
    "clarification_request",
    "evidence",
    "feedback",
    "handoff",
    "error",
    "status_update",
]

MultiAgentArchitecture = Literal[
    "router",
    "supervisor",
    "hierarchical",
    "handoff",
    "swarm",
    "collaborative",
    "generator_critic",
    "debate",
    "orchestrator",
    "blackboard",
]


class AgentDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    capabilities: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    max_iterations: int = Field(default=3, ge=1, le=8)


class AgentMessage(BaseModel):
    """Internal structured communication contract (NOT the standardized A2A protocol)."""

    model_config = ConfigDict(extra="forbid")

    message_id: str
    correlation_id: str
    sender: str
    recipient: str
    message_type: MessageType
    task_id: Optional[str] = None
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: str


class SupervisorDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    next_agent: Optional[str] = None
    task: str = ""
    required_inputs: dict[str, Any] = Field(default_factory=dict)
    completed: bool = False
    explanation: str = ""


class SpecialistResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str
    task_id: str
    status: Literal["completed", "failed", "needs_approval", "escalated", "skipped"] = "completed"
    summary: str
    evidence_refs: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)
    tools_executed: list[str] = Field(default_factory=list)
    proposed_action: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    duration_ms: float = 0.0


class HandoffPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_agent: str
    destination_agent: str
    task_objective: str
    evidence_refs: list[str] = Field(default_factory=list)
    completed_work: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    remaining_handoffs: int = Field(ge=0)


class DebateEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str
    round_number: int = Field(ge=1)
    hypothesis: str
    supporting_evidence: list[str] = Field(default_factory=list)
    contradictory_evidence: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
