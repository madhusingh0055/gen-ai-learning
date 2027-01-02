"""Pydantic schemas and centralized default budgets for Advanced Agent Architectures."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

MAX_AGENT_ITERATIONS = 10
MAX_LLM_CALLS = 15
MAX_TOOL_CALLS = 12
MAX_PLAN_TASKS = 8
MAX_REPLANS = 3
MAX_REFLECTIONS = 3
MAX_TREE_NODES = 10
MAX_CONCURRENT_TASKS = 3
MAX_EXECUTION_SECONDS = 90.0

TaskStatus = Literal["pending", "running", "completed", "failed", "skipped", "blocked"]

ArchitectureName = Literal[
    "direct_response",
    "basic_rag",
    "react",
    "plan_execute",
    "replan",
    "reflection",
    "reflexion",
    "evaluator_optimizer",
    "compiler",
    "tree_search",
    "autonomous_task",
    "clarification",
    "human_escalation",
]


class PlanTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    tool: Optional[str] = None
    query: Optional[str] = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    dependencies: list[str] = Field(default_factory=list)
    priority: int = Field(default=1, ge=1, le=5)
    status: TaskStatus = "pending"
    result: Optional[Any] = None
    error: Optional[str] = None


class ExecutionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(min_length=1)
    version: int = Field(default=1, ge=1)
    tasks: list[PlanTask] = Field(default_factory=list, max_length=MAX_PLAN_TASKS)


class CritiqueResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accepted: bool
    score: float = Field(ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    required_improvements: list[str] = Field(default_factory=list)
    needs_more_evidence: bool = False


class EpisodicLesson(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: str
    failure: str
    lesson: str
    evaluation_source: str = "validated_test_case"


class CandidateHypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    hypothesis: str
    depth: int = Field(ge=0)
    parent_id: Optional[str] = None
    required_evidence: list[str] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    pruned: bool = False
    evidence_found: list[str] = Field(default_factory=list)


class ArchitectureRouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    architecture: ArchitectureName
    explanation: str = Field(min_length=1, max_length=240)
