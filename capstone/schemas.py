"""Unified request/response/conversation/task Pydantic schemas for /api/v1/*."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class UnifiedChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    attachment_ids: list[str] = Field(default_factory=list)
    preferences: dict[str, Any] = Field(default_factory=dict)


class UnifiedChatResponse(BaseModel):
    request_id: str
    conversation_id: str
    task_id: str | None = None
    response: str
    status: Literal["completed", "approval_required", "rejected", "error", "canceled"]
    selected_agent: str
    citations: list[str] = Field(default_factory=list)
    action_summaries: list[str] = Field(default_factory=list)
    approval_required: bool = False
    approval_id: str | None = None
    error: str | None = None


class UnifiedTaskRecord(BaseModel):
    task_id: str = Field(default_factory=lambda: f"tsk_{uuid.uuid4().hex[:12]}")
    conversation_id: str
    customer_id: str
    agent_id: str
    operation: str
    resource_id: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["pending_approval", "approved", "executed", "rejected", "canceled", "completed", "failed"] = "completed"
    approval_id: str | None = None
    result: Any = None
    error: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
