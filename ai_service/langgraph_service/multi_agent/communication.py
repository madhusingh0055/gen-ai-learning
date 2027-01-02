"""Internal structured agent-to-agent messaging contract (NOT standardized A2A)."""

from __future__ import annotations

import time
import uuid
from typing import Any

from langgraph_service.multi_agent.schemas import AgentMessage, MessageType


def make_agent_message(
    *,
    sender: str,
    recipient: str,
    message_type: MessageType,
    payload: dict[str, Any],
    correlation_id: str | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Create a validated internal AgentMessage dictionary."""
    msg = AgentMessage(
        message_id=f"MSG-{uuid.uuid4().hex[:8].upper()}",
        correlation_id=correlation_id or f"CORR-{uuid.uuid4().hex[:8].upper()}",
        sender=sender,
        recipient=recipient,
        message_type=message_type,
        task_id=task_id,
        payload=payload,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    return msg.model_dump()
