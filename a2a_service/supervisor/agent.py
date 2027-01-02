"""Supervisor agent entry-point (wraps SupervisorOrchestrator; optional LangGraph node helper)."""

from __future__ import annotations

from a2a_service.supervisor.orchestration import SupervisorOrchestrator

__all__ = ["SupervisorOrchestrator"]
