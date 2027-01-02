"""Centralized AgentRegistry with capability discovery & strict tool permission checks."""

from __future__ import annotations

from typing import Any, Callable

from langgraph_service.multi_agent.schemas import AgentDefinition


class AgentRegistry:
    """Stores agent definitions & runners. Agents cannot self-grant extra permissions."""

    def __init__(self) -> None:
        self._definitions: dict[str, AgentDefinition] = {}
        self._runners: dict[str, Callable[..., dict[str, Any]]] = {}

    def register(self, definition: AgentDefinition, runner: Callable[..., dict[str, Any]] | None = None) -> None:
        self._definitions[definition.agent_id] = definition
        if runner is not None:
            self._runners[definition.agent_id] = runner

    def get(self, agent_id: str) -> AgentDefinition:
        if agent_id not in self._definitions:
            raise ValueError(f"Unknown agent '{agent_id}'.")
        return self._definitions[agent_id]

    def list_all(self) -> list[dict[str, Any]]:
        return [d.model_dump() for d in self._definitions.values()]

    def find_by_capability(self, capability: str) -> list[AgentDefinition]:
        cap = capability.strip().lower()
        return [d for d in self._definitions.values() if cap in [c.lower() for c in d.capabilities]]

    def validate_tool_permission(self, agent_id: str, tool_name: str) -> bool:
        defn = self.get(agent_id)
        return tool_name in defn.allowed_tools

    def assert_tool_permission(self, agent_id: str, tool_name: str) -> None:
        if not self.validate_tool_permission(agent_id, tool_name):
            raise PermissionError(
                f"Agent '{agent_id}' is NOT permitted to invoke tool '{tool_name}'."
            )

    def invoke(self, agent_id: str, **kwargs: Any) -> dict[str, Any]:
        if agent_id not in self._runners:
            raise ValueError(f"Agent '{agent_id}' has no registered runner.")
        return self._runners[agent_id](**kwargs)
