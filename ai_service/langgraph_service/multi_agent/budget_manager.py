"""Thread-safe global budget manager shared across nested & parallel agents."""

from __future__ import annotations

import threading
import time
from typing import Any

from langgraph_service.multi_agent.schemas import (
    MAX_AGENT_INVOCATIONS,
    MAX_DEBATE_ROUNDS,
    MAX_DELEGATION_DEPTH,
    MAX_EXECUTION_SECONDS,
    MAX_HANDOFFS,
    MAX_LLM_CALLS,
    MAX_PARALLEL_AGENTS,
    MAX_SUPERVISOR_ITERATIONS,
    MAX_TOOL_CALLS,
)


class MultiAgentBudget:
    """Prevents parallel workers or nested supervisors from exceeding global limits."""

    def __init__(
        self,
        *,
        max_supervisor_iterations: int = MAX_SUPERVISOR_ITERATIONS,
        max_agent_invocations: int = MAX_AGENT_INVOCATIONS,
        max_llm_calls: int = MAX_LLM_CALLS,
        max_tool_calls: int = MAX_TOOL_CALLS,
        max_handoffs: int = MAX_HANDOFFS,
        max_delegation_depth: int = MAX_DELEGATION_DEPTH,
        max_parallel_agents: int = MAX_PARALLEL_AGENTS,
        max_debate_rounds: int = MAX_DEBATE_ROUNDS,
        max_execution_seconds: float = MAX_EXECUTION_SECONDS,
    ) -> None:
        self.max_supervisor_iterations = max_supervisor_iterations
        self.max_agent_invocations = max_agent_invocations
        self.max_llm_calls = max_llm_calls
        self.max_tool_calls = max_tool_calls
        self.max_handoffs = max_handoffs
        self.max_delegation_depth = max_delegation_depth
        self.max_parallel_agents = max_parallel_agents
        self.max_debate_rounds = max_debate_rounds
        self.max_execution_seconds = max_execution_seconds
        self.started_at = time.perf_counter()
        self.agent_invocations = 0
        self.llm_calls = 0
        self.tool_calls = 0
        self.handoffs = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self._lock = threading.RLock()

    def try_consume_agent(self, *, depth: int = 0) -> str | None:
        with self._lock:
            if depth > self.max_delegation_depth:
                return f"max_delegation_depth ({self.max_delegation_depth})"
            if self.agent_invocations >= self.max_agent_invocations:
                return f"max_agent_invocations ({self.max_agent_invocations})"
            if (time.perf_counter() - self.started_at) >= self.max_execution_seconds:
                return f"max_execution_seconds ({self.max_execution_seconds})"
            self.agent_invocations += 1
            return None

    def try_consume_handoff(self) -> str | None:
        with self._lock:
            if self.handoffs >= self.max_handoffs:
                return f"max_handoffs ({self.max_handoffs})"
            self.handoffs += 1
            return None

    def record_llm(self, usage: dict[str, int] | None = None) -> None:
        with self._lock:
            self.llm_calls += 1
            if isinstance(usage, dict):
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                self.total_tokens += int(usage.get("total_tokens") or 0)

    def record_tool(self) -> None:
        with self._lock:
            self.tool_calls += 1

    def check_global(self) -> str | None:
        with self._lock:
            if self.llm_calls >= self.max_llm_calls:
                return f"max_llm_calls ({self.max_llm_calls})"
            if self.tool_calls >= self.max_tool_calls:
                return f"max_tool_calls ({self.max_tool_calls})"
            if (time.perf_counter() - self.started_at) >= self.max_execution_seconds:
                return f"max_execution_seconds ({self.max_execution_seconds})"
            return None

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "agent_invocations": self.agent_invocations,
                "llm_calls": self.llm_calls,
                "tool_calls": self.tool_calls,
                "handoffs": self.handoffs,
                "token_usage": {
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "total_tokens": self.total_tokens,
                },
                "total_latency_ms": round((time.perf_counter() - self.started_at) * 1000, 2),
            }
