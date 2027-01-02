"""Centralized global execution budget manager shared across nested subgraphs."""

from __future__ import annotations

import threading
import time
from typing import Any

from langgraph_service.agent_architectures.schemas import (
    MAX_AGENT_ITERATIONS,
    MAX_CONCURRENT_TASKS,
    MAX_EXECUTION_SECONDS,
    MAX_LLM_CALLS,
    MAX_PLAN_TASKS,
    MAX_REFLECTIONS,
    MAX_REPLANS,
    MAX_TOOL_CALLS,
    MAX_TREE_NODES,
)


class BudgetManager:
    """Thread-safe execution budget enforcing global caps on autonomous agents."""

    def __init__(
        self,
        *,
        max_iterations: int = MAX_AGENT_ITERATIONS,
        max_llm_calls: int = MAX_LLM_CALLS,
        max_tool_calls: int = MAX_TOOL_CALLS,
        max_plan_tasks: int = MAX_PLAN_TASKS,
        max_replans: int = MAX_REPLANS,
        max_reflections: int = MAX_REFLECTIONS,
        max_tree_nodes: int = MAX_TREE_NODES,
        max_concurrent_tasks: int = MAX_CONCURRENT_TASKS,
        max_execution_seconds: float = MAX_EXECUTION_SECONDS,
    ) -> None:
        self.max_iterations = max_iterations
        self.max_llm_calls = max_llm_calls
        self.max_tool_calls = max_tool_calls
        self.max_plan_tasks = max_plan_tasks
        self.max_replans = max_replans
        self.max_reflections = max_reflections
        self.max_tree_nodes = max_tree_nodes
        self.max_concurrent_tasks = max_concurrent_tasks
        self.max_execution_seconds = max_execution_seconds
        self.started_at = time.perf_counter()
        self.llm_calls = 0
        self.tool_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.retries = 0
        self.replans = 0
        self.reflections = 0
        self.tree_nodes = 0
        self._lock = threading.RLock()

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

    def check_exceeded(self) -> str | None:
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
                "llm_calls": self.llm_calls,
                "tool_calls": self.tool_calls,
                "token_usage": {
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "total_tokens": self.total_tokens,
                },
                "replans": self.replans,
                "reflections": self.reflections,
                "tree_nodes": self.tree_nodes,
                "retries": self.retries,
                "elapsed_ms": round((time.perf_counter() - self.started_at) * 1000, 2),
            }
