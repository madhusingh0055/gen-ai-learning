"""LangGraph RetryPolicy helpers and isolated recursion-limit demonstration.

Key concepts for learning:
- Four distinct retry layers (do NOT confuse them!):
  1. Node execution retry (`RetryPolicy`): re-runs a failing node on transient
     network/429/5xx errors without restarting the workflow.
  2. Workflow-level retry: re-invokes the entire graph when orchestration fails.
  3. LLM answer regeneration: cyclic edge back to `generate` when grounding fails.
  4. Retrieval correction: rewrites query / switches retriever when docs miss.
- Recursion limits (`GraphRecursionError`):
  - Caps total graph supersteps so accidental cycles cannot loop forever.
  - Always pair with explicit business-level `max_iterations` limits.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from langgraph_service.advanced.error_handling import PermanentConfigError, TransientServiceError

_TRANSIENT_HINTS = ("timeout", "rate limit", "429", "502", "503", "504", "temporar", "connection reset")
_PERMANENT_HINTS = ("invalid api key", "unauthorized", "401", "403", "missing", "invalid input", "bad request")


def is_transient_error(exc: Exception) -> bool:
    """Return True ONLY for transient/recoverable failures suitable for node retry."""
    if isinstance(exc, (PermanentConfigError, ValueError, KeyError, TypeError)):
        return False
    if isinstance(exc, (TransientServiceError, TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    if any(h in msg for h in _PERMANENT_HINTS):
        return False
    return any(h in msg for h in _TRANSIENT_HINTS)


def build_retry_policy(*, max_attempts: int = 3, initial_interval: float = 0.05) -> RetryPolicy:
    """Create a LangGraph RetryPolicy retrying only transient errors."""
    return RetryPolicy(
        max_attempts=max_attempts,
        initial_interval=initial_interval,
        retry_on=is_transient_error,
    )


def demo_retry_policy_behavior(*, fail_times: int = 2, permanent: bool = False) -> dict[str, Any]:
    """Demonstrate RetryPolicy recovering from transient errors & failing fast on permanent ones."""
    class _RetryState(TypedDict):
        status: str
        attempts: int

    counter = {"calls": 0}

    def flaky_node(state: _RetryState) -> dict[str, Any]:
        counter["calls"] += 1
        if permanent:
            raise PermanentConfigError("Invalid API key (401) — must NOT retry.")
        if counter["calls"] <= fail_times:
            raise TransientServiceError(f"503 temporary upstream failure on attempt {counter['calls']}")
        return {"status": "recovered", "attempts": counter["calls"]}

    builder = StateGraph(_RetryState)
    builder.add_node("flaky", flaky_node, retry_policy=build_retry_policy(max_attempts=3, initial_interval=0.01))
    builder.add_edge(START, "flaky")
    builder.add_edge("flaky", END)
    graph = builder.compile()
    try:
        out = graph.invoke({"status": "pending", "attempts": 0})
        return {"outcome": out["status"], "attempts": counter["calls"], "error": None}
    except Exception as exc:
        return {"outcome": "failed", "attempts": counter["calls"], "error": f"{type(exc).__name__}: {exc}"}


def build_nonterminating_graph():
    """EDUCATIONAL ONLY (never mounted on production routes): infinite self-loop."""
    class _LoopState(TypedDict):
        count: int

    builder = StateGraph(_LoopState)
    builder.add_node("spin", lambda s: {"count": s.get("count", 0) + 1})
    builder.add_edge(START, "spin")
    builder.add_edge("spin", "spin")  # Intentional cycle with no exit
    return builder.compile()


def demo_recursion_limit(recursion_limit: int = 10) -> dict[str, Any]:
    """Verify `GraphRecursionError` stops an unbounded cycle at `recursion_limit`."""
    graph = build_nonterminating_graph()
    try:
        graph.invoke({"count": 0}, config={"recursion_limit": recursion_limit})
        return {"stopped": False, "error": None}
    except GraphRecursionError as exc:
        return {
            "stopped": True,
            "recursion_limit": recursion_limit,
            "error_type": type(exc).__name__,
            "message": str(exc)[:200],
        }
