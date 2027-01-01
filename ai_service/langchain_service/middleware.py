"""Agent middleware examples using modern LangChain 1.7+ APIs.

Key concepts for learning:
- Agent middleware:
  - Hooks that wrap model calls and tool executions without cluttering your
    tool functions or rewriting the agent loop.
- Built-in middlewares used here:
  - ModelCallLimitMiddleware: caps model calls per run (`exit_behavior="end"`).
  - ToolCallLimitMiddleware: caps tool calls per run (`exit_behavior="continue"`).
  - ModelRetryMiddleware: retries transient model errors with backoff.
  - ToolRetryMiddleware: retries transient tool errors with backoff.
  - ToolErrorMiddleware: catches tool exceptions and returns clean error messages.
- Custom middleware (`@wrap_model_call` and `@wrap_tool_call`):
  - Logs observable call metadata (never API keys or private reasoning).
  - Prevents repeated identical tool calls within a single run.
"""

from __future__ import annotations

import json
import time
from typing import Any

from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    ToolCallLimitMiddleware,
    ToolErrorMiddleware,
    ToolRetryMiddleware,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import ToolMessage

TRANSIENT_ERRORS = (TimeoutError, ConnectionError, OSError)


def build_agent_middleware(
    *,
    max_model_calls: int = 5,
    max_tool_calls: int = 10,
    max_retries: int = 2,
) -> tuple[list[Any], dict[str, Any]]:
    """Build per-run middleware list and a fresh observable metrics tracker."""
    tracker: dict[str, Any] = {
        "model_calls": 0,
        "tool_calls": 0,
        "tools_used": [],
        "duplicate_skips": 0,
        "seen_calls": set(),
    }

    @wrap_model_call(name="log_model_call")
    def log_model_call(request: Any, handler: Any) -> Any:
        tracker["model_calls"] += 1
        call_num = tracker["model_calls"]
        start = time.perf_counter()
        print(f"[LC Middleware] Model call #{call_num} started")
        response = handler(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        print(f"[LC Middleware] Model call #{call_num} finished ({elapsed_ms} ms)")
        return response

    @wrap_tool_call(name="log_and_dedupe_tool_call")
    def log_and_dedupe_tool_call(request: Any, handler: Any) -> Any:
        tool_call = getattr(request, "tool_call", None)
        if tool_call is None and isinstance(request, dict):
            tool_call = request.get("tool_call", {})
        tool_call = tool_call or {}

        name = str(tool_call.get("name", "unknown"))
        args = tool_call.get("args", {}) or {}
        call_id = str(tool_call.get("id", "unknown_call"))
        canonical = json.dumps(args, sort_keys=True, default=str)
        key = (name, canonical)

        if key in tracker["seen_calls"]:
            tracker["duplicate_skips"] += 1
            print(f"[LC Middleware] Skipped duplicate tool call: {name}({canonical})")
            return ToolMessage(
                content=json.dumps(
                    {
                        "status": "skipped_duplicate",
                        "message": (
                            f"Tool '{name}' was already called with identical arguments. "
                            "Use the earlier result or provide a final answer."
                        ),
                    }
                ),
                tool_call_id=call_id,
                name=name,
            )

        tracker["seen_calls"].add(key)
        tracker["tool_calls"] += 1
        tracker["tools_used"].append(name)

        start = time.perf_counter()
        print(f"[LC Middleware] Executing tool '{name}' with args={canonical}")
        result = handler(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        print(f"[LC Middleware] Tool '{name}' finished ({elapsed_ms} ms)")
        return result

    def handle_tool_error(exc: Exception, _request: Any) -> str:
        print(f"[LC Middleware] Tool error handled: {type(exc).__name__}: {exc}")
        return json.dumps({"error": f"Tool execution failed: {exc}"})

    middleware = [
        ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=max_tool_calls, exit_behavior="continue"),
        ModelRetryMiddleware(
            max_retries=max_retries,
            retry_on=TRANSIENT_ERRORS,
            on_failure="error",
            initial_delay=0.2,
            max_delay=2.0,
        ),
        ToolRetryMiddleware(
            max_retries=max_retries,
            retry_on=TRANSIENT_ERRORS,
            on_failure="continue",
            initial_delay=0.2,
            max_delay=2.0,
        ),
        ToolErrorMiddleware(on_error=handle_tool_error),
        log_model_call,
        log_and_dedupe_tool_call,
    ]
    return middleware, tracker
