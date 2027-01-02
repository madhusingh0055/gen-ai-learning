"""Official MCP notification helpers (server -> client fire-and-forget messages).

JSON-RPC Requests vs. Notifications:
- Request: carries an `id`, expects a matching response or error.
- Notification: has NO `id`, does NOT expect a response (e.g. list-changed or progress).
"""

from __future__ import annotations

from typing import Any


async def notify_tool_list_changed(ctx: Any) -> bool:
    """Send official `notifications/tools/list_changed` when session supports it."""
    session = getattr(ctx, "session", None)
    fn = getattr(session, "send_tool_list_changed", None)
    if callable(fn):
        await fn()
        return True
    return False


async def notify_resource_list_changed(ctx: Any) -> bool:
    """Send official `notifications/resources/list_changed` when session supports it."""
    session = getattr(ctx, "session", None)
    fn = getattr(session, "send_resource_list_changed", None)
    if callable(fn):
        await fn()
        return True
    return False


async def notify_prompt_list_changed(ctx: Any) -> bool:
    """Send official `notifications/prompts/list_changed` when session supports it."""
    session = getattr(ctx, "session", None)
    fn = getattr(session, "send_prompt_list_changed", None)
    if callable(fn):
        await fn()
        return True
    return False
