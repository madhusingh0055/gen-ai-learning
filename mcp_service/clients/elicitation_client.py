"""Official MCP Elicitation + Roots client for CloudDesk STDIO servers.

Demonstrates:
- Server-initiated `elicitation/create` (`accept`, `decline`, `cancel`)
- Client-declared `roots/list` scoped to `docs/customer_support/`
- Honest capability declaration (no simulated capability when disabled)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Literal

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import ElicitRequestParams, ElicitResult, ListRootsResult, Root

from mcp_service.advanced.roots import DEFAULT_SUPPORT_DOCS_ROOT
from mcp_service.clients.stdio_client import _build_safe_env

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def make_elicitation_callback(
    action: Literal["accept", "decline", "cancel"] = "accept",
    payment_id: str = "pay_004",
):
    """Build an official ClientSession elicitation_callback returning ElicitResult."""

    async def _callback(context: Any, params: ElicitRequestParams) -> ElicitResult:
        if action == "accept":
            return ElicitResult(action="accept", content={"payment_id": payment_id})
        if action == "decline":
            return ElicitResult(action="decline")
        return ElicitResult(action="cancel")

    return _callback


def make_roots_callback(root_dirs: list[Path] | None = None):
    """Build an official ClientSession list_roots_callback declaring allowed directories."""
    dirs = root_dirs if root_dirs is not None else [DEFAULT_SUPPORT_DOCS_ROOT]

    async def _callback(context: Any) -> ListRootsResult:
        roots = [Root(uri=d.resolve().as_uri(), name=d.name) for d in dirs]
        return ListRootsResult(roots=roots)

    return _callback


async def run_elicitation_demo(
    customer_id: str = "cust_001",
    *,
    action: Literal["accept", "decline", "cancel"] = "accept",
    payment_id: str = "pay_004",
    declare_capability: bool = True,
) -> dict[str, Any]:
    """Connect to Customer MCP Server over STDIO and handle elicitation/create."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_service.servers.customer_server", "--transport", "stdio"],
        cwd=str(REPO_ROOT),
        env=_build_safe_env() or None,
    )
    callback = make_elicitation_callback(action=action, payment_id=payment_id) if declare_capability else None

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write, elicitation_callback=callback) as session:
            await session.initialize()
            res = await session.call_tool(
                "investigate_payment_with_elicitation",
                arguments={"customer_id": customer_id},
            )
            raw_text = getattr(res.content[0], "text", "") if getattr(res, "content", None) else ""
            parsed: Any = raw_text
            try:
                parsed = json.loads(raw_text)
            except (TypeError, ValueError):
                pass
            return {"is_error": bool(res.isError), "result": parsed}


async def run_roots_demo(
    relative_path: str = "duplicate_charge_guide.md",
    *,
    root_dirs: list[Path] | None = None,
    notifications_log: list[str] | None = None,
) -> dict[str, Any]:
    """Connect to Knowledge MCP Server over STDIO with declared MCP roots."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_service.servers.knowledge_server", "--transport", "stdio"],
        cwd=str(REPO_ROOT),
        env=_build_safe_env() or None,
    )

    async def _msg_handler(message: Any) -> None:
        if notifications_log is not None:
            method = getattr(getattr(message, "root", None), "method", None)
            if method:
                notifications_log.append(str(method))

    async with stdio_client(params) as (read, write):
        async with ClientSession(
            read,
            write,
            list_roots_callback=make_roots_callback(root_dirs),
            message_handler=_msg_handler,
        ) as session:
            await session.initialize()
            res = await session.call_tool("read_support_doc", arguments={"relative_path": relative_path})
            raw_text = getattr(res.content[0], "text", "") if getattr(res, "content", None) else ""
            parsed: Any = raw_text
            try:
                parsed = json.loads(raw_text)
            except (TypeError, ValueError):
                pass
            return {"is_error": bool(res.isError), "result": parsed}
