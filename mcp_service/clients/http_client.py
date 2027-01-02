"""Standalone Streamable HTTP MCP client for CloudDesk FastMCP server.

Connects to the localhost-only Streamable HTTP transport (`http://127.0.0.1:8002/mcp`)
using the official `mcp.client.streamable_http.streamable_http_client`.
Deprecated HTTP+SSE is intentionally not used as the default transport.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from mcp_service.clients.stdio_client import _format_tool_result
from mcp_service.config import MCP_HTTP_HOST, MCP_HTTP_PORT

DEFAULT_MCP_HTTP_URL = f"http://{MCP_HTTP_HOST}:{MCP_HTTP_PORT}/mcp"


async def list_http_capabilities(url: str = DEFAULT_MCP_HTTP_URL, timeout: float = 10.0) -> dict[str, Any]:
    """Connect over Streamable HTTP, initialize session, and discover capabilities."""
    async with httpx.AsyncClient(timeout=timeout) as http_client:
        async with streamable_http_client(url, http_client=http_client) as (read, write, get_session_id):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                tools_res = await session.list_tools()
                resources_res = await session.list_resources()
                prompts_res = await session.list_prompts()
                return {
                    "transport": "streamable-http",
                    "url": url,
                    "session_id": get_session_id(),
                    "server_name": init.serverInfo.name,
                    "protocol_version": init.protocolVersion,
                    "tools": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "input_schema": t.inputSchema,
                        }
                        for t in tools_res.tools
                    ],
                    "resources": [
                        {
                            "uri": str(r.uri),
                            "name": r.name,
                            "description": r.description,
                            "mime_type": r.mimeType,
                        }
                        for r in resources_res.resources
                    ],
                    "prompts": [
                        {
                            "name": p.name,
                            "description": p.description,
                            "arguments": [
                                {"name": a.name, "description": a.description, "required": a.required}
                                for a in (p.arguments or [])
                            ],
                        }
                        for p in prompts_res.prompts
                    ],
                }


async def call_http_tool(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    url: str = DEFAULT_MCP_HTTP_URL,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Invoke a single MCP tool over Streamable HTTP."""
    async with httpx.AsyncClient(timeout=timeout) as http_client:
        async with streamable_http_client(url, http_client=http_client) as (read, write, get_session_id):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments or {})
                return {
                    "transport": "streamable-http",
                    "url": url,
                    "session_id": get_session_id(),
                    "tool": tool_name,
                    "arguments": arguments or {},
                    "result": _format_tool_result(result),
                }


async def check_http_health(url: str = DEFAULT_MCP_HTTP_URL, timeout: float = 5.0) -> dict[str, Any]:
    """Verify whether the localhost Streamable HTTP MCP server responds to initialize()."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as http_client:
            async with streamable_http_client(url, http_client=http_client) as (read, write, get_session_id):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    return {
                        "reachable": True,
                        "transport": "streamable-http",
                        "url": url,
                        "server_name": init.serverInfo.name,
                        "protocol_version": init.protocolVersion,
                        "session_id": get_session_id(),
                    }
    except Exception as exc:
        return {
            "reachable": False,
            "transport": "streamable-http",
            "url": url,
            "error": f"{type(exc).__name__}: {exc}",
        }


async def run_demo() -> None:
    caps = await list_http_capabilities()
    hello = await call_http_tool("say_hello", {"name": "CloudDesk"})
    print(json.dumps({"capabilities": caps, "say_hello": hello}, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(run_demo())
