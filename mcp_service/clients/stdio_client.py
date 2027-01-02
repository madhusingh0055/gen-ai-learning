"""Standalone STDIO MCP client demonstrating the full MCP lifecycle.

Lifecycle demonstrated:
1. Launch server subprocess over STDIO
2. Protocol initialization & capability negotiation (session.initialize())
3. Discovery: list_tools(), list_resources(), list_prompts()
4. Tool invocation: call_tool("say_hello", {"name": ...})
5. Resource read & prompt retrieval
6. Clean session termination (async context manager exit)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _build_safe_env() -> dict[str, str]:
    """Pass only required env vars to the STDIO MCP subprocess (no API keys)."""
    env: dict[str, str] = {}
    for key in (
        "BUSINESS_API_URL",
        "MCP_HTTP_TIMEOUT_SECONDS",
        "MCP_BACKEND_AUTH_TOKEN",
        "SYSTEMROOT",
        "PATH",
        "PYTHONPATH",
    ):
        value = os.getenv(key)
        if value:
            env[key] = value
    return env


def _default_server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_service.server", "--transport", "stdio"],
        cwd=str(REPO_ROOT),
        env=_build_safe_env() or None,
    )


def _format_tool_result(result: Any) -> Any:
    """Convert an MCP CallToolResult into JSON-friendly content."""
    items = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            try:
                items.append(json.loads(text))
            except (TypeError, ValueError):
                items.append(text)
        else:
            items.append(str(block))
    payload: dict[str, Any] = {
        "is_error": bool(getattr(result, "isError", False)),
        "content": items[0] if len(items) == 1 else items,
    }
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        payload["structured_content"] = structured
    return payload


async def list_stdio_capabilities() -> dict[str, Any]:
    """Initialize a STDIO MCP session and discover tools, resources, and prompts."""
    async with stdio_client(_default_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            tools_res = await session.list_tools()
            resources_res = await session.list_resources()
            prompts_res = await session.list_prompts()
            return {
                "transport": "stdio",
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


async def call_stdio_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Invoke a single MCP tool over STDIO and return its structured response."""
    async with stdio_client(_default_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments or {})
            return {
                "transport": "stdio",
                "tool": tool_name,
                "arguments": arguments or {},
                "result": _format_tool_result(result),
            }


async def read_stdio_resource(uri: str) -> dict[str, Any]:
    """Read an MCP resource URI over STDIO."""
    async with stdio_client(_default_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.read_resource(uri)
            texts = [getattr(c, "text", str(c)) for c in (res.contents or [])]
            return {"transport": "stdio", "uri": uri, "contents": texts}


async def get_stdio_prompt(prompt_name: str, arguments: dict[str, str] | None = None) -> dict[str, Any]:
    """Retrieve a rendered MCP prompt template over STDIO."""
    async with stdio_client(_default_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.get_prompt(prompt_name, arguments=arguments or {})
            messages = [
                {
                    "role": m.role,
                    "content": getattr(m.content, "text", str(m.content)),
                }
                for m in (res.messages or [])
            ]
            return {"transport": "stdio", "prompt": prompt_name, "messages": messages}


async def run_demo() -> None:
    """Run an end-to-end STDIO MCP demonstration."""
    caps = await list_stdio_capabilities()
    hello = await call_stdio_tool("say_hello", {"name": "CloudDesk"})
    print(json.dumps({"capabilities": caps, "say_hello": hello}, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(run_demo())
