"""Multi-server MCP client using langchain-mcp-adapters (MultiServerMCPClient).

Demonstrates:
- Explicit multi-server config for customer, billing, and knowledge MCP servers
- Dynamic tool discovery & JSON Schema inspection
- Tool name collision detection & prefixing (`tool_name_prefix=True`)
- Connection failure & per-server timeout handling
- Server-specific allowlists for LangGraph specialist agents
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool

from mcp_service.security.tool_permissions import AGENT_SERVER_ALLOWLISTS

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _safe_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key in (
        "BUSINESS_API_URL",
        "MCP_HTTP_TIMEOUT_SECONDS",
        "MCP_BACKEND_AUTH_TOKEN",
        "SYSTEMROOT",
        "PATH",
        "PYTHONPATH",
    ):
        val = os.getenv(key)
        if val:
            env[key] = val
    return env


def build_default_server_connections() -> dict[str, dict[str, Any]]:
    """Explicit STDIO connection configuration for the three logical CloudDesk MCP servers."""
    env = _safe_env() or None
    return {
        "customer": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "mcp_service.servers.customer_server", "--transport", "stdio"],
            "cwd": str(REPO_ROOT),
            "env": env,
        },
        "billing": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "mcp_service.servers.billing_server", "--transport", "stdio"],
            "cwd": str(REPO_ROOT),
            "env": env,
        },
        "knowledge": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "mcp_service.servers.knowledge_server", "--transport", "stdio"],
            "cwd": str(REPO_ROOT),
            "env": env,
        },
    }


def detect_tool_collisions(tools_by_server: dict[str, list[str]]) -> dict[str, list[str]]:
    """Identify any tool names exposed by more than one MCP server."""
    owners: dict[str, list[str]] = {}
    for server, names in tools_by_server.items():
        for name in names:
            owners.setdefault(name, []).append(server)
    return {name: srvs for name, srvs in owners.items() if len(srvs) > 1}


async def discover_multi_server_tools(
    connections: dict[str, dict[str, Any]] | None = None,
    *,
    server_names: list[str] | None = None,
    timeout_seconds: float = 15.0,
    tool_name_prefix: bool = True,
) -> dict[str, Any]:
    """Connect to configured MCP servers independently with timeout and error isolation."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    conns = connections or build_default_server_connections()
    targets = server_names if server_names is not None else list(conns.keys())

    tools: list[BaseTool] = []
    tools_by_server: dict[str, list[str]] = {}
    server_errors: dict[str, str] = {}
    schemas: list[dict[str, Any]] = []

    for srv_name in targets:
        if srv_name not in conns:
            server_errors[srv_name] = f"Unknown server '{srv_name}'."
            continue
        client = MultiServerMCPClient(
            {srv_name: conns[srv_name]},
            tool_name_prefix=tool_name_prefix,
        )
        try:
            srv_tools = await asyncio.wait_for(client.get_tools(server_name=srv_name), timeout=timeout_seconds)
            tools.extend(srv_tools)
            raw_names = []
            for t in srv_tools:
                prefix = f"{srv_name}_"
                raw_name = t.name[len(prefix):] if (tool_name_prefix and t.name.startswith(prefix)) else t.name
                raw_names.append(raw_name)
                args_schema = None
                if getattr(t, "args_schema", None) is not None:
                    args_schema = t.args_schema if isinstance(t.args_schema, dict) else t.args_schema.model_json_schema()
                schemas.append(
                    {
                        "server": srv_name,
                        "tool_name": t.name,
                        "raw_name": raw_name,
                        "description": t.description,
                        "input_schema": args_schema,
                    }
                )
            tools_by_server[srv_name] = raw_names
        except asyncio.TimeoutError:
            server_errors[srv_name] = f"Connection/discovery timed out after {timeout_seconds}s."
        except Exception as exc:
            server_errors[srv_name] = f"{type(exc).__name__}: {exc}"

    return {
        "tools": tools,
        "tools_by_server": tools_by_server,
        "schemas": schemas,
        "collisions": detect_tool_collisions(tools_by_server),
        "errors": server_errors,
        "tool_name_prefix": tool_name_prefix,
    }


async def load_tools_for_agent(
    agent_id: str,
    *,
    connections: dict[str, dict[str, Any]] | None = None,
    timeout_seconds: float = 15.0,
) -> list[BaseTool]:
    """Load only the MCP servers permitted for a specific LangGraph specialist agent."""
    allowed_servers = AGENT_SERVER_ALLOWLISTS.get(agent_id)
    if allowed_servers is None:
        raise ValueError(f"Unknown agent_id '{agent_id}'. Allowed: {sorted(AGENT_SERVER_ALLOWLISTS)}")
    res = await discover_multi_server_tools(
        connections=connections,
        server_names=allowed_servers,
        timeout_seconds=timeout_seconds,
        tool_name_prefix=True,
    )
    return res["tools"]
