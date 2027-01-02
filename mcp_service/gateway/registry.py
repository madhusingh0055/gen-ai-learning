"""Server registry tracking logical CloudDesk MCP servers and capabilities."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from mcp_service.security.tool_permissions import SERVER_ALLOWED_TOOLS


class ServerEntry(BaseModel):
    server_id: str
    display_name: str
    transport: str = "stdio"
    endpoint: str
    required_scope: str
    tools: list[str] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)
    healthy: bool = True


class MCPServerRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, ServerEntry] = {}

    def register(self, entry: ServerEntry) -> None:
        self._entries[entry.server_id] = entry

    def get(self, server_id: str) -> ServerEntry | None:
        return self._entries.get(server_id)

    def list_all(self) -> list[ServerEntry]:
        return list(self._entries.values())

    def tool_owner_map(self) -> dict[str, list[str]]:
        owners: dict[str, list[str]] = {}
        for entry in self._entries.values():
            for tool_name in entry.tools:
                owners.setdefault(tool_name, []).append(entry.server_id)
        return owners


def build_default_registry() -> MCPServerRegistry:
    reg = MCPServerRegistry()
    reg.register(
        ServerEntry(
            server_id="customer",
            display_name="CloudDesk Customer MCP",
            transport="stdio",
            endpoint="python -m mcp_service.servers.customer_server",
            required_scope="customer:read",
            tools=list(SERVER_ALLOWED_TOOLS["customer"]),
        )
    )
    reg.register(
        ServerEntry(
            server_id="billing",
            display_name="CloudDesk Billing MCP",
            transport="stdio",
            endpoint="python -m mcp_service.servers.billing_server",
            required_scope="payment:read",
            tools=list(SERVER_ALLOWED_TOOLS["billing"]),
        )
    )
    reg.register(
        ServerEntry(
            server_id="knowledge",
            display_name="CloudDesk Knowledge MCP",
            transport="stdio",
            endpoint="python -m mcp_service.servers.knowledge_server",
            required_scope="knowledge:read",
            tools=list(SERVER_ALLOWED_TOOLS["knowledge"]),
            resources=["policy://refunds", "policy://subscriptions"],
        )
    )
    return reg
