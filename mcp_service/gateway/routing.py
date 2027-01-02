"""Tool routing with explicit duplicate-name collision detection."""

from __future__ import annotations

from mcp_service.gateway.registry import MCPServerRegistry


class ToolRoutingError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 404) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ToolRouter:
    def __init__(self, registry: MCPServerRegistry, *, reject_ambiguous: bool = True) -> None:
        self.registry = registry
        self.reject_ambiguous = reject_ambiguous

    def resolve(self, tool_name: str, server_id: str | None = None) -> tuple[str, str]:
        """Resolve (server_id, bare_tool_name), rejecting duplicate/ambiguous names."""
        raw = tool_name.strip()
        if "." in raw and server_id is None:
            server_id, raw = raw.split(".", 1)

        if server_id is not None:
            entry = self.registry.get(server_id)
            if entry is None:
                raise ToolRoutingError("unknown_server", f"Unknown MCP server '{server_id}'.", 404)
            if raw not in entry.tools:
                raise ToolRoutingError("unknown_tool", f"Tool '{raw}' not registered on server '{server_id}'.", 404)
            return server_id, raw

        owners = self.registry.tool_owner_map().get(raw, [])
        if not owners:
            raise ToolRoutingError("unknown_tool", f"Tool '{raw}' is not registered on any MCP server.", 404)
        if len(owners) > 1 and self.reject_ambiguous:
            raise ToolRoutingError(
                "duplicate_tool_name",
                f"Ambiguous tool '{raw}' exists on multiple servers: {owners}. Specify server_id explicitly.",
                409,
            )
        return owners[0], raw
