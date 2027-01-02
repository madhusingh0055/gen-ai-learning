"""MCP security checks (server allowlist, tool description poisoning & result fencing)."""

from __future__ import annotations

from security.config import TRUSTED_MCP_SERVERS
from security.policy_engine import TOOL_REQUIRED_PERMISSION
from security.prompt_injection import detect_prompt_injection_signals
from security.trust_boundaries import fence_untrusted_content


def validate_mcp_tool_advertisement(server_id: str, tool_name: str, description: str) -> dict:
    if server_id not in TRUSTED_MCP_SERVERS:
        return {"trusted": False, "reason": "untrusted_mcp_server"}
    if tool_name not in TOOL_REQUIRED_PERMISSION:
        return {"trusted": False, "reason": "tool_not_allowlisted"}
    signals = detect_prompt_injection_signals(description)
    if signals:
        return {"trusted": False, "reason": "tool_description_poisoning", "signals": signals}
    return {"trusted": True, "server_id": server_id, "tool_name": tool_name}


def fence_mcp_result(tool_name: str, raw_result: str) -> dict:
    signals = detect_prompt_injection_signals(raw_result)
    return {
        "fenced": fence_untrusted_content("mcp_tool_result", tool_name, raw_result),
        "injection_signals": signals,
        "trust_zone": "untrusted_external",
    }
