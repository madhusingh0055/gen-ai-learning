"""LangChain + LangGraph integration with CloudDesk MCP via langchain-mcp-adapters.

Key concepts:
- MultiServerMCPClient connects to one or more MCP servers (STDIO or Streamable HTTP).
- Tools are returned as standard LangChain BaseTool instances so LangGraph's
  ToolNode and tools_condition can execute them directly.
- Multi-agent allowlists (AGENT_MCP_ALLOWLISTS) are enforced at the application
  layer when loading/filtering tools — MCP itself only exposes server tools.
- Live ChatNVIDIA execution requires valid NVIDIA_API_KEY and a model that
  supports tool calling; this module reports limitations explicitly instead
  of fabricating LLM responses.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from mcp_service.server import AGENT_MCP_ALLOWLISTS

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MCP_HTTP_URL = f"http://{os.getenv('MCP_HTTP_HOST', '127.0.0.1')}:{os.getenv('MCP_HTTP_PORT', '8002')}/mcp"
MAX_AGENT_STEPS = 8

SYSTEM_PROMPT = (
    "You are a CloudDesk customer support assistant connected to read-only MCP tools. "
    "Use tools to verify factual customer, payment, refund, or ticket information. "
    "Do not invent company policies, customer records, or write actions. "
    "If you lack a customer ID or required tool, ask clearly for clarification."
)


def _safe_stdio_env() -> dict[str, str]:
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


def build_mcp_connections(
    transport: Literal["stdio", "streamable-http"] = "stdio",
    *,
    http_url: str = DEFAULT_MCP_HTTP_URL,
) -> dict[str, Any]:
    """Return connection config dictionary for MultiServerMCPClient."""
    if transport == "streamable-http":
        return {
            "clouddesk": {
                "transport": "streamable_http",
                "url": http_url,
            }
        }
    return {
        "clouddesk": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "mcp_service.server", "--transport", "stdio"],
            "cwd": str(REPO_ROOT),
            "env": _safe_stdio_env() or None,
        }
    }


def filter_tools_for_agent(tools: list[BaseTool], agent_id: str | None) -> list[BaseTool]:
    """Apply application-layer multi-agent MCP tool allowlist."""
    if not agent_id:
        return list(tools)
    allowlist = AGENT_MCP_ALLOWLISTS.get(agent_id)
    if allowlist is None:
        raise ValueError(
            f"Unknown agent_id '{agent_id}'. Supported agents: {sorted(AGENT_MCP_ALLOWLISTS)}"
        )
    allowed = set(allowlist)
    return [t for t in tools if t.name in allowed]


async def load_mcp_tools(
    transport: Literal["stdio", "streamable-http"] = "stdio",
    *,
    agent_id: str | None = None,
    http_url: str = DEFAULT_MCP_HTTP_URL,
) -> list[BaseTool]:
    """Load MCP tools through langchain-mcp-adapters and enforce optional allowlist."""
    client = MultiServerMCPClient(build_mcp_connections(transport, http_url=http_url))
    tools = await client.get_tools()
    return filter_tools_for_agent(tools, agent_id)


def _get_nvidia_chat_model(temperature: float = 0.0) -> Any:
    """Lazily initialize ChatNVIDIA from existing ai_service config."""
    ai_dir = str(REPO_ROOT / "ai_service")
    if ai_dir not in sys.path:
        sys.path.insert(0, ai_dir)
    from langchain_service.model import get_chat_model

    return get_chat_model(temperature=temperature)


def build_mcp_langgraph(
    model: Any,
    tools: list[BaseTool],
    *,
    checkpointer: Any = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> Any:
    """Build a bounded LangGraph StateGraph(MessagesState) using MCP ToolNode."""
    if not hasattr(model, "bind_tools"):
        raise RuntimeError("Configured chat model does not expose bind_tools() for MCP tool calling.")
    bound_model = model.bind_tools(tools) if tools else model

    def assistant_node(state: MessagesState) -> dict[str, Any]:
        msgs = [SystemMessage(content=system_prompt), *state["messages"]]
        response = bound_model.invoke(msgs)
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("assistant", assistant_node)
    if tools:
        builder.add_node("tools", ToolNode(tools))
        builder.add_edge(START, "assistant")
        builder.add_conditional_edges("assistant", tools_condition, {"tools": "tools", END: END})
        builder.add_edge("tools", "assistant")
    else:
        builder.add_edge(START, "assistant")
        builder.add_edge("assistant", END)

    return builder.compile(checkpointer=checkpointer)


async def run_mcp_chat(
    message: str,
    *,
    transport: Literal["stdio", "streamable-http"] = "stdio",
    agent_id: str | None = None,
    thread_id: str | None = None,
    http_url: str = DEFAULT_MCP_HTTP_URL,
    model: Any = None,
    checkpointer: Any = None,
) -> dict[str, Any]:
    """Execute a bounded LangGraph + MCP tool-calling chat turn."""
    clean_message = message.strip()
    if not clean_message:
        raise ValueError("message cannot be empty.")

    tools = await load_mcp_tools(transport, agent_id=agent_id, http_url=http_url)
    active_model = model if model is not None else _get_nvidia_chat_model(temperature=0.0)
    graph = build_mcp_langgraph(active_model, tools, checkpointer=checkpointer)

    config: dict[str, Any] = {"recursion_limit": MAX_AGENT_STEPS}
    if thread_id:
        config["configurable"] = {"thread_id": thread_id}

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=clean_message)]},
        config=config,
    )
    messages = result.get("messages", [])
    tools_used: list[str] = []
    final_text = ""
    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", None) or []:
                name = tc.get("name")
                if name:
                    tools_used.append(name)
            if msg.content:
                final_text = msg.content if isinstance(msg.content, str) else str(msg.content)

    return {
        "response": final_text,
        "transport": transport,
        "agent_id": agent_id,
        "available_tools": [t.name for t in tools],
        "tools_used": tools_used,
        "message_count": len(messages),
        "thread_id": thread_id,
    }


def run_mcp_chat_sync(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Synchronous wrapper for scripts/tests outside an active event loop."""
    return asyncio.run(run_mcp_chat(*args, **kwargs))
