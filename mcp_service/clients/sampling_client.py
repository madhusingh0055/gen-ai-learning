"""Official MCP Sampling client demonstrating server-initiated createMessage.

The MCP server calls `sampling/createMessage` *through* this client. The client
owns the model configuration (fake test model or optional ChatNVIDIA when
credentials are present), user consent check, and max_tokens cap.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CreateMessageRequestParams, CreateMessageResult, ErrorData, SamplingCapability, TextContent

from mcp_service.clients.stdio_client import _build_safe_env

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def make_sampling_callback(
    generator: Callable[[str, int], str],
    *,
    model_name: str = "client-configured-model",
    max_allowed_tokens: int = 256,
    approved: bool = True,
):
    """Build an official MCP ClientSession sampling_callback with consent & token guard."""

    async def _callback(context: Any, params: CreateMessageRequestParams) -> CreateMessageResult | ErrorData:
        if not approved:
            return ErrorData(code=-32001, message="User denied sampling consent.")
        capped_tokens = min(params.maxTokens, max_allowed_tokens)
        parts: list[str] = []
        for msg in params.messages:
            text = getattr(msg.content, "text", str(msg.content))
            parts.append(text)
        prompt = "\n".join(parts)
        reply = generator(prompt, capped_tokens)
        return CreateMessageResult(
            role="assistant",
            model=model_name,
            content=TextContent(type="text", text=reply),
            stopReason="endTurn",
        )

    return _callback


def make_nvidia_sampling_generator() -> Callable[[str, int], str]:
    """Optional client-side NVIDIA NIM generator (never called inside the MCP server)."""
    ai_dir = str(REPO_ROOT / "ai_service")
    if ai_dir not in sys.path:
        sys.path.insert(0, ai_dir)
    from langchain_service.model import get_chat_model

    def _gen(prompt: str, max_tokens: int) -> str:
        llm = get_chat_model(temperature=0.2, max_tokens=max_tokens)
        resp = llm.invoke(prompt)
        return resp.content if isinstance(resp.content, str) else str(resp.content)

    return _gen


async def run_knowledge_sampling_demo(
    article_text: str,
    *,
    generator: Callable[[str, int], str],
    model_name: str = "demo-local-summarizer",
    user_consented: bool = True,
    declare_capability: bool = True,
    max_tokens: int = 120,
) -> dict[str, Any]:
    """Connect to CloudDesk Knowledge MCP Server over STDIO and run sampling."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_service.servers.knowledge_server", "--transport", "stdio"],
        cwd=str(REPO_ROOT),
        env=_build_safe_env() or None,
    )
    callback = make_sampling_callback(generator, model_name=model_name, approved=user_consented) if declare_capability else None
    sampling_cap = SamplingCapability() if declare_capability else None

    async with stdio_client(params) as (read, write):
        async with ClientSession(
            read,
            write,
            sampling_callback=callback,
            sampling_capabilities=sampling_cap,
        ) as session:
            await session.initialize()
            res = await session.call_tool(
                "summarize_article_via_sampling",
                arguments={
                    "article_text": article_text,
                    "user_consented": user_consented,
                    "max_tokens": max_tokens,
                },
            )
            structured = getattr(res, "structuredContent", None)
            text = ""
            if getattr(res, "content", None):
                text = getattr(res.content[0], "text", "")
            return {"is_error": bool(res.isError), "structured": structured, "text": text}
