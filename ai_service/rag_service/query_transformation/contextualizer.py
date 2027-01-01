"""Conversational query contextualization reusing session memory."""

from __future__ import annotations

from typing import Any

from rag_service.query_transformation.prompts import (
    CONTEXTUALIZE_SYSTEM_PROMPT,
    call_transform_llm,
    clip_query,
)


def _format_history(chat_history: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for msg in chat_history[-6:]:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def contextualize_query_with_meta(
    message: str,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Rewrite a follow-up into a standalone query using prior session turns."""
    original = clip_query(message)
    if not chat_history:
        return {
            "original_query": original,
            "standalone_query": original,
            "history_turns_used": 0,
            "latency_ms": 0.0,
            "token_usage": None,
            "fallback_used": False,
            "fallback_reason": None,
        }

    history_text = _format_history(chat_history)
    user_payload = f"Conversation history:\n{history_text}\n\nFollow-up message: {original}"
    try:
        standalone, meta = call_transform_llm(
            CONTEXTUALIZE_SYSTEM_PROMPT,
            user_payload,
            temperature=0.0,
            max_tokens=128,
        )
        standalone_clean = standalone.strip().strip('"').strip("'") or original
        return {
            "original_query": original,
            "standalone_query": standalone_clean,
            "history_turns_used": len(chat_history[-6:]),
            "latency_ms": meta["latency_ms"],
            "token_usage": meta["token_usage"],
            "fallback_used": False,
            "fallback_reason": None,
        }
    except Exception as exc:
        return {
            "original_query": original,
            "standalone_query": original,
            "history_turns_used": len(chat_history[-6:]),
            "latency_ms": 0.0,
            "token_usage": None,
            "fallback_used": True,
            "fallback_reason": str(exc),
        }


def contextualize_query(message: str, chat_history: list[dict[str, str]]) -> str:
    """Resolve references in a conversational follow-up into a standalone query."""
    return contextualize_query_with_meta(message, chat_history)["standalone_query"]
