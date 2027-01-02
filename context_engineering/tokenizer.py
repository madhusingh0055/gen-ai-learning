"""Token counting abstraction (provider -> tokenizer -> conservative estimate fallback).

Why characters and whitespace words are NOT exact token counts:
- BPE/SentencePiece subword tokenizers split punctuation, JSON braces, IDs (like `PAY-102`),
  and uncommon words into multiple tokens while merging common words into single tokens.
- A conservative estimate (ceil(chars / 3.2) + slight JSON punctuation margin) avoids
  under-counting and prevents silent context-window overflows when no exact tokenizer exists.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable

from context_engineering.schemas import TokenCountResult

_PUNCT_RE = re.compile(r"[{}\[\]:,\"'()=/\\|<>`]+")


def estimate_tokens_conservative(text: str) -> TokenCountResult:
    raw = str(text or "")
    if not raw:
        return TokenCountResult(tokens=0, method="conservative_estimate", is_estimated=True, characters=0, words=0)
    chars = len(raw)
    words = len(raw.split())
    punct_chunks = len(_PUNCT_RE.findall(raw))
    # Conservative blend: never underestimate dense JSON/code/IDs.
    est = max(math.ceil(chars / 3.2), math.ceil(words * 1.35) + math.ceil(punct_chunks * 0.25))
    return TokenCountResult(
        tokens=int(est),
        method="conservative_estimate",
        is_estimated=True,
        characters=chars,
        words=words,
    )


def count_tokens(
    content: Any,
    *,
    provider_counter: Callable[[str], int] | None = None,
    tokenizer: Any = None,
) -> TokenCountResult:
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
    chars = len(text)
    words = len(text.split())

    if provider_counter is not None:
        return TokenCountResult(
            tokens=max(0, int(provider_counter(text))),
            method="provider",
            is_estimated=False,
            characters=chars,
            words=words,
        )

    if tokenizer is not None and hasattr(tokenizer, "encode"):
        encoded = tokenizer.encode(text)
        return TokenCountResult(
            tokens=len(encoded),
            method="tokenizer",
            is_estimated=False,
            characters=chars,
            words=words,
        )

    return estimate_tokens_conservative(text)


def count_context_breakdown(
    *,
    system_instructions: str = "",
    developer_instructions: str = "",
    conversation: list[dict[str, Any]] | str = "",
    tool_schemas: list[dict[str, Any]] | str = "",
    tool_results: list[Any] | str = "",
    retrieved_docs: list[Any] | str = "",
    memory: list[Any] | str = "",
    user_message: str = "",
    output_reserve: int = 0,
    provider_counter: Callable[[str], int] | None = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    parts = {
        "system": system_instructions,
        "developer": developer_instructions,
        "conversation": conversation,
        "tool_schemas": tool_schemas,
        "tool_results": tool_results,
        "retrieval": retrieved_docs,
        "memory": memory,
        "user_message": user_message,
    }
    breakdown: dict[str, dict[str, Any]] = {}
    total_input = 0
    any_estimated = False
    method = "conservative_estimate"
    for key, val in parts.items():
        res = count_tokens(val, provider_counter=provider_counter, tokenizer=tokenizer)
        breakdown[key] = res.model_dump()
        total_input += res.tokens
        any_estimated = any_estimated or res.is_estimated
        method = res.method

    return {
        "sections": breakdown,
        "input_tokens": total_input,
        "output_reserve": max(0, int(output_reserve)),
        "total_tokens": total_input + max(0, int(output_reserve)),
        "method": method,
        "is_estimated": any_estimated,
    }
