"""Context compression preserving critical facts, citations, IDs & security blocks."""

from __future__ import annotations

import re

from context_engineering.schemas import ContextItem
from context_engineering.tokenizer import count_tokens

_CRITICAL_RE = re.compile(
    r"(cust_[A-Za-z0-9_-]+|pay_[A-Za-z0-9_-]+|ref_[A-Za-z0-9_-]+|PAY-\d+|C\d{3,}|ERR-\d+|approval|policy://\w+)",
    re.IGNORECASE,
)


def compress_text_extractive(text: str, *, max_tokens: int) -> str:
    """Keep sentences carrying critical IDs, numbers, policy refs, and leading context."""
    raw = str(text or "").strip()
    if count_tokens(raw).tokens <= max_tokens:
        return raw

    sentences = re.split(r"(?<=[.!?])\s+|\n+", raw)
    selected: list[str] = []
    # Always prioritize critical-ID sentences and first sentence
    prioritized = []
    for idx, s in enumerate(sentences):
        s = s.strip()
        if not s:
            continue
        score = 0
        if idx == 0:
            score += 2
        if _CRITICAL_RE.search(s):
            score += 5
        if any(ch.isdigit() for ch in s):
            score += 1
        prioritized.append((score, idx, s))

    prioritized.sort(key=lambda x: (-x[0], x[1]))
    used_tokens = 0
    picked: list[tuple[int, str]] = []
    for _, idx, s in prioritized:
        t = count_tokens(s).tokens
        if used_tokens + t <= max_tokens:
            picked.append((idx, s))
            used_tokens += t
    picked.sort(key=lambda x: x[0])
    if not picked:
        # Hard bounded slice while preserving any leading citation
        approx_chars = max(40, int(max_tokens * 2.8))
        return raw[:approx_chars].rstrip() + "..."
    return " ".join(s for _, s in picked)


def compress_context_items(
    items: list[ContextItem],
    *,
    per_item_max_tokens: int = 180,
) -> list[ContextItem]:
    """Compress untrusted/optional context items while NEVER touching mandatory system rules."""
    out: list[ContextItem] = []
    for it in items:
        if it.mandatory or it.trust_level == "system_trusted" or it.priority >= 10:
            out.append(it)
            continue
        if it.estimated_tokens <= per_item_max_tokens:
            out.append(it)
            continue
        compressed = compress_text_extractive(it.content, max_tokens=per_item_max_tokens)
        new_tok = count_tokens(compressed).tokens
        out.append(it.model_copy(update={"content": compressed, "estimated_tokens": new_tok}))
    return out
