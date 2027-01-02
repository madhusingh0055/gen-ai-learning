"""Retrieval context optimization (deduplication, MMR-style diversity, compression & citations)."""

from __future__ import annotations

import re
from typing import Any

from context_engineering.context_compressor import compress_text_extractive
from context_engineering.tokenizer import count_tokens

_WORD_RE = re.compile(r"[A-Za-z0-9_-]{2,}")


def _jaccard(a: str, b: str) -> float:
    sa = {m.group(0).lower() for m in _WORD_RE.finditer(a)}
    sb = {m.group(0).lower() for m in _WORD_RE.finditer(b)}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def optimize_retrieved_docs(
    docs: list[dict[str, Any]],
    *,
    query: str,
    top_k: int = 3,
    mode: str = "compressed",  # naive | reranked | compressed
    similarity_threshold: float = 0.85,
    per_doc_max_tokens: int = 120,
) -> dict[str, Any]:
    """Compare naive vs reranked vs compressed retrieval while preserving citations."""
    before_tokens = sum(count_tokens(d.get("content", "")).tokens for d in docs)

    if mode == "naive":
        selected = list(docs[:top_k])
    else:
        # Score by lexical relevance + existing retrieval score
        q_set = {m.group(0).lower() for m in _WORD_RE.finditer(query or "")}
        scored = []
        for d in docs:
            content = str(d.get("content", ""))
            d_set = {m.group(0).lower() for m in _WORD_RE.finditer(content)}
            lex = len(q_set & d_set) / max(len(q_set), 1)
            base_score = float(d.get("score", 0.5))
            scored.append((0.6 * lex + 0.4 * base_score, d))
        scored.sort(key=lambda x: x[0], reverse=True)

        # Deduplicate + simple MMR diversity
        selected = []
        seen_ids: set[str] = set()
        for _, cand in scored:
            cid = str(cand.get("document_id", cand.get("id", "")))
            if cid and cid in seen_ids:
                continue
            text = str(cand.get("content", ""))
            if any(_jaccard(text, str(s.get("content", ""))) >= similarity_threshold for s in selected):
                continue
            selected.append(cand)
            if cid:
                seen_ids.add(cid)
            if len(selected) >= top_k:
                break

    if mode == "compressed":
        compressed_docs = []
        for d in selected:
            new_text = compress_text_extractive(str(d.get("content", "")), max_tokens=per_doc_max_tokens)
            compressed_docs.append({**d, "content": new_text, "compressed": True})
        selected = compressed_docs

    after_tokens = sum(count_tokens(d.get("content", "")).tokens for d in selected)
    citations = [str(d.get("document_id", d.get("id", ""))) for d in selected if d.get("document_id") or d.get("id")]
    return {
        "mode": mode,
        "documents": selected,
        "citations": citations,
        "tokens_before": before_tokens,
        "tokens_after": after_tokens,
        "tokens_saved": max(0, before_tokens - after_tokens),
    }
