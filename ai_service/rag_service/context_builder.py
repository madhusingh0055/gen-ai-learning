"""Format retrieved documents into a bounded context string with source IDs.

Key concepts for learning:
- Context window management:
  - LLMs have a maximum context window shared by instructions, retrieved docs,
    the question, and the generated answer.
- Character-based limit vs. token-based limit:
  - Here we use a simple `max_chars` limit (roughly ~4 English characters per
    token, so 3000 chars ~ 750 tokens).
  - Real production systems count exact tokens using the model's tokenizer
    because punctuation, numbers, code, and non-English text change the ratio.
- Source attribution:
  - Including `[Source: D001]` headers makes it easy for the LLM to cite the
    exact document ID supporting each claim.
"""

from __future__ import annotations

from typing import Any

DEFAULT_MAX_CONTEXT_CHARS = 3000


def build_context(
    documents: list[dict[str, Any]],
    *,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> tuple[str, list[dict[str, Any]]]:
    """Convert retrieved docs into formatted context respecting `max_chars`.

    Returns:
        (formatted_context_string, included_documents)
    """
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1.")
    if not documents:
        return "", []

    blocks: list[str] = []
    included: list[dict[str, Any]] = []
    used_chars = 0

    for doc in documents:
        doc_id = doc.get("document_id", doc.get("id", ""))
        title = doc.get("title", "")
        content = doc.get("content", "")
        block = (
            f"[Source: {doc_id}]\n"
            f"Title: {title}\n"
            f"Content: {content}"
        )
        separator_len = 2 if blocks else 0
        if used_chars + separator_len + len(block) > max_chars:
            # Stop cleanly rather than chopping a policy document mid-sentence.
            break
        blocks.append(block)
        included.append(doc)
        used_chars += separator_len + len(block)

    return "\n\n".join(blocks), included
