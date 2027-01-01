"""Light document preprocessing preserving headings, lists, and policy conditions.

Key concepts for learning:
- Text preprocessing removes formatting noise (extra spaces, weird line breaks,
  blank paragraphs) that wastes tokens and degrades embedding clarity.
- Avoid aggressive stripping (e.g., removing punctuation, numbers, "not", or
  headings), because numbers like "30 days" and conditions like "unless" or
  "cannot" carry critical policy meaning.
"""

from __future__ import annotations

import re
from typing import Any


def clean_text(text: str) -> str:
    """Normalize line breaks, trim excess spaces, and drop empty paragraphs."""
    # Normalize Windows/Mac line endings to '\n'.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        # Collapse repeated spaces/tabs inside each line while keeping structure.
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        cleaned_lines.append(line)

    # Rejoin and collapse 3+ consecutive newlines down to one blank line.
    rejoined = "\n".join(cleaned_lines)
    rejoined = re.sub(r"\n{3,}", "\n\n", rejoined)
    return rejoined.strip()


def compare_cleaning(original: str) -> dict[str, Any]:
    """Return original vs. cleaned text stats for learning inspection."""
    cleaned = clean_text(original)
    return {
        "original_chars": len(original),
        "cleaned_chars": len(cleaned),
        "chars_removed": len(original) - len(cleaned),
        "original_preview": original[:200],
        "cleaned_preview": cleaned[:200],
        "cleaned_text": cleaned,
    }
