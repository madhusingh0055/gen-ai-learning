"""Simple tokenizer preserving technical identifiers (e.g., ERR-401, PAY-102, C001).

Key concepts for learning:
- Vocabulary & bag of words:
  - Vocabulary = unique terms across the corpus.
  - Bag of words ignores word order and represents a document by term counts.
- Preprocessing trade-offs:
  - Lowercasing merges "Refund" and "refund".
  - Stop-word removal drops high-frequency filler ("the", "is").
  - Simple stemming merges simple inflections ("payments" -> "payment").
  - Preserving hyphens/underscores keeps codes like `err-401`, `pay-102`,
    `cust_001`, and `v4.2.1` intact instead of splitting them apart!
"""

from __future__ import annotations

import math
import re
from collections import Counter

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "may", "of", "on", "or", "that",
    "the", "this", "to", "was", "were", "will", "with",
}

# Preserves identifiers like ERR-401, PAY-102, cust_001, and versions like v4.2.1.
_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*(?:\.[0-9]+)*")


def simple_stem(token: str) -> str:
    """Tiny educational suffix stripper (never touches hyphen/digit identifiers)."""
    if any(ch.isdigit() or ch in "-_" for ch in token) or len(token) <= 4:
        return token
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(
    text: str,
    *,
    remove_stopwords: bool = True,
    use_stemming: bool = False,
) -> list[str]:
    """Tokenize text into normalized lowercase terms preserving codes/IDs."""
    raw_tokens = [m.group(0).lower() for m in _TOKEN_PATTERN.finditer(text)]
    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOP_WORDS:
            continue
        if use_stemming:
            tok = simple_stem(tok)
        tokens.append(tok)
    return tokens


def term_frequencies(tokens: list[str]) -> dict[str, int]:
    """Count raw term frequencies inside a token list."""
    return dict(Counter(tokens))


def term_frequency_variants(
    term: str,
    tokens: list[str],
    *,
    k1: float = 1.5,
) -> dict[str, float]:
    """Demonstrate raw, normalized, logarithmic, and saturated TF.

    Why saturation matters: repeating a word 50 times does not make a document
    50x more relevant than mentioning it 5 times.
    """
    t = term.lower()
    raw = sum(1 for tok in tokens if tok == t)
    doc_len = len(tokens)
    normalized = raw / doc_len if doc_len > 0 else 0.0
    logarithmic = (1.0 + math.log(raw)) if raw > 0 else 0.0
    saturated = (raw * (k1 + 1.0)) / (raw + k1) if raw > 0 else 0.0
    return {
        "raw": float(raw),
        "normalized": round(normalized, 6),
        "logarithmic": round(logarithmic, 6),
        "saturated": round(saturated, 6),
    }


def build_vocabulary(tokenized_docs: dict[str, list[str]]) -> list[str]:
    """Return sorted unique terms across all documents."""
    vocab: set[str] = set()
    for tokens in tokenized_docs.values():
        vocab.update(tokens)
    return sorted(vocab)
