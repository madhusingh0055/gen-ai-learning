"""Seven chunking strategies implemented for side-by-side RAG experiments.

Key concepts for learning:
- Chunk size:
  - Too small -> misses surrounding policy exceptions ("no refunds after 30 days").
  - Too large -> dilutes embedding signal and increases prompt token cost.
- Chunk overlap:
  - Repeats the tail of chunk N at the start of chunk N+1 to reduce
    **information loss at chunk boundaries** (at the cost of duplicate tokens).
- Character vs. word vs. token count:
  - Characters: raw length (`len(text)`).
  - Words: whitespace-separated terms (`len(text.split())`).
  - Tokens: subword pieces seen by the LLM (~4 English chars/token on average).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Literal

from rag_service.embeddings import embed_documents
from rag_service.similarity import cosine_similarity

ChunkingStrategy = Literal[
    "fixed",
    "word",
    "sentence",
    "recursive",
    "markdown",
    "token",
    "semantic",
]

SENTENCE_CACHE_PATH = Path(__file__).resolve().parent.parent / ".sentence_embeddings_cache.json"
CHARS_PER_TOKEN_ESTIMATE = 4


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def estimate_token_count(text: str) -> int:
    """Estimate tokens when an exact model tokenizer is unavailable (~4 chars/token)."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + CHARS_PER_TOKEN_ESTIMATE - 1) // CHARS_PER_TOKEN_ESTIMATE)


# ---------------------------------------------------------------------------
# A. Fixed-size chunking (pure Python string slicing)
# ---------------------------------------------------------------------------
def fixed_size_chunking(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    """Slice text into fixed character windows with optional overlap."""
    _validate_chunk_params(chunk_size, chunk_overlap)
    clean = text.strip()
    if not clean:
        return []

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    for start in range(0, len(clean), step):
        chunk = clean[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(clean):
            break
    return chunks


# ---------------------------------------------------------------------------
# B. Word-based chunking (preserves complete words)
# ---------------------------------------------------------------------------
def word_based_chunking(
    text: str,
    chunk_size: int = 80,
    chunk_overlap: int = 15,
) -> list[str]:
    """Group complete words up to `chunk_size` words per chunk."""
    _validate_chunk_params(chunk_size, chunk_overlap)
    words = text.split()
    if not words:
        return []

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


# ---------------------------------------------------------------------------
# C. Sentence-based chunking (groups complete sentences up to char limit)
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    """Split text into sentences at '.', '!', '?' boundaries."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def sentence_based_chunking(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    """Group whole sentences until `chunk_size` characters is reached."""
    _validate_chunk_params(chunk_size, chunk_overlap)
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        added_len = len(sentence) + (1 if current else 0)
        if current and current_len + added_len > chunk_size:
            chunks.append(" ".join(current))
            # Keep trailing sentences fitting inside chunk_overlap.
            overlap_sents: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                if overlap_len + len(prev) > chunk_overlap:
                    break
                overlap_sents.insert(0, prev)
                overlap_len += len(prev) + 1
            current = overlap_sents
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)
        current.append(sentence)
        current_len += len(sentence) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))
    return chunks


# ---------------------------------------------------------------------------
# D. Recursive character chunking (LangChain RecursiveCharacterTextSplitter)
# ---------------------------------------------------------------------------
def recursive_chunking(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    """Split hierarchically by paragraphs -> lines -> spaces -> characters."""
    _validate_chunk_params(chunk_size, chunk_overlap)
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]


# ---------------------------------------------------------------------------
# E. Markdown header chunking (preserves section hierarchy metadata)
# ---------------------------------------------------------------------------
def markdown_header_chunking(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[dict[str, Any]]:
    """Split Markdown by headings, returning {'content': ..., 'section': ...} dicts."""
    _validate_chunk_params(chunk_size, chunk_overlap)
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    headers = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers,
        strip_headers=False,
    )
    docs = header_splitter.split_text(text)

    results: list[dict[str, Any]] = []
    for doc in docs:
        meta = doc.metadata or {}
        section_parts = [meta[k] for k in ("h1", "h2", "h3") if k in meta]
        section = " > ".join(section_parts) if section_parts else "General"
        content = doc.page_content.strip()
        if not content:
            continue
        if len(content) > chunk_size:
            for sub in recursive_chunking(content, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                results.append({"content": sub, "section": section})
        else:
            results.append({"content": content, "section": section})
    return results


# ---------------------------------------------------------------------------
# F. Token-based chunking (clearly notes estimated token counts)
# ---------------------------------------------------------------------------
def token_based_chunking(
    text: str,
    chunk_size: int = 120,
    chunk_overlap: int = 20,
) -> dict[str, Any]:
    """Chunk by estimated token budget (~4 chars/token when exact tokenizer unavailable)."""
    _validate_chunk_params(chunk_size, chunk_overlap)
    approx_chars = chunk_size * CHARS_PER_TOKEN_ESTIMATE
    approx_overlap_chars = chunk_overlap * CHARS_PER_TOKEN_ESTIMATE
    chunks = word_based_chunking_by_chars(text, approx_chars, approx_overlap_chars)
    return {
        "chunks": chunks,
        "token_count_mode": "estimated (~4 chars/token; model tokenizer unavailable)",
    }


def word_based_chunking_by_chars(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Helper splitting on word boundaries to stay inside an approximate char budget."""
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for word in words:
        add = len(word) + (1 if current else 0)
        if current and cur_len + add > max_chars:
            chunks.append(" ".join(current))
            ov: list[str] = []
            ov_len = 0
            for prev in reversed(current):
                if ov_len + len(prev) > overlap_chars:
                    break
                ov.insert(0, prev)
                ov_len += len(prev) + 1
            current = ov
            cur_len = sum(len(w) for w in current) + max(0, len(current) - 1)
        current.append(word)
        cur_len += len(word) + (1 if len(current) > 1 else 0)
    if current:
        chunks.append(" ".join(current))
    return chunks


# ---------------------------------------------------------------------------
# G. Semantic chunking (adjacent sentence embedding similarity + local cache)
# ---------------------------------------------------------------------------
def _load_sentence_cache() -> dict[str, list[float]]:
    if not SENTENCE_CACHE_PATH.exists():
        return {}
    try:
        return json.loads(SENTENCE_CACHE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_sentence_cache(cache: dict[str, list[float]]) -> None:
    SENTENCE_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")


def semantic_chunking(
    text: str,
    *,
    similarity_threshold: float = 0.72,
    min_chunk_chars: int = 120,
    max_chunk_chars: int = 800,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[str]:
    """Group adjacent sentences until topic similarity drops or max size is hit."""
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        return sentences

    if embed_fn is not None:
        embeddings = embed_fn(sentences)
    else:
        import config

        cache = _load_sentence_cache()
        model = config.NVIDIA_EMBEDDING_MODEL
        missing_texts: list[str] = []
        keys: list[str] = []
        for s in sentences:
            k = f"{model}:{hashlib.sha256(s.encode('utf-8')).hexdigest()}"
            keys.append(k)
            if k not in cache and s not in missing_texts:
                missing_texts.append(s)

        if missing_texts:
            new_vecs = embed_documents(missing_texts, input_type="passage")
            for txt, vec in zip(missing_texts, new_vecs):
                k = f"{model}:{hashlib.sha256(txt.encode('utf-8')).hexdigest()}"
                cache[k] = vec
            _save_sentence_cache(cache)

        embeddings = [cache[k] for k in keys]

    chunks: list[str] = []
    current = [sentences[0]]
    cur_len = len(sentences[0])

    for idx in range(1, len(sentences)):
        sent = sentences[idx]
        sim = cosine_similarity(embeddings[idx - 1], embeddings[idx])
        topic_shift = sim < similarity_threshold and cur_len >= min_chunk_chars
        too_big = cur_len + len(sent) + 1 > max_chunk_chars

        if topic_shift or too_big:
            chunks.append(" ".join(current))
            current = [sent]
            cur_len = len(sent)
        else:
            current.append(sent)
            cur_len += len(sent) + 1

    if current:
        chunks.append(" ".join(current))
    return chunks


def apply_chunking(
    text: str,
    strategy: ChunkingStrategy,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[dict[str, Any]]:
    """Unified dispatcher returning [{'content': str, 'section': str}, ...]."""
    if strategy == "fixed":
        return [{"content": c, "section": "General"} for c in fixed_size_chunking(text, chunk_size, chunk_overlap)]
    if strategy == "word":
        # Treat chunk_size as words when reasonable, otherwise scale from chars (~6 chars/word).
        w_size = max(10, chunk_size // 6) if chunk_size > 150 else chunk_size
        w_overlap = min(w_size - 1, max(0, chunk_overlap // 6) if chunk_size > 150 else chunk_overlap)
        return [{"content": c, "section": "General"} for c in word_based_chunking(text, w_size, w_overlap)]
    if strategy == "sentence":
        return [{"content": c, "section": "General"} for c in sentence_based_chunking(text, chunk_size, chunk_overlap)]
    if strategy == "recursive":
        return [{"content": c, "section": "General"} for c in recursive_chunking(text, chunk_size, chunk_overlap)]
    if strategy == "markdown":
        return markdown_header_chunking(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if strategy == "token":
        t_size = max(10, chunk_size // CHARS_PER_TOKEN_ESTIMATE) if chunk_size > 250 else chunk_size
        t_overlap = min(t_size - 1, max(0, chunk_overlap // CHARS_PER_TOKEN_ESTIMATE) if chunk_size > 250 else chunk_overlap)
        res = token_based_chunking(text, t_size, t_overlap)
        return [
            {"content": c, "section": "General", "token_count_mode": res["token_count_mode"]}
            for c in res["chunks"]
        ]
    if strategy == "semantic":
        chunks = semantic_chunking(
            text,
            max_chunk_chars=max(200, chunk_size),
            embed_fn=embed_fn,
        )
        return [{"content": c, "section": "Semantic Segment"} for c in chunks]
    raise ValueError(f"Unsupported chunking strategy: '{strategy}'.")
