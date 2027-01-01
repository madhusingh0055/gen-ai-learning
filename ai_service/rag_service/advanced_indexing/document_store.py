"""Shared JSON document store, corpus loader, caching, and vector namespace adapter.

Key concepts for learning:
- Retrieval granularity:
  - Small chunks give sharp embedding vectors (high retrieval precision).
  - Large passages give full policy conditions and exceptions (high context completeness).
  - Advanced indexing decouples *what you search* from *what you return to the LLM*.
- Safe persistence & versioning:
  - Each document carries a SHA-256 content hash. When a document changes,
    obsolete parents, children, sentences, summaries, and vectors are removed
    so stale policies never pollute retrieval.
- Vector namespaces:
  - Every indexing strategy writes to its own isolated Qdrant collection
    (e.g. `clouddesk_arch_parent_child`) or local JSON/NumPy namespace when
    explicitly running with `backend="numpy"`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from openai import APIError
from openai.types.chat import ChatCompletion

import config
from llm import get_client
from rag_service.embeddings import embed_documents, embed_text
from rag_service.ingestion.chunkers import estimate_token_count
from rag_service.ingestion.cleaner import clean_text
from rag_service.ingestion.loaders import load_document
from rag_service.ingestion.pipeline import DOCUMENT_REGISTRY, resolve_document_path
from rag_service.similarity import cosine_similarity

INDEXING_DIR = Path(__file__).resolve().parent
INDEX_STORE_DIR = INDEXING_DIR / "index_store"
EMBED_CACHE_PATH = INDEX_STORE_DIR / ".embedding_cache.json"

# Execution controls (centralized and easy to tune)
MAX_PARENT_CONTEXT_CHARS = 4000
MAX_EXPANDED_CONTEXT_CHARS = 6000
MAX_REPRESENTATIONS_PER_DOC = 8
MAX_SENTENCE_WINDOW_SIZE = 5
MAX_CONCURRENT_CALLS = 4
LLM_TIMEOUT_SECONDS = 25.0

_cache_lock = threading.RLock()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_collection_name(strategy: str) -> str:
    clean = re.sub(r"[^a-z0-9_]+", "_", strategy.strip().lower())
    return f"clouddesk_arch_{clean}"


def deterministic_point_id(namespace: str, item_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"clouddesk:{namespace}:{item_id}"))


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


class JsonDocumentStore:
    """Thread-safe JSON store for parent docs, relationships, versions, and LLM caches."""

    def __init__(self, name: str, base_dir: Path | None = None) -> None:
        self.name = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower())
        self.path = (base_dir or INDEX_STORE_DIR) / f"{self.name}.json"
        self._lock = threading.RLock()

    def _default(self) -> dict[str, Any]:
        return {
            "store_name": self.name,
            "doc_versions": {},
            "records": {},
            "relationships": {},
            "cache": {},
            "updated_at": None,
        }

    def load(self) -> dict[str, Any]:
        with self._lock:
            data = _read_json(self.path, self._default())
            if not isinstance(data, dict):
                return self._default()
            for key, val in self._default().items():
                data.setdefault(key, val)
            return data

    def save(self, data: dict[str, Any]) -> None:
        with self._lock:
            data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _atomic_write_json(self.path, data)

    def clear(self) -> None:
        with self._lock:
            self.save(self._default())


def load_knowledge_corpus(document_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Load and clean the CloudDesk knowledge corpus with SHA-256 content hashes."""
    ids = document_ids or sorted(DOCUMENT_REGISTRY.keys())
    corpus: list[dict[str, Any]] = []
    for doc_id in ids:
        path = resolve_document_path(doc_id)
        pages = load_document(path, document_id=doc_id)
        cleaned_pages: list[dict[str, Any]] = []
        full_parts: list[str] = []
        for rec in pages:
            cleaned = clean_text(rec["content"])
            if not cleaned:
                continue
            cleaned_pages.append(
                {
                    "page_number": rec.get("page_number"),
                    "content": cleaned,
                    "filename": rec.get("filename", path.name),
                    "metadata": rec.get("metadata", {}),
                }
            )
            full_parts.append(cleaned)
        full_text = "\n\n".join(full_parts)
        title = _extract_doc_title(full_text, fallback=path.stem.replace("_", " ").title())
        category = _infer_category(path.stem)
        corpus.append(
            {
                "document_id": doc_id,
                "filename": path.name,
                "title": title,
                "category": category,
                "content": full_text,
                "pages": cleaned_pages,
                "content_hash": sha256_text(full_text),
            }
        )
    return corpus


def _extract_doc_title(text: str, *, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or fallback
        if stripped:
            return stripped[:90]
    return fallback


def _infer_category(stem: str) -> str:
    lower = stem.lower()
    for key in ("refund", "billing", "subscription", "account", "troubleshoot", "technical", "product"):
        if key in lower:
            return key
    return "general"


def split_into_sections(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a cleaned document into section blocks while preserving page numbers."""
    sections: list[dict[str, Any]] = []
    heading_re = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
    section_idx = 0

    for page in doc["pages"]:
        page_num = page.get("page_number")
        current_title = doc["title"]
        current_lines: list[str] = []

        def flush() -> None:
            nonlocal section_idx
            body = "\n".join(current_lines).strip()
            if not body:
                return
            section_idx += 1
            sections.append(
                {
                    "section_id": f"{doc['document_id']}-SEC{section_idx:03d}",
                    "document_id": doc["document_id"],
                    "filename": doc["filename"],
                    "category": doc["category"],
                    "section": current_title,
                    "page_number": page_num,
                    "content": body,
                    "content_hash": sha256_text(body),
                }
            )

        for raw_line in page["content"].splitlines():
            match = heading_re.match(raw_line.strip())
            if match:
                has_body = any(
                    line.strip() and not heading_re.match(line.strip())
                    for line in current_lines
                )
                if has_body:
                    flush()
                    current_lines = [raw_line.strip()]
                else:
                    current_lines.append(raw_line.strip())
                current_title = match.group(2).strip()
            else:
                current_lines.append(raw_line)
        flush()

    if not sections and doc["content"].strip():
        sections.append(
            {
                "section_id": f"{doc['document_id']}-SEC001",
                "document_id": doc["document_id"],
                "filename": doc["filename"],
                "category": doc["category"],
                "section": doc["title"],
                "page_number": doc["pages"][0].get("page_number") if doc["pages"] else None,
                "content": doc["content"].strip(),
                "content_hash": doc["content_hash"],
            }
        )
    return sections


def get_embedding_model_id() -> str:
    return (config.NVIDIA_EMBEDDING_MODEL or "unconfigured").strip()


def _load_embed_cache() -> dict[str, Any]:
    with _cache_lock:
        data = _read_json(EMBED_CACHE_PATH, {"model": None, "vectors": {}})
        if data.get("model") != get_embedding_model_id():
            return {"model": get_embedding_model_id(), "vectors": {}}
        return data


def _save_embed_cache(cache: dict[str, Any]) -> None:
    with _cache_lock:
        _atomic_write_json(EMBED_CACHE_PATH, cache)


def cached_embed_documents(
    texts: list[str],
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    use_cache: bool = True,
) -> tuple[list[list[float]], dict[str, int]]:
    """Embed passages with SHA-256 + model caching. Returns (vectors, stats)."""
    if not texts:
        return [], {"cache_hits": 0, "api_embedded": 0, "api_calls": 0}

    fn = embed_fn or (lambda batch: embed_documents(batch, input_type="passage"))
    if not use_cache:
        vecs = fn(texts)
        return vecs, {"cache_hits": 0, "api_embedded": len(texts), "api_calls": 1}

    cache = _load_embed_cache()
    vectors_map: dict[str, list[float]] = cache["vectors"]
    keys = [f"passage:{sha256_text(t.strip())}" for t in texts]

    missing_indices: list[int] = []
    missing_texts: list[str] = []
    seen_missing: dict[str, int] = {}
    for idx, (text, key) in enumerate(zip(texts, keys)):
        if key not in vectors_map and key not in seen_missing:
            seen_missing[key] = idx
            missing_indices.append(idx)
            missing_texts.append(text.strip())

    api_calls = 0
    if missing_texts:
        generated = fn(missing_texts)
        api_calls = 1
        for idx, vec in zip(missing_indices, generated):
            vectors_map[keys[idx]] = vec
        _save_embed_cache(cache)

    return [vectors_map[k] for k in keys], {
        "cache_hits": len(texts) - len(missing_texts),
        "api_embedded": len(missing_texts),
        "api_calls": api_calls,
    }


def cached_embed_query(
    query: str,
    *,
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> list[float]:
    """Embed a query string using input_type='query' (or an injected test function)."""
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")
    if embed_query_fn is not None:
        return embed_query_fn(clean)
    return embed_text(clean, input_type="query")


def _numpy_vector_path(collection_name: str) -> Path:
    return INDEX_STORE_DIR / f"vectors_{collection_name}.json"


def upsert_namespace_vectors(
    collection_name: str,
    points: list[dict[str, Any]],
    *,
    backend: str = "qdrant",
    remove_document_ids: set[str] | None = None,
) -> int:
    """Upsert points into an isolated Qdrant collection or NumPy JSON namespace.

    Each point dict must contain: {"id": str, "vector": list[float], "payload": dict}.
    Returns total stored vector count in the namespace after upsert.
    """
    if backend not in ("qdrant", "numpy"):
        raise ValueError("backend must be 'qdrant' or 'numpy'.")

    if backend == "numpy":
        path = _numpy_vector_path(collection_name)
        existing = _read_json(path, {"collection": collection_name, "points": {}})
        store_map: dict[str, dict[str, Any]] = existing.get("points", {})
        if remove_document_ids:
            store_map = {
                pid: p
                for pid, p in store_map.items()
                if p.get("payload", {}).get("document_id") not in remove_document_ids
            }
        for pt in points:
            store_map[pt["id"]] = pt
        _atomic_write_json(path, {"collection": collection_name, "points": store_map})
        return len(store_map)

    # Qdrant persistent local mode
    from rag_service.vector_store import _import_qdrant, create_collection, get_qdrant_client

    _, models = _import_qdrant()
    client = get_qdrant_client()
    if points:
        dim = len(points[0]["vector"])
        if not client.collection_exists(collection_name):
            create_collection(collection_name, vector_size=dim)
    if remove_document_ids and client.collection_exists(collection_name):
        for doc_id in remove_document_ids:
            client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
            )
    if points and client.collection_exists(collection_name):
        qpoints = [
            models.PointStruct(id=pt["id"], vector=pt["vector"], payload=pt["payload"])
            for pt in points
        ]
        client.upsert(collection_name=collection_name, points=qpoints)
    if not client.collection_exists(collection_name):
        return 0
    return int(client.count(collection_name=collection_name, exact=True).count)


def count_namespace_vectors(collection_name: str, *, backend: str = "qdrant") -> int:
    if backend == "numpy":
        existing = _read_json(_numpy_vector_path(collection_name), {"points": {}})
        return len(existing.get("points", {}))
    from rag_service.vector_store import get_qdrant_client

    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        return 0
    return int(client.count(collection_name=collection_name, exact=True).count)


def search_namespace_vectors(
    collection_name: str,
    query_vector: list[float],
    *,
    top_k: int = 5,
    backend: str = "qdrant",
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Query an isolated vector namespace with optional exact/list metadata filters."""
    if backend not in ("qdrant", "numpy"):
        raise ValueError("backend must be 'qdrant' or 'numpy'.")

    if backend == "numpy":
        data = _read_json(_numpy_vector_path(collection_name), {"points": {}})
        points = list(data.get("points", {}).values())
        scored: list[dict[str, Any]] = []
        for pt in points:
            payload = pt.get("payload", {})
            if not _matches_filters(payload, filters):
                continue
            score = cosine_similarity(query_vector, pt["vector"])
            scored.append(
                {
                    "point_id": pt["id"],
                    "score": round(float(score), 6),
                    "payload": payload,
                }
            )
        scored.sort(key=lambda r: (-r["score"], str(r["payload"].get("chunk_id", r["point_id"]))))
        for rank, item in enumerate(scored[:top_k], start=1):
            item["rank"] = rank
        return scored[:top_k]

    from rag_service.vector_store import _import_qdrant, get_qdrant_client

    _, models = _import_qdrant()
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        raise RuntimeError(
            f"Qdrant collection '{collection_name}' is not indexed yet. Call the corresponding /index/* endpoint first."
        )
    qfilter = None
    if filters:
        conditions = []
        for key, value in filters.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                conditions.append(
                    models.FieldCondition(key=key, match=models.MatchAny(any=list(value)))
                )
            else:
                conditions.append(
                    models.FieldCondition(key=key, match=models.MatchValue(value=value))
                )
        if conditions:
            qfilter = models.Filter(must=conditions)
    res = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=qfilter,
        limit=top_k,
        with_payload=True,
    )
    out: list[dict[str, Any]] = []
    for rank, hit in enumerate(res.points, start=1):
        out.append(
            {
                "point_id": str(hit.id),
                "score": round(float(hit.score), 6),
                "payload": dict(hit.payload or {}),
                "rank": rank,
            }
        )
    return out


def _matches_filters(payload: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, value in filters.items():
        if value is None:
            continue
        actual = payload.get(key)
        if isinstance(value, (list, tuple, set)):
            if actual not in value:
                return False
        elif actual != value:
            return False
    return True


def call_indexing_llm(
    system_prompt: str,
    user_content: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 256,
) -> tuple[str, dict[str, Any]]:
    """Call NVIDIA NIM chat completions (`jiter`-free) for summaries/context/questions."""
    client = get_client().with_options(timeout=LLM_TIMEOUT_SECONDS)
    start = time.perf_counter()
    try:
        completion = client.post(
            "/chat/completions",
            body={
                "model": config.NVIDIA_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            cast_to=ChatCompletion,
        )
    except APIError as exc:
        raise RuntimeError(f"NVIDIA NIM API error during indexing: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Indexing LLM call failed: {exc}") from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    if not completion.choices or not completion.choices[0].message.content:
        raise RuntimeError("NVIDIA NIM returned an empty indexing response.")

    usage = None
    if completion.usage is not None:
        usage = {
            "prompt_tokens": completion.usage.prompt_tokens,
            "completion_tokens": completion.usage.completion_tokens,
            "total_tokens": completion.usage.total_tokens,
        }
    return completion.choices[0].message.content.strip(), {
        "latency_ms": latency_ms,
        "token_usage": usage,
    }


def clip_context(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars].rstrip() + " ...", True


def dedupe_by_hash(items: list[dict[str, Any]], content_key: str = "content") -> list[dict[str, Any]]:
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for item in items:
        norm = " ".join(str(item.get(content_key, "")).lower().split())
        digest = sha256_text(norm)
        if digest not in seen:
            seen.add(digest)
            kept.append(item)
    return kept


def compute_text_redundancy(texts: list[str]) -> float:
    """Simple lexical Jaccard redundancy across returned passages (0.0 = unique, 1.0 = identical)."""
    if len(texts) < 2:
        return 0.0
    token_sets = [set(re.findall(r"[a-z0-9]+", t.lower())) for t in texts]
    overlaps: list[float] = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            a, b = token_sets[i], token_sets[j]
            union = len(a | b)
            overlaps.append(len(a & b) / union if union else 0.0)
    return round(sum(overlaps) / max(1, len(overlaps)), 4)


def compute_context_stats(passages: list[str]) -> dict[str, Any]:
    joined = "\n\n".join(passages)
    return {
        "context_chars": len(joined),
        "context_tokens_est": estimate_token_count(joined),
        "redundancy": compute_text_redundancy(passages),
    }


def safe_mean_embedding(vectors: list[list[float]]) -> list[float]:
    arr = np.asarray(vectors, dtype=np.float64)
    return np.mean(arr, axis=0).tolist()
