"""Multi-Vector Retrieval architecture.

Key concepts for learning:
- Multiple searchable lenses for one document:
  - `original`: verbatim policy text.
  - `title`: section title.
  - `summary`: concise summary (`verified=False` — search index only!).
  - `hypothetical_question`: questions a user might ask (`verified=False` — search index only!).
- Fair parent-level aggregation:
  - Summing scores would unfairly favor a document with 6 questions over one
    with 2. We aggregate by **max score** (single best matching vector) OR
    **best-rank RRF** `1 / (60 + best_rank)` so representation count cannot game ranking.
- Evidence integrity:
  - Generated summaries and hypothetical questions are NEVER returned as
    authoritative policy evidence; we always resolve back to `original_content`.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Literal

import config
from rag_service.advanced_indexing.document_store import (
    MAX_CONCURRENT_CALLS,
    MAX_PARENT_CONTEXT_CHARS,
    MAX_REPRESENTATIONS_PER_DOC,
    JsonDocumentStore,
    cached_embed_documents,
    cached_embed_query,
    call_indexing_llm,
    clip_context,
    compute_context_stats,
    count_namespace_vectors,
    deterministic_point_id,
    load_knowledge_corpus,
    safe_collection_name,
    search_namespace_vectors,
    sha256_text,
    split_into_sections,
    upsert_namespace_vectors,
)

COLLECTION_NAME = safe_collection_name("multi_vector")
STORE_NAME = "multi_vector"

REPRESENTATION_TYPES = ("original", "title", "summary", "hypothetical_question")
AggregationMode = Literal["max", "rrf"]

MULTI_VEC_SYSTEM_PROMPT = (
    "You are an indexing assistant for CloudDesk customer support. "
    "Given a policy section, generate: "
    "(1) a concise 1-2 sentence summary, and "
    "(2) up to 3 realistic user questions this section answers. "
    'Return ONLY valid JSON: {"summary": "...", "questions": ["q1", "q2", "q3"]}. '
    "No Markdown fences or explanations."
)


def _generate_representations_llm(
    section: dict[str, Any],
    *,
    llm_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None = None,
) -> tuple[str, list[str], dict[str, Any]]:
    prompt = f"Section title: {section['section']}\nContent:\n{section['content'][:2500]}"
    fn = llm_fn or (lambda s, u: call_indexing_llm(s, u, temperature=0.2, max_tokens=256))
    raw, meta = fn(MULTI_VEC_SYSTEM_PROMPT, prompt)
    try:
        parsed = json.loads(raw)
        summary = str(parsed.get("summary", "")).strip()
        questions = [str(q).strip() for q in parsed.get("questions", []) if str(q).strip()][:3]
        if summary:
            return summary, questions, meta
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    # Safe extractive fallback if LLM emits invalid JSON
    first_line = section["content"].splitlines()[0][:240]
    return first_line, [f"What is the policy for {section['section']}?"], {**meta, "fallback_used": True}


def _extractive_representations(section: dict[str, Any]) -> tuple[str, list[str]]:
    first_sent = section["content"].replace("\n", " ")[:240].strip()
    questions = [
        f"What is the CloudDesk policy regarding {section['section']}?",
        f"Explain {section['section']} for {section['category']}.",
    ]
    return first_sent, questions


def index_multi_vector(
    *,
    max_representations: int = MAX_REPRESENTATIONS_PER_DOC,
    force_reindex: bool = False,
    backend: str = "qdrant",
    document_ids: list[str] | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Generate and index multiple representations linked to a common parent_id."""
    if max_representations < 1 or max_representations > MAX_REPRESENTATIONS_PER_DOC:
        raise ValueError(f"max_representations must be between 1 and {MAX_REPRESENTATIONS_PER_DOC}.")
    start = time.perf_counter()
    store = JsonDocumentStore(STORE_NAME)
    data = store.load()
    corpus = load_knowledge_corpus(document_ids)
    current_ids = {d["document_id"] for d in corpus}

    doc_versions: dict[str, str] = data["doc_versions"]
    parents: dict[str, dict[str, Any]] = data["records"]  # parent_id -> original section
    rep_cache: dict[str, dict[str, Any]] = data["cache"]
    removed_docs = set(doc_versions.keys()) - current_ids if document_ids is None else set()

    model_tag = (config.NVIDIA_MODEL or "unconfigured").strip() if use_llm else "extractive"
    config_tag = f"mv:{max_representations}:{model_tag}"

    changed_docs: list[dict[str, Any]] = []
    skipped = 0
    for doc in corpus:
        vkey = f"{doc['content_hash']}:{config_tag}"
        if not force_reindex and doc_versions.get(doc["document_id"]) == vkey:
            skipped += 1
        else:
            changed_docs.append(doc)

    remove_ids = removed_docs | {d["document_id"] for d in changed_docs}
    if remove_ids:
        parents = {pid: p for pid, p in parents.items() if p["document_id"] not in remove_ids}
        for rid in removed_docs:
            doc_versions.pop(rid, None)

    all_reps: list[dict[str, Any]] = []
    pending_sections: list[tuple[dict[str, Any], str]] = []
    llm_calls = 0
    cache_hits = 0
    sec_meta: dict[str, tuple[str, list[str]]] = {}

    sections_to_index: list[dict[str, Any]] = []
    for doc in changed_docs:
        for sec in split_into_sections(doc):
            sections_to_index.append(sec)
            parents[sec["section_id"]] = {
                "parent_id": sec["section_id"],
                "document_id": sec["document_id"],
                "filename": sec["filename"],
                "category": sec["category"],
                "section": sec["section"],
                "page_number": sec["page_number"],
                "content": sec["content"],
            }
            ckey = sha256_text(f"{sec['content_hash']}:{model_tag}")
            if ckey in rep_cache and not force_reindex:
                cache_hits += 1
                sec_meta[sec["section_id"]] = (rep_cache[ckey]["summary"], rep_cache[ckey]["questions"])
            elif not use_llm:
                s, qs = _extractive_representations(sec)
                rep_cache[ckey] = {"summary": s, "questions": qs}
                sec_meta[sec["section_id"]] = (s, qs)
            else:
                pending_sections.append((sec, ckey))

    if pending_sections:
        with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_CALLS) as pool:
            fmap = {
                pool.submit(_generate_representations_llm, sec, llm_fn=llm_fn): (sec, ckey)
                for sec, ckey in pending_sections
            }
            for fut in as_completed(fmap):
                sec, ckey = fmap[fut]
                summary, questions, _ = fut.result()
                llm_calls += 1
                rep_cache[ckey] = {"summary": summary, "questions": questions}
                sec_meta[sec["section_id"]] = (summary, questions)

    for sec in sections_to_index:
        summary, questions = sec_meta[sec["section_id"]]
        candidates: list[dict[str, Any]] = [
            {"representation_type": "original", "text": sec["content"], "verified": True},
            {"representation_type": "title", "text": sec["section"], "verified": True},
            {"representation_type": "summary", "text": summary, "verified": False},
        ]
        for q in questions:
            candidates.append({"representation_type": "hypothetical_question", "text": q, "verified": False})
        for idx, rep in enumerate(candidates[:max_representations], start=1):
            rep_text = rep["text"].strip()
            if not rep_text:
                continue
            all_reps.append(
                {
                    "rep_id": f"{sec['section_id']}-R{idx:02d}",
                    "parent_id": sec["section_id"],
                    "document_id": sec["document_id"],
                    "category": sec["category"],
                    "section": sec["section"],
                    "page_number": sec["page_number"],
                    "representation_type": rep["representation_type"],
                    "verified": rep["verified"],
                    "text": rep_text,
                }
            )

    for doc in changed_docs:
        doc_versions[doc["document_id"]] = f"{doc['content_hash']}:{config_tag}"

    embed_stats = {"cache_hits": 0, "api_embedded": 0, "api_calls": 0}
    points: list[dict[str, Any]] = []
    if all_reps:
        vectors, embed_stats = cached_embed_documents([r["text"] for r in all_reps], embed_fn=embed_fn)
        for rep, vec in zip(all_reps, vectors):
            points.append(
                {
                    "id": deterministic_point_id(COLLECTION_NAME, rep["rep_id"]),
                    "vector": vec,
                    "payload": rep,
                }
            )

    total_vectors = upsert_namespace_vectors(
        COLLECTION_NAME, points, backend=backend, remove_document_ids=remove_ids or None
    )
    data["doc_versions"] = doc_versions
    data["records"] = parents
    data["cache"] = rep_cache
    store.save(data)

    return {
        "strategy": "multi_vector",
        "collection": COLLECTION_NAME,
        "backend": backend,
        "indexed_documents": len(changed_docs),
        "skipped_documents": skipped,
        "removed_documents": len(removed_docs),
        "parents_count": len(parents),
        "representations_indexed": len(all_reps),
        "llm_calls": llm_calls,
        "cache_hits": cache_hits,
        "stored_vectors": total_vectors,
        "embedding_stats": embed_stats,
        "indexing_latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def aggregate_parent_hits(
    hits: list[dict[str, Any]],
    *,
    aggregation: AggregationMode = "max",
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Aggregate representation-level hits at the parent level WITHOUT count bias.

    - `max`: uses only the highest similarity score across a parent's matched representations.
    - `rrf`: uses best-rank `1 / (rrf_k + best_rank)` so extra questions cannot inflate score.
    """
    buckets: dict[str, dict[str, Any]] = {}
    for hit in hits:
        p = hit["payload"]
        pid = p["parent_id"]
        match_info = {
            "rep_id": p.get("rep_id"),
            "representation_type": p.get("representation_type"),
            "verified": p.get("verified", False),
            "score": hit["score"],
            "rep_rank": hit["rank"],
            "matched_text_preview": str(p.get("text", ""))[:120],
        }
        if pid not in buckets:
            buckets[pid] = {
                "parent_id": pid,
                "best_score": hit["score"],
                "best_rank": hit["rank"],
                "matched_representations": [match_info],
            }
        else:
            buckets[pid]["matched_representations"].append(match_info)
            if hit["score"] > buckets[pid]["best_score"]:
                buckets[pid]["best_score"] = hit["score"]
            if hit["rank"] < buckets[pid]["best_rank"]:
                buckets[pid]["best_rank"] = hit["rank"]

    ranked: list[dict[str, Any]] = []
    for entry in buckets.values():
        score = (
            entry["best_score"]
            if aggregation == "max"
            else round(1.0 / (rrf_k + entry["best_rank"]), 6)
        )
        ranked.append({**entry, "score": score, "aggregation": aggregation})

    ranked.sort(key=lambda r: (-r["score"], -r["best_score"], r["parent_id"]))
    return ranked


def multi_vector_search(
    query: str,
    top_k: int = 5,
    representation_types: list[str] | None = None,
    *,
    aggregation: AggregationMode = "max",
    max_parent_chars: int = MAX_PARENT_CONTEXT_CHARS,
    backend: str = "qdrant",
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Retrieve matching representations, resolve parent originals, and aggregate fairly."""
    if representation_types:
        invalid = [t for t in representation_types if t not in REPRESENTATION_TYPES]
        if invalid:
            raise ValueError(f"Unsupported representation_types: {invalid}. Allowed: {list(REPRESENTATION_TYPES)}")
    start = time.perf_counter()
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")

    parents = JsonDocumentStore(STORE_NAME).load()["records"]
    qvec = cached_embed_query(clean, embed_query_fn=embed_query_fn)
    filters = {"representation_type": representation_types} if representation_types else None
    rep_hits = search_namespace_vectors(
        COLLECTION_NAME, qvec, top_k=max(top_k * 4, 20), backend=backend, filters=filters
    )
    aggregated = aggregate_parent_hits(rep_hits, aggregation=aggregation)[:top_k]

    results: list[dict[str, Any]] = []
    for rank, agg in enumerate(aggregated, start=1):
        parent = parents.get(agg["parent_id"])
        if not parent:
            continue
        clipped, truncated = clip_context(parent["content"], max_parent_chars)
        results.append(
            {
                "rank": rank,
                "parent_id": parent["parent_id"],
                "document_id": parent["document_id"],
                "filename": parent["filename"],
                "category": parent["category"],
                "section": parent["section"],
                "page_number": parent["page_number"],
                # Always return authoritative ORIGINAL content, never summary/question:
                "content": clipped,
                "truncated": truncated,
                "authoritative_source": "original_content",
                "score": agg["score"],
                "best_rep_score": agg["best_score"],
                "aggregation": aggregation,
                "matched_representations": agg["matched_representations"],
            }
        )

    passages = [r["content"] for r in results]
    return {
        "strategy": "multi_vector",
        "query": clean,
        "aggregation": aggregation,
        "representation_types": representation_types or list(REPRESENTATION_TYPES),
        "backend": backend,
        "results": results,
        "expanded_context": "\n\n---\n\n".join(passages),
        "stored_vectors": count_namespace_vectors(COLLECTION_NAME, backend=backend),
        **compute_context_stats(passages),
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }
