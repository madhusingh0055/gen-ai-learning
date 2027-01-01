"""Advanced reducers and structured error handling for concurrent LangGraph workflows.

Key concepts for learning:
- Associativity, ordering & duplicate handling:
  - Parallel workers finish in non-deterministic wall-clock order!
  - Reducers used in fan-in steps MUST be associative/commutative or sort
    deterministically so the final merged state never depends on race timing.
- Never silently drop failed workers:
  - `merge_errors` accumulates structured error entries, and `merge_by_worker_id`
    records failed worker statuses alongside successful ones.
"""

from __future__ import annotations

from typing import Any


class TransientServiceError(RuntimeError):
    """Recoverable error (network blip, rate limit, 502/503/504, timeout)."""


class PermanentConfigError(ValueError):
    """Non-recoverable error (bad credentials, invalid input, missing config)."""


def make_error_record(
    *,
    component: str,
    error_type: str,
    message: str,
    recoverable: bool,
    worker_id: str | None = None,
) -> dict[str, Any]:
    return {
        "component": component,
        "worker_id": worker_id,
        "error_type": error_type,
        "message": str(message)[:300],
        "recoverable": recoverable,
    }


def merge_list(existing: list[Any] | None, incoming: list[Any] | None) -> list[Any]:
    return list(existing or []) + list(incoming or [])


def merge_dicts(existing: dict[str, Any] | None, incoming: dict[str, Any] | None) -> dict[str, Any]:
    merged = {**(existing or {}), **(incoming or {})}
    return dict(sorted(merged.items(), key=lambda kv: str(kv[0])))


def merge_token_usage(
    existing: dict[str, int] | None,
    incoming: dict[str, int] | None,
) -> dict[str, int]:
    """Accumulate prompt, completion, and total tokens safely across parallel nodes."""
    a = existing or {}
    b = incoming or {}
    prompt = int(a.get("prompt_tokens", 0)) + int(b.get("prompt_tokens", 0))
    completion = int(a.get("completion_tokens", 0)) + int(b.get("completion_tokens", 0))
    total = int(a.get("total_tokens", 0)) + int(b.get("total_tokens", 0))
    if total == 0 and (prompt or completion):
        total = prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def merge_documents(
    existing: list[dict[str, Any]] | None,
    incoming: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Unique document reducer with deterministic conflict resolution.

    Conflict rule (independent of worker completion order):
    - Key by `chunk_id` (falling back to `document_id`).
    - Merge originating `retrievers` lists without duplicates.
    - Keep the higher `score`; break ties deterministically by smallest key.
    """
    merged: dict[str, dict[str, Any]] = {}
    for doc in [*(existing or []), *(incoming or [])]:
        key = str(doc.get("chunk_id") or doc.get("document_id") or "")
        if not key:
            continue
        retrievers = list(doc.get("retrievers") or ([doc["retriever"]] if doc.get("retriever") else []))
        if key not in merged:
            entry = {**doc}
            if retrievers:
                entry["retrievers"] = sorted(set(retrievers))
            merged[key] = entry
        else:
            prev = merged[key]
            prev_ret = set(prev.get("retrievers") or [])
            combined_ret = sorted(prev_ret | set(retrievers))
            if float(doc.get("score", 0.0)) > float(prev.get("score", 0.0)):
                winner = {**doc}
            else:
                winner = {**prev}
            if combined_ret:
                winner["retrievers"] = combined_ret
            merged[key] = winner

    # Deterministic output order regardless of parallel arrival order.
    return sorted(
        merged.values(),
        key=lambda d: (-float(d.get("score", 0.0)), str(d.get("chunk_id") or d.get("document_id") or "")),
    )


def merge_by_worker_id(
    existing: dict[str, dict[str, Any]] | None,
    incoming: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Aggregate parallel worker outputs by worker_id in sorted key order."""
    merged = {**(existing or {}), **(incoming or {})}
    return dict(sorted(merged.items(), key=lambda kv: kv[0]))


def merge_errors(
    existing: list[dict[str, Any]] | None,
    incoming: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Accumulate structured errors while removing exact duplicates deterministically."""
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for err in [*(existing or []), *(incoming or [])]:
        sig = (
            str(err.get("component", "")),
            str(err.get("worker_id") or ""),
            str(err.get("message", "")),
        )
        if sig not in seen:
            seen.add(sig)
            out.append(err)
    return out
