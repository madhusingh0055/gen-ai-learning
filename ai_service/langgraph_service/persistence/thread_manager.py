"""Lightweight JSON thread registry and per-thread concurrency serialization.

Security note:
- A `thread_id` is an identifier for state isolation, NOT authentication or
  authorization. Always use synthetic customer data in this learning service.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from langgraph_service.persistence.checkpointer import DATA_DIR

THREADS_PATH = DATA_DIR / "threads.json"
_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")

_registry_lock = threading.RLock()
_thread_locks: dict[str, threading.Lock] = {}


def validate_thread_id(thread_id: str) -> str:
    clean = thread_id.strip()
    if not _THREAD_ID_RE.match(clean):
        raise ValueError(
            "Invalid thread_id. Use 1-80 characters containing letters, digits, '-' or '_'."
        )
    return clean


@contextmanager
def acquire_thread_lock(thread_id: str, *, blocking: bool = True, timeout: float = 5.0) -> Iterator[None]:
    """Serialize concurrent requests targeting the same thread_id."""
    tid = validate_thread_id(thread_id)
    with _registry_lock:
        lock = _thread_locks.setdefault(tid, threading.Lock())
    acquired = lock.acquire(blocking=blocking, timeout=timeout if blocking else -1)
    if not acquired:
        raise RuntimeError(f"Thread '{tid}' is currently busy processing another request.")
    try:
        yield
    finally:
        lock.release()


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _load_registry(path: Path | None = None) -> dict[str, dict[str, Any]]:
    target = path or THREADS_PATH
    if not target.exists():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_registry(data: dict[str, dict[str, Any]], path: Path | None = None) -> None:
    target = path or THREADS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def create_thread(
    *,
    title: str = "New CloudDesk Support Thread",
    customer_id: str | None = None,
    thread_id: str | None = None,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    tid = validate_thread_id(thread_id) if thread_id else f"thread-{uuid.uuid4().hex[:12]}"
    now = _utc_now()
    record = {
        "thread_id": tid,
        "title": title.strip()[:120] or "New CloudDesk Support Thread",
        "customer_id": customer_id,
        "created_at": now,
        "updated_at": now,
    }
    with _registry_lock:
        reg = _load_registry(registry_path)
        if tid in reg:
            raise ValueError(f"Thread '{tid}' already exists.")
        reg[tid] = record
        _save_registry(reg, registry_path)
    return record


def list_threads(*, registry_path: Path | None = None) -> list[dict[str, Any]]:
    with _registry_lock:
        reg = _load_registry(registry_path)
        return sorted(reg.values(), key=lambda r: r.get("updated_at", ""), reverse=True)


def get_thread(thread_id: str, *, registry_path: Path | None = None) -> dict[str, Any] | None:
    tid = validate_thread_id(thread_id)
    with _registry_lock:
        return _load_registry(registry_path).get(tid)


def touch_thread(
    thread_id: str,
    *,
    title: str | None = None,
    customer_id: str | None = None,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    tid = validate_thread_id(thread_id)
    now = _utc_now()
    with _registry_lock:
        reg = _load_registry(registry_path)
        if tid not in reg:
            reg[tid] = {
                "thread_id": tid,
                "title": title or "CloudDesk Support Thread",
                "customer_id": customer_id,
                "created_at": now,
                "updated_at": now,
            }
        else:
            if title is not None:
                reg[tid]["title"] = title.strip()[:120]
            if customer_id is not None:
                reg[tid]["customer_id"] = customer_id
            reg[tid]["updated_at"] = now
        _save_registry(reg, registry_path)
        return reg[tid]


def delete_thread_metadata(thread_id: str, *, registry_path: Path | None = None) -> bool:
    tid = validate_thread_id(thread_id)
    with _registry_lock:
        reg = _load_registry(registry_path)
        if tid not in reg:
            return False
        del reg[tid]
        _save_registry(reg, registry_path)
        return True
