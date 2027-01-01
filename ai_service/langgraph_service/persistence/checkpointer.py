"""Checkpointer lifecycle helpers for InMemorySaver, SqliteSaver, and AsyncSqliteSaver.

Key concepts for learning:
- Checkpointer:
  - Saves a snapshot of graph state at every execution boundary (superstep).
- InMemorySaver vs. SqliteSaver:
  - `InMemorySaver`: lives in RAM; ultra-fast for tests/learning, wiped on restart.
  - `SqliteSaver`: persists checkpoints to a local SQLite file (`checkpoints.sqlite`)
    so conversations and interrupted workflows survive process restarts.
- `AsyncSqliteSaver`:
  - Async counterpart using `aiosqlite` for async FastAPI/LangGraph workflows.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SQLITE_DB_PATH = DATA_DIR / "checkpoints.sqlite"

_sqlite_conn: sqlite3.Connection | None = None
_sqlite_saver: Any = None
_sqlite_path: Path | None = None


def create_in_memory_checkpointer() -> InMemorySaver:
    """Create a fresh RAM-only checkpointer (lost on process restart)."""
    return InMemorySaver()


def get_sqlite_checkpointer(db_path: Path | None = None) -> Any:
    """Initialize (or reuse) a persistent SqliteSaver managed by app lifespan."""
    global _sqlite_conn, _sqlite_saver, _sqlite_path
    target = (db_path or SQLITE_DB_PATH).resolve()
    if _sqlite_saver is not None and _sqlite_path == target:
        return _sqlite_saver
    if _sqlite_conn is not None:
        close_sqlite_checkpointer()

    from langgraph.checkpoint.sqlite import SqliteSaver

    target.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False allows FastAPI threadpool access; concurrency per
    # thread_id is serialized by thread_manager.acquire_thread_lock().
    conn = sqlite3.connect(str(target), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    _sqlite_conn = conn
    _sqlite_saver = saver
    _sqlite_path = target
    return saver


def close_sqlite_checkpointer() -> None:
    """Close the shared SQLite connection cleanly during FastAPI shutdown."""
    global _sqlite_conn, _sqlite_saver, _sqlite_path
    if _sqlite_conn is not None:
        try:
            _sqlite_conn.close()
        finally:
            _sqlite_conn = None
            _sqlite_saver = None
            _sqlite_path = None


async def open_async_sqlite_checkpointer(db_path: Path | None = None):
    """Return an `AsyncSqliteSaver.from_conn_string(...)` async context manager."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    target = (db_path or SQLITE_DB_PATH).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    return AsyncSqliteSaver.from_conn_string(str(target))


def delete_thread_checkpoints(checkpointer: Any, thread_id: str) -> bool:
    """Delete checkpoints for `thread_id` using LangGraph's delete_thread API."""
    if hasattr(checkpointer, "delete_thread"):
        checkpointer.delete_thread(thread_id)
        return True
    return False
