"""SQLite-backed context offloading store with customer-level authorization."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from context_engineering.config import OFFLOAD_DB_PATH
from context_engineering.schemas import OffloadReference


class OffloadAccessError(Exception):
    """Raised when an unauthorized caller tries to read offloaded content."""


class ContextOffloadStore:
    """Stores oversized tool outputs outside the prompt (never exposes filesystem paths)."""

    def __init__(self, db_path: Path = OFFLOAD_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS offloaded_context (
                    ref_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    source TEXT NOT NULL,
                    customer_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL,
                    content TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def store(
        self,
        *,
        content: str,
        source: str,
        customer_id: str,
        ttl_seconds: float | None = 3600.0,
    ) -> OffloadReference:
        now = time.time()
        ref_id = f"ctx_{uuid.uuid4().hex[:12]}"
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        expires_at = (now + ttl_seconds) if ttl_seconds is not None else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO offloaded_context (ref_id, content_hash, source, customer_id, created_at, expires_at, content)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ref_id, content_hash, source, customer_id, now, expires_at, content),
            )
            conn.commit()
        return OffloadReference(
            ref_id=ref_id,
            content_hash=content_hash,
            source=source,
            customer_id=customer_id,
            created_at=now,
            expires_at=expires_at,
            char_length=len(content),
            preview=content[:200],
        )

    def retrieve(
        self,
        ref_id: str,
        *,
        customer_id: str,
        start: int = 0,
        end: int | None = None,
    ) -> str:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT customer_id, expires_at, content FROM offloaded_context WHERE ref_id = ?",
                (ref_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Offload reference '{ref_id}' not found.")
        owner, expires_at, content = row
        if owner != customer_id:
            raise OffloadAccessError(
                f"Customer '{customer_id}' is not authorized to read offload reference '{ref_id}'."
            )
        if expires_at is not None and float(expires_at) <= time.time():
            raise KeyError(f"Offload reference '{ref_id}' has expired.")
        slice_start = max(0, start)
        return content[slice_start:end] if end is not None else content[slice_start:]
