"""SQLite durable persistence for unified capstone conversations, tasks & traces."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from capstone.schemas import UnifiedTaskRecord

DEFAULT_CAPSTONE_DB = Path(__file__).resolve().parent / "data" / "capstone.sqlite"


class CapstoneStore:
    def __init__(self, db_path: Path = DEFAULT_CAPSTONE_DB) -> None:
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
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    messages_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    request_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def append_message(self, conversation_id: str, customer_id: str, role: str, content: str) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT customer_id, messages_json FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if row is not None and row[0] != customer_id:
                raise PermissionError("Cross-customer conversation access denied.")
            msgs = json.loads(row[1]) if row else []
            msgs.append({"role": role, "content": content, "ts": now})
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, customer_id, messages_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET messages_json = excluded.messages_json, updated_at = excluded.updated_at
                """,
                (conversation_id, customer_id, json.dumps(msgs), now),
            )
            conn.commit()
            return msgs

    def list_conversations(self, customer_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT conversation_id, messages_json, updated_at FROM conversations WHERE customer_id = ? ORDER BY updated_at DESC",
                (customer_id,),
            ).fetchall()
        return [
            {"conversation_id": r[0], "message_count": len(json.loads(r[1])), "updated_at": r[2]}
            for r in rows
        ]

    def get_conversation(self, conversation_id: str, customer_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT customer_id, messages_json, updated_at FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        if row is None:
            return None
        if row[0] != customer_id:
            raise PermissionError("Cross-customer conversation access denied.")
        return {"conversation_id": conversation_id, "customer_id": row[0], "messages": json.loads(row[1]), "updated_at": row[2]}

    def save_task(self, task: UnifiedTaskRecord) -> UnifiedTaskRecord:
        task.updated_at = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (task_id, customer_id, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET payload_json = excluded.payload_json, updated_at = excluded.updated_at
                """,
                (task.task_id, task.customer_id, task.model_dump_json(), task.updated_at),
            )
            conn.commit()
        return task

    def get_task(self, task_id: str, customer_id: str, *, is_admin: bool = False) -> UnifiedTaskRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT customer_id, payload_json FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        if not is_admin and row[0] != customer_id:
            raise PermissionError("Cross-customer task access denied.")
        return UnifiedTaskRecord.model_validate_json(row[1])

    def save_trace(self, request_id: str, customer_id: str, trace: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO traces (request_id, customer_id, trace_json, created_at) VALUES (?, ?, ?, ?)",
                (request_id, customer_id, json.dumps(trace, default=str), time.time()),
            )
            conn.commit()

    def get_trace(self, request_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT trace_json FROM traces WHERE request_id = ?", (request_id,)).fetchone()
        return json.loads(row[0]) if row else None
