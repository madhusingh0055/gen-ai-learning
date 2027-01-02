"""SQLite persistence for durable local A2A task state.

Note:
- Keeps the existing JSON business database completely unchanged.
- Production multi-instance deployments require stronger shared transactional
  persistence (e.g., managed relational DB) than a single local SQLite file.
- Never stores credentials, bearer tokens, or unnecessary sensitive PII.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from a2a_service.common.config import TASK_DB_PATH
from a2a_service.common.schemas import PersistedA2ATask


class SQLiteTaskRepository:
    def __init__(self, db_path: Path = TASK_DB_PATH) -> None:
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
                CREATE TABLE IF NOT EXISTS a2a_tasks (
                    task_id TEXT PRIMARY KEY,
                    context_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    input_ref TEXT NOT NULL DEFAULT '',
                    artifacts_json TEXT NOT NULL DEFAULT '[]',
                    error_info TEXT
                )
                """
            )
            conn.commit()

    def upsert(
        self,
        *,
        task_id: str,
        context_id: str,
        agent_id: str,
        status: str,
        input_ref: str = "",
        artifacts: list[dict[str, Any]] | None = None,
        error_info: str | None = None,
    ) -> PersistedA2ATask:
        now = time.time()
        art_json = json.dumps(artifacts or [], default=str)
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT created_at FROM a2a_tasks WHERE task_id = ?", (task_id,)).fetchone()
            created = float(existing[0]) if existing else now
            conn.execute(
                """
                INSERT INTO a2a_tasks
                    (task_id, context_id, agent_id, status, created_at, updated_at, input_ref, artifacts_json, error_info)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    artifacts_json = excluded.artifacts_json,
                    error_info = excluded.error_info
                """,
                (task_id, context_id, agent_id, status, created, now, input_ref[:300], art_json, error_info),
            )
            conn.commit()
        return PersistedA2ATask(
            task_id=task_id,
            context_id=context_id,
            agent_id=agent_id,
            status=status,
            created_at=created,
            updated_at=now,
            input_ref=input_ref[:300],
            artifacts=artifacts or [],
            error_info=error_info,
        )

    def get(self, task_id: str) -> PersistedA2ATask | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT task_id, context_id, agent_id, status, created_at, updated_at, input_ref, artifacts_json, error_info FROM a2a_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if not row:
            return None
        return PersistedA2ATask(
            task_id=row[0],
            context_id=row[1],
            agent_id=row[2],
            status=row[3],
            created_at=float(row[4]),
            updated_at=float(row[5]),
            input_ref=row[6],
            artifacts=json.loads(row[7] or "[]"),
            error_info=row[8],
        )

    def list_by_context(self, context_id: str) -> list[PersistedA2ATask]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT task_id, context_id, agent_id, status, created_at, updated_at, input_ref, artifacts_json, error_info FROM a2a_tasks WHERE context_id = ? ORDER BY created_at ASC",
                (context_id,),
            ).fetchall()
        return [
            PersistedA2ATask(
                task_id=r[0],
                context_id=r[1],
                agent_id=r[2],
                status=r[3],
                created_at=float(r[4]),
                updated_at=float(r[5]),
                input_ref=r[6],
                artifacts=json.loads(r[7] or "[]"),
                error_info=r[8],
            )
            for r in rows
        ]
