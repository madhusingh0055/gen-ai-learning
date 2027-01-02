"""Optional PostgreSQL-compatible repository interface (JSON remains local default)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BusinessRepository(ABC):
    """Repository contract implemented by JSON local store and optional PostgreSQL store."""

    @abstractmethod
    def get_customer(self, customer_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def list_payments(self, customer_id: str) -> list[dict[str, Any]]: ...

    @abstractmethod
    def list_refunds(self, customer_id: str) -> list[dict[str, Any]]: ...

    @abstractmethod
    def list_tickets(self, customer_id: str) -> list[dict[str, Any]]: ...


class JsonBusinessRepository(BusinessRepository):
    """Read-only wrapper over existing backend/data/*.json (local dev default)."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    def _load(self, name: str) -> list[dict[str, Any]]:
        path = self.data_dir / name
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def get_customer(self, customer_id: str) -> dict[str, Any] | None:
        return next((c for c in self._load("customers.json") if c.get("id") == customer_id), None)

    def list_payments(self, customer_id: str) -> list[dict[str, Any]]:
        return [p for p in self._load("payments.json") if p.get("customer_id") == customer_id]

    def list_refunds(self, customer_id: str) -> list[dict[str, Any]]:
        return [r for r in self._load("refunds.json") if r.get("customer_id") == customer_id]

    def list_tickets(self, customer_id: str) -> list[dict[str, Any]]:
        return [t for t in self._load("tickets.json") if t.get("customer_id") == customer_id]


class PostgresBusinessRepository(BusinessRepository):
    """Optional PostgreSQL adapter placeholder (requires DATABASE_URL + psycopg/asyncpg)."""

    def __init__(self, database_url: str) -> None:
        if not database_url.startswith(("postgresql://", "postgres://")):
            raise ValueError("PostgresBusinessRepository requires a postgresql:// DATABASE_URL.")
        self.database_url = database_url

    def _not_connected(self) -> None:
        raise RuntimeError(
            "PostgreSQL driver/connection is not initialized in local JSON mode. "
            "Apply deployment/persistence/schema.sql and wire psycopg in staging/production."
        )

    def get_customer(self, customer_id: str) -> dict[str, Any] | None:
        self._not_connected()
        return None

    def list_payments(self, customer_id: str) -> list[dict[str, Any]]:
        self._not_connected()
        return []

    def list_refunds(self, customer_id: str) -> list[dict[str, Any]]:
        self._not_connected()
        return []

    def list_tickets(self, customer_id: str) -> list[dict[str, Any]]:
        self._not_connected()
        return []
