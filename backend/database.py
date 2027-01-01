"""Simple JSON file storage with a process-level lock and atomic writes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

DATA_DIR = Path(__file__).resolve().parent / "data"

# Re-entrant lock so compound read-check-write operations can hold it safely.
lock = threading.RLock()


def get_file_path(collection: str) -> Path:
    """Return the JSON file path for a collection (e.g. 'customers')."""
    return DATA_DIR / f"{collection}.json"


def generate_id(prefix: str) -> str:
    """Generate a short, unique, readable identifier."""
    return f"{prefix}_{uuid4().hex[:8]}"


def current_timestamp() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_records(collection: str) -> list[dict[str, Any]]:
    """Read and return all records from a JSON collection file."""
    path = get_file_path(collection)
    with lock:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)


def write_records(collection: str, records: list[dict[str, Any]]) -> None:
    """Atomically write all records to a JSON collection file."""
    path = get_file_path(collection)
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_path = temp_file.name
                json.dump(records, temp_file, indent=2)
                temp_file.write("\n")
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.replace(temp_path, path)
        except Exception:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            raise


def filter_records(collection: str, **filters: Any) -> list[dict[str, Any]]:
    """Return records matching all non-None equality filters."""
    records = read_records(collection)
    return [
        record
        for record in records
        if all(
            record.get(key) == value
            for key, value in filters.items()
            if value is not None
        )
    ]


def get_record_by_id(collection: str, record_id: str) -> dict[str, Any] | None:
    """Return a single record by its 'id' field, or None if not found."""
    for record in read_records(collection):
        if record.get("id") == record_id:
            return record
    return None


def create_record(collection: str, record: dict[str, Any]) -> dict[str, Any]:
    """Append a new record to a collection and return it."""
    with lock:
        records = read_records(collection)
        records.append(record)
        write_records(collection, records)
        return record


def compute_request_hash(payload: dict[str, Any]) -> str:
    """Compute a canonical SHA-256 hash of a mutation request payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def find_record_by_idempotency_key(
    collection: str, idempotency_key: str
) -> dict[str, Any] | None:
    """Find a record created or updated with the given idempotency key."""
    for record in read_records(collection):
        if record.get("idempotency_key") == idempotency_key:
            return record
        history = record.get("operation_keys")
        if isinstance(history, dict) and idempotency_key in history:
            return record
    return None


def update_record(
    collection: str, record_id: str, updates: dict[str, Any]
) -> dict[str, Any] | None:
    """Update fields on a record by ID. Returns updated record or None."""
    with lock:
        records = read_records(collection)
        for index, record in enumerate(records):
            if record.get("id") == record_id:
                updated = {**record, **updates}
                records[index] = updated
                write_records(collection, records)
                return updated
        return None
