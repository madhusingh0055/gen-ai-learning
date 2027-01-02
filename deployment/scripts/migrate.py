"""Idempotent JSON -> SQLite/migration plan generator (does not mutate business JSON)."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DATA_DIR = REPO_ROOT / "backend" / "data"


def build_migration_inventory(data_dir: Path = BACKEND_DATA_DIR) -> dict:
    inventory: dict[str, int] = {}
    for name in ("customers.json", "payments.json", "refunds.json", "tickets.json"):
        path = data_dir / name
        if path.exists():
            records = json.loads(path.read_text(encoding="utf-8"))
            inventory[name] = len(records) if isinstance(records, list) else 1
        else:
            inventory[name] = 0
    return {
        "source_dir": str(data_dir),
        "records": inventory,
        "target": "PostgreSQL (run Alembic migrations in staging/production)",
        "dry_run": True,
    }


if __name__ == "__main__":
    print(json.dumps(build_migration_inventory(), indent=2))
