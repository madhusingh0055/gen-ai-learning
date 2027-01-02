"""Smoke test verifying health & deployment readiness config."""

from __future__ import annotations

import json
import sys

from deployment.config import load_and_validate_settings
from deployment.scripts.migrate import build_migration_inventory


def run_smoke() -> dict:
    settings = load_and_validate_settings()
    inv = build_migration_inventory()
    return {
        "ok": True,
        "app_env": settings.app_env,
        "business_api_url": settings.business_api_url,
        "inventory": inv["records"],
    }


if __name__ == "__main__":
    try:
        print(json.dumps(run_smoke(), indent=2))
    except Exception as exc:
        print(f"Smoke test failed: {exc}", file=sys.stderr)
        sys.exit(1)
