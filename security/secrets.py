"""Safe environment secret accessor (never prints or logs credential values)."""

from __future__ import annotations

import os


def has_secret(name: str) -> bool:
    return bool(os.getenv(name, "").strip())


def redact_env_summary(keys: list[str]) -> dict[str, bool]:
    return {k: has_secret(k) for k in keys}
