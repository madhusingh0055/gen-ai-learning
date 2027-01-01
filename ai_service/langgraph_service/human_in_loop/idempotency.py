"""Deterministic idempotency keys and canonical argument hashing."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def compute_argument_hash(tool_name: str, arguments: dict[str, Any]) -> str:
    """Canonical SHA-256 hash binding an approval to the exact tool & arguments."""
    canonical = json.dumps(
        {"tool_name": tool_name.strip().lower(), "arguments": arguments},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_idempotency_key(action_id: str, proposal_version: int) -> str:
    """Stable operation identifier combining action_id and proposal_version."""
    return f"{action_id.strip()}-V{int(proposal_version)}"
