"""Cache-friendly prompt ordering & safe customer-isolated application-level caching.

IMPORTANT:
- Never claim provider-level prompt cache hits when NVIDIA NIM does not expose or
  document caching for the configured model/endpoint!
- Never cache customer-specific responses across different customers.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any


def build_cache_friendly_layout(
    *,
    system_instructions: str,
    tool_descriptions: str,
    stable_context: str,
    dynamic_conversation: str,
    user_request: str,
    provider_supports_caching: bool = False,
) -> dict[str, Any]:
    """Order prompt blocks from most-stable prefix to most-dynamic suffix."""
    ordered = [
        ("1_stable_system", system_instructions),
        ("2_stable_tools", tool_descriptions),
        ("3_stable_context", stable_context),
        ("4_dynamic_conversation", dynamic_conversation),
        ("5_current_user_request", user_request),
    ]
    stable_prefix = "\n\n".join(text for name, text in ordered[:3] if text)
    prefix_hash = hashlib.sha256(stable_prefix.encode("utf-8")).hexdigest()[:16]
    return {
        "ordered_sections": [name for name, text in ordered if text],
        "stable_prefix_hash": prefix_hash,
        "provider_prompt_caching_supported": bool(provider_supports_caching),
        "provider_cache_hit_claimed": False,
        "note": (
            "Provider prompt caching is configured as supported (verify actual usage header)."
            if provider_supports_caching
            else "Provider prompt caching is NOT verified/claimed for this model; layout still minimizes recomputation."
        ),
    }


class SafeReadOnlyCache:
    """Tenant/customer-scoped deterministic cache (never shares customer data across users)."""

    def __init__(self, default_ttl_seconds: float = 300.0) -> None:
        self.default_ttl_seconds = default_ttl_seconds
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, Any]] = {}

    def _make_key(self, namespace: str, customer_id: str | None, key_material: str) -> str:
        # Always include customer scope in the cache key (use 'public' only for non-customer policy data).
        scope = customer_id or "public"
        raw = f"{namespace}|{scope}|{key_material}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def set(self, namespace: str, customer_id: str | None, key_material: str, value: Any, *, ttl_seconds: float | None = None) -> None:
        k = self._make_key(namespace, customer_id, key_material)
        exp = time.time() + (ttl_seconds if ttl_seconds is not None else self.default_ttl_seconds)
        with self._lock:
            self._store[k] = (exp, value)

    def get(self, namespace: str, customer_id: str | None, key_material: str) -> Any | None:
        k = self._make_key(namespace, customer_id, key_material)
        with self._lock:
            entry = self._store.get(k)
            if entry is None:
                return None
            exp, val = entry
            if exp <= time.time():
                self._store.pop(k, None)
                return None
            return val
