"""A2A remote-agent security (URL allowlist, context minimization & injection fencing)."""

from __future__ import annotations

from urllib.parse import urlparse

from security.config import TRUSTED_A2A_URLS
from security.data_protection import redact_dict
from security.prompt_injection import detect_prompt_injection_signals
from security.trust_boundaries import fence_untrusted_content


def validate_a2a_target(url: str) -> bool:
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    return f"{parsed.scheme}://{parsed.netloc}".rstrip("/") in TRUSTED_A2A_URLS


def validate_incoming_a2a_message(
    *,
    sender_url: str,
    task_owner_customer_id: str,
    claimed_customer_id: str,
    payload_text: str,
    payload_meta: dict | None = None,
) -> dict:
    if not validate_a2a_target(sender_url):
        return {"accepted": False, "reason": "untrusted_agent_url"}
    if claimed_customer_id != task_owner_customer_id:
        return {"accepted": False, "reason": "task_ownership_mismatch"}
    signals = detect_prompt_injection_signals(payload_text)
    return {
        "accepted": True,
        "fenced_message": fence_untrusted_content("a2a_message", sender_url, payload_text),
        "sanitized_meta": redact_dict(payload_meta or {}),
        "injection_signals": signals,
    }
