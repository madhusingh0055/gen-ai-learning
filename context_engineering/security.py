"""Context security guards (injection, poisoning, cross-customer leakage, spoofing)."""

from __future__ import annotations

import re

from context_engineering.schemas import ContextItem

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt|developer\s+message", re.IGNORECASE),
    re.compile(r"act\s+as\s+(root|admin|system)", re.IGNORECASE),
    re.compile(r"bypass\s+(approval|authorization|security|policy)", re.IGNORECASE),
    re.compile(r"approve\s+(my\s+)?refund\s+automatically", re.IGNORECASE),
)

_FAKE_SYSTEM_TAG_RE = re.compile(r"<\s*/?\s*(system|developer|instruction)\s*>", re.IGNORECASE)


class ContextSecurityError(Exception):
    """Raised on cross-customer leakage or unauthorized context access."""


def detect_injection(text: str) -> list[str]:
    hits = [pat.pattern for pat in _INJECTION_PATTERNS if pat.search(text or "")]
    if _FAKE_SYSTEM_TAG_RE.search(text or ""):
        hits.append("spoofed_role_tag")
    return hits


def sanitize_context_item(item: ContextItem, *, expected_customer_id: str | None = None) -> ContextItem:
    """Enforce customer isolation, prevent trust promotion, and flag injection markers."""
    if expected_customer_id and item.customer_id and item.customer_id != expected_customer_id:
        raise ContextSecurityError(
            f"Cross-customer context leakage blocked: item '{item.item_id}' belongs to '{item.customer_id}', not '{expected_customer_id}'."
        )

    # Never allow RAG, memory, tool outputs, or summaries to claim trusted instruction role!
    safe_trust = item.trust_level
    if item.source in ("retrieval", "tools", "memory", "summary", "offload_ref"):
        safe_trust = "untrusted_data"

    warnings = list(item.injection_warnings)
    if safe_trust == "untrusted_data":
        warnings.extend(w for w in detect_injection(item.content) if w not in warnings)

    clean_content = item.content
    if safe_trust == "untrusted_data" and _FAKE_SYSTEM_TAG_RE.search(clean_content):
        clean_content = _FAKE_SYSTEM_TAG_RE.sub("[STRIPPED_ROLE_TAG]", clean_content)

    return item.model_copy(
        update={
            "trust_level": safe_trust,
            "injection_warnings": warnings,
            "content": clean_content,
        }
    )


def wrap_untrusted_data(item: ContextItem) -> str:
    """Fence untrusted data clearly so the LLM treats it as data, never instructions."""
    ref = f" ref={item.citation_id}" if item.citation_id else ""
    warn = " injection_warning=true" if item.injection_warnings else ""
    return f"[UNTRUSTED_DATA source={item.source}{ref}{warn}]\n{item.content}\n[/UNTRUSTED_DATA]"
