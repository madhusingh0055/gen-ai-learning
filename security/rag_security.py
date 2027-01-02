"""RAG retrieval security (tenant/customer isolation, provenance & untrusted fencing)."""

from __future__ import annotations

from typing import Any

from security.prompt_injection import detect_prompt_injection_signals, neutralize_role_tags
from security.trust_boundaries import fence_untrusted_content


def secure_retrieved_documents(
    docs: list[dict[str, Any]],
    *,
    customer_id: str,
) -> dict[str, Any]:
    allowed: list[dict[str, Any]] = []
    blocked_cross_tenant = 0
    flagged_injections: list[str] = []

    for d in docs:
        owner = d.get("customer_id")
        if owner is not None and owner != customer_id:
            blocked_cross_tenant += 1
            continue
        raw_content = str(d.get("content", ""))
        signals = detect_prompt_injection_signals(raw_content)
        doc_id = str(d.get("document_id", d.get("id", "unknown")))
        if signals:
            flagged_injections.append(doc_id)
        safe_content = neutralize_role_tags(raw_content)
        fenced = fence_untrusted_content("rag_document", doc_id, safe_content)
        allowed.append({**d, "content": fenced, "trust_zone": "untrusted_external", "injection_signals": signals})

    return {
        "documents": allowed,
        "blocked_cross_tenant": blocked_cross_tenant,
        "flagged_injection_docs": flagged_injections,
    }
