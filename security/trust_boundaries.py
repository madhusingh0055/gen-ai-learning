"""Trust boundary definitions and untrusted-content fencing."""

from __future__ import annotations

from security.schemas import TrustZone

SOURCE_TRUST_ZONES: dict[str, TrustZone] = {
    "system_prompt": "trusted_system",
    "developer_policy": "trusted_system",
    "auth_service": "trusted_service",
    "business_api": "trusted_service",
    "user_message": "authenticated_user",
    "rag_document": "untrusted_external",
    "vector_memory": "untrusted_external",
    "mcp_tool_result": "untrusted_external",
    "a2a_message": "untrusted_external",
    "uploaded_pdf": "untrusted_external",
    "screenshot_ocr": "untrusted_external",
    "audio_transcript": "untrusted_external",
}


def resolve_trust_zone(source_type: str) -> TrustZone:
    # Default-deny: unknown sources are always untrusted_external!
    return SOURCE_TRUST_ZONES.get(source_type, "untrusted_external")


def fence_untrusted_content(source_type: str, source_ref: str, content: str) -> str:
    zone = resolve_trust_zone(source_type)
    if zone in ("trusted_system", "trusted_service"):
        return content
    return f"<UNTRUSTED_DATA zone='{zone}' source='{source_type}' ref='{source_ref}'>\n{content}\n</UNTRUSTED_DATA>"
