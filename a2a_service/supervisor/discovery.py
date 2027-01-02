"""Official A2A Agent Card discovery client (allowlisted URLs only)."""

from __future__ import annotations

from typing import Any

import httpx
from a2a.client.card_resolver import A2ACardResolver
from a2a.types import AgentCard

from a2a_service.common.config import A2A_TIMEOUT_SECONDS
from a2a_service.common.security import assert_allowlisted_url


def card_to_summary(card: AgentCard) -> dict[str, Any]:
    return {
        "name": card.name,
        "description": card.description,
        "version": card.version,
        "streaming": bool(card.capabilities.streaming),
        "push_notifications": bool(card.capabilities.push_notifications),
        "interfaces": [
            {
                "url": iface.url,
                "protocol_binding": iface.protocol_binding,
                "protocol_version": iface.protocol_version,
            }
            for iface in card.supported_interfaces
        ],
        "skills": [
            {
                "id": s.id,
                "name": s.name,
                "description": s.description,
                "tags": list(s.tags),
            }
            for s in card.skills
        ],
    }


def find_skill(card: AgentCard, *, tag: str | None = None, skill_id: str | None = None) -> bool:
    for s in card.skills:
        if skill_id and s.id == skill_id:
            return True
        if tag and tag in s.tags:
            return True
    return False


async def discover_agent_card(
    base_url: str,
    *,
    timeout: float = A2A_TIMEOUT_SECONDS,
    extra_allowed_urls: set[str] | None = None,
    httpx_client: httpx.AsyncClient | None = None,
) -> AgentCard:
    """Resolve and validate an Agent Card from an explicitly allowlisted URL."""
    safe_url = assert_allowlisted_url(base_url, extra_allowed=extra_allowed_urls)
    own = httpx_client is None
    client = httpx_client or httpx.AsyncClient(timeout=timeout)
    try:
        resolver = A2ACardResolver(httpx_client=client, base_url=safe_url)
        return await resolver.get_agent_card()
    finally:
        if own:
            await client.aclose()
