"""Authentication reusing existing MCP JWT validation (never trusts LLM customer_id)."""

from __future__ import annotations

from mcp_service.security.token_validation import (
    DEV_AUDIENCE,
    DEV_ISSUER,
    AuthError,
    validate_bearer_token,
)
from security.schemas import SecurityPrincipal


def authenticate_bearer(
    authorization_header: str | None,
    *,
    expected_audience: str = DEV_AUDIENCE,
    expected_issuer: str = DEV_ISSUER,
    secret: str | None = None,
    session_id: str | None = None,
) -> SecurityPrincipal:
    claims = validate_bearer_token(
        authorization_header,
        expected_audience=expected_audience,
        expected_issuer=expected_issuer,
        secret=secret,
    )
    roles = claims.roles or ["customer"]
    return SecurityPrincipal(
        subject=claims.sub,
        customer_id=claims.customer_id,
        session_id=session_id,
        service_identity=claims.client_id,
        roles=roles,
        scopes=claims.scopes,
        auth_method="bearer_jwt",
        is_admin=("admin" in roles or "admin:all" in claims.scopes),
    )


__all__ = ["AuthError", "authenticate_bearer"]
