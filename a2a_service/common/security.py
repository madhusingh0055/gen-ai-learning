"""Inter-agent A2A authentication, authorization, URL allowlisting & audit helpers.

IMPORTANT:
- Agent Cards describe *claimed capabilities* — they are NOT proof of identity.
- Do NOT trust a customer_id merely because another agent supplied it.
- Production deployments must use HTTPS/TLS and external OAuth 2.1 / OIDC / mTLS.
"""

from __future__ import annotations

import os
from urllib.parse import urlparse

from fastapi import HTTPException, Request

from a2a_service.common.config import ALLOWED_AGENT_URLS
from mcp_service.security.authentication import AuthenticatedPrincipal, extract_principal_from_header
from mcp_service.security.token_validation import (
    AuthError,
    DEV_ISSUER,
    make_dev_token,
)

A2A_AUDIENCE = os.getenv("A2A_AUDIENCE", "https://clouddesk-a2a.local")


def is_url_allowlisted(url: str, *, extra_allowed: set[str] | None = None) -> bool:
    """Validate URL scheme and membership in explicit local agent allowlist."""
    parsed = urlparse(str(url).strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    normalized = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
    allowed = set(ALLOWED_AGENT_URLS)
    if extra_allowed:
        allowed |= {u.rstrip("/") for u in extra_allowed}
    return normalized in allowed


def assert_allowlisted_url(url: str, *, extra_allowed: set[str] | None = None) -> str:
    if not is_url_allowlisted(url, extra_allowed=extra_allowed):
        raise ValueError(f"Agent URL '{url}' is not in the configured A2A allowlist.")
    return url.rstrip("/") + "/"


def mint_a2a_dev_token(
    *,
    subject: str = "supervisor-agent",
    customer_id: str | None = "cust_001",
    scopes: list[str] | None = None,
    expires_in_seconds: int = 3600,
    secret: str | None = None,
) -> str:
    """Mint a local-dev bearer JWT scoped for A2A testing (NOT for production)."""
    return make_dev_token(
        subject=subject,
        customer_id=customer_id,
        scopes=scopes or ["a2a:invoke", "customer:read", "payment:read", "refund:read", "knowledge:read"],
        audience=A2A_AUDIENCE,
        issuer=DEV_ISSUER,
        expires_in_seconds=expires_in_seconds,
        secret=secret,
    )


def verify_a2a_bearer(authorization_header: str | None, *, secret: str | None = None) -> AuthenticatedPrincipal:
    """Verify an inter-agent Bearer JWT and return a trusted principal."""
    return extract_principal_from_header(
        authorization_header,
        expected_audience=A2A_AUDIENCE,
        expected_issuer=DEV_ISSUER,
        secret=secret,
    )


def enforce_customer_authz(principal: AuthenticatedPrincipal, target_customer_id: str, required_scope: str) -> None:
    """Verify scope and customer ownership from trusted principal context."""
    if not principal.is_admin and required_scope not in principal.scopes:
        raise HTTPException(status_code=403, detail=f"Missing required scope '{required_scope}'.")
    if not principal.is_admin and principal.customer_id and principal.customer_id != target_customer_id:
        raise HTTPException(
            status_code=403,
            detail="Cross-customer access denied: agent-supplied customer_id does not match authenticated principal.",
        )


def install_a2a_auth_middleware(app, *, require_auth: bool = True, secret: str | None = None) -> None:
    """Protect A2A RPC routes with Bearer JWT while leaving Agent Card discovery readable."""
    from starlette.responses import JSONResponse

    @app.middleware("http")
    async def _a2a_auth_mw(request: Request, call_next):
        # Well-known Agent Card discovery is intentionally unauthenticated metadata.
        if not require_auth or request.url.path.endswith("/.well-known/agent-card.json") or request.url.path == "/health":
            return await call_next(request)
        try:
            principal = verify_a2a_bearer(request.headers.get("Authorization"), secret=secret)
            request.state.principal = principal
        except AuthError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"error_code": exc.code, "message": exc.message},
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)
