"""MCP Streamable HTTP authentication helpers using official SDK TokenVerifier.

OAuth 2.1 roles in MCP:
- Authorization Server: authenticates users and issues scoped access tokens (external in prod).
- Resource Server (this MCP server): validates bearer tokens, audience, expiry, and scopes.
- Protected Resource Metadata: tells clients which authorization server and scopes apply.
"""

from __future__ import annotations

from typing import Any

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from pydantic import BaseModel, Field

from mcp_service.security.token_validation import (
    DEV_AUDIENCE,
    DEV_ISSUER,
    AuthError,
    validate_bearer_token,
)


class AuthenticatedPrincipal(BaseModel):
    """Trusted authenticated identity derived from verified token or local STDIO context."""

    subject: str = Field(min_length=1)
    client_id: str = Field(default="local-stdio")
    customer_id: str | None = None
    scopes: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    auth_method: str = Field(default="bearer_jwt")
    is_admin: bool = False


class LocalDevTokenVerifier(TokenVerifier):
    """Official MCP SDK TokenVerifier backed by our local development JWT fixture."""

    def __init__(
        self,
        *,
        expected_audience: str = DEV_AUDIENCE,
        expected_issuer: str = DEV_ISSUER,
        secret: str | None = None,
    ) -> None:
        self.expected_audience = expected_audience
        self.expected_issuer = expected_issuer
        self.secret = secret

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            claims = validate_bearer_token(
                token,
                expected_audience=self.expected_audience,
                expected_issuer=self.expected_issuer,
                secret=self.secret,
            )
        except AuthError:
            return None
        return AccessToken(
            token=token,
            client_id=claims.client_id,
            scopes=claims.scopes,
            expires_at=claims.exp,
            resource=claims.aud,
            subject=claims.sub,
            claims={
                "customer_id": claims.customer_id,
                "roles": claims.roles,
                "iss": claims.iss,
            },
        )


def build_auth_settings(
    resource_server_url: str = DEV_AUDIENCE,
    issuer_url: str = DEV_ISSUER,
    required_scopes: list[str] | None = None,
) -> AuthSettings:
    """Build official FastMCP AuthSettings for Streamable HTTP protected resource mode."""
    return AuthSettings(
        issuer_url=issuer_url,
        resource_server_url=resource_server_url,
        required_scopes=required_scopes,
        validate_token_resource=True,
    )


def build_protected_resource_metadata(
    resource_url: str = DEV_AUDIENCE,
    issuer_url: str = DEV_ISSUER,
    scopes_supported: list[str] | None = None,
) -> dict[str, Any]:
    """Return RFC 9728-style protected resource metadata descriptor for learning/debugging."""
    return {
        "resource": resource_url,
        "authorization_servers": [issuer_url],
        "bearer_methods_supported": ["header"],
        "scopes_supported": scopes_supported or [
            "customer:read",
            "payment:read",
            "refund:read",
            "refund:write",
            "knowledge:read",
            "admin:all",
        ],
        "note": "Local development fixture only. Production deployments must use HTTPS and a real OAuth 2.1 Authorization Server.",
    }


def extract_principal_from_header(
    authorization_header: str | None,
    *,
    expected_audience: str = DEV_AUDIENCE,
    expected_issuer: str = DEV_ISSUER,
    secret: str | None = None,
) -> AuthenticatedPrincipal:
    """Authenticate an HTTP Authorization header into a trusted principal."""
    claims = validate_bearer_token(
        authorization_header,
        expected_audience=expected_audience,
        expected_issuer=expected_issuer,
        secret=secret,
    )
    return AuthenticatedPrincipal(
        subject=claims.sub,
        client_id=claims.client_id,
        customer_id=claims.customer_id,
        scopes=claims.scopes,
        roles=claims.roles,
        auth_method="bearer_jwt",
        is_admin=("admin:all" in claims.scopes or "admin" in claims.roles),
    )


def make_local_stdio_principal(
    *,
    customer_id: str | None = "cust_001",
    scopes: list[str] | None = None,
) -> AuthenticatedPrincipal:
    """Explicit trusted principal for local STDIO OS-process boundary demonstrations."""
    return AuthenticatedPrincipal(
        subject="local-stdio-process",
        client_id="stdio-local",
        customer_id=customer_id,
        scopes=scopes if scopes is not None else [
            "customer:read",
            "payment:read",
            "refund:read",
            "knowledge:read",
        ],
        roles=["local_developer"],
        auth_method="stdio_os_process",
        is_admin=False,
    )
