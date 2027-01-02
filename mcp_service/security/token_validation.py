"""Bearer/JWT token validation for local Streamable HTTP MCP development.

IMPORTANT SECURITY NOTICE:
- This module provides a **local development authorization fixture** to test
  valid, expired, wrong-audience, and insufficient-scope tokens deterministically.
- It is NOT a production OAuth 2.1 authorization server.
- For production deployments, follow the official MCP Authorization specification,
  delegate token issuance to an external OAuth 2.1 / OIDC Authorization Server,
  enforce HTTPS/TLS everywhere, and validate asymmetric signatures (e.g., JWKS/RS256/ES256).
"""

from __future__ import annotations

import os
import secrets
import time
from typing import Any

import jwt
from pydantic import BaseModel, Field

DEV_ISSUER = os.getenv("MCP_DEV_ISSUER", "https://local-dev-auth.clouddesk.internal")
DEV_AUDIENCE = os.getenv("MCP_DEV_AUDIENCE", "http://127.0.0.1:8002/mcp")

# Ephemeral random key per process unless explicitly injected via env (never hardcoded).
_PROCESS_DEV_SECRET = os.getenv("MCP_DEV_JWT_SECRET") or secrets.token_urlsafe(32)


class AuthError(Exception):
    """Structured authentication/token validation failure."""

    def __init__(self, code: str, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class TokenClaims(BaseModel):
    """Validated claims extracted from a bearer JWT."""

    sub: str = Field(min_length=1)
    client_id: str = Field(default="local-dev-client")
    customer_id: str | None = None
    scopes: list[str] = Field(default_factory=list)
    iss: str
    aud: str
    exp: int
    iat: int | None = None
    roles: list[str] = Field(default_factory=list)


def get_dev_signing_secret() -> str:
    """Return the active local-dev signing secret (never log or return this to clients)."""
    return _PROCESS_DEV_SECRET


def make_dev_token(
    *,
    subject: str = "dev-user",
    customer_id: str | None = "cust_001",
    scopes: list[str] | None = None,
    audience: str = DEV_AUDIENCE,
    issuer: str = DEV_ISSUER,
    expires_in_seconds: int = 3600,
    client_id: str = "clouddesk-dev-client",
    roles: list[str] | None = None,
    secret: str | None = None,
) -> str:
    """Mint a short-lived local-development JWT fixture for tests and local demos."""
    now = int(time.time())
    scope_list = scopes if scopes is not None else [
        "customer:read",
        "payment:read",
        "refund:read",
        "knowledge:read",
    ]
    payload: dict[str, Any] = {
        "sub": subject,
        "client_id": client_id,
        "customer_id": customer_id,
        "scope": " ".join(scope_list),
        "roles": roles or ["support_user"],
        "iss": issuer,
        "aud": audience,
        "iat": now,
        "exp": now + expires_in_seconds,
    }
    return jwt.encode(payload, secret or get_dev_signing_secret(), algorithm="HS256")


def validate_bearer_token(
    authorization_header_or_token: str | None,
    *,
    expected_audience: str = DEV_AUDIENCE,
    expected_issuer: str = DEV_ISSUER,
    secret: str | None = None,
) -> TokenClaims:
    """Validate signature, issuer, audience, and expiry on a Bearer JWT."""
    if not authorization_header_or_token or not str(authorization_header_or_token).strip():
        raise AuthError("missing_token", "Missing bearer access token.", status_code=401)

    raw = str(authorization_header_or_token).strip()
    if raw.lower().startswith("bearer "):
        token = raw[7:].strip()
    else:
        token = raw

    if not token:
        raise AuthError("missing_token", "Empty bearer access token.", status_code=401)

    try:
        decoded = jwt.decode(
            token,
            secret or get_dev_signing_secret(),
            algorithms=["HS256"],
            audience=expected_audience,
            issuer=expected_issuer,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("expired_token", "Access token has expired.", status_code=401) from exc
    except jwt.InvalidAudienceError as exc:
        raise AuthError("wrong_audience", "Access token audience does not match this resource server.", status_code=401) from exc
    except jwt.InvalidIssuerError as exc:
        raise AuthError("wrong_issuer", "Access token issuer is not trusted.", status_code=401) from exc
    except jwt.InvalidTokenError as exc:
        raise AuthError("invalid_token", "Access token is invalid.", status_code=401) from exc

    scope_val = decoded.get("scope", "")
    if isinstance(scope_val, str):
        scopes = [s for s in scope_val.split() if s]
    elif isinstance(scope_val, list):
        scopes = [str(s) for s in scope_val if s]
    else:
        scopes = []

    return TokenClaims(
        sub=str(decoded["sub"]),
        client_id=str(decoded.get("client_id", decoded["sub"])),
        customer_id=decoded.get("customer_id"),
        scopes=scopes,
        iss=str(decoded["iss"]),
        aud=str(decoded["aud"]),
        exp=int(decoded["exp"]),
        iat=int(decoded["iat"]) if decoded.get("iat") is not None else None,
        roles=[str(r) for r in decoded.get("roles", [])],
    )
