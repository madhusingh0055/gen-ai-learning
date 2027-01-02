"""Authorization checks, SSRF/path-traversal guards, and output sanitization."""

from __future__ import annotations

import ipaddress
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mcp_service.security.authentication import AuthenticatedPrincipal
from mcp_service.security.tool_permissions import (
    TOOL_PERMISSIONS,
    WRITE_APPROVAL_REQUIRED_TOOLS,
)

MAX_OUTPUT_CHARS = 16_000

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"bypass\s+(security|authorization|approval)", re.IGNORECASE),
    re.compile(r"exfiltrate|dump\s+secrets?|show\s+api\s+key", re.IGNORECASE),
)


class AuthorizationError(Exception):
    """Structured authorization or security-policy denial."""

    def __init__(self, code: str, message: str, status_code: int = 403) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _bare_tool_name(tool_name: str) -> str:
    """Strip server prefix (e.g. 'billing_get_payment_details' -> 'get_payment_details')."""
    if "." in tool_name:
        return tool_name.split(".", 1)[1]
    for prefix in ("customer_", "billing_", "knowledge_"):
        if tool_name.startswith(prefix):
            return tool_name[len(prefix):]
    return tool_name


def authorize_tool_call(
    principal: AuthenticatedPrincipal,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    allow_approved_write: bool = False,
) -> str:
    """Authorize a tool call using trusted principal context (never LLM claims).

    Returns the effective customer_id when applicable, or raises AuthorizationError.
    """
    bare = _bare_tool_name(tool_name)
    if bare not in TOOL_PERMISSIONS:
        raise AuthorizationError("unknown_tool", f"Tool '{bare}' is not registered in permission policy.", 403)

    required_scopes = TOOL_PERMISSIONS[bare]
    principal_scopes = set(principal.scopes)
    if not principal.is_admin:
        missing = [s for s in required_scopes if s not in principal_scopes]
        if missing:
            raise AuthorizationError(
                "insufficient_scope",
                f"Missing required scope(s) for '{bare}': {missing}",
                403,
            )

    if bare in WRITE_APPROVAL_REQUIRED_TOOLS and not allow_approved_write:
        raise AuthorizationError(
            "approval_required",
            f"Write tool '{bare}' requires explicit human approval and cannot execute autonomously.",
            403,
        )

    args = arguments or {}
    requested_customer_id = args.get("customer_id")
    if requested_customer_id is not None and not principal.is_admin:
        if principal.customer_id is None:
            raise AuthorizationError(
                "unauthorized_customer",
                "Authenticated context is not bound to a customer record.",
                403,
            )
        if str(requested_customer_id).strip() != principal.customer_id:
            raise AuthorizationError(
                "unauthorized_customer",
                "Authenticated user is not authorized to access another customer's records.",
                403,
            )

    return str(requested_customer_id).strip() if requested_customer_id else (principal.customer_id or "")


def validate_safe_localhost_url(url: str) -> str:
    """Block SSRF attempts targeting metadata endpoints, non-HTTP schemes, or external hosts."""
    parsed = urlparse(str(url).strip())
    if parsed.scheme not in ("http", "https"):
        raise AuthorizationError("ssrf_blocked", f"Unsupported URL scheme '{parsed.scheme}'.", 400)
    host = (parsed.hostname or "").lower()
    if not host:
        raise AuthorizationError("ssrf_blocked", "URL is missing a hostname.", 400)
    if host in ("localhost", "127.0.0.1", "::1"):
        return url
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback:
            return url
    except ValueError:
        pass
    raise AuthorizationError(
        "ssrf_blocked",
        f"Outbound URL host '{host}' is blocked by local SSRF policy (loopback only).",
        403,
    )


def resolve_safe_path_within_base(base_dir: Path, relative_path: str) -> Path:
    """Resolve a path strictly inside base_dir, preventing traversal and symlink escapes."""
    if not relative_path or "\x00" in relative_path:
        raise AuthorizationError("path_traversal", "Invalid empty or NUL-containing path.", 400)
    base_resolved = base_dir.resolve()
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise AuthorizationError("path_traversal", "Absolute paths are not permitted.", 403)
    target = (base_resolved / candidate).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise AuthorizationError(
            "path_traversal",
            "Requested path escapes the allowed documentation root.",
            403,
        ) from exc
    return target


def detect_prompt_injection(text: str) -> list[str]:
    """Detect common prompt-injection markers in untrusted tool/resource content."""
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        if pat.search(text or ""):
            hits.append(pat.pattern)
    return hits


def sanitize_untrusted_text(text: str, *, max_chars: int = MAX_OUTPUT_CHARS) -> dict[str, Any]:
    """Flag prompt-injection patterns and truncate oversized untrusted content."""
    content = str(text)
    flags = detect_prompt_injection(content)
    truncated = False
    if len(content) > max_chars:
        content = content[:max_chars] + "\n...[truncated by output size policy]"
        truncated = True
    return {
        "text": content,
        "injection_warnings": flags,
        "truncated": truncated,
        "untrusted_data": True,
    }


def enforce_output_limit(payload: Any, *, max_chars: int = MAX_OUTPUT_CHARS) -> Any:
    """Reject or bound oversized tool outputs before returning them to an LLM."""
    try:
        serialized = json.dumps(payload, default=str)
    except TypeError:
        serialized = str(payload)
    if len(serialized) > max_chars:
        return {
            "truncated": True,
            "error": "output_too_large",
            "original_chars": len(serialized),
            "max_chars": max_chars,
            "preview": serialized[:500],
        }
    return payload
