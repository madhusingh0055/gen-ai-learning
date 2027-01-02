"""MCP Roots inspection and independent filesystem boundary enforcement.

Important security rule:
- Client-declared MCP roots communicate *intended scope* — they are NOT a complete
  security sandbox! The server must independently enforce allowed base directories,
  canonical path resolution, and path-traversal prevention.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from mcp_service.security.authorization import (
    AuthorizationError,
    resolve_safe_path_within_base,
    sanitize_untrusted_text,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SUPPORT_DOCS_ROOT = (REPO_ROOT / "docs" / "customer_support").resolve()


def _file_uri_to_path(uri: str) -> Path | None:
    parsed = urlparse(str(uri))
    if parsed.scheme != "file":
        return None
    raw_path = unquote(parsed.path)
    # Windows file:///D:/path -> strip leading slash before drive letter
    if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
        raw_path = raw_path[1:]
    return Path(raw_path).resolve()


async def list_declared_roots(ctx: Any) -> list[dict[str, str]]:
    """Inspect roots declared by the connected MCP client via roots/list."""
    if ctx is None:
        return []
    session = getattr(ctx, "session", None)
    if session is None:
        return []
    params = getattr(session, "client_params", None)
    caps = getattr(params, "capabilities", None) if params is not None else None
    if getattr(caps, "roots", None) is None:
        return []
    res = await session.list_roots()
    return [
        {"uri": str(r.uri), "name": getattr(r, "name", None) or ""}
        for r in (getattr(res, "roots", []) or [])
    ]


def read_scoped_support_document(
    relative_path: str,
    *,
    declared_roots: list[dict[str, str]] | None = None,
    allowed_base_dir: Path = DEFAULT_SUPPORT_DOCS_ROOT,
) -> dict[str, Any]:
    """Read a markdown/text doc strictly within allowed_base_dir (and declared roots if given)."""
    base = allowed_base_dir.resolve()
    target = resolve_safe_path_within_base(base, relative_path)

    # Independent check against declared roots if provided (intersection, never widening!).
    if declared_roots:
        allowed_by_root = False
        for entry in declared_roots:
            root_path = _file_uri_to_path(entry.get("uri", ""))
            if root_path is None:
                continue
            try:
                target.relative_to(root_path)
                allowed_by_root = True
                break
            except ValueError:
                continue
        if not allowed_by_root:
            raise AuthorizationError(
                "outside_declared_roots",
                "Requested file is outside the client-declared MCP roots.",
                403,
            )

    if not target.exists() or not target.is_file():
        return {"ok": False, "status_code": 404, "error": "Support document not found."}

    if target.suffix.lower() not in (".md", ".txt"):
        raise AuthorizationError("unsupported_file_type", "Only .md and .txt documentation files may be read.", 403)

    sanitized = sanitize_untrusted_text(target.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "relative_path": target.relative_to(base).as_posix(),
        "base_root": str(base),
        "content": sanitized["text"],
        "injection_warnings": sanitized["injection_warnings"],
        "truncated": sanitized["truncated"],
        "untrusted_data": True,
    }
