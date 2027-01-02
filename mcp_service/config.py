"""Configuration and safe HTTPX helper for CloudDesk MCP Service.

Security rules:
- Localhost-only default transport for development.
- Log strictly to stderr so STDIO transport stays clean for JSON-RPC frames.
- Never log secrets or API keys.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from typing import Any

import httpx

BUSINESS_API_URL = os.getenv("BUSINESS_API_URL", "http://127.0.0.1:8000").rstrip("/")
MCP_HTTP_HOST = os.getenv("MCP_HTTP_HOST", "127.0.0.1")
MCP_HTTP_PORT = int(os.getenv("MCP_HTTP_PORT", "8002"))
HTTP_TIMEOUT_SECONDS = float(os.getenv("MCP_HTTP_TIMEOUT_SECONDS", "10.0"))
MCP_BACKEND_AUTH_TOKEN = os.getenv("MCP_BACKEND_AUTH_TOKEN", "")

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("clouddesk_mcp")


def validate_identifier(value: str, label: str = "id") -> str:
    clean = str(value).strip()
    if not _SAFE_ID_RE.match(clean):
        raise ValueError(
            f"Invalid {label}: use 1-64 characters containing letters, digits, '-' or '_'."
        )
    return clean


def _build_headers(extra_headers: dict[str, str] | None = None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if MCP_BACKEND_AUTH_TOKEN:
        headers["Authorization"] = f"Bearer {MCP_BACKEND_AUTH_TOKEN}"
    if extra_headers:
        headers.update(extra_headers)
    return headers


def backend_get(
    path: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = HTTP_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Call a read-only CloudDesk FastAPI backend endpoint with sanitized errors."""
    url = f"{BUSINESS_API_URL}{path}"
    own = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        resp = http.get(url, headers=_build_headers())
        if resp.status_code == 404:
            return {"ok": False, "status_code": 404, "error": "Requested record was not found."}
        if resp.status_code >= 400:
            return {"ok": False, "status_code": resp.status_code, "error": f"Backend returned HTTP {resp.status_code}."}
        data = resp.json()
        if not isinstance(data, (dict, list)):
            return {"ok": False, "status_code": resp.status_code, "error": "Invalid JSON structure returned by backend."}
        return {"ok": True, "status_code": resp.status_code, "data": data}
    except httpx.TimeoutException:
        return {"ok": False, "status_code": 504, "error": "Business backend request timed out."}
    except httpx.ConnectError:
        return {"ok": False, "status_code": 503, "error": "Business backend is unavailable."}
    except ValueError:
        return {"ok": False, "status_code": 502, "error": "Invalid JSON response from business backend."}
    except Exception as exc:
        logger.warning("Unexpected backend error on %s: %s", path, type(exc).__name__)
        return {"ok": False, "status_code": 502, "error": "Unexpected error calling business backend."}
    finally:
        if own:
            http.close()
