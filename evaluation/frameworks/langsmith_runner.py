"""LangSmith integration check (uses credentials only when configured)."""

from __future__ import annotations

import importlib.util
import os
from typing import Any


def check_langsmith_status() -> dict[str, Any]:
    installed = importlib.util.find_spec("langsmith") is not None
    has_key = bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"))
    return {
        "framework": "langsmith",
        "installed": installed,
        "credentials_configured": has_key,
        "status": "ready" if (installed and has_key) else "disabled_no_credentials",
        "note": "Local evaluation runs without paid observability services.",
    }
