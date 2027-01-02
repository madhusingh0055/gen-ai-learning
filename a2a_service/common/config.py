"""Configuration and allowlisted local agent URLs for CloudDesk A2A."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "a2a_service" / "data"
TASK_DB_PATH = Path(os.getenv("A2A_TASK_DB_PATH", str(DATA_DIR / "a2a_tasks.sqlite")))

GREETING_AGENT_URL = os.getenv("A2A_GREETING_URL", "http://127.0.0.1:8100/")
BILLING_AGENT_URL = os.getenv("A2A_BILLING_URL", "http://127.0.0.1:8101/")
REFUND_AGENT_URL = os.getenv("A2A_REFUND_URL", "http://127.0.0.1:8102/")
BUSINESS_API_URL = os.getenv("BUSINESS_API_URL", "http://127.0.0.1:8000").rstrip("/")

A2A_TIMEOUT_SECONDS = float(os.getenv("A2A_TIMEOUT_SECONDS", "15.0"))

# Explicit allowlist of trusted local agent endpoints (no arbitrary internet discovery).
ALLOWED_AGENT_URLS: set[str] = {
    GREETING_AGENT_URL.rstrip("/"),
    BILLING_AGENT_URL.rstrip("/"),
    REFUND_AGENT_URL.rstrip("/"),
    "http://localhost:8100",
    "http://localhost:8101",
    "http://localhost:8102",
}
