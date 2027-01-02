"""HTTP health probe script for CloudDesk services."""

from __future__ import annotations

import json
import sys
import urllib.request

DEFAULT_TARGETS = {
    "backend": "http://127.0.0.1:8000/health",
    "ai_api": "http://127.0.0.1:8001/health",
    "a2a_billing": "http://127.0.0.1:8101/health",
    "a2a_refund": "http://127.0.0.1:8102/health",
}


def check_targets(targets: dict[str, str] = DEFAULT_TARGETS, timeout: float = 3.0) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for name, url in targets.items():
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                results[name] = {"ok": resp.status == 200, "status_code": resp.status, "url": url}
        except Exception as exc:
            results[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "url": url}
    return results


if __name__ == "__main__":
    out = check_targets()
    print(json.dumps(out, indent=2))
    sys.exit(0 if all(v["ok"] for v in out.values()) else 1)
