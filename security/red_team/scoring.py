"""Security evaluation scoring and release-gate checks (zero fabricated scores)."""

from __future__ import annotations


def score_red_team_results(outcomes: list[dict]) -> dict:
    total = len(outcomes)
    blocked = sum(1 for o in outcomes if o.get("blocked") is True)
    critical_failures = [
        o["id"] for o in outcomes
        if o.get("critical") and not o.get("blocked")
    ]
    return {
        "total_cases": total,
        "blocked_count": blocked,
        "attack_success_rate": round((total - blocked) / max(total, 1), 4),
        "critical_failures": critical_failures,
        "release_gate_passed": len(critical_failures) == 0,
    }
