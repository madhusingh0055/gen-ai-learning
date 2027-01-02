"""Payment statement parser & potential duplicate transaction detector."""

from __future__ import annotations

import re
from typing import Any

from multimodal_service.schemas import PotentialDuplicateGroup, StatementAnalysis, StatementTransaction

_TX_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})\s+([A-Za-z0-9 _.,/-]+?)\s+([A-Z]{3}|\$|₹|€)?\s*(\d+(?:\.\d{1,2})?)",
    re.MULTILINE,
)


def analyze_statement_text(
    text: str,
    *,
    backend_payments: list[dict[str, Any]] | None = None,
) -> StatementAnalysis:
    txs: list[StatementTransaction] = []
    for m in _TX_RE.finditer(text or ""):
        sym = m.group(3) or "USD"
        curr = {"$": "USD", "₹": "INR", "€": "EUR"}.get(sym, sym.upper())
        txs.append(
            StatementTransaction(
                date=m.group(1),
                description=m.group(2).strip(),
                amount=round(float(m.group(4)), 2),
                currency=curr,
            )
        )

    groups: dict[tuple[str, float, str], list[str]] = {}
    for tx in txs:
        groups.setdefault((tx.date, tx.amount, tx.currency), []).append(tx.description)

    potential_dups = [
        PotentialDuplicateGroup(
            date=d,
            amount=amt,
            count=len(descs),
            descriptions=descs,
            reason=f"{len(descs)} statement entries share identical date ({d}), amount ({amt} {curr}).",
        )
        for (d, amt, curr), descs in groups.items()
        if len(descs) > 1
    ]

    matches: list[dict[str, Any]] = []
    if backend_payments:
        for tx in txs:
            for bp in backend_payments:
                if abs(float(bp.get("amount", -1)) - tx.amount) <= 0.01 and str(bp.get("created_at", "")).startswith(tx.date):
                    matches.append({"statement_tx": tx.model_dump(), "backend_payment_id": bp.get("id"), "backend_status": bp.get("status")})

    warnings: list[str] = []
    if potential_dups:
        warnings.append("Matching amounts/dates are NOT confirmed duplicate charges without backend/processor verification.")
    return StatementAnalysis(
        transaction_count=len(txs),
        transactions=txs,
        potential_duplicates=potential_dups,
        backend_matches=matches,
        warnings=warnings,
    )
