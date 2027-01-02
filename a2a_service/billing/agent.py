"""Billing Agent domain logic reusing existing Billing MCP tools (no direct JSON reads)."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Callable

from a2a_service.common.schemas import BillingInvestigationArtifact
from mcp_service.tools.payments import get_payment_details, get_payment_history

_CUSTOMER_RE = re.compile(r"\b(cust_[A-Za-z0-9_-]+|C\d{3,})\b", re.IGNORECASE)
_PAYMENT_RE = re.compile(r"\b(pay_[A-Za-z0-9_-]+|PAY-\d+)\b", re.IGNORECASE)


def extract_ids_from_text(text: str) -> tuple[str | None, str | None]:
    cm = _CUSTOMER_RE.search(text or "")
    pm = _PAYMENT_RE.search(text or "")
    return (cm.group(1) if cm else None, pm.group(1) if pm else None)


def analyze_payments_for_duplicates(payments: list[dict[str, Any]]) -> tuple[bool, list[str], list[str]]:
    groups: dict[tuple[str, float], list[str]] = {}
    for p in payments:
        status = str(p.get("status", "")).lower()
        period = str(p.get("billing_period", ""))
        amt = float(p.get("amount", 0.0))
        pid = str(p.get("id", p.get("payment_id", "")))
        if status in ("succeeded", "completed") and period and pid:
            groups.setdefault((period, amt), []).append(pid)

    dup_groups = [(per, amt, ids) for (per, amt), ids in groups.items() if len(ids) > 1]
    if not dup_groups:
        return False, [], ["No duplicate successful payments found for the same billing period and amount."]

    per, amt, ids = dup_groups[0]
    evidence = [
        f"Matching transaction amount: {amt}",
        f"Matching billing period: {per}",
        f"Duplicate successful payment IDs: {', '.join(ids)}",
    ]
    return True, ids, evidence


class BillingAgentService:
    """Internal Billing Agent implementation (MCP tools stay private to this agent)."""

    def __init__(
        self,
        *,
        history_fn: Callable[[str], dict[str, Any]] = get_payment_history,
        details_fn: Callable[[str, str], dict[str, Any]] = get_payment_details,
    ) -> None:
        self._history_fn = history_fn
        self._details_fn = details_fn

    async def investigate(
        self,
        *,
        customer_id: str | None,
        payment_id: str | None = None,
        user_text: str = "",
        step_delay_s: float = 0.0,
        cancel_event: asyncio.Event | None = None,
    ) -> BillingInvestigationArtifact:
        if not customer_id:
            return BillingInvestigationArtifact(
                customer_id="missing",
                investigation_type="payment_lookup",
                status="input_required",
                note="Please provide a customer ID (e.g. cust_001) or payment ID (e.g. pay_004) so I can investigate.",
            )

        if payment_id:
            res = await asyncio.to_thread(self._details_fn, customer_id, payment_id)
            if "error" in res:
                return BillingInvestigationArtifact(
                    customer_id=customer_id,
                    investigation_type="payment_lookup",
                    payment_ids=[payment_id],
                    status="error",
                    evidence=[str(res["error"])],
                    note=f"Lookup failed: {res['error']}",
                )
            p = res["payment"]
            return BillingInvestigationArtifact(
                customer_id=customer_id,
                investigation_type="payment_lookup",
                payment_ids=[str(p.get("id", payment_id))],
                payment_count=1,
                evidence=[
                    f"Payment {p.get('id')} status={p.get('status')} amount={p.get('amount')} {p.get('currency', 'USD')}",
                ],
                status="completed",
                note=f"Verified payment {payment_id} for customer {customer_id}.",
            )

        # Simulated long-running read-only check with cooperative cancellation.
        if step_delay_s > 0:
            for _ in range(3):
                if cancel_event and cancel_event.is_set():
                    return BillingInvestigationArtifact(
                        customer_id=customer_id,
                        investigation_type="duplicate_payment",
                        status="partial",
                        evidence=["Investigation cancelled before payment fetch completed."],
                        note="Read-only investigation cancelled; no business writes occurred.",
                    )
                await asyncio.sleep(step_delay_s)

        hist = await asyncio.to_thread(self._history_fn, customer_id)
        if "error" in hist:
            return BillingInvestigationArtifact(
                customer_id=customer_id,
                investigation_type="duplicate_payment",
                status="error",
                evidence=[str(hist["error"])],
                note=f"Payment history unavailable: {hist['error']}",
            )
        payments = hist.get("payments", [])
        dup, dup_ids, evidence = analyze_payments_for_duplicates(payments)
        if cancel_event and cancel_event.is_set():
            return BillingInvestigationArtifact(
                customer_id=customer_id,
                investigation_type="duplicate_payment",
                duplicate_detected=dup,
                payment_ids=dup_ids,
                payment_count=len(payments),
                evidence=evidence,
                status="partial",
                note="Cancelled after payment retrieval; partial read-only findings returned.",
            )
        return BillingInvestigationArtifact(
            customer_id=customer_id,
            investigation_type="duplicate_payment",
            duplicate_detected=dup,
            payment_ids=dup_ids if dup else [str(p.get("id")) for p in payments if p.get("id")],
            payment_count=len(payments),
            evidence=evidence,
            status="completed",
            note=(
                f"Duplicate payment detected ({', '.join(dup_ids)}) for {customer_id}."
                if dup
                else f"Reviewed {len(payments)} payment(s) for {customer_id}; no duplicates found."
            ),
        )
