"""Progress reporting for long-running read-only MCP investigations."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Callable

from mcp_service.advanced.cancellation import CancellationToken
from mcp_service.advanced.structured_outputs import (
    InvestigationSummary,
    validate_customer_dict,
    validate_payment_dict,
    validate_refund_dict,
    validate_ticket_dict,
)
from mcp_service.config import backend_get, validate_identifier


async def _emit_progress(ctx: Any, progress: float, total: float, message: str) -> None:
    """Emit progress ONLY when the active MCP request context supports it."""
    if ctx is None:
        return
    report = getattr(ctx, "report_progress", None)
    if callable(report):
        try:
            await report(progress=progress, total=total, message=message)
        except Exception:
            # Progress notifications are best-effort and must not abort read-only work.
            pass


def _find_duplicate_payments(payments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, float], list[str]] = {}
    for p in payments:
        status = str(p.get("status", "")).lower()
        period = str(p.get("billing_period", ""))
        amt = float(p.get("amount", 0.0))
        pid = str(p.get("id", p.get("payment_id", "")))
        if status in ("succeeded", "completed") and period:
            groups.setdefault((period, amt), []).append(pid)
    return [
        {"billing_period": period, "amount": amt, "payment_ids": ids}
        for (period, amt), ids in groups.items()
        if len(ids) > 1
    ]


async def run_customer_investigation(
    customer_id: str,
    *,
    ctx: Any = None,
    correlation_id: str | None = None,
    fetcher: Callable[[str], dict[str, Any]] = backend_get,
    stage_delay_s: float = 0.0,
    cancel_token: CancellationToken | None = None,
) -> InvestigationSummary:
    """Execute the 5-stage read-only investigation with progress and cancellation."""
    cid = validate_identifier(customer_id, "customer_id")
    corr = correlation_id or uuid.uuid4().hex[:12]
    total_stages = 5
    stages_completed: list[str] = []

    customer_obj = None
    payment_objs = []
    raw_payments: list[dict[str, Any]] = []
    refund_objs = []
    ticket_objs = []
    duplicates: list[dict[str, Any]] = []

    def _is_cancelled() -> bool:
        return cancel_token is not None and cancel_token.is_cancelled()

    async def _pause() -> None:
        if stage_delay_s > 0:
            await asyncio.sleep(stage_delay_s)

    try:
        # Stage 1: customer
        if _is_cancelled():
            return InvestigationSummary(
                customer_id=cid, correlation_id=corr, status="cancelled",
                stages_completed=stages_completed,
                note="Cancelled before stage 1 (read-only operation; no business writes occurred).",
            )
        await _emit_progress(ctx, 1, total_stages, f"[{corr}] Retrieving customer {cid}")
        c_res = await asyncio.to_thread(fetcher, f"/customers/{cid}")
        if c_res.get("ok") and isinstance(c_res.get("data"), dict):
            customer_obj = validate_customer_dict(c_res["data"])
        stages_completed.append("retrieve_customer")
        await _pause()

        # Stage 2: payments
        if _is_cancelled():
            return InvestigationSummary(
                customer_id=cid, correlation_id=corr, status="partial",
                stages_completed=stages_completed, customer=customer_obj,
                note="Cancelled after stage 1; partial read-only results returned.",
            )
        await _emit_progress(ctx, 2, total_stages, f"[{corr}] Retrieving payments for {cid}")
        p_res = await asyncio.to_thread(fetcher, f"/customers/{cid}/payments")
        if p_res.get("ok") and isinstance(p_res.get("data"), list):
            raw_payments = p_res["data"]
            payment_objs = [validate_payment_dict(x) for x in raw_payments if isinstance(x, dict)]
        stages_completed.append("retrieve_payments")
        await _pause()

        # Stage 3: refunds
        if _is_cancelled():
            return InvestigationSummary(
                customer_id=cid, correlation_id=corr, status="partial",
                stages_completed=stages_completed, customer=customer_obj, payments=payment_objs,
                note="Cancelled after stage 2; partial read-only results returned.",
            )
        await _emit_progress(ctx, 3, total_stages, f"[{corr}] Retrieving refunds for {cid}")
        r_res = await asyncio.to_thread(fetcher, f"/customers/{cid}/refunds")
        if r_res.get("ok") and isinstance(r_res.get("data"), list):
            refund_objs = [validate_refund_dict(x) for x in r_res["data"] if isinstance(x, dict)]
        stages_completed.append("retrieve_refunds")
        await _pause()

        # Stage 4: tickets
        if _is_cancelled():
            return InvestigationSummary(
                customer_id=cid, correlation_id=corr, status="partial",
                stages_completed=stages_completed, customer=customer_obj,
                payments=payment_objs, refunds=refund_objs,
                note="Cancelled after stage 3; partial read-only results returned.",
            )
        await _emit_progress(ctx, 4, total_stages, f"[{corr}] Retrieving tickets for {cid}")
        t_res = await asyncio.to_thread(fetcher, f"/customers/{cid}/tickets")
        if t_res.get("ok") and isinstance(t_res.get("data"), list):
            ticket_objs = [validate_ticket_dict(x) for x in t_res["data"] if isinstance(x, dict)]
        stages_completed.append("retrieve_tickets")
        await _pause()

        # Stage 5: aggregate
        if _is_cancelled():
            return InvestigationSummary(
                customer_id=cid, correlation_id=corr, status="partial",
                stages_completed=stages_completed, customer=customer_obj,
                payments=payment_objs, refunds=refund_objs, tickets=ticket_objs,
                note="Cancelled before aggregation; partial read-only results returned.",
            )
        await _emit_progress(ctx, 5, total_stages, f"[{corr}] Aggregating findings for {cid}")
        duplicates = _find_duplicate_payments(raw_payments)
        stages_completed.append("aggregate_results")

        return InvestigationSummary(
            customer_id=cid,
            correlation_id=corr,
            status="completed",
            stages_completed=stages_completed,
            customer=customer_obj,
            payments=payment_objs,
            refunds=refund_objs,
            tickets=ticket_objs,
            duplicate_payment_groups=duplicates,
            note="Read-only investigation completed.",
        )
    except asyncio.CancelledError:
        return InvestigationSummary(
            customer_id=cid,
            correlation_id=corr,
            status="partial" if stages_completed else "cancelled",
            stages_completed=stages_completed,
            customer=customer_obj,
            payments=payment_objs,
            refunds=refund_objs,
            tickets=ticket_objs,
            note="Cancelled via asyncio task cancellation; cleanup complete. No committed actions were rolled back.",
        )
