"""Refund Agent domain logic reusing Refund MCP tools & policy resource (no real payouts)."""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from a2a_service.common.schemas import RefundEvaluationArtifact
from mcp_service.resources.policies import get_refund_policy_resource
from mcp_service.tools.refunds import get_customer_refunds, get_refund_details


class RefundAgentService:
    """Evaluates refund eligibility strictly read-only (HITL required for any refund write)."""

    def __init__(
        self,
        *,
        refunds_fn: Callable[[str], dict[str, Any]] = get_customer_refunds,
        refund_detail_fn: Callable[[str, str], dict[str, Any]] = get_refund_details,
        policy_fn: Callable[[], str] = get_refund_policy_resource,
    ) -> None:
        self._refunds_fn = refunds_fn
        self._refund_detail_fn = refund_detail_fn
        self._policy_fn = policy_fn

    async def evaluate(
        self,
        *,
        customer_id: str,
        duplicate_detected: bool = False,
        payment_ids: list[str] | None = None,
    ) -> RefundEvaluationArtifact:
        ref_res = await asyncio.to_thread(self._refunds_fn, customer_id)
        policy_text = await asyncio.to_thread(self._policy_fn)
        refunds = ref_res.get("refunds", []) if isinstance(ref_res, dict) and "error" not in ref_res else []
        refund_ids = [str(r.get("id")) for r in refunds if isinstance(r, dict) and r.get("id")]

        evidence = []
        if duplicate_detected:
            evidence.append(f"Verified duplicate charge reported for payments: {payment_ids or []}")
        if refunds:
            evidence.append(f"Found {len(refunds)} existing refund request(s): {refund_ids}")
        else:
            evidence.append("No existing refund requests on file for this customer.")
        evidence.append("Policy checked: policy://refunds (no automated payout executed).")

        eligible = bool(duplicate_detected)
        note = (
            f"Customer {customer_id} is eligible for duplicate-payment refund review under policy://refunds. "
            f"Existing refund requests: {len(refunds)}. Any refund creation requires HITL human approval."
            if eligible
            else f"No duplicate payment confirmed for {customer_id}; standard refund eligibility requires manual review. Existing refunds: {len(refunds)}."
        )
        return RefundEvaluationArtifact(
            customer_id=customer_id,
            eligible=eligible,
            existing_refund_count=len(refunds),
            refund_ids=refund_ids,
            policy_uri="policy://refunds",
            policy_summary=policy_text[:300].strip(),
            requires_human_approval=True,
            executed_financial_refund=False,
            evidence=evidence,
            note=note,
        )
