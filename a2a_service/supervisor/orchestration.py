"""Supervisor orchestration delegating to Billing & Refund agents over A2A."""

from __future__ import annotations

import time
import uuid
from typing import Any

from a2a_service.common.config import BILLING_AGENT_URL, REFUND_AGENT_URL
from a2a_service.common.logging import log_a2a_event
from a2a_service.common.persistence import SQLiteTaskRepository
from a2a_service.supervisor.a2a_client import CloudDeskA2AClient
from a2a_service.supervisor.discovery import card_to_summary, discover_agent_card, find_skill


class SupervisorOrchestrator:
    """Discovers specialist A2A agents, delegates tasks, and synthesizes grounded responses."""

    def __init__(
        self,
        *,
        billing_url: str = BILLING_AGENT_URL,
        refund_url: str = REFUND_AGENT_URL,
        client: CloudDeskA2AClient | None = None,
        task_repo: SQLiteTaskRepository | None = None,
        extra_allowed_urls: set[str] | None = None,
    ) -> None:
        self.billing_url = billing_url
        self.refund_url = refund_url
        self.extra_allowed_urls = extra_allowed_urls
        self.client = client or CloudDeskA2AClient(extra_allowed_urls=extra_allowed_urls)
        self.task_repo = task_repo

    async def list_discovered_agents(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for agent_id, url in (("billing", self.billing_url), ("refund", self.refund_url)):
            try:
                card = await discover_agent_card(url, extra_allowed_urls=self.extra_allowed_urls)
                info = card_to_summary(card)
                info["agent_id"] = agent_id
                info["reachable"] = True
                results.append(info)
            except Exception as exc:
                results.append(
                    {"agent_id": agent_id, "url": url, "reachable": False, "error": f"{type(exc).__name__}: {exc}"}
                )
        return results

    async def handle_request(
        self,
        message: str,
        *,
        customer_id: str | None = None,
        bearer_token: str | None = None,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        corr_id = correlation_id or uuid.uuid4().hex[:12]
        context_id = corr_id

        # 1. Discover Billing Agent & verify capability
        billing_card = await discover_agent_card(self.billing_url, extra_allowed_urls=self.extra_allowed_urls)
        if not find_skill(billing_card, tag="billing", skill_id="payment_investigation"):
            raise RuntimeError("Billing Agent Card does not advertise payment_investigation skill.")

        # 2. Delegate payment investigation over A2A
        billing_res = await self.client.send_and_collect(
            self.billing_url,
            message,
            data={"customer_id": customer_id, "correlation_id": corr_id} if customer_id else {"correlation_id": corr_id},
            context_id=context_id,
            bearer_token=bearer_token,
        )
        billing_task = billing_res.get("task") or {}
        if billing_task.get("status") == "input_required":
            return {
                "correlation_id": corr_id,
                "context_id": context_id,
                "status": "input_required",
                "response": billing_task.get("status_message") or "Please provide your customer ID or payment ID.",
                "billing_task": billing_task,
                "refund_task": None,
            }

        billing_art: dict[str, Any] = {}
        for art in billing_task.get("artifacts", []):
            if art.get("name") == "billing_investigation" and isinstance(art.get("data"), dict):
                billing_art = art["data"]
                break

        # Preserve trusted customer_id (never silently trust an unrelated ID from another agent)
        verified_cid = customer_id or billing_art.get("customer_id")
        if customer_id and billing_art.get("customer_id") not in (None, customer_id):
            raise PermissionError("Billing Agent returned mismatched customer_id; refusing cross-customer delegation.")

        # 3. Discover Refund Agent & delegate eligibility check with verified evidence
        refund_card = await discover_agent_card(self.refund_url, extra_allowed_urls=self.extra_allowed_urls)
        if not find_skill(refund_card, tag="refund", skill_id="refund_eligibility"):
            raise RuntimeError("Refund Agent Card does not advertise refund_eligibility skill.")

        refund_res = await self.client.send_and_collect(
            self.refund_url,
            f"Evaluate refund eligibility for {verified_cid}.",
            data={
                "customer_id": verified_cid,
                "duplicate_detected": bool(billing_art.get("duplicate_detected", False)),
                "payment_ids": list(billing_art.get("payment_ids", [])),
                "correlation_id": corr_id,
            },
            context_id=context_id,
            bearer_token=bearer_token,
        )
        refund_task = refund_res.get("task") or {}
        refund_art: dict[str, Any] = {}
        for art in refund_task.get("artifacts", []):
            if art.get("name") == "refund_evaluation" and isinstance(art.get("data"), dict):
                refund_art = art["data"]
                break

        # 4. Grounded final synthesis
        dup = bool(billing_art.get("duplicate_detected", False))
        pids = billing_art.get("payment_ids", [])
        if dup:
            final_text = (
                f"Billing investigation for {verified_cid} detected duplicate successful payment(s): {pids}. "
                f"Refund evaluation under {refund_art.get('policy_uri', 'policy://refunds')}: eligible for duplicate-payment refund review "
                f"(existing refunds: {refund_art.get('existing_refund_count', 0)}; human HITL approval required before any payout)."
            )
        else:
            final_text = (
                f"Billing investigation for {verified_cid} completed: {billing_art.get('note', 'no duplicates found')}. "
                f"Refund status: {refund_art.get('note', 'manual review required if needed')}."
            )

        log_a2a_event(
            correlation_id=corr_id,
            task_id=billing_task.get("task_id"),
            context_id=context_id,
            source_agent="supervisor",
            destination_agent="billing+refund",
            status="completed",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {
            "correlation_id": corr_id,
            "context_id": context_id,
            "status": "completed",
            "response": final_text,
            "billing_task": billing_task,
            "refund_task": refund_task,
            "billing_artifact": billing_art,
            "refund_artifact": refund_art,
        }
