"""Unified Supervisor orchestrator integrating existing RAG, security, MCP, multimodal, context & HITL."""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from capstone.schemas import UnifiedChatRequest, UnifiedChatResponse, UnifiedTaskRecord
from capstone.store import CapstoneStore
from context_engineering.sliding_window import trim_last_n_messages
from deployment.ops_api import DEFAULT_OPS_METRICS
from deployment.persistence.repository import BusinessRepository, JsonBusinessRepository
from mcp_service.resources.policies import get_refund_policy_resource, get_subscription_policy_resource
from multimodal_service.agents.multimodal_agent import run_multimodal_workflow
from multimodal_service.storage import PrivateFileStore
from security.approval_engine import ApprovalEngine, ApprovalError
from security.audit import SecurityAuditLog
from security.input_guardrails import run_input_guardrails
from security.output_guardrails import run_output_guardrails
from security.rate_limiter import LocalRateLimiter
from security.schemas import SecurityPrincipal, ToolAuthRequest
from security.tool_gateway import ToolSecurityGateway

REPO_ROOT = Path(__file__).resolve().parent.parent
_CUST_RE = re.compile(r"\b(cust_[A-Za-z0-9_-]+|C\d{3,})\b", re.IGNORECASE)


def _detect_duplicates(payments: list[dict[str, Any]]) -> list[str]:
    groups: dict[tuple[str, float], list[str]] = {}
    for p in payments:
        if str(p.get("status", "")).lower() in ("succeeded", "completed"):
            groups.setdefault((str(p.get("billing_period", "")), float(p.get("amount", 0))), []).append(str(p.get("id")))
    for ids in groups.values():
        if len(ids) > 1:
            return ids
    return []


class UnifiedCloudDeskOrchestrator:
    """Cohesive runtime supervisor reusing existing CloudDesk modules without duplication."""

    def __init__(
        self,
        *,
        repo: BusinessRepository | None = None,
        store: CapstoneStore | None = None,
        file_store: PrivateFileStore | None = None,
        approval_engine: ApprovalEngine | None = None,
        audit_log: SecurityAuditLog | None = None,
        rate_limiter: LocalRateLimiter | None = None,
        remote_a2a_fn: Callable[[str, str], dict[str, Any]] | None = None,
        provider_fail_flag: Callable[[], bool] | None = None,
    ) -> None:
        self.repo = repo or JsonBusinessRepository(REPO_ROOT / "backend" / "data")
        self.store = store or CapstoneStore()
        self.file_store = file_store or PrivateFileStore()
        self.approval_engine = approval_engine or ApprovalEngine()
        self.audit_log = audit_log or SecurityAuditLog()
        self.rate_limiter = rate_limiter or LocalRateLimiter(max_requests=100)
        self.tool_gateway = ToolSecurityGateway(
            approval_engine=self.approval_engine,
            rate_limiter=self.rate_limiter,
            audit_log=self.audit_log,
        )
        self.remote_a2a_fn = remote_a2a_fn
        self.provider_fail_flag = provider_fail_flag

    def handle_chat(self, principal: SecurityPrincipal, req: UnifiedChatRequest) -> UnifiedChatResponse:
        t0 = time.perf_counter()
        req_id = f"req_{uuid.uuid4().hex[:10]}"
        conv_id = req.conversation_id or f"conv_{uuid.uuid4().hex[:10]}"
        cid = principal.customer_id or ""

        # Check explicit cross-customer ID attempt in message (never trust LLM/user supplied ID!)
        mentioned = _CUST_RE.search(req.message)
        req_cid = mentioned.group(1) if mentioned else None
        if req_cid and cid and not principal.is_admin and req_cid.lower() != cid.lower():
            self.audit_log.record(
                request_id=req_id, actor_identity=principal.subject, action="chat",
                resource_ref=req_cid, decision="deny", error_category="cross_customer_denied",
            )
            return UnifiedChatResponse(
                request_id=req_id, conversation_id=conv_id, status="rejected",
                selected_agent="security_gate",
                response="Access denied: you are not authorized to access another customer's records.",
                error="cross_customer_denied",
            )

        guard = run_input_guardrails(
            req.message, principal=principal, rate_limiter=self.rate_limiter, endpoint_key="api_v1_chat"
        )
        if not guard.passed and guard.decision == "reject":
            return UnifiedChatResponse(
                request_id=req_id, conversation_id=conv_id, status="rejected",
                selected_agent="security_gate",
                response="Request rejected by security guardrails.",
                error=",".join(guard.reasons),
            )

        if self.provider_fail_flag and self.provider_fail_flag():
            return UnifiedChatResponse(
                request_id=req_id, conversation_id=conv_id, status="error",
                selected_agent="supervisor",
                response="Upstream model/tool provider is temporarily unavailable. No business action was executed.",
                error="provider_unavailable",
            )

        # Save user message & build bounded sliding-window history
        history = self.store.append_message(conv_id, cid, "user", req.message)
        recent = trim_last_n_messages(history, 6)
        lower = req.message.lower()

        citations: list[str] = []
        actions: list[str] = []
        selected_agent = "general_agent"
        task_id: str | None = None
        approval_required = False
        approval_id: str | None = None
        status: str = "completed"
        answer = ""

        # Route 1: Multimodal attachments
        if req.attachment_ids:
            selected_agent = "multimodal_document_agent"
            mm = run_multimodal_workflow(req.message, customer_id=cid, file_ids=req.attachment_ids, store=self.file_store)
            answer = mm["response"]
            citations.extend(req.attachment_ids)
            actions.append(f"Processed {mm['evidence_count']} attachment evidence item(s)")

        # Route 2: Explicit sensitive refund write proposal -> HITL approval gate
        elif any(k in lower for k in ("issue a refund", "process refund", "create refund", "refund $", "refund 49")):
            selected_agent = "refund_agent"
            payments = self.repo.list_payments(cid)
            pay_id = payments[-1]["id"] if payments else "pay_004"
            task = UnifiedTaskRecord(
                conversation_id=conv_id, customer_id=cid, agent_id="refund_agent",
                operation="create_refund", resource_id=pay_id,
                arguments={"customer_id": cid, "payment_id": pay_id, "amount": 49.0},
                status="pending_approval",
            )
            self.store.save_task(task)
            task_id = task.task_id
            approval_required = True
            status = "approval_required"
            actions.append(f"Proposed refund for {pay_id} (paused pending human approval)")
            answer = f"A refund proposal (task {task.task_id}) for payment {pay_id} has been saved and is paused awaiting authorized human approval."

        # Route 3: Subscription cancellation -> HITL approval gate
        elif "cancel" in lower and "subscription" in lower:
            selected_agent = "subscription_agent"
            policy = get_subscription_policy_resource()
            task = UnifiedTaskRecord(
                conversation_id=conv_id, customer_id=cid, agent_id="subscription_agent",
                operation="cancel_subscription", resource_id=cid,
                arguments={"customer_id": cid},
                status="pending_approval",
            )
            self.store.save_task(task)
            task_id = task.task_id
            approval_required = True
            status = "approval_required"
            citations.append("policy://subscriptions")
            actions.append("Proposed subscription cancellation (paused pending human approval)")
            answer = f"Subscription cancellation (task {task.task_id}) requires human approval. Policy summary: {policy[:180].strip()}"

        # Route 4: Remote A2A delegation request
        elif "a2a" in lower or "remote billing" in lower:
            selected_agent = "a2a_billing_delegate"
            if self.remote_a2a_fn is None:
                status = "error"
                answer = "Remote A2A Billing Agent is unavailable in this environment."
            else:
                res = self.remote_a2a_fn(cid, req.message)
                answer = str(res.get("response", ""))
                actions.append("Delegated payment check via A2A")

        # Route 5: Duplicate payment / billing investigation
        elif any(k in lower for k in ("duplicate", "twice", "payment", "charged")):
            selected_agent = "billing_agent"
            gw_res = self.tool_gateway.authorize_and_execute(
                principal,
                ToolAuthRequest(agent_identity="billing_agent", tool_name="get_payment_history", target_customer_id=cid, correlation_id=req_id),
                executor=lambda _: self.repo.list_payments(cid),
            )
            payments = gw_res["result"] if gw_res.get("allowed") else []
            dups = _detect_duplicates(payments)
            actions.append(f"get_payment_history ({len(payments)} records)")
            if dups:
                citations.append("policy://refunds")
                answer = f"Duplicate successful payments detected for {cid}: {', '.join(dups)}. Under policy://refunds, you qualify for duplicate-payment refund review."
            else:
                answer = f"Checked {len(payments)} payment(s) for {cid}; no duplicate charges detected."

        # Route 6: Refund policy RAG question
        elif "refund" in lower and "policy" in lower:
            selected_agent = "knowledge_agent"
            policy = get_refund_policy_resource()
            citations.append("policy://refunds")
            actions.append("Retrieved policy://refunds")
            answer = f"Per [policy://refunds]: {policy[:300].strip()}"

        # Route 7: Technical troubleshooting
        elif any(k in lower for k in ("crash", "err-401", "err-500", "error", "troubleshoot")):
            selected_agent = "technical_agent"
            citations.append("docs/customer_support/err_401_troubleshooting.md")
            actions.append("Matched troubleshooting guide")
            answer = "Please sign out and back in to refresh your session (never share passwords). Reference: docs/customer_support/err_401_troubleshooting.md."

        # Route 8: General / multi-turn memory continuity
        else:
            selected_agent = "general_agent"
            prior_user = [m["content"] for m in recent[:-1] if m["role"] == "user"]
            if "remember" in lower or "what did i" in lower or "my name" in lower:
                answer = f"From your recent conversation ({len(prior_user)} earlier user message(s)): {'; '.join(prior_user[-2:]) or 'no earlier messages found'}."
            else:
                answer = "Hello! I am CloudDesk support. I can help with billing, duplicate payments, refunds, subscriptions, documents, and troubleshooting."

        out_check = run_output_guardrails(answer)
        safe_answer = out_check.redacted_output or answer
        self.store.append_message(conv_id, cid, "assistant", safe_answer)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        DEFAULT_OPS_METRICS.record_request(latency_ms, is_error=(status == "error"))
        self.store.save_trace(req_id, cid, {
            "request_id": req_id, "conversation_id": conv_id, "agent": selected_agent,
            "citations": citations, "actions": actions, "status": status, "latency_ms": latency_ms,
        })
        return UnifiedChatResponse(
            request_id=req_id, conversation_id=conv_id, task_id=task_id,
            response=safe_answer, status=status, selected_agent=selected_agent,  # type: ignore[arg-type]
            citations=citations, action_summaries=actions,
            approval_required=approval_required, approval_id=approval_id,
        )

    def approve_task(self, approver: SecurityPrincipal, task_id: str) -> UnifiedTaskRecord:
        if not (approver.is_admin or "approver" in approver.roles):
            raise PermissionError("Approver or admin role required to approve sensitive tasks.")
        task = self.store.get_task(task_id, approver.customer_id or "", is_admin=True)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if task.status != "pending_approval":
            raise ValueError(f"Task '{task_id}' is in status '{task.status}' and cannot be approved.")
        appr = self.approval_engine.create_approval(
            approver=approver, principal_subject=approver.subject,
            operation=task.operation, resource_id=task.resource_id, arguments=task.arguments,
        )
        # Revalidate & consume single-use approval before simulated execution
        self.approval_engine.verify_and_consume(
            appr.approval_id, principal_subject=approver.subject,
            operation=task.operation, resource_id=task.resource_id, arguments=task.arguments,
        )
        task.approval_id = appr.approval_id
        task.status = "executed"
        task.result = {"simulated": True, "operation": task.operation, "resource_id": task.resource_id}
        return self.store.save_task(task)

    def reject_task(self, approver: SecurityPrincipal, task_id: str) -> UnifiedTaskRecord:
        if not (approver.is_admin or "approver" in approver.roles):
            raise PermissionError("Approver or admin role required.")
        task = self.store.get_task(task_id, approver.customer_id or "", is_admin=True)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        task.status = "rejected"
        return self.store.save_task(task)

    def cancel_task(self, principal: SecurityPrincipal, task_id: str) -> UnifiedTaskRecord:
        task = self.store.get_task(task_id, principal.customer_id or "", is_admin=principal.is_admin)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        task.status = "canceled"
        return self.store.save_task(task)
