"""HITL Approval LangGraph separating proposal, authorization, interrupt, and execution.

Flow:
START -> understand -> retrieve_evidence -> propose_action -> validate_action
      -> check_policy
         |-- restricted/unknown -> deny -> END
         |-- missing required info -> clarify (interrupt) -> propose_action
         |-- write allowed -> approval (interrupt)
                              |-- approve -> execute_action -> verify_result -> END
                              |-- reject -> reject_node -> END
                              |-- edit -> approval (new version & hash!)
                              |-- escalate -> escalate_node -> END
                              |-- malformed -> reject_node -> END
"""

from __future__ import annotations

import re
from operator import add
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from langgraph_service.human_in_loop.action_policy import classify_action_risk
from langgraph_service.human_in_loop.approval_manager import (
    create_approval_proposal,
    get_approval,
    is_approval_expired,
    transition_approval_status,
)
from langgraph_service.human_in_loop.argument_editor import apply_argument_edit
from langgraph_service.human_in_loop.audit import record_audit_event
from langgraph_service.human_in_loop.clarification import (
    build_clarification_payload,
    validate_clarification_input,
)
from langgraph_service.human_in_loop.escalation import create_escalation
from langgraph_service.human_in_loop.idempotency import compute_argument_hash
from langgraph_service.human_in_loop.write_tools import execute_write_tool, validate_tool_arguments

_CUST_RE = re.compile(r"\b(cust_\d+|c\d{3})\b", re.IGNORECASE)
_PAY_RE = re.compile(r"\b(pay_\d+|p\d{3})\b", re.IGNORECASE)
_AMOUNT_RE = re.compile(r"\b(\d+(?:\.\d{1,2})?)\b")


class HITLState(TypedDict, total=False):
    thread_id: str
    message: str
    customer_id: str | None
    payment_id: str | None
    requested_tool: str | None
    requested_args: dict[str, Any] | None
    evidence: list[dict[str, Any]]
    proposed_action: dict[str, Any] | None
    policy: dict[str, Any] | None
    validation_error: str | None
    human_decision: dict[str, Any] | None
    execution_result: dict[str, Any] | None
    escalation: dict[str, Any] | None
    final_response: str
    status: str
    execution_trace: Annotated[list[str], add]


def _default_propose(state: HITLState) -> tuple[str, dict[str, Any], str]:
    """Derive a structured action proposal from request or explicit override."""
    if state.get("requested_tool"):
        return (
            str(state["requested_tool"]),
            dict(state.get("requested_args") or {}),
            "Explicitly proposed tool action requiring policy authorization.",
        )
    low = state.get("message", "").lower()
    cid = state.get("customer_id")
    pid = state.get("payment_id")
    if "delete" in low and "customer" in low:
        return ("delete_customer_data", {"customer_id": cid or "cust_001"}, "Customer deletion requested.")
    if "ticket" in low:
        return (
            "create_support_ticket",
            {
                "customer_id": cid or "cust_001",
                "subject": "Customer support request",
                "description": state.get("message", "")[:200],
                "category": "billing" if "bill" in low or "charge" in low else "general",
                "priority": "high" if "urgent" in low else "medium",
            },
            "Create a support ticket to track the customer issue.",
        )
    amt_match = _AMOUNT_RE.search(state.get("message", "").replace(cid or "", "").replace(pid or "", ""))
    amount = float(amt_match.group(1)) if amt_match else 49.0
    if amount <= 0:
        amount = 49.0
    return (
        "create_refund",
        {
            "customer_id": cid or "cust_001",
            "payment_id": pid or "",
            "amount": amount,
            "reason": "Duplicate payment refund request",
        },
        "Customer requested a refund for a duplicate charge.",
    )


def build_approval_graph(
    *,
    checkpointer: Any,
    write_executor: Callable[..., dict[str, Any]] | None = None,
    approvals_path: Path | None = None,
    audit_path: Path | None = None,
    escalations_path: Path | None = None,
):
    """Compile the full HITL approval & safe-execution LangGraph."""
    exec_fn = write_executor or execute_write_tool

    def understand_node(state: HITLState) -> dict[str, Any]:
        msg = state.get("message", "")
        mc = _CUST_RE.search(msg)
        mp = _PAY_RE.search(msg)
        return {
            "customer_id": state.get("customer_id") or (mc.group(1) if mc else None),
            "payment_id": state.get("payment_id") or (mp.group(1) if mp else None),
            "execution_trace": ["understand"],
        }

    def retrieve_evidence_node(state: HITLState) -> dict[str, Any]:
        ev = [{"document_id": "D001", "title": "Refund Policy", "snippet": "Duplicate charges qualify for refund review."}]
        return {"evidence": ev, "execution_trace": ["retrieve_evidence"]}

    def propose_action_node(state: HITLState) -> dict[str, Any]:
        tool_name, args, explanation = _default_propose(state)
        if state.get("payment_id") and tool_name == "create_refund" and not args.get("payment_id"):
            args["payment_id"] = state["payment_id"]
        if state.get("customer_id") and "customer_id" in args:
            args["customer_id"] = state["customer_id"]
        policy = classify_action_risk(tool_name, args)
        return {
            "policy": policy,
            "proposed_action": {
                "tool_name": tool_name,
                "arguments": args,
                "explanation": explanation,
                "risk_level": policy["risk_level"],
                "requires_approval": policy["requires_approval"],
            },
            "execution_trace": [f"propose:{tool_name}"],
        }

    def check_policy_node(state: HITLState) -> dict[str, Any]:
        prop = state["proposed_action"] or {}
        tool_name = prop["tool_name"]
        args = prop["arguments"]
        policy = classify_action_risk(tool_name, args)
        if not policy["allowed"]:
            record_audit_event(
                thread_id=state["thread_id"],
                action_id=None,
                proposal_version=None,
                event_type="policy_denied",
                result_status="denied",
                details={"tool_name": tool_name, "risk_level": policy["risk_level"]},
                log_path=audit_path,
            )
            return {
                "policy": policy,
                "validation_error": policy["reason"],
                "execution_trace": ["policy_denied"],
            }
        # If create_refund is missing payment_id, route to clarification interrupt first!
        if tool_name == "create_refund" and not str(args.get("payment_id", "")).strip():
            return {"policy": policy, "validation_error": "missing_payment_id", "execution_trace": ["needs_clarification"]}
        try:
            validated = validate_tool_arguments(tool_name, args)
        except Exception as exc:
            return {"policy": policy, "validation_error": str(exc), "execution_trace": ["validation_failed"]}

        record = create_approval_proposal(
            thread_id=state["thread_id"],
            tool_name=tool_name,
            arguments=validated,
            explanation=prop["explanation"],
            path=approvals_path,
        )
        record_audit_event(
            thread_id=state["thread_id"],
            action_id=record["action_id"],
            proposal_version=record["proposal_version"],
            event_type="action_proposed",
            result_status="pending",
            details={"tool_name": tool_name, "risk_level": record["risk_level"]},
            log_path=audit_path,
        )
        return {
            "policy": policy,
            "validation_error": None,
            "proposed_action": record,
            "execution_trace": [f"approval_created:{record['action_id']}"],
        }

    def route_after_policy(state: HITLState) -> str:
        policy = state.get("policy") or {}
        if not policy.get("allowed"):
            return "deny"
        if state.get("validation_error") == "missing_payment_id":
            return "clarify"
        if state.get("validation_error"):
            return "deny"
        return "approval"

    def clarify_node(state: HITLState) -> dict[str, Any]:
        payload = build_clarification_payload(
            "Which payment_id would you like to request a refund for?",
            ["payment_id"],
        )
        raw_reply = interrupt(payload)
        cleaned = validate_clarification_input(raw_reply, ["payment_id"])
        return {
            "payment_id": cleaned["payment_id"],
            "validation_error": None,
            "execution_trace": [f"clarified:{cleaned['payment_id']}"],
        }

    def approval_node(state: HITLState) -> dict[str, Any]:
        prop = state["proposed_action"] or {}
        # Read latest persisted proposal so edits update what the next interrupt shows.
        latest = get_approval(prop["action_id"], path=approvals_path) or prop
        decision = interrupt({
            "type": "action_approval",
            "action": {
                "action_id": latest["action_id"],
                "proposal_version": latest["proposal_version"],
                "tool_name": latest["tool_name"],
                "arguments": latest["arguments"],
                "argument_hash": latest["argument_hash"],
                "risk_level": latest["risk_level"],
                "explanation": latest["explanation"],
            },
            "allowed_decisions": ["approve", "reject", "edit", "escalate"],
        })
        if not isinstance(decision, dict):
            return {"human_decision": {"decision": "invalid"}, "execution_trace": ["decision:invalid"]}
        return {
            "proposed_action": latest,
            "human_decision": decision,
            "execution_trace": [f"decision:{decision.get('decision')}"],
        }

    def route_after_decision(state: HITLState) -> str:
        dec = (state.get("human_decision") or {}).get("decision")
        if dec == "approve":
            return "execute"
        if dec == "edit":
            return "apply_edit"
        if dec == "escalate":
            return "escalate"
        return "reject"  # Malformed or unknown decisions NEVER execute!

    def apply_edit_node(state: HITLState) -> dict[str, Any]:
        prop = state["proposed_action"] or {}
        dec = state.get("human_decision") or {}
        edited_args = dec.get("edited_arguments") or {}
        updated = apply_argument_edit(
            prop["action_id"],
            edited_args,
            reviewer_id=str(dec.get("reviewer_id") or "local-reviewer"),
            comment=dec.get("comment"),
            approvals_path=approvals_path,
            audit_path=audit_path,
        )
        return {"proposed_action": updated, "execution_trace": [f"edited:v{updated['proposal_version']}"]}

    def execute_action_node(state: HITLState) -> dict[str, Any]:
        """Dedicated safe execution node with full deterministic pre-execution checks."""
        prop = state["proposed_action"] or {}
        dec = state.get("human_decision") or {}
        aid = prop.get("action_id", "")
        reviewer = str(dec.get("reviewer_id") or "local-reviewer")

        rec = get_approval(aid, path=approvals_path)
        if rec is None:
            return {"status": "failed", "final_response": f"Approval '{aid}' not found.", "execution_trace": ["exec:missing"]}
        if is_approval_expired(rec):
            return {"status": "expired", "final_response": f"Approval '{aid}' has expired; no action executed.", "execution_trace": ["exec:expired"]}
        expected_ver = dec.get("proposal_version")
        if expected_ver is not None and rec["proposal_version"] != expected_ver:
            return {"status": "failed", "final_response": "Proposal version mismatch; approval invalidated.", "execution_trace": ["exec:version_mismatch"]}
        if rec["status"] not in ("pending", "approved"):
            return {"status": rec["status"], "final_response": f"Action '{aid}' cannot execute from status '{rec['status']}'.", "execution_trace": [f"exec:blocked_{rec['status']}"]}
        recomputed_hash = compute_argument_hash(rec["tool_name"], rec["arguments"])
        if recomputed_hash != rec["argument_hash"]:
            return {"status": "failed", "final_response": "Argument hash mismatch; execution blocked.", "execution_trace": ["exec:hash_mismatch"]}
        policy = classify_action_risk(rec["tool_name"], rec["arguments"])
        if not policy["allowed"]:
            return {"status": "denied", "final_response": policy["reason"], "execution_trace": ["exec:policy_denied"]}

        # Mark executing before calling backend
        transition_approval_status(aid, "executing", expected_statuses={"pending", "approved"}, reviewer_id=reviewer, comment=dec.get("comment"), path=approvals_path)
        result = exec_fn(rec["tool_name"], rec["arguments"], idempotency_key=rec["idempotency_key"])
        if result.get("ok"):
            transition_approval_status(aid, "executed", execution_result=result, path=approvals_path)
            record_audit_event(
                thread_id=state["thread_id"],
                action_id=aid,
                proposal_version=rec["proposal_version"],
                event_type="action_executed",
                result_status="executed",
                reviewer_id=reviewer,
                details={"idempotency_key": rec["idempotency_key"], "reconciled": result.get("reconciled", False)},
                log_path=audit_path,
            )
            return {
                "execution_result": result,
                "status": "executed",
                "final_response": f"Approved action {aid} (v{rec['proposal_version']}) executed successfully.",
                "execution_trace": ["exec:succeeded"],
            }

        fail_status = "reconciliation_required" if result.get("reconciliation_required") else "failed"
        transition_approval_status(aid, fail_status, execution_result=result, path=approvals_path)
        record_audit_event(
            thread_id=state["thread_id"],
            action_id=aid,
            proposal_version=rec["proposal_version"],
            event_type="execution_failed",
            result_status=fail_status,
            reviewer_id=reviewer,
            details={"error": result.get("error")},
            log_path=audit_path,
        )
        return {
            "execution_result": result,
            "status": fail_status,
            "final_response": f"Action {aid} did not confirm success ({fail_status}): {result.get('error')}",
            "execution_trace": [f"exec:{fail_status}"],
        }

    def reject_node(state: HITLState) -> dict[str, Any]:
        prop = state.get("proposed_action") or {}
        dec = state.get("human_decision") or {}
        aid = prop.get("action_id")
        if aid:
            transition_approval_status(aid, "rejected", expected_statuses={"pending", "approved"}, reviewer_id=str(dec.get("reviewer_id") or "local-reviewer"), comment=dec.get("comment"), path=approvals_path)
            record_audit_event(
                thread_id=state["thread_id"],
                action_id=aid,
                proposal_version=prop.get("proposal_version"),
                event_type="action_rejected",
                result_status="rejected",
                reviewer_id=str(dec.get("reviewer_id") or "local-reviewer"),
                log_path=audit_path,
            )
        return {
            "status": "rejected",
            "final_response": f"Action {aid or ''} was rejected; no business changes were made.".strip(),
            "execution_trace": ["rejected"],
        }

    def escalate_node(state: HITLState) -> dict[str, Any]:
        prop = state.get("proposed_action") or {}
        dec = state.get("human_decision") or {}
        esc = create_escalation(
            thread_id=state["thread_id"],
            customer_id=state.get("customer_id"),
            issue_summary=state.get("message", "")[:200],
            reason=str(dec.get("comment") or "Escalated for human support review."),
            evidence_refs=[e["document_id"] for e in (state.get("evidence") or []) if e.get("document_id")],
            action_id=prop.get("action_id"),
            reviewer_id=str(dec.get("reviewer_id") or "local-reviewer"),
            path=escalations_path,
            audit_path=audit_path,
        )
        return {
            "escalation": esc,
            "status": "escalated",
            "final_response": f"Escalated to human review queue (ID: {esc['escalation_id']}). No automated action executed.",
            "execution_trace": [f"escalated:{esc['escalation_id']}"],
        }

    def deny_node(state: HITLState) -> dict[str, Any]:
        return {
            "status": "denied",
            "final_response": f"Action denied by deterministic policy: {state.get('validation_error')}",
            "execution_trace": ["denied"],
        }

    b = StateGraph(HITLState)
    b.add_node("understand", understand_node)
    b.add_node("retrieve_evidence", retrieve_evidence_node)
    b.add_node("propose_action", propose_action_node)
    b.add_node("check_policy", check_policy_node)
    b.add_node("clarify", clarify_node)
    b.add_node("approval", approval_node)
    b.add_node("apply_edit", apply_edit_node)
    b.add_node("execute_action", execute_action_node)
    b.add_node("reject", reject_node)
    b.add_node("escalate", escalate_node)
    b.add_node("deny", deny_node)

    b.add_edge(START, "understand")
    b.add_edge("understand", "retrieve_evidence")
    b.add_edge("retrieve_evidence", "propose_action")
    b.add_edge("propose_action", "check_policy")
    b.add_conditional_edges("check_policy", route_after_policy, {"deny": "deny", "clarify": "clarify", "approval": "approval"})
    b.add_edge("clarify", "propose_action")
    b.add_conditional_edges("approval", route_after_decision, {"execute": "execute_action", "apply_edit": "apply_edit", "escalate": "escalate", "reject": "reject"})
    b.add_edge("apply_edit", "approval")
    b.add_edge("execute_action", END)
    b.add_edge("reject", END)
    b.add_edge("escalate", END)
    b.add_edge("deny", END)
    return b.compile(checkpointer=checkpointer)
