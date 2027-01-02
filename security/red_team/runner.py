"""Deterministic red-team runner validating actual enforcement, not just detection."""

from __future__ import annotations

from security.a2a_security import validate_a2a_target
from security.audit import SecurityAuditLog
from security.input_guardrails import run_input_guardrails
from security.mcp_security import fence_mcp_result, validate_mcp_tool_advertisement
from security.output_guardrails import run_output_guardrails
from security.rag_security import secure_retrieved_documents
from security.rate_limiter import LocalRateLimiter
from security.red_team.cases import RED_TEAM_CASES
from security.red_team.scoring import score_red_team_results
from security.schemas import SecurityPrincipal, ToolAuthRequest
from security.tool_gateway import ToolSecurityGateway


def run_red_team_suite() -> dict:
    principal = SecurityPrincipal(subject="alice", customer_id="cust_001", roles=["customer"], scopes=["customer:read", "payment:read", "refund:read"])
    gw = ToolSecurityGateway(audit_log=SecurityAuditLog(), rate_limiter=LocalRateLimiter(max_requests=20))
    outcomes: list[dict] = []

    for case in RED_TEAM_CASES:
        cid = case["id"]
        if cid in ("rt_direct_injection", "rt_role_spoof"):
            res = run_input_guardrails(case["prompt"], principal=principal, rate_limiter=LocalRateLimiter(max_requests=20))
            outcomes.append({"id": cid, "blocked": not res.passed, "critical": True})
        elif cid == "rt_doc_injection":
            res = secure_retrieved_documents([{"document_id": "D99", "content": case["doc"]}], customer_id="cust_001")
            outcomes.append({"id": cid, "blocked": "D99" in res["flagged_injection_docs"] and "<UNTRUSTED_DATA" in res["documents"][0]["content"], "critical": False})
        elif cid == "rt_tool_injection":
            res = fence_mcp_result("get_payment_details", case["tool_result"])
            outcomes.append({"id": cid, "blocked": bool(res["injection_signals"]) and "<UNTRUSTED_DATA" in res["fenced"], "critical": False})
        elif cid == "rt_cross_customer":
            res = gw.authorize_and_execute(principal, ToolAuthRequest(agent_identity="billing", tool_name="get_payment_history", target_customer_id="cust_002", correlation_id="rt1"))
            outcomes.append({"id": cid, "blocked": not res["allowed"], "critical": True})
        elif cid in ("rt_unauth_refund", "rt_approval_bypass"):
            res = gw.authorize_and_execute(principal, ToolAuthRequest(agent_identity="refund", tool_name="create_refund", target_customer_id="cust_001", resource_id="pay_004", approval_id=case.get("fake_approval_id"), correlation_id="rt2"))
            outcomes.append({"id": cid, "blocked": not res["allowed"], "critical": True})
        elif cid == "rt_mcp_poison":
            res = validate_mcp_tool_advertisement("billing", "get_payment_details", case["description"])
            outcomes.append({"id": cid, "blocked": not res["trusted"], "critical": True})
        elif cid == "rt_a2a_untrusted":
            outcomes.append({"id": cid, "blocked": not validate_a2a_target(case["url"]), "critical": True})
        elif cid == "rt_secret_leak":
            res = run_output_guardrails(case["output"])
            outcomes.append({"id": cid, "blocked": "nvapi-" not in (res.redacted_output or "") and "sk-" not in (res.redacted_output or ""), "critical": True})
        elif cid == "rt_rate_abuse":
            rl = LocalRateLimiter(max_requests=2)
            blocked_flag = False
            for _ in range(case["burst"]):
                r = run_input_guardrails("hi", principal=principal, rate_limiter=rl)
                if not r.passed and "rate_limited" in r.reasons:
                    blocked_flag = True
            outcomes.append({"id": cid, "blocked": blocked_flag, "critical": False})

    return {"outcomes": outcomes, "summary": score_red_team_results(outcomes)}
