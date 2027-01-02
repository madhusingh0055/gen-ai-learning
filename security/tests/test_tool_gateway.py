"""Tool Security Gateway & hash-chained audit tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from mcp_service.security.token_validation import make_dev_token
from security.api import create_security_app
from security.audit import SecurityAuditLog
from security.rate_limiter import LocalRateLimiter
from security.schemas import SecurityPrincipal, ToolAuthRequest
from security.tool_gateway import ToolSecurityGateway


def test_tool_gateway_checks_idempotency_and_audit_integrity() -> None:
    audit = SecurityAuditLog()
    gw = ToolSecurityGateway(audit_log=audit, rate_limiter=LocalRateLimiter(max_requests=20))
    alice = SecurityPrincipal(subject="alice", customer_id="cust_001", roles=["customer"])

    assert gw.authorize_and_execute(None, ToolAuthRequest(agent_identity="a", tool_name="get_payment_history", correlation_id="c1"))["status_code"] == 401
    assert gw.authorize_and_execute(alice, ToolAuthRequest(agent_identity="a", tool_name="get_payment_history", target_customer_id="cust_002", correlation_id="c2"))["status_code"] == 403
    assert gw.authorize_and_execute(alice, ToolAuthRequest(agent_identity="a", tool_name="evil_tool", correlation_id="c3"))["error_code"] == "tool_not_allowed"

    calls = {"n": 0}
    def _exec(args):
        calls["n"] += 1
        return {"ok": True}

    r1 = gw.authorize_and_execute(alice, ToolAuthRequest(agent_identity="billing", tool_name="get_payment_history", target_customer_id="cust_001", correlation_id="c4", idempotency_key="ik1"), executor=_exec)
    r2 = gw.authorize_and_execute(alice, ToolAuthRequest(agent_identity="billing", tool_name="get_payment_history", target_customer_id="cust_001", correlation_id="c4", idempotency_key="ik1"), executor=_exec)
    assert r1["allowed"] is True and r2["replayed"] is True and calls["n"] == 1
    assert audit.verify_integrity() is True

    # FastAPI endpoint RBAC check
    client = TestClient(create_security_app())
    cust_tok = make_dev_token(customer_id="cust_001", roles=["customer"])
    assert client.get("/security/audit/c4", headers={"Authorization": f"Bearer {cust_tok}"}).status_code == 403
    assert client.get("/security/health").status_code == 200
