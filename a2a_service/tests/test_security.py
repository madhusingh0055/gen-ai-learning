"""Authentication, authorization, allowlisting & unavailability tests for A2A."""

from __future__ import annotations

import asyncio
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi import HTTPException

from a2a_service.billing.server import create_billing_app
from a2a_service.common.logging import get_a2a_events, log_a2a_event
from a2a_service.common.security import (
    enforce_customer_authz,
    is_url_allowlisted,
    mint_a2a_dev_token,
    verify_a2a_bearer,
)
from a2a_service.supervisor.a2a_client import CloudDeskA2AClient
from mcp_service.security.authentication import AuthenticatedPrincipal
from mcp_service.security.token_validation import AuthError


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start(app, port: int):
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    deadline = time.time() + 10.0
    while time.time() < deadline and not server.started:
        time.sleep(0.05)
    assert server.started
    return server, t


def test_a2a_bearer_auth_and_cross_customer_guard() -> None:
    secret = "a2a-unit-test-secret-32-bytes-minimum!!"
    valid = mint_a2a_dev_token(customer_id="cust_001", scopes=["a2a:invoke", "payment:read"], secret=secret)
    principal = verify_a2a_bearer(f"Bearer {valid}", secret=secret)
    assert principal.customer_id == "cust_001"

    expired = mint_a2a_dev_token(expires_in_seconds=-5, secret=secret)
    with pytest.raises(AuthError):
        verify_a2a_bearer(f"Bearer {expired}", secret=secret)

    # Cross-customer denial
    with pytest.raises(HTTPException) as exc:
        enforce_customer_authz(principal, "cust_002", "payment:read")
    assert exc.value.status_code == 403

    # Missing scope denial
    no_scope = AuthenticatedPrincipal(subject="u", customer_id="cust_001", scopes=["knowledge:read"])
    with pytest.raises(HTTPException) as exc2:
        enforce_customer_authz(no_scope, "cust_001", "payment:read")
    assert exc2.value.status_code == 403

    assert is_url_allowlisted("http://127.0.0.1:8101/") is True
    assert is_url_allowlisted("http://evil.example.com:8101/") is False


def test_http_a2a_server_enforces_bearer_auth_and_keeps_card_readable() -> None:
    secret = "a2a-http-test-secret-32-bytes-minimum!!"
    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    app = create_billing_app(url=url, require_auth=True, auth_secret=secret)
    srv, thread = _start(app, port)
    try:
        # Agent Card discovery works
        r_card = httpx.get(f"{url}.well-known/agent-card.json", timeout=5.0)
        assert r_card.status_code == 200
        assert r_card.json()["name"] == "CloudDesk Billing Agent"

        # Unauthenticated RPC rejected with 401
        r_unauth = httpx.post(url, json={"jsonrpc": "2.0", "id": 1, "method": "message/send"}, timeout=5.0)
        assert r_unauth.status_code == 401

        # Authenticated request passes auth middleware and hits A2A handler
        tok = mint_a2a_dev_token(secret=secret)
        client = CloudDeskA2AClient(extra_allowed_urls={url})
        res = asyncio.run(client.send_and_collect(url, "Investigate my payment.", bearer_token=tok))
        assert res["task"]["status"] == "input_required"
    finally:
        srv.should_exit = True
        thread.join(timeout=5)


def test_agent_unavailability_and_audit_redaction() -> None:
    client = CloudDeskA2AClient(timeout=1.0, extra_allowed_urls={"http://127.0.0.1:1/"})
    with pytest.raises(Exception):
        asyncio.run(client.send_and_collect("http://127.0.0.1:1/", "hello"))

    log_a2a_event(
        correlation_id="corr-sec",
        source_agent="supervisor",
        destination_agent="billing",
        status="denied",
        extra={"authorization": "Bearer top-secret"},
    )
    ev = get_a2a_events("corr-sec")[-1]
    assert ev["extra"]["authorization"] == "[REDACTED]"
