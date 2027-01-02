"""Authentication tests (missing, expired, valid)."""

from __future__ import annotations

import pytest

from mcp_service.security.token_validation import make_dev_token
from security.authentication import AuthError, authenticate_bearer


def test_missing_expired_and_valid_auth() -> None:
    with pytest.raises(AuthError):
        authenticate_bearer(None)
    with pytest.raises(AuthError):
        authenticate_bearer(f"Bearer {make_dev_token(expires_in_seconds=-5)}")
    tok = make_dev_token(customer_id="cust_001", roles=["customer"], scopes=["payment:read"])
    p = authenticate_bearer(f"Bearer {tok}", session_id="sess-1")
    assert p.customer_id == "cust_001"
    assert p.session_id == "sess-1"
