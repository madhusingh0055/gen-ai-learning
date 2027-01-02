"""Integration tests for official MCP Sampling (createMessage) over STDIO."""

from __future__ import annotations

import asyncio

from mcp_service.advanced.sampling import SamplingPolicy, request_article_summary
from mcp_service.clients.sampling_client import run_knowledge_sampling_demo


def test_sampling_success_consent_and_missing_capability() -> None:
    def _fake_model(prompt: str, max_tokens: int) -> str:
        assert "ERR-401" in prompt
        return f"ERR-401 means session expired; sign in again. (max_tokens={max_tokens})"

    ok = asyncio.run(
        run_knowledge_sampling_demo(
            "ERR-401 indicates an expired session token. Ask the customer to sign in again.",
            generator=_fake_model,
            model_name="fake-test-model",
            user_consented=True,
            declare_capability=True,
            max_tokens=80,
        )
    )
    assert ok["is_error"] is False
    assert "ERR-401" in ok["text"]
    assert "mcp_sampling" in ok["text"]

    no_consent = asyncio.run(
        run_knowledge_sampling_demo(
            "ERR-401 article",
            generator=_fake_model,
            user_consented=False,
            declare_capability=True,
        )
    )
    assert "consent_required" in no_consent["text"]

    unsupported = asyncio.run(
        run_knowledge_sampling_demo(
            "ERR-401 article",
            generator=_fake_model,
            user_consented=True,
            declare_capability=False,
        )
    )
    assert "unsupported" in unsupported["text"]


def test_sampling_cost_limit_guard() -> None:
    class _FakeSession:
        client_params = type("P", (), {"capabilities": type("C", (), {"sampling": object()})()})()

    class _FakeCtx:
        session = _FakeSession()

    res = asyncio.run(
        request_article_summary(
            _FakeCtx(),
            "a" * 2000,
            policy=SamplingPolicy(max_tokens=200, estimated_cost_limit_usd=0.0001, require_user_consent=True),
            user_consented=True,
        )
    )
    assert res["status"] == "cost_limit_exceeded"
