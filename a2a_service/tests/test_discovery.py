"""Agent discovery and allowlist enforcement tests."""

from __future__ import annotations

import asyncio
import socket
import threading
import time

import pytest
import uvicorn

from a2a_service.demos.hello_agent import create_greeting_app, run_hello_client
from a2a_service.supervisor.discovery import discover_agent_card


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_uvicorn(app, port: int):
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    deadline = time.time() + 10.0
    while time.time() < deadline and not server.started:
        time.sleep(0.05)
    assert server.started
    return server, t


def test_hello_world_a2a_discovery_and_message_exchange() -> None:
    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    app = create_greeting_app(url=url)
    srv, thread = _run_uvicorn(app, port)
    try:
        card = asyncio.run(discover_agent_card(url, extra_allowed_urls={url}))
        assert card.name == "Greeting Agent"
        assert card.skills[0].id == "greeting"

        res = asyncio.run(run_hello_client(url))
        assert res["agent_name"] == "Greeting Agent"
        assert any("Greeting Agent" in r for r in res["replies"])
    finally:
        srv.should_exit = True
        thread.join(timeout=5)


def test_discovery_blocks_unlisted_external_url() -> None:
    with pytest.raises(ValueError, match="allowlist"):
        asyncio.run(discover_agent_card("https://untrusted-agent.example.com/"))
