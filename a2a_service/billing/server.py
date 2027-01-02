"""Standalone FastAPI A2A server for CloudDesk Billing Agent (port 8101)."""

from __future__ import annotations

import uvicorn
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.fastapi_routes import add_a2a_routes_to_fastapi
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from fastapi import FastAPI

from a2a_service.billing.agent import BillingAgentService
from a2a_service.billing.card import build_billing_agent_card
from a2a_service.billing.executor import BillingAgentExecutor
from a2a_service.common.config import BILLING_AGENT_URL
from a2a_service.common.persistence import SQLiteTaskRepository
from a2a_service.common.security import install_a2a_auth_middleware


def create_billing_app(
    *,
    url: str = BILLING_AGENT_URL,
    service: BillingAgentService | None = None,
    task_repo: SQLiteTaskRepository | None = None,
    require_auth: bool = False,
    auth_secret: str | None = None,
    step_delay_s: float = 0.0,
) -> FastAPI:
    app = FastAPI(title="CloudDesk Billing A2A Agent", version="1.0.0")
    card = build_billing_agent_card(url=url)
    executor = BillingAgentExecutor(service=service, task_repo=task_repo, step_delay_s=step_delay_s)
    handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/"),
    )
    install_a2a_auth_middleware(app, require_auth=require_auth, secret=auth_secret)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "agent": "CloudDesk Billing Agent"}

    return app


app = create_billing_app()


if __name__ == "__main__":
    uvicorn.run("a2a_service.billing.server:app", host="127.0.0.1", port=8101, reload=False)
