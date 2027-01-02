"""FastAPI convenience endpoints (/a2a-demo/*) wrapping SupervisorOrchestrator.

Note: These are learning/debugging REST endpoints — NOT the A2A protocol endpoints.
Actual A2A protocol endpoints (`/.well-known/agent-card.json` and JSON-RPC `/`) are
served by `billing/server.py` (8101) and `refund/server.py` (8102) via `a2a-sdk`.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from a2a_service.common.config import BILLING_AGENT_URL, REFUND_AGENT_URL
from a2a_service.common.persistence import SQLiteTaskRepository
from a2a_service.supervisor.orchestration import SupervisorOrchestrator


class A2AChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        examples=["I was charged twice. Investigate my payments and determine refund eligibility."],
    )
    customer_id: str | None = Field(default=None, examples=["cust_001"])
    correlation_id: str | None = None


def build_a2a_demo_router(
    orchestrator: SupervisorOrchestrator | None = None,
    task_repo: SQLiteTaskRepository | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/a2a-demo", tags=["A2A Demo"])
    orch = orchestrator or SupervisorOrchestrator()
    repo = task_repo or SQLiteTaskRepository()

    @router.post("/chat")
    async def a2a_chat(payload: A2AChatRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        token = None
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        try:
            return await orch.handle_request(
                payload.message,
                customer_id=payload.customer_id,
                bearer_token=token,
                correlation_id=payload.correlation_id,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"A2A orchestration failed: {type(exc).__name__}: {exc}") from exc

    @router.get("/agents")
    async def a2a_agents() -> dict[str, Any]:
        agents = await orch.list_discovered_agents()
        return {
            "count": len(agents),
            "agents": agents,
            "note": "Convenience REST wrapper — actual Agent Cards live at /.well-known/agent-card.json on each agent server.",
        }

    @router.get("/tasks/{task_id}")
    async def a2a_get_task(task_id: str, agent: str = "billing", authorization: str | None = Header(default=None)) -> dict[str, Any]:
        persisted = repo.get(task_id)
        if persisted is not None:
            return persisted.model_dump()
        token = authorization[7:].strip() if (authorization and authorization.lower().startswith("bearer ")) else None
        url = BILLING_AGENT_URL if agent == "billing" else REFUND_AGENT_URL
        try:
            return await orch.client.get_task(url, task_id, bearer_token=token)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found: {type(exc).__name__}") from exc

    @router.post("/tasks/{task_id}/cancel")
    async def a2a_cancel_task(task_id: str, agent: str = "billing", authorization: str | None = Header(default=None)) -> dict[str, Any]:
        token = authorization[7:].strip() if (authorization and authorization.lower().startswith("bearer ")) else None
        url = BILLING_AGENT_URL if agent == "billing" else REFUND_AGENT_URL
        try:
            return await orch.client.cancel_task(url, task_id, bearer_token=token)
        except Exception as exc:
            raise HTTPException(status_code=409, detail=f"Could not cancel task '{task_id}': {type(exc).__name__}: {exc}") from exc

    @router.get("/health")
    async def a2a_health() -> dict[str, Any]:
        agents = await orch.list_discovered_agents()
        return {
            "status": "ok" if any(a.get("reachable") for a in agents) else "degraded",
            "agents": [{"agent_id": a.get("agent_id"), "reachable": a.get("reachable")} for a in agents],
            "note": "Demo health endpoint — actual A2A protocol endpoints run on ports 8101 (Billing) and 8102 (Refund).",
        }

    return router


def create_supervisor_app(
    orchestrator: SupervisorOrchestrator | None = None,
    task_repo: SQLiteTaskRepository | None = None,
) -> FastAPI:
    app = FastAPI(title="CloudDesk A2A Supervisor Demo API", version="1.0.0")
    app.include_router(build_a2a_demo_router(orchestrator=orchestrator, task_repo=task_repo))
    return app


app = create_supervisor_app()
