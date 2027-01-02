"""Protected internal FastAPI security endpoints (/security/*)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict

from security.audit import DEFAULT_SECURITY_AUDIT
from security.authentication import AuthError, authenticate_bearer
from security.input_guardrails import run_input_guardrails
from security.output_guardrails import run_output_guardrails
from security.red_team.runner import run_red_team_suite
from security.schemas import ToolAuthRequest
from security.tool_gateway import ToolSecurityGateway

_GATEWAY = ToolSecurityGateway()


class CheckInputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    customer_id: str | None = None


class CheckOutputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    output_text: str
    context_text: str = ""


def _require_principal(authorization: str | None):
    try:
        return authenticate_bearer(authorization)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"error_code": exc.code, "message": exc.message}) from exc


def build_security_router() -> APIRouter:
    router = APIRouter(prefix="/security", tags=["AI Security"])

    @router.post("/check-input")
    def check_input_endpoint(payload: CheckInputRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        return run_input_guardrails(payload.text, principal=principal, requested_customer_id=payload.customer_id).model_dump()

    @router.post("/check-output")
    def check_output_endpoint(payload: CheckOutputRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        _require_principal(authorization)
        return run_output_guardrails(payload.output_text, context_text=payload.context_text).model_dump()

    @router.post("/authorize-tool")
    def authorize_tool_endpoint(payload: ToolAuthRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        return _GATEWAY.authorize_and_execute(principal, payload, executor=None)

    @router.post("/evaluate")
    def evaluate_endpoint(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        if not principal.is_admin and "support_agent" not in principal.roles:
            raise HTTPException(status_code=403, detail="Admin or support_agent role required for security evaluation.")
        return run_red_team_suite()

    @router.get("/audit/{request_id}")
    def audit_endpoint(request_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        if not principal.is_admin:
            raise HTTPException(status_code=403, detail="Admin role required to inspect security audit logs.")
        return {"request_id": request_id, "integrity_ok": DEFAULT_SECURITY_AUDIT.verify_integrity(), "events": DEFAULT_SECURITY_AUDIT.get_by_request(request_id)}

    @router.get("/health")
    def health_endpoint() -> dict[str, str]:
        return {"status": "ok"}

    return router


def create_security_app() -> FastAPI:
    app = FastAPI(title="CloudDesk Security & Guardrails API", version="1.0.0")
    app.include_router(build_security_router())
    return app
