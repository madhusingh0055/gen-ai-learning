"""Primary unified CloudDesk FastAPI application (/api/v1/* + mounted platform routers)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from a2a_service.supervisor.api import build_a2a_demo_router
from capstone.orchestrator import UnifiedCloudDeskOrchestrator
from capstone.schemas import UnifiedChatRequest
from context_engineering.api import build_context_router
from deployment.ops_api import build_ops_router
from fine_tuning.inference.api import build_fine_tuning_router
from multimodal_service.router import build_multimodal_router
from multimodal_service.storage import StorageAccessError
from multimodal_service.validators import UploadValidationError, validate_upload_bytes
from security.api import build_security_router
from security.authentication import AuthError, authenticate_bearer


def _require_principal(authorization: str | None):
    try:
        return authenticate_bearer(authorization)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"error_code": exc.code, "message": exc.message}) from exc


def create_capstone_app(orchestrator: UnifiedCloudDeskOrchestrator | None = None) -> FastAPI:
    orch = orchestrator or UnifiedCloudDeskOrchestrator()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Lightweight lifecycle: avoid initializing expensive optional GPU/LLM models at startup.
        yield

    app = FastAPI(
        title="CloudDesk Unified AI Customer Support Platform",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Mount existing platform routers consistently
    app.include_router(build_ops_router())
    app.include_router(build_context_router())
    app.include_router(build_multimodal_router(store=orch.file_store))
    app.include_router(build_fine_tuning_router())
    app.include_router(build_security_router())
    app.include_router(build_a2a_demo_router())

    @app.post("/api/v1/chat", tags=["CloudDesk v1"])
    def v1_chat(payload: UnifiedChatRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        return orch.handle_chat(principal, payload).model_dump()

    @app.post("/api/v1/chat/stream", tags=["CloudDesk v1"])
    async def v1_chat_stream(payload: UnifiedChatRequest, authorization: str | None = Header(default=None)):
        principal = _require_principal(authorization)

        async def _events():
            yield f"data: {json.dumps({'event': 'request_accepted'})}\n\n"
            yield f"data: {json.dumps({'event': 'retrieval_started'})}\n\n"
            res = orch.handle_chat(principal, payload)
            yield f"data: {json.dumps({'event': 'agent_selected', 'agent': res.selected_agent})}\n\n"
            if res.approval_required:
                yield f"data: {json.dumps({'event': 'approval_required', 'task_id': res.task_id})}\n\n"
            yield f"data: {json.dumps({'event': 'response_delta', 'delta': res.response})}\n\n"
            yield f"data: {json.dumps({'event': 'response_completed', 'request_id': res.request_id, 'status': res.status})}\n\n"

        return StreamingResponse(_events(), media_type="text/event-stream")

    @app.post("/api/v1/files", tags=["CloudDesk v1"])
    async def v1_upload(file: UploadFile = File(...), authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        if not principal.customer_id:
            raise HTTPException(status_code=403, detail="customer_id scope required.")
        raw = await file.read()
        try:
            v = validate_upload_bytes(raw, file.filename or "upload", file.content_type)
            meta = orch.file_store.save(
                raw, customer_id=principal.customer_id, modality=v["modality"],
                extension=v["extension"], mime_type=v["mime_type"], details=v["details"],
            )
            return meta.model_dump()
        except (UploadValidationError, StorageAccessError) as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    @app.get("/api/v1/conversations", tags=["CloudDesk v1"])
    def v1_list_conversations(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        items = orch.store.list_conversations(principal.customer_id or "")
        return {"count": len(items), "conversations": items}

    @app.get("/api/v1/conversations/{conversation_id}", tags=["CloudDesk v1"])
    def v1_get_conversation(conversation_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        try:
            conv = orch.store.get_conversation(conversation_id, principal.customer_id or "")
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return conv

    @app.get("/api/v1/tasks/{task_id}", tags=["CloudDesk v1"])
    def v1_get_task(task_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        try:
            task = orch.store.get_task(task_id, principal.customer_id or "", is_admin=principal.is_admin)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found.")
        return task.model_dump()

    @app.post("/api/v1/tasks/{task_id}/approve", tags=["CloudDesk v1"])
    def v1_approve_task(task_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        try:
            return orch.approve_task(principal, task_id).model_dump()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/tasks/{task_id}/reject", tags=["CloudDesk v1"])
    def v1_reject_task(task_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        try:
            return orch.reject_task(principal, task_id).model_dump()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/tasks/{task_id}/cancel", tags=["CloudDesk v1"])
    def v1_cancel_task(task_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        try:
            return orch.cancel_task(principal, task_id).model_dump()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_capstone_app()
