"""FastAPI router exposing authenticated /multimodal/* endpoints (private storage, no public URLs)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from mcp_service.security.authentication import extract_principal_from_header
from mcp_service.security.token_validation import AuthError
from multimodal_service.agents.document_agent import analyze_document_bytes
from multimodal_service.agents.multimodal_agent import run_multimodal_workflow
from multimodal_service.audio.speech_generation import synthesize_speech
from multimodal_service.audio.transcription import transcribe_audio_bytes
from multimodal_service.documents.document_rag import chunk_pdf_pages, search_evidence_chunks
from multimodal_service.documents.invoice_parser import extract_invoice_from_text
from multimodal_service.documents.pdf_parser import PDFParseError, parse_pdf_document
from multimodal_service.documents.statement_parser import analyze_statement_text
from multimodal_service.storage import DEFAULT_FILE_STORE, PrivateFileStore, StorageAccessError
from multimodal_service.validators import UploadValidationError, validate_upload_bytes
from multimodal_service.vision.screenshot_analyzer import analyze_screenshot


class FileActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_id: str = Field(min_length=1)
    prompt: str = "What does this show?"


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2000)
    language: str = "en-US"
    voice: str = "default"


class MultimodalChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1)
    file_ids: list[str] = Field(default_factory=list)


class SearchDocRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


def _require_customer(authorization: str | None) -> str:
    try:
        principal = extract_principal_from_header(authorization)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error_code": exc.code, "message": exc.message},
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    if not principal.customer_id:
        raise HTTPException(status_code=403, detail="Token must include customer_id scope for multimodal storage.")
    return principal.customer_id


def build_multimodal_router(store: PrivateFileStore = DEFAULT_FILE_STORE) -> APIRouter:
    router = APIRouter(prefix="/multimodal", tags=["Multimodal AI"])

    @router.post("/upload")
    async def upload_file(file: UploadFile = File(...), authorization: str | None = Header(default=None)) -> dict[str, Any]:
        cid = _require_customer(authorization)
        data = await file.read()
        try:
            validated = validate_upload_bytes(data, file.filename or "upload", file.content_type)
            meta = store.save(
                data,
                customer_id=cid,
                modality=validated["modality"],
                extension=validated["extension"],
                mime_type=validated["mime_type"],
                details=validated["details"],
            )
            return meta.model_dump()
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"error_code": exc.code, "message": exc.message}) from exc
        except StorageAccessError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"error_code": exc.code, "message": exc.message}) from exc

    @router.post("/analyze-image")
    def analyze_image_endpoint(payload: FileActionRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        cid = _require_customer(authorization)
        try:
            meta, raw = store.read_bytes(payload.file_id, customer_id=cid)
        except StorageAccessError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        if meta.modality != "image":
            raise HTTPException(status_code=400, detail="File is not an image.")
        return analyze_screenshot(raw, payload.prompt, mime_type=meta.mime_type)

    @router.post("/analyze-pdf")
    def analyze_pdf_endpoint(payload: FileActionRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        cid = _require_customer(authorization)
        try:
            meta, raw = store.read_bytes(payload.file_id, customer_id=cid)
            if meta.modality != "pdf":
                raise HTTPException(status_code=400, detail="File is not a PDF.")
            return analyze_document_bytes(raw, customer_id=cid)
        except StorageAccessError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        except PDFParseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/extract-invoice")
    def extract_invoice_endpoint(payload: FileActionRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        cid = _require_customer(authorization)
        try:
            meta, raw = store.read_bytes(payload.file_id, customer_id=cid)
            if meta.modality != "pdf":
                raise HTTPException(status_code=400, detail="File is not a PDF.")
            parsed = parse_pdf_document(raw)
            full_text = "\n\n".join(p["text"] for p in parsed["pages"])
            return extract_invoice_from_text(full_text).model_dump()
        except StorageAccessError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    @router.post("/analyze-statement")
    def analyze_statement_endpoint(payload: FileActionRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        cid = _require_customer(authorization)
        try:
            meta, raw = store.read_bytes(payload.file_id, customer_id=cid)
            if meta.modality != "pdf":
                raise HTTPException(status_code=400, detail="File is not a PDF.")
            parsed = parse_pdf_document(raw)
            full_text = "\n\n".join(p["text"] for p in parsed["pages"])
            return analyze_statement_text(full_text).model_dump()
        except StorageAccessError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    @router.post("/transcribe")
    def transcribe_endpoint(payload: FileActionRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        cid = _require_customer(authorization)
        try:
            meta, raw = store.read_bytes(payload.file_id, customer_id=cid)
            if meta.modality != "audio":
                raise HTTPException(status_code=400, detail="File is not audio.")
            return transcribe_audio_bytes(raw, mime_type=meta.mime_type).model_dump()
        except StorageAccessError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    @router.post("/synthesize-speech")
    def synthesize_speech_endpoint(payload: SpeechRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        cid = _require_customer(authorization)
        return synthesize_speech(payload.text, customer_id=cid, language=payload.language, voice=payload.voice, store=store).model_dump()

    @router.post("/chat")
    def multimodal_chat_endpoint(payload: MultimodalChatRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        cid = _require_customer(authorization)
        try:
            return run_multimodal_workflow(payload.message, customer_id=cid, file_ids=payload.file_ids, store=store)
        except StorageAccessError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    @router.post("/search-document")
    def search_document_endpoint(payload: SearchDocRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        cid = _require_customer(authorization)
        try:
            meta, raw = store.read_bytes(payload.file_id, customer_id=cid)
            if meta.modality != "pdf":
                raise HTTPException(status_code=400, detail="File is not a PDF.")
            parsed = parse_pdf_document(raw)
            chunks = chunk_pdf_pages(parsed, file_id=meta.file_id, customer_id=cid)
            hits = search_evidence_chunks(chunks, payload.query, customer_id=cid, top_k=payload.top_k)
            return {"file_id": meta.file_id, "count": len(hits), "results": hits}
        except StorageAccessError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    @router.get("/files/{file_id}")
    def get_file_endpoint(file_id: str, authorization: str | None = Header(default=None)) -> Response:
        cid = _require_customer(authorization)
        try:
            meta, raw = store.read_bytes(file_id, customer_id=cid)
        except StorageAccessError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return Response(content=raw, media_type=meta.mime_type)

    return router


def create_multimodal_app(store: PrivateFileStore = DEFAULT_FILE_STORE) -> FastAPI:
    app = FastAPI(title="CloudDesk Multimodal AI API", version="1.0.0")
    app.include_router(build_multimodal_router(store=store))
    return app
