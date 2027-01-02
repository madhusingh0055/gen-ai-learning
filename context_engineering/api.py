"""FastAPI router exposing /context/* endpoints (reusing bearer auth, no private data leaks)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from context_engineering.compaction import compact_agent_context
from context_engineering.config import DEFAULT_CONTEXT_BUDGET, load_model_profile
from context_engineering.context_assembler import ContextAssembler
from context_engineering.context_compressor import compress_text_extractive
from context_engineering.evaluator import run_strategy_evaluation
from context_engineering.observability import DEFAULT_CONTEXT_METRICS
from context_engineering.schemas import ContextItem
from context_engineering.security import ContextSecurityError
from context_engineering.semantic_memory import DEFAULT_MEMORY_STORE
from context_engineering.summarization import summarize_conversation
from context_engineering.tokenizer import count_context_breakdown
from context_engineering.tool_output_optimizer import optimize_tool_output
from mcp_service.security.authentication import extract_principal_from_header
from mcp_service.security.token_validation import AuthError


class CountTokensRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    system_instructions: str = ""
    conversation: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[Any] = Field(default_factory=list)
    retrieved_docs: list[Any] = Field(default_factory=list)
    user_message: str = ""
    output_reserve: int = 2000


class AssembleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_request: str
    agent_id: str = "supervisor"
    task_objective: str = "Customer support"
    system_instructions: str = "You are CloudDesk support assistant."
    conversation: list[str] = Field(default_factory=list)
    customer_id: str | None = None


class CompressRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    max_tokens: int = Field(default=120, ge=10, le=4000)


class SummarizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    messages: list[dict[str, Any]]
    customer_id: str | None = None


class CompactRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    messages: list[dict[str, Any]]
    customer_id: str
    max_tokens: int = Field(default=150, ge=20, le=8000)
    preserve_recent_messages: int = Field(default=2, ge=1, le=20)


class RetrieveMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    memory_type: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class OptimizeToolOutputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_name: str = ""
    payload: Any


def _require_principal(authorization: str | None):
    try:
        return extract_principal_from_header(authorization)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error_code": exc.code, "message": exc.message},
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def build_context_router() -> APIRouter:
    router = APIRouter(prefix="/context", tags=["Context Engineering"])

    @router.post("/count-tokens")
    def count_tokens_endpoint(payload: CountTokensRequest) -> dict[str, Any]:
        return count_context_breakdown(
            system_instructions=payload.system_instructions,
            conversation=payload.conversation,
            tool_results=payload.tool_results,
            retrieved_docs=payload.retrieved_docs,
            user_message=payload.user_message,
            output_reserve=payload.output_reserve,
        )

    @router.post("/assemble")
    def assemble_endpoint(payload: AssembleRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        cid = payload.customer_id or principal.customer_id
        if payload.customer_id and not principal.is_admin and payload.customer_id != principal.customer_id:
            raise HTTPException(status_code=403, detail="Cross-customer context assembly denied.")
        profile = load_model_profile("explicit-16k-dev")
        assembler = ContextAssembler(profile)
        conv_items = [
            ContextItem(item_id=f"c-{i}", source="conversation", content=txt, customer_id=cid)
            for i, txt in enumerate(payload.conversation)
        ]
        try:
            res = assembler.assemble(
                user_request=payload.user_request,
                agent_id=payload.agent_id,
                task_objective=payload.task_objective,
                system_instructions=payload.system_instructions,
                conversation_items=conv_items,
                customer_id=cid,
            )
            return res.model_dump()
        except ContextSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @router.post("/compress")
    def compress_endpoint(payload: CompressRequest) -> dict[str, Any]:
        compressed = compress_text_extractive(payload.text, max_tokens=payload.max_tokens)
        return {"original_chars": len(payload.text), "compressed_chars": len(compressed), "compressed": compressed}

    @router.post("/summarize")
    def summarize_endpoint(payload: SummarizeRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        cid = payload.customer_id or principal.customer_id
        return summarize_conversation(payload.messages, customer_id=cid).model_dump()

    @router.post("/compact")
    def compact_endpoint(payload: CompactRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        if not principal.is_admin and payload.customer_id != principal.customer_id:
            raise HTTPException(status_code=403, detail="Cross-customer compaction denied.")
        return compact_agent_context(
            payload.messages,
            customer_id=payload.customer_id,
            max_tokens=payload.max_tokens,
            preserve_recent_messages=payload.preserve_recent_messages,
        )

    @router.post("/retrieve-memory")
    def retrieve_memory_endpoint(payload: RetrieveMemoryRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        principal = _require_principal(authorization)
        if not principal.customer_id:
            raise HTTPException(status_code=403, detail="Token has no customer scope for memory retrieval.")
        hits = DEFAULT_MEMORY_STORE.retrieve(
            customer_id=principal.customer_id,
            query=payload.query,
            memory_type=payload.memory_type,
            top_k=payload.top_k,
        )
        return {"count": len(hits), "memories": hits}

    @router.post("/optimize-tool-output")
    def optimize_tool_output_endpoint(payload: OptimizeToolOutputRequest) -> dict[str, Any]:
        return optimize_tool_output(payload.payload, tool_name=payload.tool_name)

    @router.post("/evaluate")
    def evaluate_endpoint() -> dict[str, Any]:
        return run_strategy_evaluation()

    @router.get("/budget")
    def budget_endpoint() -> dict[str, Any]:
        return {
            "default_budget": DEFAULT_CONTEXT_BUDGET,
            "note": "Illustrative local allocation; adjust per configured NVIDIA NIM model limit.",
        }

    @router.get("/metrics")
    def metrics_endpoint() -> dict[str, Any]:
        return DEFAULT_CONTEXT_METRICS.snapshot()

    return router


def create_context_app() -> FastAPI:
    app = FastAPI(title="CloudDesk Context Engineering API", version="1.0.0")
    app.include_router(build_context_router())
    return app
