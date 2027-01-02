"""Minimal FastAPI service exposing /health, /hello, /chat, and session memory endpoints."""

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mcp_service.clients.http_client import (
    DEFAULT_MCP_HTTP_URL,
    call_http_tool,
    check_http_health,
    list_http_capabilities,
)
from mcp_service.clients.langgraph_client import run_mcp_chat
from mcp_service.clients.stdio_client import (
    call_stdio_tool,
    list_stdio_capabilities,
)
from mcp_service.server import AGENT_MCP_ALLOWLISTS
from mcp_service.advanced.progress import run_customer_investigation
from mcp_service.gateway.app import MCPGateway
from mcp_service.langgraph_mcp_workflow import run_supervisor_mcp_workflow
from mcp_service.observability.audit import DEFAULT_AUDIT_LOGGER
from mcp_service.observability.metrics import DEFAULT_METRICS
from mcp_service.observability.tracing import DEFAULT_TRACE_STORE
from mcp_service.security.authentication import (
    build_protected_resource_metadata,
    extract_principal_from_header,
)
from mcp_service.security.authorization import AuthorizationError, authorize_tool_call
from mcp_service.security.token_validation import AuthError

_DEFAULT_MCP_GATEWAY = MCPGateway()

from a2a_service.supervisor.api import build_a2a_demo_router
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent import run_agent
from classifier import ClassificationError, classify_message
from langchain_service.agent import (
    run_bind_tools_chat as run_lc_bind_tools,
    run_langchain_agent as run_lc_agent,
)
from langchain_service.chains import (
    run_classification as run_lc_classification,
    run_summarization as run_lc_summarization,
    run_support_batch as run_lc_support_batch,
    run_support_chat as run_lc_support_chat,
)
from langchain_service.workflows import (
    benchmark_sequential_vs_parallel as run_lc_benchmark,
    run_complaint_analysis as run_lc_analyze,
    run_parallel_analysis as run_lc_parallel,
    run_routed_response as run_lc_route,
)
from langgraph_service.advanced import (
    benchmark_sequential_vs_parallel,
    get_advanced_mermaid,
    run_command_graph,
    run_cyclic_graph,
    run_dynamic_parallel,
    run_fan_out_graph,
    run_integrated_support_workflow,
    run_map_reduce,
    run_parallel_graph,
    run_subgraph,
)
from langgraph_service.multi_agent import (
    build_default_registry,
    build_supervisor_worker_graph,
    execute_multi_agent,
    get_multi_agent_mermaid,
    run_blackboard_architecture,
    run_collaborative_agents,
    run_debate_architecture,
    run_generator_critic,
    run_handoff_architecture,
    run_hierarchical_architecture,
    run_orchestrator_worker,
    run_router_architecture,
    run_supervisor_worker,
    run_swarm_architecture,
)
from langgraph_service.agent_architectures import (
    execute_architecture,
    get_architecture_mermaid,
    route_architecture,
    run_autonomous_agent,
    run_evaluator_optimizer,
    run_llm_compiler,
    run_plan_execute,
    run_react_agent,
    run_reflection_agent,
    run_reflexion_agent,
    run_replanning_agent,
    run_tree_of_thoughts,
)
from langgraph_service.agentic_rag import (
    build_agentic_rag_graph,
    create_retrieval_plan,
    get_agentic_rag_mermaid,
    run_adaptive_graph,
    run_agentic_rag,
    run_corrective_graph,
    run_self_rag_graph,
    run_tool_calling_agent,
)
from langgraph_service.human_in_loop import (
    get_approval,
    get_audit_events,
    get_hitl_mermaid,
    list_approvals,
    list_escalations,
    reset_cached_hitl_graph,
    resume_clarification,
    start_hitl_chat,
    submit_approval_decision,
)
from langgraph_service.persistence import (
    branch_from_checkpoint,
    close_sqlite_checkpointer,
    create_thread,
    delete_customer_memory,
    delete_thread_checkpoints,
    delete_thread_metadata,
    get_checkpoint_history,
    get_customer_memory,
    get_sqlite_checkpointer,
    get_thread_state,
    list_threads,
    put_customer_memory,
    replay_from_checkpoint,
    reset_cached_persistent_graph,
    run_persistent_chat,
    run_recovery_demo,
    update_thread_state,
    validate_thread_id,
)
from langgraph_service import (
    build_basic_graph,
    build_conditional_graph,
    build_sequential_graph,
    compare_native_vs_langgraph_rag,
    get_mermaid_diagram,
    run_basic_graph,
    run_chat_graph,
    run_conditional_graph,
    run_rag_graph,
    run_sequential_graph,
)
from llm import generate_response, run_tool_chat
from memory import add_message, clear_history, get_history
from rag_service.advanced_retrieval.pipeline import (
    AdvancedRetriever,
    compare_advanced_modes,
)
from rag_service.embeddings import embed_text
from rag_service.hybrid_retrieval.retriever import (
    HybridRetriever,
    compare_fusion_methods,
)
from rag_service.context_builder import build_context
from rag_service.generator import generate_answer
from rag_service.pipeline import validate_citations
from rag_service.indexing import compare_bruteforce_vs_qdrant, index_documents
from rag_service.ingestion.loaders import DocumentLoadError
from rag_service.ingestion.pipeline import (
    chunk_document,
    compare_chunking_strategies,
    compare_rag_chunking,
    index_document_chunks,
    save_uploaded_file,
)
from rag_service.pipeline import compare_normal_vs_rag, rag_pipeline
from rag_service.query_transformation.contextualizer import contextualize_query_with_meta
from rag_service.query_transformation.decomposition import decompose_query_with_meta
from rag_service.query_transformation.hyde import generate_hypothetical_document_with_meta
from rag_service.query_transformation.multi_query import generate_queries_with_meta
from rag_service.query_transformation.pipeline import (
    QueryTransformationPipeline,
    compare_strategies as compare_query_strategies,
)
from rag_service.query_transformation.query_rewriter import rewrite_query_with_meta
from rag_service.query_transformation.step_back import generate_step_back_query_with_meta
from rag_service.advanced_indexing import (
    AdvancedIndexingRetriever,
    compare_architectures,
    index_contextual,
    index_hierarchical,
    index_multi_vector,
    index_parent_child,
    index_sentence_window,
    index_small_to_big,
)
from rag_service.intelligent_rag import (
    AdaptiveRAG,
    CorrectiveRAG,
    SelfRAG,
    deterministic_route_query,
    grade_answer,
    grade_documents_batch,
    grade_evidence,
    grade_grounding,
    route_query,
)
from rag_service.retriever import retrieve_documents
from rag_service.semantic_search import compare_search, keyword_search, semantic_search
from rag_service.similarity import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
    vector_magnitude,
)
from rag_service.sparse_retrieval.retriever import (
    compare_all_retrievers,
    get_term_info,
    get_vocabulary_stats,
    search_bm25,
    search_tfidf,
)
from rag_service.vector_store import (
    close_qdrant_client,
    delete_point,
    get_collection_info,
    get_point,
    list_collections,
    search as qdrant_search,
)
from schemas import (
    AdaptiveRagRequest,
    AdvancedRagRequest,
    AdvancedSearchRequest,
    AgentArchitectureRequest,
    AgenticPlanRequest,
    AgenticRagRequest,
    AgentRequest,
    AgentResponse,
    AgentTraceStep,
    ArchitectureCompareRequest,
    ArchitectureRagRequest,
    ArchitectureSearchRequest,
    BM25SearchRequest,
    BenchmarkResponse,
    ClassificationResult,
    ClassifyRequest,
    CompareAllSearchResponse,
    CompareChunkingRequest,
    CompareChunkingResponse,
    CompareSearchResponse,
    ComplaintAnalysisResponse,
    ContextualIndexRequest,
    ContextualizeQueryRequest,
    CorrectiveRagRequest,
    CustomerMemoryRequest,
    DocumentChunkRequest,
    DocumentChunkResponse,
    DocumentIndexResponse,
    DocumentUploadResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    HITLChatRequest,
    HITLDecisionRequest,
    HITLEditRequest,
    HITLResumeRequest,
    GradeAnswerRequest,
    GradeDocumentsRequest,
    GradeGroundingRequest,
    HierarchicalIndexRequest,
    HybridCompareResponse,
    HybridDebugResponse,
    HybridRagRequest,
    HybridSearchRequest,
    HybridSearchResponse,
    IndexBuildRequest,
    IntelligentCompareRequest,
    IntelligentRouteRequest,
    KeywordSearchResponse,
    LangChainAgentResponse,
    LangChainBatchRequest,
    LangChainBatchResponse,
    LangChainMessageRequest,
    LangChainTextResponse,
    LangChainToolsResponse,
    LangGraphAdvancedSupportRequest,
    LangGraphBasicRequest,
    LangGraphChatRequest,
    LangGraphCyclicRequest,
    LangGraphDynamicRequest,
    LangGraphFanOutRequest,
    LangGraphMapReduceRequest,
    LangGraphParallelRequest,
    LangGraphRagRequest,
    LangGraphStreamRequest,
    LangGraphSubgraphRequest,
    LangGraphSupportRequest,
    MCPAdvancedChatRequest,
    MCPAdvancedInvestigateRequest,
    MCPAdvancedInvokeRequest,
    MCPChatRequest,
    MCPHelloRequest,
    MCPInvokeRequest,
    MultiAgentRequest,
    MultiVectorIndexRequest,
    ParallelAnalysisResponse,
    ParentChildIndexRequest,
    QueryCompareRequest,
    QueryTransformRequest,
    RagChatResponse,
    RagCompareChunkingRequest,
    RagCompareChunkingResponse,
    RagCompareResponse,
    RagDebugResponse,
    RagRequest,
    RagRetrieveResponse,
    RouteResponse,
    SearchRequest,
    SelfRagRequest,
    SemanticSearchResponse,
    SimilarityRequest,
    SimilarityResponse,
    SmallToBigIndexRequest,
    SparseSearchRequest,
    SparseSearchResponse,
    TermInfoResponse,
    ThreadBranchRequest,
    ThreadChatRequest,
    ThreadCreateRequest,
    ThreadReplayRequest,
    ThreadStateUpdateRequest,
    ToolChatRequest,
    ToolChatResponse,
    ToolUsed,
    TransformedSearchRequest,
    VectorCollectionInfoResponse,
    VectorCollectionsResponse,
    VectorCompareResponse,
    VectorDeleteResponse,
    VectorDocumentResponse,
    VectorIndexRequest,
    VectorIndexResponse,
    VectorSearchRequest,
    VectorSearchResponse,
    VocabularyStatsResponse,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    # Cleanly close persistent local Qdrant and SQLite checkpoint storage on shutdown.
    close_qdrant_client()
    reset_cached_persistent_graph()
    reset_cached_hitl_graph()
    close_sqlite_checkpointer()


app = FastAPI(
    title="NVIDIA NIM AI Service",
    description=(
        "Minimal FastAPI wrapper calling NVIDIA NIM via the OpenAI SDK "
        "with simple in-memory conversation history."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

HELLO_PROMPT = "Respond with exactly: Hello World, I am your assistant."

# System prompt defining the CloudDesk customer support assistant persona.
# Kept separate from conversation history so it is always preserved.
SYSTEM_PROMPT = (
    "You are a helpful customer support assistant for a software company called "
    "CloudDesk. Respond politely, clearly and concisely. Do not invent company "
    "policies or customer information."
)


class HelloResponse(BaseModel):
    response: str = Field(examples=["Hello World, I am your assistant."])


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, examples=["session-001"])
    message: str = Field(min_length=1, examples=["My name is Rahul."])


class ChatResponse(BaseModel):
    session_id: str = Field(examples=["session-001"])
    response: str = Field(examples=["Hello Rahul! How can I help you today?"])


class MessageItem(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    history: list[MessageItem]


class ClearSessionResponse(BaseModel):
    session_id: str
    cleared: bool
    message: str


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/hello", response_model=HelloResponse)
def hello() -> HelloResponse:
    """Call NVIDIA NIM and return the actual generated response."""
    try:
        text = generate_response(HELLO_PROMPT)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return HelloResponse(response=text)


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """Send system prompt, session history, and user message to NVIDIA NIM."""
    session_id = payload.session_id.strip()
    user_message = payload.message.strip()

    if not session_id:
        raise HTTPException(status_code=400, detail="session_id cannot be empty.")
    if not user_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    # Retrieve prior messages for this session (sliding window of latest 10).
    history = get_history(session_id)

    try:
        reply = generate_response(
            prompt=user_message,
            system_prompt=SYSTEM_PROMPT,
            history=history,
            temperature=0.3,
            max_tokens=512,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    # Save both turns only after the LLM call succeeds so failed calls do not
    # leave unanswered user messages in conversation history.
    add_message(session_id, "user", user_message)
    add_message(session_id, "assistant", reply)

    return ChatResponse(session_id=session_id, response=reply)


@app.get("/sessions/{session_id}/history", response_model=HistoryResponse)
def session_history(session_id: str) -> HistoryResponse:
    """Retrieve stored conversation history for a session."""
    return HistoryResponse(
        session_id=session_id,
        history=[MessageItem(**msg) for msg in get_history(session_id)],
    )


@app.delete("/sessions/{session_id}", response_model=ClearSessionResponse)
def delete_session(session_id: str) -> ClearSessionResponse:
    """Clear stored conversation history for a session."""
    cleared = clear_history(session_id)
    message = (
        f"Conversation history cleared for session '{session_id}'."
        if cleared
        else f"No conversation history found for session '{session_id}'."
    )
    return ClearSessionResponse(
        session_id=session_id,
        cleared=cleared,
        message=message,
    )


@app.post("/classify", response_model=ClassificationResult)
def classify(payload: ClassifyRequest) -> ClassificationResult:
    """Classify a single customer message into structured JSON (no memory)."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        return classify_message(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ClassificationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/chat/tools", response_model=ToolChatResponse)
def chat_with_tools(payload: ToolChatRequest) -> ToolChatResponse:
    """Chat endpoint using native LLM function calling against the business backend."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = run_tool_chat(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ToolChatResponse(
        response=result["response"],
        tools_used=[ToolUsed(**tool) for tool in result["tools_used"]],
    )


@app.post("/chat/agent", response_model=AgentResponse)
def chat_with_agent(payload: AgentRequest) -> AgentResponse:
    """Run the bounded ReAct investigation agent using read-only backend tools."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = run_agent(clean_message, include_trace=payload.include_trace)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    trace = (
        [AgentTraceStep(**step) for step in result["trace"]]
        if payload.include_trace and "trace" in result
        else None
    )
    return AgentResponse(
        response=result["response"],
        iterations=result["iterations"],
        tools_used=result["tools_used"],
        status=result["status"],
        termination_reason=result["termination_reason"],
        trace=trace,
    )


@app.post("/langchain/chat", response_model=LangChainTextResponse, tags=["LangChain"])
def langchain_chat(payload: LangChainMessageRequest) -> LangChainTextResponse:
    """Customer support chat powered by an LCEL chain and ChatNVIDIA."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        text = run_lc_support_chat(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LangChain NIM error: {exc}") from exc

    return LangChainTextResponse(response=text)


@app.post("/langchain/classify", response_model=ClassificationResult, tags=["LangChain"])
def langchain_classify(payload: LangChainMessageRequest) -> ClassificationResult:
    """Intent classification powered by LCEL + PydanticOutputParser."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        return run_lc_classification(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LangChain classification error: {exc}",
        ) from exc


@app.post("/langchain/summarize", response_model=LangChainTextResponse, tags=["LangChain"])
def langchain_summarize(payload: LangChainMessageRequest) -> LangChainTextResponse:
    """Summarize customer complaint text using an LCEL chain."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        text = run_lc_summarization(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LangChain NIM error: {exc}") from exc

    return LangChainTextResponse(response=text)


@app.post("/langchain/batch", response_model=LangChainBatchResponse, tags=["LangChain"])
def langchain_batch(payload: LangChainBatchRequest) -> LangChainBatchResponse:
    """Process multiple messages using LangChain's .batch() Runnable method."""
    cleaned = [msg.strip() for msg in payload.messages]
    if any(not msg for msg in cleaned):
        raise HTTPException(status_code=400, detail="messages cannot contain empty items.")

    try:
        responses = run_lc_support_batch(cleaned)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LangChain batch error: {exc}") from exc

    return LangChainBatchResponse(responses=responses)


@app.post("/langchain/analyze", response_model=ComplaintAnalysisResponse, tags=["LangChain"])
def langchain_analyze(payload: LangChainMessageRequest) -> ComplaintAnalysisResponse:
    """Full workflow: normalize -> preserve -> parallel analysis -> branch -> reply."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = run_lc_analyze(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LangChain workflow error: {exc}") from exc

    return ComplaintAnalysisResponse(**result)


@app.post("/langchain/parallel", response_model=ParallelAnalysisResponse, tags=["LangChain"])
def langchain_parallel(payload: LangChainMessageRequest) -> ParallelAnalysisResponse:
    """Execute classification, sentiment analysis, and summarization concurrently."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = run_lc_parallel(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LangChain parallel error: {exc}") from exc

    return ParallelAnalysisResponse(**result)


@app.post("/langchain/route", response_model=RouteResponse, tags=["LangChain"])
def langchain_route(payload: LangChainMessageRequest) -> RouteResponse:
    """Classify a message and route it to a specialized response chain via RunnableBranch."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = run_lc_route(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LangChain routing error: {exc}") from exc

    return RouteResponse(**result)


@app.post("/langchain/benchmark", response_model=BenchmarkResponse, tags=["LangChain"])
def langchain_benchmark(payload: LangChainMessageRequest) -> BenchmarkResponse:
    """Benchmark sequential vs. parallel execution of classification, sentiment, and summary."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = run_lc_benchmark(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LangChain benchmark error: {exc}") from exc

    return BenchmarkResponse(**result)


@app.post("/langchain/tools", response_model=LangChainToolsResponse, tags=["LangChain"])
def langchain_tools(payload: LangChainMessageRequest) -> LangChainToolsResponse:
    """Demonstrate ChatNVIDIA.bind_tools() with manual tool execution."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = run_lc_bind_tools(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return LangChainToolsResponse(
        response=result["response"],
        tools_used=[ToolUsed(**t) for t in result["tools_used"]],
        execution_time_ms=result["execution_time_ms"],
    )


@app.post("/langchain/agent", response_model=LangChainAgentResponse, tags=["LangChain"])
def langchain_agent(payload: LangChainMessageRequest) -> LangChainAgentResponse:
    """Run the modern LangChain create_agent() with execution-limit middleware."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = run_lc_agent(clean_message)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return LangChainAgentResponse(**result)


@app.post("/embeddings", response_model=EmbeddingResponse, tags=["Embeddings & Search"])
def create_embedding(payload: EmbeddingRequest) -> EmbeddingResponse:
    """Generate an embedding vector via NVIDIA NIM and return dimensions/magnitude."""
    clean_text = payload.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="text cannot be empty.")

    try:
        vector = embed_text(clean_text, input_type="query")
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return EmbeddingResponse(
        dimensions=len(vector),
        magnitude=round(vector_magnitude(vector), 6),
        embedding=vector,
    )


@app.post("/similarity", response_model=SimilarityResponse, tags=["Embeddings & Search"])
def compute_similarity(payload: SimilarityRequest) -> SimilarityResponse:
    """Embed two texts and compute cosine similarity, Euclidean distance, and dot product."""
    t1 = payload.text1.strip()
    t2 = payload.text2.strip()
    if not t1 or not t2:
        raise HTTPException(status_code=400, detail="text1 and text2 cannot be empty.")

    try:
        v1 = embed_text(t1, input_type="query")
        v2 = embed_text(t2, input_type="query")
        return SimilarityResponse(
            dimensions=len(v1),
            cosine_similarity=round(cosine_similarity(v1, v2), 6),
            euclidean_distance=round(euclidean_distance(v1, v2), 6),
            dot_product=round(dot_product(v1, v2), 6),
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/semantic", response_model=SemanticSearchResponse, tags=["Embeddings & Search"])
def search_semantic(payload: SearchRequest) -> SemanticSearchResponse:
    """Perform brute-force semantic search over CloudDesk support documents."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        results = semantic_search(clean_query, top_k=payload.top_k, metric=payload.metric)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return SemanticSearchResponse(
        query=clean_query,
        metric=payload.metric,
        results=results,
    )


@app.post("/search/keyword", response_model=KeywordSearchResponse, tags=["Embeddings & Search"])
def search_keyword(payload: SearchRequest) -> KeywordSearchResponse:
    """Perform simple word-overlap keyword search over CloudDesk support documents."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    results = keyword_search(clean_query, top_k=payload.top_k)
    return KeywordSearchResponse(query=clean_query, results=results)


@app.post("/search/compare", response_model=CompareSearchResponse, tags=["Embeddings & Search"])
def search_compare(payload: SearchRequest) -> CompareSearchResponse:
    """Compare keyword search and semantic search side by side for the same query."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        comparison = compare_search(clean_query, top_k=payload.top_k, metric=payload.metric)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return CompareSearchResponse(**comparison)


@app.post("/vector/index", response_model=VectorIndexResponse, tags=["Qdrant Vector DB"])
def vector_index(payload: VectorIndexRequest = VectorIndexRequest()) -> VectorIndexResponse:
    """Validate, embed (reusing cache), and batch upsert all docs into local Qdrant."""
    try:
        stats = index_documents(force_reindex=payload.force_reindex)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return VectorIndexResponse(**stats)


@app.get("/vector/collections", response_model=VectorCollectionsResponse, tags=["Qdrant Vector DB"])
def vector_collections() -> VectorCollectionsResponse:
    """List available Qdrant collections."""
    try:
        return VectorCollectionsResponse(collections=list_collections())
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/vector/collections/info", response_model=VectorCollectionInfoResponse, tags=["Qdrant Vector DB"])
def vector_collection_info() -> VectorCollectionInfoResponse:
    """Return clouddesk_knowledge collection configuration and point count."""
    try:
        return VectorCollectionInfoResponse(**get_collection_info())
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/vector/search", response_model=VectorSearchResponse, tags=["Qdrant Vector DB"])
def vector_search(payload: VectorSearchRequest) -> VectorSearchResponse:
    """Search Qdrant using query_points() with optional metadata filters."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        results = qdrant_search(
            clean_query,
            top_k=payload.top_k,
            category=payload.category,
            categories=payload.categories,
            document_id=payload.document_id,
            exclude_categories=payload.exclude_categories,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return VectorSearchResponse(query=clean_query, results=results)


@app.get("/vector/documents/{document_id}", response_model=VectorDocumentResponse, tags=["Qdrant Vector DB"])
def vector_get_document(document_id: str) -> VectorDocumentResponse:
    """Retrieve a single indexed document from Qdrant by document ID."""
    try:
        doc = get_point(document_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if doc is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{document_id}' not found in Qdrant.",
        )
    return VectorDocumentResponse(**doc)


@app.delete("/vector/documents/{document_id}", response_model=VectorDeleteResponse, tags=["Qdrant Vector DB"])
def vector_delete_document(document_id: str) -> VectorDeleteResponse:
    """Delete an indexed document from Qdrant by document ID."""
    try:
        deleted = delete_point(document_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{document_id}' not found in Qdrant.",
        )
    return VectorDeleteResponse(
        document_id=document_id,
        deleted=True,
        message=f"Document '{document_id}' deleted from Qdrant.",
    )


@app.post("/vector/compare", response_model=VectorCompareResponse, tags=["Qdrant Vector DB"])
def vector_compare(payload: VectorSearchRequest) -> VectorCompareResponse:
    """Compare NumPy brute-force search vs. Qdrant retrieval (embedding time separated)."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        result = compare_bruteforce_vs_qdrant(
            clean_query,
            top_k=payload.top_k,
            category=payload.category,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return VectorCompareResponse(**result)


@app.post("/rag/chat", response_model=RagChatResponse, tags=["RAG"])
def rag_chat(payload: RagRequest) -> RagChatResponse:
    """Run the full RAG pipeline (retrieve -> context -> generate -> validate citations)."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = rag_pipeline(
            clean_message,
            top_k=payload.top_k,
            score_threshold=payload.score_threshold,
            category=payload.category,
            max_context_chars=payload.max_context_chars,
            backend=payload.backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return RagChatResponse(**result)


@app.post("/rag/retrieve", response_model=RagRetrieveResponse, tags=["RAG"])
def rag_retrieve(payload: RagRequest) -> RagRetrieveResponse:
    """Retrieve matching documents without generating an answer."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    import time

    start = time.perf_counter()
    try:
        docs = retrieve_documents(
            clean_message,
            top_k=payload.top_k,
            score_threshold=payload.score_threshold,
            category=payload.category,
            backend=payload.backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    return RagRetrieveResponse(
        query=clean_message,
        documents=docs,
        retrieval_time_ms=elapsed_ms,
    )


@app.post("/rag/compare", response_model=RagCompareResponse, tags=["RAG"])
def rag_compare(payload: RagRequest) -> RagCompareResponse:
    """Compare ungrounded normal LLM answer vs. grounded RAG answer."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = compare_normal_vs_rag(
            clean_message,
            top_k=payload.top_k,
            score_threshold=payload.score_threshold,
            category=payload.category,
            backend=payload.backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return RagCompareResponse(**result)


@app.post("/rag/debug", response_model=RagDebugResponse, tags=["RAG"])
def rag_debug(payload: RagRequest) -> RagDebugResponse:
    """Return full observable RAG trace (no API keys or private reasoning)."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = rag_pipeline(
            clean_message,
            top_k=payload.top_k,
            score_threshold=payload.score_threshold,
            category=payload.category,
            max_context_chars=payload.max_context_chars,
            backend=payload.backend,
            include_debug=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return RagDebugResponse(**result)


@app.post("/documents/upload", response_model=DocumentUploadResponse, tags=["Document Ingestion"])
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    """Validate and safely store an uploaded PDF, Markdown, TXT, or JSON document."""
    filename = file.filename or ""
    content = await file.read()
    try:
        saved = save_uploaded_file(filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DocumentUploadResponse(**saved)


@app.post("/documents/chunk", response_model=DocumentChunkResponse, tags=["Document Ingestion"])
def chunk_single_document(payload: DocumentChunkRequest) -> DocumentChunkResponse:
    """Load, clean, chunk, and attach metadata for a document."""
    try:
        result = chunk_document(
            payload.document_id,
            strategy=payload.strategy,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DocumentLoadError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return DocumentChunkResponse(**result)


@app.post("/documents/index", response_model=DocumentIndexResponse, tags=["Document Ingestion"])
def index_single_document(payload: DocumentChunkRequest) -> DocumentIndexResponse:
    """Chunk and index a document into a strategy-specific Qdrant collection."""
    try:
        result = index_document_chunks(
            payload.document_id,
            strategy=payload.strategy,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DocumentLoadError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return DocumentIndexResponse(**result)


@app.post("/documents/compare-chunking", response_model=CompareChunkingResponse, tags=["Document Ingestion"])
def compare_chunking(payload: CompareChunkingRequest) -> CompareChunkingResponse:
    """Compare multiple chunking strategies on the same document."""
    try:
        result = compare_chunking_strategies(
            payload.document_id,
            strategies=payload.strategies,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DocumentLoadError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return CompareChunkingResponse(**result)


@app.post("/rag/compare-chunking", response_model=RagCompareChunkingResponse, tags=["RAG"])
def rag_compare_chunking(payload: RagCompareChunkingRequest) -> RagCompareChunkingResponse:
    """Run the same question against collections built with different chunking strategies."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        result = compare_rag_chunking(
            clean_message,
            collections=payload.collections,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return RagCompareChunkingResponse(**result)


@app.post("/search/tfidf", response_model=SparseSearchResponse, tags=["Sparse Retrieval"])
def search_tfidf_endpoint(payload: SparseSearchRequest) -> SparseSearchResponse:
    """Rank CloudDesk chunks using scratch-built TF-IDF and cosine similarity."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        results = search_tfidf(clean_query, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return SparseSearchResponse(query=clean_query, metric="tfidf_cosine", results=results)


@app.post("/search/bm25", response_model=SparseSearchResponse, tags=["Sparse Retrieval"])
def search_bm25_endpoint(payload: BM25SearchRequest) -> SparseSearchResponse:
    """Rank CloudDesk chunks using scratch-built BM25 Okapi."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        results = search_bm25(clean_query, top_k=payload.top_k, k1=payload.k1, b=payload.b)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return SparseSearchResponse(query=clean_query, metric="bm25_okapi", results=results)


@app.get("/search/vocabulary", response_model=VocabularyStatsResponse, tags=["Sparse Retrieval"])
def search_vocabulary_endpoint() -> VocabularyStatsResponse:
    """Return inverted-index vocabulary size, document count, and average doc length."""
    return VocabularyStatsResponse(**get_vocabulary_stats())


@app.get("/search/term/{term}", response_model=TermInfoResponse, tags=["Sparse Retrieval"])
def search_term_endpoint(term: str) -> TermInfoResponse:
    """Return term frequency, document frequency, IDF variants, and posting list."""
    try:
        return TermInfoResponse(**get_term_info(term))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/search/compare-all", response_model=CompareAllSearchResponse, tags=["Sparse Retrieval"])
def search_compare_all_endpoint(payload: SparseSearchRequest) -> CompareAllSearchResponse:
    """Compare keyword, TF-IDF, BM25, and dense Qdrant search side by side."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        return CompareAllSearchResponse(**compare_all_retrievers(clean_query, top_k=payload.top_k))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/search/hybrid", response_model=HybridSearchResponse, tags=["Hybrid Retrieval"])
def search_hybrid_endpoint(payload: HybridSearchRequest) -> HybridSearchResponse:
    """Run hybrid BM25 + dense vector retrieval with configurable fusion."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        res = HybridRetriever().search(
            clean_query,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            fusion_method=payload.fusion_method,
            alpha=payload.alpha,
            rrf_k=payload.rrf_k,
            bm25_weight=payload.bm25_weight,
            dense_weight=payload.dense_weight,
            normalization=payload.normalization,
            category=payload.category,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return HybridSearchResponse(**res)


@app.post("/search/fusion/compare", response_model=HybridCompareResponse, tags=["Hybrid Retrieval"])
def search_fusion_compare_endpoint(payload: HybridSearchRequest) -> HybridCompareResponse:
    """Compare BM25, dense, weighted score fusion, RRF, and weighted RRF."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        res = compare_fusion_methods(
            clean_query,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            alpha=payload.alpha,
            rrf_k=payload.rrf_k,
            category=payload.category,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return HybridCompareResponse(**res)


@app.post("/search/fusion/debug", response_model=HybridDebugResponse, tags=["Hybrid Retrieval"])
def search_fusion_debug_endpoint(payload: HybridSearchRequest) -> HybridDebugResponse:
    """Return raw sparse/dense candidates, normalized scores, fusion breakdown, and latency."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        res = HybridRetriever().search(
            clean_query,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            fusion_method=payload.fusion_method,
            alpha=payload.alpha,
            rrf_k=payload.rrf_k,
            bm25_weight=payload.bm25_weight,
            dense_weight=payload.dense_weight,
            normalization=payload.normalization,
            category=payload.category,
            dense_backend=payload.dense_backend,
            debug=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return HybridDebugResponse(**res)


@app.post("/rag/hybrid", tags=["RAG"])
def rag_hybrid_endpoint(payload: HybridRagRequest) -> dict:
    """Retrieve context via HybridRetriever and generate a grounded cited answer."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        ret = HybridRetriever().search(
            clean_message,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            fusion_method=payload.fusion_method,
            alpha=payload.alpha,
            rrf_k=payload.rrf_k,
            category=payload.category,
            dense_backend=payload.dense_backend,
        )
        context_docs = [
            {
                "document_id": item["document_id"],
                "title": item["chunk_id"],
                "category": item["category"],
                "content": item["content"],
                "score": item["fusion_score"],
            }
            for item in ret["results"]
        ]
        context, included = build_context(context_docs)
        if not included:
            return {
                "answer": "I could not find sufficient information in the CloudDesk knowledge base to answer that question.",
                "degraded": ret["degraded"],
                "degraded_reason": ret["degraded_reason"],
                "sources": [],
                "cited_sources": [],
                "unsupported_citations": [],
                "retrieval_latency_ms": ret["latency_ms"],
            }
        answer, gen_meta = generate_answer(clean_message, context)
        cit = validate_citations(answer, included)
        return {
            "answer": answer,
            "fusion_method": payload.fusion_method,
            "degraded": ret["degraded"],
            "degraded_reason": ret["degraded_reason"],
            "sources": ret["results"],
            "cited_sources": cit["cited_sources"],
            "unsupported_citations": cit["unsupported_citations"],
            "retrieval_latency_ms": ret["latency_ms"],
            "generation_time_ms": gen_meta["generation_time_ms"],
            "token_usage": gen_meta["token_usage"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/rerank", tags=["Advanced Retrieval"])
def search_rerank_endpoint(payload: AdvancedSearchRequest) -> dict:
    """Two-stage retrieval: hybrid candidates -> cross-encoder reranking."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        return AdvancedRetriever().search(
            clean_query,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            rerank=True,
            use_mmr=False,
            category=payload.category,
            deduplicate=payload.deduplicate,
            similarity_threshold=payload.similarity_threshold,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/mmr", tags=["Advanced Retrieval"])
def search_mmr_endpoint(payload: AdvancedSearchRequest) -> dict:
    """Hybrid retrieval followed by Maximal Marginal Relevance diversity selection."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        return AdvancedRetriever().search(
            clean_query,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            rerank=False,
            use_mmr=True,
            lambda_mult=payload.lambda_mult,
            category=payload.category,
            deduplicate=payload.deduplicate,
            similarity_threshold=payload.similarity_threshold,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/advanced", tags=["Advanced Retrieval"])
def search_advanced_endpoint(payload: AdvancedSearchRequest) -> dict:
    """Configurable advanced retrieval (hybrid + dedupe + optional rerank + optional MMR)."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        return AdvancedRetriever().search(
            clean_query,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            rerank=payload.rerank,
            use_mmr=payload.use_mmr,
            lambda_mult=payload.lambda_mult,
            category=payload.category,
            deduplicate=payload.deduplicate,
            similarity_threshold=payload.similarity_threshold,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/rerank/compare", tags=["Advanced Retrieval"])
def search_rerank_compare_endpoint(payload: AdvancedSearchRequest) -> dict:
    """Compare dense, hybrid, hybrid+rerank, hybrid+MMR, and hybrid+rerank+MMR."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        return compare_advanced_modes(
            clean_query,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            lambda_mult=payload.lambda_mult,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/advanced", tags=["RAG"])
def rag_advanced_endpoint(payload: AdvancedRagRequest) -> dict:
    """RAG pipeline powered by AdvancedRetriever (hybrid + rerank + MMR + citations)."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        ret = AdvancedRetriever().search(
            clean_message,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            rerank=payload.rerank,
            use_mmr=payload.use_mmr,
            lambda_mult=payload.lambda_mult,
            category=payload.category,
            dense_backend=payload.dense_backend,
        )
        context_docs = [
            {
                "document_id": item["document_id"],
                "title": item["chunk_id"],
                "category": item["category"],
                "content": item["content"],
                "score": item.get("rerank_score") if item.get("rerank_score") is not None else item.get("fusion_score", 0.0),
            }
            for item in ret["results"]
        ]
        context, included = build_context(context_docs)
        if not included:
            return {
                "answer": "I could not find sufficient information in the CloudDesk knowledge base to answer that question.",
                "degraded": ret["degraded"],
                "degraded_reason": ret["degraded_reason"],
                "sources": [],
                "cited_sources": [],
                "unsupported_citations": [],
                "retrieval_latency_ms": ret["retrieval_latency_ms"],
                "reranking_latency_ms": ret["reranking_latency_ms"],
                "generation_latency_ms": 0.0,
            }
        answer, gen_meta = generate_answer(clean_message, context)
        cit = validate_citations(answer, included)
        return {
            "answer": answer,
            "degraded": ret["degraded"],
            "degraded_reason": ret["degraded_reason"],
            "sources": ret["results"],
            "cited_sources": cit["cited_sources"],
            "unsupported_citations": cit["unsupported_citations"],
            "retrieval_latency_ms": ret["retrieval_latency_ms"],
            "reranking_latency_ms": ret["reranking_latency_ms"],
            "generation_latency_ms": gen_meta["generation_time_ms"],
            "total_latency_ms": round(
                ret["total_latency_ms"] + gen_meta["generation_time_ms"], 2
            ),
            "avg_pairwise_similarity": ret["avg_pairwise_similarity"],
            "token_usage": gen_meta["token_usage"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/query/rewrite", tags=["Query Transformation"])
def query_rewrite_endpoint(payload: QueryTransformRequest) -> dict:
    """Rewrite an informal or ambiguous query into a clear retrieval query."""
    try:
        return rewrite_query_with_meta(payload.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/multi", tags=["Query Transformation"])
def query_multi_endpoint(payload: QueryTransformRequest) -> dict:
    """Generate alternative search queries representing multiple perspectives."""
    try:
        return generate_queries_with_meta(payload.query, num_queries=payload.num_queries)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/hyde", tags=["Query Transformation"])
def query_hyde_endpoint(payload: QueryTransformRequest) -> dict:
    """Generate an unverified hypothetical document for HyDE retrieval."""
    try:
        return generate_hypothetical_document_with_meta(payload.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/step-back", tags=["Query Transformation"])
def query_step_back_endpoint(payload: QueryTransformRequest) -> dict:
    """Generate a broader conceptual step-back question."""
    try:
        return generate_step_back_query_with_meta(payload.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/decompose", tags=["Query Transformation"])
def query_decompose_endpoint(payload: QueryTransformRequest) -> dict:
    """Decompose a complex multi-part question into independent subquestions."""
    try:
        return decompose_query_with_meta(payload.query, max_subquestions=max(2, payload.num_queries))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/contextualize", tags=["Query Transformation"])
def query_contextualize_endpoint(payload: ContextualizeQueryRequest) -> dict:
    """Convert a conversational follow-up into a standalone query using session memory."""
    clean_sid = payload.session_id.strip()
    if not clean_sid:
        raise HTTPException(status_code=400, detail="session_id cannot be empty.")
    try:
        history = get_history(clean_sid)
        return contextualize_query_with_meta(payload.message, history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/search/transformed", tags=["Query Transformation"])
def search_transformed_endpoint(payload: TransformedSearchRequest) -> dict:
    """Transform query using the selected strategy and retrieve fused results."""
    try:
        history = get_history(payload.session_id.strip()) if payload.session_id else None
        return QueryTransformationPipeline().retrieve(
            payload.query,
            strategy=payload.strategy,
            num_queries=payload.num_queries,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            chat_history=history,
            rerank=payload.rerank,
            category=payload.category,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/transformed", tags=["RAG"])
def rag_transformed_endpoint(payload: TransformedSearchRequest) -> dict:
    """Execute full query transformation, retrieval, optional rerank, and RAG answer."""
    try:
        history = get_history(payload.session_id.strip()) if payload.session_id else None
        return QueryTransformationPipeline().run_rag(
            payload.query,
            strategy=payload.strategy,
            num_queries=payload.num_queries,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            chat_history=history,
            rerank=payload.rerank,
            category=payload.category,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/query/compare", tags=["Query Transformation"])
def query_compare_endpoint(payload: QueryCompareRequest) -> dict:
    """Compare retrieval across multiple query transformation strategies."""
    try:
        return compare_query_strategies(
            payload.query,
            strategies=payload.strategies,
            num_queries=payload.num_queries,
            top_k=payload.top_k,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/rerank", tags=["Advanced Retrieval"])
def search_rerank_endpoint(payload: AdvancedSearchRequest) -> dict:
    """Two-stage retrieval: hybrid candidates -> cross-encoder reranking."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        return AdvancedRetriever().search(
            clean_query,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            rerank=True,
            use_mmr=False,
            category=payload.category,
            deduplicate=payload.deduplicate,
            similarity_threshold=payload.similarity_threshold,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/mmr", tags=["Advanced Retrieval"])
def search_mmr_endpoint(payload: AdvancedSearchRequest) -> dict:
    """Hybrid retrieval followed by Maximal Marginal Relevance diversity selection."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        return AdvancedRetriever().search(
            clean_query,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            rerank=False,
            use_mmr=True,
            lambda_mult=payload.lambda_mult,
            category=payload.category,
            deduplicate=payload.deduplicate,
            similarity_threshold=payload.similarity_threshold,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/advanced", tags=["Advanced Retrieval"])
def search_advanced_endpoint(payload: AdvancedSearchRequest) -> dict:
    """Configurable advanced retrieval (hybrid + dedupe + optional rerank + optional MMR)."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        return AdvancedRetriever().search(
            clean_query,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            rerank=payload.rerank,
            use_mmr=payload.use_mmr,
            lambda_mult=payload.lambda_mult,
            category=payload.category,
            deduplicate=payload.deduplicate,
            similarity_threshold=payload.similarity_threshold,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/rerank/compare", tags=["Advanced Retrieval"])
def search_rerank_compare_endpoint(payload: AdvancedSearchRequest) -> dict:
    """Compare dense, hybrid, hybrid+rerank, hybrid+MMR, and hybrid+rerank+MMR."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        return compare_advanced_modes(
            clean_query,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            lambda_mult=payload.lambda_mult,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/advanced", tags=["RAG"])
def rag_advanced_endpoint(payload: AdvancedRagRequest) -> dict:
    """RAG pipeline powered by AdvancedRetriever (hybrid + rerank + MMR + citations)."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        ret = AdvancedRetriever().search(
            clean_message,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
            rerank=payload.rerank,
            use_mmr=payload.use_mmr,
            lambda_mult=payload.lambda_mult,
            category=payload.category,
            dense_backend=payload.dense_backend,
        )
        context_docs = [
            {
                "document_id": item["document_id"],
                "title": item["chunk_id"],
                "category": item["category"],
                "content": item["content"],
                "score": item.get("rerank_score") if item.get("rerank_score") is not None else item.get("fusion_score", 0.0),
            }
            for item in ret["results"]
        ]
        context, included = build_context(context_docs)
        if not included:
            return {
                "answer": "I could not find sufficient information in the CloudDesk knowledge base to answer that question.",
                "degraded": ret["degraded"],
                "degraded_reason": ret["degraded_reason"],
                "sources": [],
                "cited_sources": [],
                "unsupported_citations": [],
                "retrieval_latency_ms": ret["retrieval_latency_ms"],
                "reranking_latency_ms": ret["reranking_latency_ms"],
                "generation_latency_ms": 0.0,
            }
        answer, gen_meta = generate_answer(clean_message, context)
        cit = validate_citations(answer, included)
        return {
            "answer": answer,
            "degraded": ret["degraded"],
            "degraded_reason": ret["degraded_reason"],
            "sources": ret["results"],
            "cited_sources": cit["cited_sources"],
            "unsupported_citations": cit["unsupported_citations"],
            "retrieval_latency_ms": ret["retrieval_latency_ms"],
            "reranking_latency_ms": ret["reranking_latency_ms"],
            "generation_latency_ms": gen_meta["generation_time_ms"],
            "total_latency_ms": round(
                ret["total_latency_ms"] + gen_meta["generation_time_ms"], 2
            ),
            "avg_pairwise_similarity": ret["avg_pairwise_similarity"],
            "token_usage": gen_meta["token_usage"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/query/rewrite", tags=["Query Transformation"])
def query_rewrite_endpoint(payload: QueryTransformRequest) -> dict:
    """Rewrite an informal or ambiguous query into a clear retrieval query."""
    try:
        return rewrite_query_with_meta(payload.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/multi", tags=["Query Transformation"])
def query_multi_endpoint(payload: QueryTransformRequest) -> dict:
    """Generate alternative search queries representing multiple perspectives."""
    try:
        return generate_queries_with_meta(payload.query, num_queries=payload.num_queries)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/hyde", tags=["Query Transformation"])
def query_hyde_endpoint(payload: QueryTransformRequest) -> dict:
    """Generate an unverified hypothetical document for HyDE retrieval."""
    try:
        return generate_hypothetical_document_with_meta(payload.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/step-back", tags=["Query Transformation"])
def query_step_back_endpoint(payload: QueryTransformRequest) -> dict:
    """Generate a broader conceptual step-back question."""
    try:
        return generate_step_back_query_with_meta(payload.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/decompose", tags=["Query Transformation"])
def query_decompose_endpoint(payload: QueryTransformRequest) -> dict:
    """Decompose a complex multi-part question into independent subquestions."""
    try:
        return decompose_query_with_meta(payload.query, max_subquestions=max(2, payload.num_queries))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query/contextualize", tags=["Query Transformation"])
def query_contextualize_endpoint(payload: ContextualizeQueryRequest) -> dict:
    """Convert a conversational follow-up into a standalone query using session memory."""
    clean_sid = payload.session_id.strip()
    if not clean_sid:
        raise HTTPException(status_code=400, detail="session_id cannot be empty.")
    try:
        history = get_history(clean_sid)
        return contextualize_query_with_meta(payload.message, history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/search/transformed", tags=["Query Transformation"])
def search_transformed_endpoint(payload: TransformedSearchRequest) -> dict:
    """Transform query using the selected strategy and retrieve fused results."""
    try:
        history = get_history(payload.session_id.strip()) if payload.session_id else None
        return QueryTransformationPipeline().retrieve(
            payload.query,
            strategy=payload.strategy,
            num_queries=payload.num_queries,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            chat_history=history,
            rerank=payload.rerank,
            category=payload.category,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/transformed", tags=["RAG"])
def rag_transformed_endpoint(payload: TransformedSearchRequest) -> dict:
    """Execute full query transformation, retrieval, optional rerank, and RAG answer."""
    try:
        history = get_history(payload.session_id.strip()) if payload.session_id else None
        return QueryTransformationPipeline().run_rag(
            payload.query,
            strategy=payload.strategy,
            num_queries=payload.num_queries,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            chat_history=history,
            rerank=payload.rerank,
            category=payload.category,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/query/compare", tags=["Query Transformation"])
def query_compare_endpoint(payload: QueryCompareRequest) -> dict:
    """Compare retrieval across multiple query transformation strategies."""
    try:
        return compare_query_strategies(
            payload.query,
            strategies=payload.strategies,
            num_queries=payload.num_queries,
            top_k=payload.top_k,
            dense_backend=payload.dense_backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/index/parent-child", tags=["Advanced Indexing"])
def index_parent_child_endpoint(payload: ParentChildIndexRequest) -> dict:
    """Build the Parent-Child index (child vectors + parent JSON store)."""
    try:
        return index_parent_child(
            parent_chunk_size=payload.parent_chunk_size,
            child_chunk_size=payload.child_chunk_size,
            child_chunk_overlap=payload.child_chunk_overlap,
            force_reindex=payload.force_reindex,
            backend=payload.backend,
            document_ids=payload.document_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/index/small-to-big", tags=["Advanced Indexing"])
def index_small_to_big_endpoint(payload: SmallToBigIndexRequest) -> dict:
    """Build the ordered small-chunk index used by flat and small_to_big strategies."""
    try:
        return index_small_to_big(
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            force_reindex=payload.force_reindex,
            backend=payload.backend,
            document_ids=payload.document_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/index/sentence-window", tags=["Advanced Indexing"])
def index_sentence_window_endpoint(payload: IndexBuildRequest) -> dict:
    """Build the sentence-level index with positional neighbor metadata."""
    try:
        return index_sentence_window(
            force_reindex=payload.force_reindex,
            backend=payload.backend,
            document_ids=payload.document_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/index/contextual", tags=["Advanced Indexing"])
def index_contextual_endpoint(payload: ContextualIndexRequest) -> dict:
    """Generate contextual descriptions and build contextualized dense + BM25 indexes."""
    try:
        return index_contextual(
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            force_reindex=payload.force_reindex,
            backend=payload.backend,
            document_ids=payload.document_ids,
            use_llm=payload.use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/index/multi-vector", tags=["Advanced Indexing"])
def index_multi_vector_endpoint(payload: MultiVectorIndexRequest) -> dict:
    """Generate and index multiple representations (original, title, summary, questions)."""
    try:
        return index_multi_vector(
            max_representations=payload.max_representations,
            force_reindex=payload.force_reindex,
            backend=payload.backend,
            document_ids=payload.document_ids,
            use_llm=payload.use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/index/hierarchical", tags=["Advanced Indexing"])
def index_hierarchical_endpoint(payload: HierarchicalIndexRequest) -> dict:
    """Build the 3-level hierarchical document index (doc -> section -> chunk)."""
    try:
        return index_hierarchical(
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            force_reindex=payload.force_reindex,
            backend=payload.backend,
            document_ids=payload.document_ids,
            use_llm=payload.use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/architecture", tags=["Advanced Indexing"])
def search_architecture_endpoint(payload: ArchitectureSearchRequest) -> dict:
    """Retrieve using any supported indexing architecture."""
    try:
        return AdvancedIndexingRetriever().search(
            payload.query,
            strategy=payload.strategy,
            top_k=payload.top_k,
            expansion_size=payload.expansion_size,
            window_size=payload.window_size,
            representation_types=payload.representation_types,
            aggregation=payload.aggregation,
            top_docs=payload.top_docs,
            top_sections=payload.top_sections,
            allow_flat_fallback=payload.allow_flat_fallback,
            backend=payload.backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/search/architecture/compare", tags=["Advanced Indexing"])
def search_architecture_compare_endpoint(payload: ArchitectureCompareRequest) -> dict:
    """Compare all supported document indexing and retrieval architectures."""
    try:
        return compare_architectures(
            payload.query,
            top_k=payload.top_k,
            strategies=payload.strategies,
            expansion_size=payload.expansion_size,
            window_size=payload.window_size,
            backend=payload.backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/architecture", tags=["RAG"])
def rag_architecture_endpoint(payload: ArchitectureRagRequest) -> dict:
    """Execute the selected indexing architecture and generate a grounded cited answer."""
    try:
        return AdvancedIndexingRetriever().run_rag(
            payload.message,
            strategy=payload.strategy,
            top_k=payload.top_k,
            expansion_size=payload.expansion_size,
            window_size=payload.window_size,
            representation_types=payload.representation_types,
            aggregation=payload.aggregation,
            max_context_chars=payload.max_context_chars,
            backend=payload.backend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/route", tags=["Intelligent RAG"])
def rag_route_endpoint(payload: IntelligentRouteRequest) -> dict:
    """Classify query complexity and return the selected processing route."""
    try:
        history = get_history(payload.session_id.strip()) if payload.session_id else None
        if payload.use_deterministic_router:
            return deterministic_route_query(payload.query, chat_history=history)
        return route_query(payload.query, chat_history=history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/grade/documents", tags=["Intelligent RAG"])
def rag_grade_documents_endpoint(payload: GradeDocumentsRequest) -> dict:
    """Evaluate relevance of retrieved documents to a query."""
    try:
        grades = grade_documents_batch(payload.query, payload.documents)
        return {"query": payload.query, "grades": grades}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/grade/evidence", tags=["Intelligent RAG"])
def rag_grade_evidence_endpoint(payload: GradeDocumentsRequest) -> dict:
    """Evaluate whether combined documents contain sufficient evidence."""
    try:
        return grade_evidence(payload.query, payload.documents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/grade/grounding", tags=["Intelligent RAG"])
def rag_grade_grounding_endpoint(payload: GradeGroundingRequest) -> dict:
    """Check whether an answer's claims and citations are supported by evidence."""
    try:
        return grade_grounding(payload.answer, payload.documents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/grade/answer", tags=["Intelligent RAG"])
def rag_grade_answer_endpoint(payload: GradeAnswerRequest) -> dict:
    """Evaluate answer relevance, completeness, and clarity independently of grounding."""
    try:
        return grade_answer(payload.query, payload.answer)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/adaptive", tags=["Intelligent RAG"])
def rag_adaptive_endpoint(payload: AdaptiveRagRequest) -> dict:
    """Execute Adaptive RAG with dynamic query routing."""
    try:
        history = get_history(payload.session_id.strip()) if payload.session_id else None
        return AdaptiveRAG(backend=payload.backend).run(
            payload.query,
            chat_history=history,
            use_deterministic_router=payload.use_deterministic_router,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/corrective", tags=["Intelligent RAG"])
def rag_corrective_endpoint(payload: CorrectiveRagRequest) -> dict:
    """Execute Corrective RAG (CRAG-inspired) using the local knowledge base."""
    try:
        return CorrectiveRAG(backend=payload.backend).run(
            payload.query, max_retries=payload.max_retries
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/self", tags=["Intelligent RAG"])
def rag_self_endpoint(payload: SelfRagRequest) -> dict:
    """Execute the Self-RAG-inspired reflection and verification loop."""
    try:
        return SelfRAG(backend=payload.backend).run(
            payload.query, max_iterations=payload.max_iterations
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/rag/intelligent/compare", tags=["Intelligent RAG"])
def rag_intelligent_compare_endpoint(payload: IntelligentCompareRequest) -> dict:
    """Compare Basic, Advanced, Adaptive, Corrective, and Self-RAG-inspired workflows."""
    results: list[dict] = []
    runners = [
        ("basic_rag", lambda: rag_pipeline(payload.query, top_k=4, backend=payload.backend)),
        (
            "advanced_rag",
            lambda: AdvancedRetriever().search(
                payload.query, top_k=5, rerank=False, use_mmr=True, dense_backend=payload.backend
            ),
        ),
        ("adaptive_rag", lambda: AdaptiveRAG(backend=payload.backend).run(payload.query)),
        (
            "corrective_rag",
            lambda: CorrectiveRAG(backend=payload.backend).run(
                payload.query, max_retries=payload.max_retries
            ),
        ),
        (
            "self_rag",
            lambda: SelfRAG(backend=payload.backend).run(
                payload.query, max_iterations=payload.max_iterations
            ),
        ),
    ]
    for name, fn in runners:
        try:
            out = fn()
            results.append({"workflow": name, "status": "ok", "result": out})
        except Exception as exc:
            results.append({"workflow": name, "status": "error", "error": str(exc)})
    return {"query": payload.query, "backend": payload.backend, "comparisons": results}


@app.post("/langgraph/basic", tags=["LangGraph"])
def langgraph_basic_endpoint(payload: LangGraphBasicRequest) -> dict:
    """Execute the minimal non-LLM StateGraph (START -> process -> END)."""
    try:
        return run_basic_graph(payload.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/chat", tags=["LangGraph"])
def langgraph_chat_endpoint(payload: LangGraphChatRequest) -> dict:
    """Execute the MessagesState chatbot graph using ChatNVIDIA."""
    try:
        return run_chat_graph(payload.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/langgraph/sequential", tags=["LangGraph"])
def langgraph_sequential_endpoint(payload: LangGraphSupportRequest) -> dict:
    """Execute the sequential support graph (normalize -> classify -> generate -> validate)."""
    try:
        return run_sequential_graph(payload.message, use_llm=payload.use_llm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/langgraph/conditional", tags=["LangGraph"])
def langgraph_conditional_endpoint(payload: LangGraphSupportRequest) -> dict:
    """Execute intent-based conditional routing graph."""
    try:
        return run_conditional_graph(payload.message, use_llm=payload.use_llm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/langgraph/rag", tags=["LangGraph"])
def langgraph_rag_endpoint(payload: LangGraphRagRequest) -> dict:
    """Execute the sequential LangGraph conversion of Basic RAG."""
    try:
        return run_rag_graph(
            payload.query, top_k=payload.top_k, backend=payload.backend
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/langgraph/stream", tags=["LangGraph"])
async def langgraph_stream_endpoint(payload: LangGraphStreamRequest, request: Request):
    """Stream LangGraph execution events via Server-Sent Events (SSE)."""
    if payload.graph_name == "basic":
        graph = build_basic_graph()
        init_state = {"message": payload.message}
    elif payload.graph_name == "sequential":
        graph = build_sequential_graph(use_llm=payload.use_llm)
        init_state = {"message": payload.message, "execution_trace": [], "node_latencies_ms": {}, "errors": []}
    else:
        graph = build_conditional_graph(use_llm=payload.use_llm)
        init_state = {"message": payload.message, "execution_trace": [], "node_latencies_ms": {}, "errors": []}

    async def event_generator():
        try:
            async for event in graph.astream(init_state, stream_mode=payload.stream_mode):
                if await request.is_disconnected():
                    break
                yield f"data: {json.dumps(event, default=str)}\n\n"
            yield "data: {\"event\": \"done\"}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'event': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/langgraph/visualize/{graph_name}", tags=["LangGraph"])
def langgraph_visualize_endpoint(graph_name: str) -> dict:
    """Return Mermaid source diagram for the requested LangGraph workflow."""
    try:
        return {
            "graph_name": graph_name,
            "mermaid": get_mermaid_diagram(graph_name),
        }
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/langgraph/compare", tags=["LangGraph"])
def langgraph_compare_endpoint(payload: LangGraphRagRequest) -> dict:
    """Compare native Python RAG pipeline against the LangGraph RAG pipeline."""
    try:
        return compare_native_vs_langgraph_rag(
            payload.query, top_k=payload.top_k, backend=payload.backend
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/langgraph/cyclic", tags=["LangGraph Advanced"])
def langgraph_cyclic_endpoint(payload: LangGraphCyclicRequest) -> dict:
    """Execute bounded cyclic Generate -> Evaluate -> Accept/Retry graph."""
    try:
        return run_cyclic_graph(
            payload.query,
            max_iterations=payload.max_iterations,
            documents=payload.documents,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/langgraph/parallel", tags=["LangGraph Advanced"])
def langgraph_parallel_endpoint(payload: LangGraphParallelRequest) -> dict:
    """Execute classify, sentiment, and summarize concurrently with barrier combine."""
    try:
        return run_parallel_graph(
            payload.message, simulated_delay_ms=payload.simulated_delay_ms
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/fan-out", tags=["LangGraph Advanced"])
def langgraph_fan_out_endpoint(payload: LangGraphFanOutRequest) -> dict:
    """Fan-out BM25, Dense, and Parent-Child retrievers and fuse with RRF."""
    try:
        return run_fan_out_graph(
            payload.query, top_k=payload.top_k, backend=payload.backend
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/langgraph/dynamic", tags=["LangGraph Advanced"])
def langgraph_dynamic_endpoint(payload: LangGraphDynamicRequest) -> dict:
    """Dynamic parallel retrieval using LangGraph Send (max 5 workers)."""
    try:
        return run_dynamic_parallel(
            payload.query,
            backend=payload.backend,
            subquestions=payload.subquestions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/langgraph/command", tags=["LangGraph Advanced"])
def langgraph_command_endpoint(payload: LangGraphBasicRequest) -> dict:
    """Demonstrate Command(update=..., goto=...) state update and routing."""
    try:
        return run_command_graph(payload.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/subgraph", tags=["LangGraph Advanced"])
def langgraph_subgraph_endpoint(payload: LangGraphSubgraphRequest) -> dict:
    """Execute one reusable support or retrieval subgraph."""
    try:
        return run_subgraph(
            payload.subgraph_name,
            payload.message,
            customer_id=payload.customer_id,
            payment_id=payload.payment_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/map-reduce", tags=["LangGraph Advanced"])
def langgraph_map_reduce_endpoint(payload: LangGraphMapReduceRequest) -> dict:
    """Summarize large text using parallel Send map chunks and ordered reduce."""
    try:
        return run_map_reduce(
            payload.text,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            simulated_delay_ms=payload.simulated_delay_ms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/support", tags=["LangGraph Advanced"])
def langgraph_support_endpoint(payload: LangGraphAdvancedSupportRequest) -> dict:
    """Execute the integrated advanced CloudDesk customer support workflow."""
    try:
        return run_integrated_support_workflow(
            payload.message,
            customer_id=payload.customer_id,
            payment_id=payload.payment_id,
            max_iterations=payload.max_iterations,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/benchmark", tags=["LangGraph Advanced"])
def langgraph_benchmark_endpoint(payload: LangGraphParallelRequest) -> dict:
    """Compare measured wall-clock latency of sequential vs. static parallel execution."""
    try:
        return benchmark_sequential_vs_parallel(
            payload.message,
            simulated_delay_ms=payload.simulated_delay_ms or 40.0,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/langgraph/advanced/visualize/{graph_name}", tags=["LangGraph Advanced"])
def langgraph_advanced_visualize_endpoint(graph_name: str) -> dict:
    """Return Mermaid source for any advanced LangGraph workflow or subgraph."""
    try:
        return {
            "graph_name": graph_name,
            "mermaid": get_advanced_mermaid(graph_name),
        }
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/langgraph/threads", tags=["LangGraph Persistence"])
def langgraph_create_thread_endpoint(payload: ThreadCreateRequest) -> dict:
    """Create a new conversation thread in the local JSON registry."""
    try:
        return create_thread(
            title=payload.title,
            customer_id=payload.customer_id,
            thread_id=payload.thread_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/langgraph/threads", tags=["LangGraph Persistence"])
def langgraph_list_threads_endpoint() -> dict:
    """List local demonstration threads."""
    threads = list_threads()
    return {
        "count": len(threads),
        "threads": threads,
        "security_note": "thread_id isolates state only; it is not authentication or authorization.",
    }


@app.post("/langgraph/threads/{thread_id}/chat", tags=["LangGraph Persistence"])
def langgraph_thread_chat_endpoint(thread_id: str, payload: ThreadChatRequest) -> dict:
    """Continue a persistent SQLite-backed support conversation."""
    try:
        return run_persistent_chat(
            thread_id,
            payload.message,
            customer_id=payload.customer_id,
            use_llm=payload.use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/langgraph/threads/{thread_id}/state", tags=["LangGraph Persistence"])
def langgraph_thread_state_endpoint(thread_id: str) -> dict:
    """Return sanitized current StateSnapshot for a thread."""
    try:
        return get_thread_state(thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/langgraph/threads/{thread_id}/history", tags=["LangGraph Persistence"])
def langgraph_thread_history_endpoint(thread_id: str, limit: int = 20) -> dict:
    """Return checkpoint lineage (newest first) for a thread."""
    try:
        return get_checkpoint_history(thread_id, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/threads/{thread_id}/state", tags=["LangGraph Persistence"])
def langgraph_update_thread_state_endpoint(thread_id: str, payload: ThreadStateUpdateRequest) -> dict:
    """Apply an allowlisted manual state update (local dev debugging)."""
    updates = {
        k: v
        for k, v in (
            ("customer_id", payload.customer_id),
            ("intent", payload.intent),
            ("active_issue", payload.active_issue),
        )
        if v is not None
    }
    if not updates:
        raise HTTPException(status_code=400, detail="Provide at least one allowlisted field to update.")
    try:
        return update_thread_state(thread_id, updates, as_node=payload.as_node)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/langgraph/threads/{thread_id}/replay", tags=["LangGraph Persistence"])
def langgraph_replay_endpoint(thread_id: str, payload: ThreadReplayRequest) -> dict:
    """Replay downstream execution starting from a chosen historical checkpoint."""
    try:
        return replay_from_checkpoint(thread_id, payload.checkpoint_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/langgraph/threads/{thread_id}/branch", tags=["LangGraph Persistence"])
def langgraph_branch_endpoint(thread_id: str, payload: ThreadBranchRequest) -> dict:
    """Create a forked branch from a historical checkpoint and compare outcomes."""
    try:
        return branch_from_checkpoint(
            thread_id,
            new_intent=payload.new_intent,
            checkpoint_id=payload.checkpoint_id,
            as_node=payload.as_node,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/langgraph/threads/{thread_id}", tags=["LangGraph Persistence"])
def langgraph_delete_thread_endpoint(thread_id: str) -> dict:
    """Delete thread metadata and its SQLite checkpoints."""
    try:
        tid = validate_thread_id(thread_id)
        cp_deleted = delete_thread_checkpoints(get_sqlite_checkpointer(), tid)
        meta_deleted = delete_thread_metadata(tid)
        return {
            "thread_id": tid,
            "checkpoints_deleted": cp_deleted,
            "metadata_deleted": meta_deleted,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/persistence/recovery-demo", tags=["LangGraph Persistence"])
def langgraph_recovery_demo_endpoint() -> dict:
    """Demonstrate controlled failure followed by checkpoint-based resume."""
    return run_recovery_demo(checkpointer=get_sqlite_checkpointer())


@app.post("/langgraph/memory/{customer_id}", tags=["LangGraph Persistence"])
def langgraph_put_memory_endpoint(customer_id: str, payload: CustomerMemoryRequest) -> dict:
    """Store synthetic cross-thread customer memory in InMemoryStore."""
    try:
        return put_customer_memory(
            customer_id,
            payload.key,
            payload.value,
            category=payload.category,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/langgraph/memory/{customer_id}", tags=["LangGraph Persistence"])
def langgraph_get_memory_endpoint(
    customer_id: str,
    key: str | None = None,
    category: str = "preferences",
) -> dict:
    """Retrieve synthetic cross-thread customer memory."""
    try:
        return get_customer_memory(customer_id, key=key, category=category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/langgraph/memory/{customer_id}/{key}", tags=["LangGraph Persistence"])
def langgraph_delete_memory_endpoint(
    customer_id: str,
    key: str,
    category: str = "preferences",
) -> dict:
    """Delete a synthetic customer memory entry."""
    try:
        return delete_customer_memory(customer_id, key, category=category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/hitl/chat", tags=["LangGraph HITL"])
def langgraph_hitl_chat_endpoint(payload: HITLChatRequest) -> dict:
    """Start or continue a Human-in-the-Loop support workflow."""
    try:
        return start_hitl_chat(
            payload.message,
            thread_id=payload.thread_id,
            customer_id=payload.customer_id,
            payment_id=payload.payment_id,
            requested_tool=payload.requested_tool,
            requested_args=payload.requested_args,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/langgraph/approvals", tags=["LangGraph HITL"])
def langgraph_list_approvals_endpoint(status: str | None = "pending") -> dict:
    """List approvals (local dev only — production requires reviewer auth/RBAC)."""
    items = list_approvals(status=status)
    return {
        "count": len(items),
        "approvals": items,
        "security_note": "Local dev endpoint only; production requires authenticated reviewers and RBAC.",
    }


@app.get("/langgraph/approvals/{action_id}", tags=["LangGraph HITL"])
def langgraph_get_approval_endpoint(action_id: str) -> dict:
    """Retrieve one action proposal and approval metadata."""
    rec = get_approval(action_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Approval '{action_id}' not found.")
    return rec


@app.post("/langgraph/approvals/{action_id}/approve", tags=["LangGraph HITL"])
def langgraph_approve_endpoint(action_id: str, payload: HITLDecisionRequest) -> dict:
    """Approve the exact proposal version and resume safe execution."""
    try:
        return submit_approval_decision(
            action_id,
            "approve",
            reviewer_id=payload.reviewer_id,
            comment=payload.comment,
            proposal_version=payload.proposal_version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/langgraph/approvals/{action_id}/reject", tags=["LangGraph HITL"])
def langgraph_reject_endpoint(action_id: str, payload: HITLDecisionRequest) -> dict:
    """Reject a proposed action without executing any business mutation."""
    try:
        return submit_approval_decision(
            action_id,
            "reject",
            reviewer_id=payload.reviewer_id,
            comment=payload.comment,
            proposal_version=payload.proposal_version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/langgraph/approvals/{action_id}/edit", tags=["LangGraph HITL"])
def langgraph_edit_endpoint(action_id: str, payload: HITLEditRequest) -> dict:
    """Edit proposed arguments, invalidate prior approval, and re-pause for approval."""
    try:
        return submit_approval_decision(
            action_id,
            "edit",
            reviewer_id=payload.reviewer_id,
            comment=payload.comment,
            edited_arguments=payload.edited_arguments,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/langgraph/approvals/{action_id}/escalate", tags=["LangGraph HITL"])
def langgraph_escalate_endpoint(action_id: str, payload: HITLDecisionRequest) -> dict:
    """Escalate the proposed action to the local human support queue."""
    try:
        return submit_approval_decision(
            action_id,
            "escalate",
            reviewer_id=payload.reviewer_id,
            comment=payload.comment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/langgraph/threads/{thread_id}/resume", tags=["LangGraph HITL"])
def langgraph_resume_clarification_endpoint(thread_id: str, payload: HITLResumeRequest) -> dict:
    """Resume a clarification interrupt with validated missing inputs."""
    try:
        return resume_clarification(thread_id, payload.values)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/langgraph/escalations", tags=["LangGraph HITL"])
def langgraph_list_escalations_endpoint(status: str | None = None) -> dict:
    """Retrieve pending human escalations."""
    items = list_escalations(status=status)
    return {"count": len(items), "escalations": items}


@app.get("/langgraph/audit/{thread_id}", tags=["LangGraph HITL"])
def langgraph_audit_endpoint(thread_id: str) -> dict:
    """Retrieve sanitized append-oriented audit events for a thread."""
    try:
        tid = validate_thread_id(thread_id)
        events = get_audit_events(tid)
        return {
            "thread_id": tid,
            "count": len(events),
            "events": events,
            "security_note": "Local JSON audit log is not tamper-proof (demo only).",
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/langgraph/hitl/visualize", tags=["LangGraph HITL"])
def langgraph_hitl_visualize_endpoint() -> dict:
    """Return Mermaid source diagram for the HITL approval workflow."""
    return {"graph_name": "hitl_approval", "mermaid": get_hitl_mermaid()}


@app.post("/langgraph/rag/adaptive", tags=["Agentic RAG"])
def langgraph_rag_adaptive_endpoint(payload: AgenticRagRequest) -> dict:
    """Execute graph-based Adaptive RAG."""
    try:
        return run_adaptive_graph(payload.message, customer_id=payload.customer_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/rag/corrective", tags=["Agentic RAG"])
def langgraph_rag_corrective_endpoint(payload: AgenticRagRequest) -> dict:
    """Execute graph-based Corrective RAG."""
    try:
        return run_corrective_graph(payload.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/rag/self", tags=["Agentic RAG"])
def langgraph_rag_self_endpoint(payload: AgenticRagRequest) -> dict:
    """Execute Self-RAG-inspired LangGraph."""
    try:
        return run_self_rag_graph(payload.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/rag/plan", tags=["Agentic RAG"])
def langgraph_rag_plan_endpoint(payload: AgenticPlanRequest) -> dict:
    """Generate and validate a bounded retrieval plan."""
    try:
        return create_retrieval_plan(
            payload.query,
            customer_id=payload.customer_id,
            payment_id=payload.payment_id,
            use_llm=payload.use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/rag/agent", tags=["Agentic RAG"])
def langgraph_rag_agent_endpoint(payload: AgenticRagRequest) -> dict:
    """Execute the read-only ToolNode + tools_condition retrieval agent."""
    try:
        return run_tool_calling_agent(payload.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/langgraph/rag/agentic", tags=["Agentic RAG"])
def langgraph_rag_agentic_endpoint(payload: AgenticRagRequest) -> dict:
    """Execute the complete Agentic RAG workflow (with optional checkpointing)."""
    try:
        cp = get_sqlite_checkpointer() if payload.thread_id else None
        return run_agentic_rag(
            payload.message,
            thread_id=payload.thread_id,
            customer_id=payload.customer_id,
            payment_id=payload.payment_id,
            checkpointer=cp,
            use_llm_planner=payload.use_llm_planner,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/langgraph/rag/stream", tags=["Agentic RAG"])
async def langgraph_rag_stream_endpoint(payload: AgenticRagRequest, request: Request):
    """Stream observable Agentic RAG workflow events via SSE."""
    from langchain_core.messages import HumanMessage
    from langgraph_service.agentic_rag.state import initial_turn_state

    graph = build_agentic_rag_graph(use_llm_planner=payload.use_llm_planner)
    init = initial_turn_state(payload.message, customer_id=payload.customer_id, payment_id=payload.payment_id)
    init["messages"] = [HumanMessage(content=payload.message.strip())]

    async def gen():
        try:
            async for ev in graph.astream(init, stream_mode="updates"):
                if await request.is_disconnected():
                    break
                yield f"data: {json.dumps(ev, default=str)}\n\n"
            yield 'data: {"event": "done"}\n\n'
        except Exception as exc:
            yield f"data: {json.dumps({'event': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/langgraph/rag/compare", tags=["Agentic RAG"])
def langgraph_rag_compare_endpoint(payload: AgenticRagRequest) -> dict:
    """Compare adaptive, corrective, self-RAG, and full agentic LangGraph workflows."""
    results = []
    for name, fn in (
        ("adaptive", lambda: run_adaptive_graph(payload.message, customer_id=payload.customer_id)),
        ("corrective", lambda: run_corrective_graph(payload.message)),
        ("self_rag", lambda: run_self_rag_graph(payload.message)),
        ("agentic", lambda: run_agentic_rag(payload.message, customer_id=payload.customer_id, payment_id=payload.payment_id)),
    ):
        try:
            results.append({"architecture": name, "status": "ok", "result": fn()})
        except Exception as exc:
            results.append({"architecture": name, "status": "error", "error": str(exc)})
    return {"message": payload.message, "comparisons": results}


@app.get("/langgraph/rag/visualize/{graph_name}", tags=["Agentic RAG"])
def langgraph_rag_visualize_endpoint(graph_name: str) -> dict:
    """Return Mermaid source for any Agentic RAG graph."""
    try:
        return {"graph_name": graph_name, "mermaid": get_agentic_rag_mermaid(graph_name)}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/agents/react", tags=["Agent Architectures"])
def agents_react_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Execute ReAct ToolNode + tools_condition agent."""
    try:
        return run_react_agent(payload.objective, customer_id=payload.customer_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/agents/plan-execute", tags=["Agent Architectures"])
def agents_plan_execute_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Execute Plan-and-Execute agent with DAG validation."""
    try:
        return run_plan_execute(payload.objective, customer_id=payload.customer_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/replan", tags=["Agent Architectures"])
def agents_replan_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Execute dynamic replanning workflow."""
    try:
        return run_replanning_agent(payload.objective, customer_id=payload.customer_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/reflection", tags=["Agent Architectures"])
def agents_reflection_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Execute Generate -> Critique -> Revise -> Accept reflection loop."""
    try:
        return run_reflection_agent(payload.objective)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/reflexion", tags=["Agent Architectures"])
def agents_reflexion_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Execute Reflexion-inspired workflow using validated episodic memory."""
    try:
        return run_reflexion_agent(payload.objective, use_episodic_memory=payload.use_episodic_memory)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/evaluator-optimizer", tags=["Agent Architectures"])
def agents_eval_opt_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Execute Evaluator-Optimizer loop with deterministic citation checks."""
    try:
        return run_evaluator_optimizer(payload.objective)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/compiler", tags=["Agent Architectures"])
def agents_compiler_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Execute LLM Compiler-inspired dependency-aware parallel task scheduler."""
    try:
        return run_llm_compiler(
            payload.objective,
            customer_id=payload.customer_id,
            simulated_delay_ms=payload.simulated_delay_ms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/tree-search", tags=["Agent Architectures"])
def agents_tree_search_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Execute bounded Tree of Thoughts-inspired beam search."""
    try:
        return run_tree_of_thoughts(
            payload.objective,
            branching_factor=payload.branching_factor,
            max_depth=payload.max_depth,
            beam_width=payload.beam_width,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/autonomous", tags=["Agent Architectures"])
def agents_autonomous_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Execute bounded goal-oriented autonomous task agent."""
    try:
        return run_autonomous_agent(payload.objective, customer_id=payload.customer_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/route", tags=["Agent Architectures"])
def agents_route_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Select the simplest reliable agent architecture for an objective."""
    try:
        return route_architecture(payload.objective)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/execute", tags=["Agent Architectures"])
def agents_execute_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Route (when architecture='auto') and execute the chosen agent architecture."""
    try:
        return execute_architecture(
            payload.objective,
            architecture=payload.architecture,
            customer_id=payload.customer_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/agents/compare", tags=["Agent Architectures"])
def agents_compare_endpoint(payload: AgentArchitectureRequest) -> dict:
    """Compare non-LLM-dependent advanced agent architectures on the same objective."""
    results = []
    for name, fn in (
        ("replan", lambda: run_replanning_agent(payload.objective, customer_id=payload.customer_id)),
        ("reflection", lambda: run_reflection_agent(payload.objective)),
        ("reflexion", lambda: run_reflexion_agent(payload.objective, use_episodic_memory=payload.use_episodic_memory)),
        ("evaluator_optimizer", lambda: run_evaluator_optimizer(payload.objective)),
        ("compiler", lambda: run_llm_compiler(payload.objective, customer_id=payload.customer_id)),
        ("tree_search", lambda: run_tree_of_thoughts(payload.objective)),
        ("autonomous_task", lambda: run_autonomous_agent(payload.objective, customer_id=payload.customer_id)),
    ):
        try:
            results.append({"architecture": name, "status": "ok", "result": fn()})
        except Exception as exc:
            results.append({"architecture": name, "status": "error", "error": str(exc)})
    return {"objective": payload.objective, "comparisons": results}


@app.get("/agents/visualize/{architecture}", tags=["Agent Architectures"])
def agents_visualize_endpoint(architecture: str) -> dict:
    """Return Mermaid diagram source for graph-backed agent architectures."""
    try:
        return {"architecture": architecture, "mermaid": get_architecture_mermaid(architecture)}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/multi-agent/router", tags=["Multi-Agent"])
def ma_router_endpoint(payload: MultiAgentRequest) -> dict:
    return run_router_architecture(payload.message, customer_id=payload.customer_id)


@app.post("/multi-agent/supervisor", tags=["Multi-Agent"])
def ma_supervisor_endpoint(payload: MultiAgentRequest) -> dict:
    return run_supervisor_worker(payload.message, customer_id=payload.customer_id)


@app.post("/multi-agent/hierarchical", tags=["Multi-Agent"])
def ma_hierarchical_endpoint(payload: MultiAgentRequest) -> dict:
    return run_hierarchical_architecture(payload.message, customer_id=payload.customer_id)


@app.post("/multi-agent/handoff", tags=["Multi-Agent"])
def ma_handoff_endpoint(payload: MultiAgentRequest) -> dict:
    return run_handoff_architecture(payload.message, customer_id=payload.customer_id)


@app.post("/multi-agent/swarm", tags=["Multi-Agent"])
def ma_swarm_endpoint(payload: MultiAgentRequest) -> dict:
    return run_swarm_architecture(payload.message, customer_id=payload.customer_id)


@app.post("/multi-agent/collaborative", tags=["Multi-Agent"])
def ma_collaborative_endpoint(payload: MultiAgentRequest) -> dict:
    return run_collaborative_agents(payload.message, customer_id=payload.customer_id)


@app.post("/multi-agent/generator-critic", tags=["Multi-Agent"])
def ma_gen_critic_endpoint(payload: MultiAgentRequest) -> dict:
    return run_generator_critic(payload.message)


@app.post("/multi-agent/debate", tags=["Multi-Agent"])
def ma_debate_endpoint(payload: MultiAgentRequest) -> dict:
    return run_debate_architecture(payload.message)


@app.post("/multi-agent/orchestrator", tags=["Multi-Agent"])
def ma_orchestrator_endpoint(payload: MultiAgentRequest) -> dict:
    return run_orchestrator_worker(payload.message, customer_id=payload.customer_id)


@app.post("/multi-agent/blackboard", tags=["Multi-Agent"])
def ma_blackboard_endpoint(payload: MultiAgentRequest) -> dict:
    return run_blackboard_architecture(payload.message, customer_id=payload.customer_id)


@app.post("/multi-agent/chat", tags=["Multi-Agent"])
def ma_chat_endpoint(payload: MultiAgentRequest) -> dict:
    try:
        return execute_multi_agent(
            payload.message,
            architecture=payload.architecture,
            customer_id=payload.customer_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/multi-agent/compare", tags=["Multi-Agent"])
def ma_compare_endpoint(payload: MultiAgentRequest) -> dict:
    results = []
    for arch in ("router", "supervisor", "hierarchical", "handoff", "swarm", "collaborative", "generator_critic", "debate", "orchestrator", "blackboard"):
        try:
            results.append({"architecture": arch, "status": "ok", "result": execute_multi_agent(payload.message, architecture=arch, customer_id=payload.customer_id)})
        except Exception as exc:
            results.append({"architecture": arch, "status": "error", "error": str(exc)})
    return {"message": payload.message, "comparisons": results}


@app.post("/multi-agent/stream", tags=["Multi-Agent"])
async def ma_stream_endpoint(payload: MultiAgentRequest, request: Request):
    graph = build_supervisor_worker_graph()
    init = {
        "objective": payload.message,
        "customer_id": payload.customer_id,
        "messages": [],
        "iteration": 0,
        "agent_results": {},
        "evidence_refs": [],
        "pending_approvals": [],
        "execution_trace": [],
    }

    async def gen():
        try:
            async for ev in graph.astream(init, stream_mode="updates"):
                if await request.is_disconnected():
                    break
                yield f"data: {json.dumps(ev, default=str)}\n\n"
            yield 'data: {"event": "done"}\n\n'
        except Exception as exc:
            yield f"data: {json.dumps({'event': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/multi-agent/registry", tags=["Multi-Agent"])
def ma_registry_endpoint() -> dict:
    reg = build_default_registry()
    agents = reg.list_all()
    return {"count": len(agents), "agents": agents}


@app.get("/multi-agent/visualize/{architecture}", tags=["Multi-Agent"])
def ma_visualize_endpoint(architecture: str) -> dict:
    try:
        return {"architecture": architecture, "mermaid": get_multi_agent_mermaid(architecture)}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/mcp-demo/hello", tags=["MCP Demo"])
async def mcp_demo_hello_endpoint(payload: MCPHelloRequest) -> dict:
    """FastAPI MCP-client demo calling say_hello on the CloudDesk FastMCP server."""
    try:
        if payload.transport == "streamable-http":
            return await call_http_tool("say_hello", {"name": payload.name})
        return await call_stdio_tool("say_hello", {"name": payload.name})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"MCP server call failed: {type(exc).__name__}: {exc}") from exc


@app.get("/mcp-demo/tools", tags=["MCP Demo"])
async def mcp_demo_tools_endpoint(
    transport: str = "stdio",
    agent_id: str | None = None,
) -> dict:
    """Discover MCP tools (optionally filtered by application-layer agent allowlist)."""
    if transport not in ("stdio", "streamable-http"):
        raise HTTPException(status_code=400, detail="transport must be 'stdio' or 'streamable-http'.")
    try:
        caps = await (list_http_capabilities() if transport == "streamable-http" else list_stdio_capabilities())
        tools = caps["tools"]
        if agent_id is not None:
            allowlist = AGENT_MCP_ALLOWLISTS.get(agent_id)
            if allowlist is None:
                raise HTTPException(status_code=400, detail=f"Unknown agent_id '{agent_id}'.")
            allowed = set(allowlist)
            tools = [t for t in tools if t["name"] in allowed]
        return {
            "transport": caps["transport"],
            "server_name": caps["server_name"],
            "protocol_version": caps["protocol_version"],
            "agent_id": agent_id,
            "count": len(tools),
            "tools": tools,
            "note": "FastAPI demo client endpoint — distinct from the MCP transport endpoint (/mcp).",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"MCP tool discovery failed: {type(exc).__name__}: {exc}") from exc


@app.get("/mcp-demo/resources", tags=["MCP Demo"])
async def mcp_demo_resources_endpoint(transport: str = "stdio") -> dict:
    """List read-only MCP resources exposed by the CloudDesk FastMCP server."""
    if transport not in ("stdio", "streamable-http"):
        raise HTTPException(status_code=400, detail="transport must be 'stdio' or 'streamable-http'.")
    try:
        caps = await (list_http_capabilities() if transport == "streamable-http" else list_stdio_capabilities())
        return {
            "transport": caps["transport"],
            "server_name": caps["server_name"],
            "count": len(caps["resources"]),
            "resources": caps["resources"],
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"MCP resource discovery failed: {type(exc).__name__}: {exc}") from exc


@app.get("/mcp-demo/prompts", tags=["MCP Demo"])
async def mcp_demo_prompts_endpoint(transport: str = "stdio") -> dict:
    """List reusable MCP prompt templates exposed by the CloudDesk FastMCP server."""
    if transport not in ("stdio", "streamable-http"):
        raise HTTPException(status_code=400, detail="transport must be 'stdio' or 'streamable-http'.")
    try:
        caps = await (list_http_capabilities() if transport == "streamable-http" else list_stdio_capabilities())
        return {
            "transport": caps["transport"],
            "server_name": caps["server_name"],
            "count": len(caps["prompts"]),
            "prompts": caps["prompts"],
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"MCP prompt discovery failed: {type(exc).__name__}: {exc}") from exc


@app.post("/mcp-demo/invoke", tags=["MCP Demo"])
async def mcp_demo_invoke_endpoint(payload: MCPInvokeRequest) -> dict:
    """Invoke a read-only MCP tool through the FastAPI demo client (enforces agent allowlist)."""
    if payload.agent_id is not None:
        allowlist = AGENT_MCP_ALLOWLISTS.get(payload.agent_id)
        if allowlist is None:
            raise HTTPException(status_code=400, detail=f"Unknown agent_id '{payload.agent_id}'.")
        if payload.tool_name not in allowlist:
            raise HTTPException(
                status_code=403,
                detail=f"Tool '{payload.tool_name}' is not allowed for agent '{payload.agent_id}'.",
            )
    try:
        if payload.transport == "streamable-http":
            return await call_http_tool(payload.tool_name, payload.arguments)
        return await call_stdio_tool(payload.tool_name, payload.arguments)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"MCP tool invocation failed: {type(exc).__name__}: {exc}") from exc


@app.post("/mcp-demo/chat", tags=["MCP Demo"])
async def mcp_demo_chat_endpoint(payload: MCPChatRequest) -> dict:
    """Run LangGraph + langchain-mcp-adapters + ChatNVIDIA over MCP tools."""
    try:
        cp = get_sqlite_checkpointer() if payload.thread_id else None
        return await run_mcp_chat(
            payload.message,
            transport=payload.transport,
            agent_id=payload.agent_id,
            thread_id=payload.thread_id,
            checkpointer=cp,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"MCP LangGraph chat unavailable (check NVIDIA_API_KEY and tool-calling model): {type(exc).__name__}: {exc}",
        ) from exc


@app.get("/mcp-demo/health", tags=["MCP Demo"])
async def mcp_demo_health_endpoint() -> dict:
    """Report STDIO capability probe and localhost Streamable HTTP MCP server reachability."""
    stdio_status: dict
    try:
        caps = await list_stdio_capabilities()
        stdio_status = {
            "reachable": True,
            "transport": "stdio",
            "server_name": caps["server_name"],
            "protocol_version": caps["protocol_version"],
            "tool_count": len(caps["tools"]),
            "resource_count": len(caps["resources"]),
            "prompt_count": len(caps["prompts"]),
        }
    except Exception as exc:
        stdio_status = {"reachable": False, "transport": "stdio", "error": f"{type(exc).__name__}: {exc}"}

    http_status = await check_http_health(DEFAULT_MCP_HTTP_URL, timeout=2.0)
    return {
        "status": "ok" if stdio_status["reachable"] else "degraded",
        "stdio": stdio_status,
        "streamable_http": http_status,
        "note": "Demo client health check — separate from the MCP transport endpoint (/mcp).",
    }


def _require_mcp_principal(authorization: str | None):
    try:
        return extract_principal_from_header(authorization)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error_code": exc.code, "message": exc.message},
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


@app.get("/mcp-advanced/servers", tags=["MCP Advanced"])
def mcp_advanced_servers_endpoint() -> dict:
    """List logical CloudDesk MCP servers registered in the application-level gateway."""
    servers = _DEFAULT_MCP_GATEWAY.list_servers()
    return {
        "count": len(servers),
        "servers": servers,
        "protected_resource_metadata": build_protected_resource_metadata(),
        "note": "Demonstration REST endpoint — distinct from the MCP transport endpoint (/mcp).",
    }


@app.get("/mcp-advanced/tools", tags=["MCP Advanced"])
def mcp_advanced_tools_endpoint() -> dict:
    """List qualified tools across customer, billing, and knowledge MCP servers."""
    tools = _DEFAULT_MCP_GATEWAY.list_tools()
    return {"count": len(tools), "tools": tools}


@app.post("/mcp-advanced/invoke", tags=["MCP Advanced"])
async def mcp_advanced_invoke_endpoint(
    payload: MCPAdvancedInvokeRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    """Authenticated gateway tool invocation enforcing scopes, ownership, and audit logging."""
    _require_mcp_principal(authorization)
    res = await _DEFAULT_MCP_GATEWAY.invoke_tool(
        payload.tool_name,
        payload.arguments,
        server_id=payload.server_id,
        authorization_header=authorization,
        correlation_id=payload.correlation_id,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=int(res.get("status_code", 502)), detail=res)
    return res


@app.post("/mcp-advanced/chat", tags=["MCP Advanced"])
async def mcp_advanced_chat_endpoint(
    payload: MCPAdvancedChatRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    """Authenticated Supervisor + Billing/Account/Knowledge/Verification LangGraph MCP flow."""
    principal = _require_mcp_principal(authorization)
    target_cid = payload.customer_id or principal.customer_id
    if not target_cid:
        raise HTTPException(status_code=400, detail="customer_id is required when token has no bound customer.")
    if payload.customer_id and not principal.is_admin and payload.customer_id != principal.customer_id:
        raise HTTPException(status_code=403, detail="Not authorized to investigate another customer's records.")
    return await run_supervisor_mcp_workflow(
        payload.message,
        customer_id=target_cid,
        gateway=_DEFAULT_MCP_GATEWAY,
        principal=principal,
    )


@app.post("/mcp-advanced/investigate", tags=["MCP Advanced"])
async def mcp_advanced_investigate_endpoint(
    payload: MCPAdvancedInvestigateRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    """Authenticated 5-stage read-only customer account investigation."""
    principal = _require_mcp_principal(authorization)
    try:
        authorize_tool_call(principal, "investigate_customer_account", {"customer_id": payload.customer_id})
    except AuthorizationError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"error_code": exc.code, "message": exc.message}) from exc
    summary = await run_customer_investigation(
        payload.customer_id,
        correlation_id=payload.correlation_id,
        stage_delay_s=payload.stage_delay_s,
    )
    return summary.model_dump(mode="json")


@app.get("/mcp-advanced/traces/{request_id}", tags=["MCP Advanced"])
def mcp_advanced_traces_endpoint(
    request_id: str,
    authorization: str | None = Header(default=None),
) -> dict:
    """Return sanitized gateway trace spans and audit records for a request_id (auth required)."""
    _require_mcp_principal(authorization)
    return {
        "request_id": request_id,
        "spans": DEFAULT_TRACE_STORE.get(request_id),
        "audit": DEFAULT_AUDIT_LOGGER.list_records(request_id=request_id),
        "metrics": DEFAULT_METRICS.snapshot(),
    }


@app.get("/mcp-advanced/health", tags=["MCP Advanced"])
def mcp_advanced_health_endpoint() -> dict:
    """Report gateway registry health and local-dev metadata (no secrets exposed)."""
    servers = _DEFAULT_MCP_GATEWAY.list_servers()
    return {
        "status": "ok",
        "server_count": len(servers),
        "servers": [s["server_id"] for s in servers],
        "auth_mode": "bearer_jwt_local_dev_fixture",
        "note": "Demo health endpoint — distinct from the MCP transport endpoint (/mcp).",
    }


app.include_router(build_a2a_demo_router())

from context_engineering.api import build_context_router

app.include_router(build_context_router())

from multimodal_service.router import build_multimodal_router

app.include_router(build_multimodal_router())

from fine_tuning.inference.api import build_fine_tuning_router

app.include_router(build_fine_tuning_router())

from security.api import build_security_router

app.include_router(build_security_router())
