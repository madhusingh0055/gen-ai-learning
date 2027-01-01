"""Minimal FastAPI service exposing /health, /hello, /chat, and session memory endpoints."""

from fastapi import FastAPI, HTTPException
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
from llm import generate_response, run_tool_chat
from memory import add_message, clear_history, get_history
from schemas import (
    AgentRequest,
    AgentResponse,
    AgentTraceStep,
    BenchmarkResponse,
    ClassificationResult,
    ClassifyRequest,
    ComplaintAnalysisResponse,
    LangChainAgentResponse,
    LangChainBatchRequest,
    LangChainBatchResponse,
    LangChainMessageRequest,
    LangChainTextResponse,
    LangChainToolsResponse,
    ParallelAnalysisResponse,
    RouteResponse,
    ToolChatRequest,
    ToolChatResponse,
    ToolUsed,
)

app = FastAPI(
    title="NVIDIA NIM AI Service",
    description=(
        "Minimal FastAPI wrapper calling NVIDIA NIM via the OpenAI SDK "
        "with simple in-memory conversation history."
    ),
    version="1.0.0",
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
