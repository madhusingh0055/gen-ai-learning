# Session 6 — Native LLM Function Calling (`POST /chat/tools`)

**Date:** 2027-01-01  
**Project Folders:** `d:\Gen AI\ai_service` (port `8001`) → `d:\Gen AI\backend` (port `8000`)

## Goal
Implement native OpenAI-compatible LLM function calling without any AI framework (no LangChain, LangGraph, or MCP), connecting the AI service to the existing read-only Customer Support FastAPI backend using HTTPX.

## Changes Made (What, Why & Use)

### 1. [config.py](file:///d:/Gen%20AI/ai_service/config.py), [requirements.txt](file:///d:/Gen%20AI/ai_service/requirements.txt), [.env.example](file:///d:/Gen%20AI/ai_service/.env.example)
- **What changed:** Added `BUSINESS_API_URL=http://127.0.0.1:8000` (and appended it to local `.env` without modifying existing keys) and added `httpx>=0.27.0` to `requirements.txt`.
- **Why:** Keeps the backend URL configurable per environment rather than hardcoded inside tool functions.

### 2. [tools.py](file:///d:/Gen%20AI/ai_service/tools.py) — 5 Read-Only HTTPX Backend Tools
- **What changed:** Implemented:
  - `get_customer_details(customer_id)` → `GET /customers/{id}`
  - `get_payment_history(customer_id)` → `GET /customers/{id}/payments`
  - `get_payment_details(payment_id)` → `GET /payments/{id}`
  - `get_customer_refunds(customer_id)` → `GET /customers/{id}/refunds`
  - `get_customer_tickets(customer_id)` → `GET /customers/{id}/tickets`
- Uses `urllib.parse.quote(..., safe="")` to prevent URL path injection, `timeout=10.0`, and structured error dicts for HTTP errors (`404`, etc.), timeouts, connection failures, and invalid JSON.
- Falls back to `httpx2` (already bundled with `openai>=3.x`) if standalone `httpx` isn't installed yet.
- **Why:** Returning structured error dicts lets the LLM explain failures honestly (`"Customer C999 was not found"`) instead of crashing the server or fabricating data.

### 3. [tool_registry.py](file:///d:/Gen%20AI/ai_service/tool_registry.py) — Tool Definitions & Registry
- **What changed:**
  - Defined `TOOL_DEFINITIONS` in OpenAI-compatible format (`type: "function"`, `name`, `description`, `parameters` JSON schema with `required` and `additionalProperties: False`).
  - Defined `TOOL_FUNCTIONS` mapping each tool name to its Python callable.
  - Added `execute_tool(name, raw_arguments)` that checks unknown tool names, parses JSON arguments, validates required/allowed string parameters, executes the function, and measures latency in milliseconds.
- **Why:** The LLM never runs Python code directly—it only proposes a tool name and JSON arguments. The registry acts as an explicit allowlist and validator before any code runs.

### 4. [llm.py](file:///d:/Gen%20AI/ai_service/llm.py) — Single-Round Function Calling Workflow
- **What changed:** Added `TOOL_SYSTEM_PROMPT` and `run_tool_chat(message)`:
  1. Sends `system`, `user`, `tools=TOOL_DEFINITIONS`, `tool_choice="auto"`, `temperature=0` to NVIDIA NIM (still using the `jiter`-free `client.post(..., cast_to=ChatCompletion)` pattern).
  2. If the LLM returns no `tool_calls`, returns its direct reply (`tools_used: []`).
  3. Otherwise appends the assistant `tool_calls` message, executes **every** requested tool call (supporting multiple tool calls in a single response), and appends each result with `role: "tool"` and the matching `tool_call_id`.
  4. Sends the updated messages back to NVIDIA NIM for **one** final natural-language answer round (no autonomous loop).
  5. Logs available tool definitions, selected tool name, generated arguments, execution latency, execution result, token usage (rounds 1 & 2), and final response—never logging API keys.
  6. Detects model errors indicating unsupported tool calling (`400`/`404`/`422`) and reports the limitation clearly instead of faking tool calls.

### 5. [schemas.py](file:///d:/Gen%20AI/ai_service/schemas.py) & [main.py](file:///d:/Gen%20AI/ai_service/main.py) & [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- Added `ToolChatRequest`, `ToolUsed`, `ToolChatResponse`, and `POST /chat/tools` (preserving all existing endpoints untouched).
- Documented the 5 tools, `BUSINESS_API_URL`, ID format note (`cust_001` / `pay_001`), and sample `curl` request in `README.md`.

## Key Concepts Learned
- **Function calling vs. normal generation:** Normal generation answers directly from model weights; function calling lets the LLM request live data from external tools first.
- **Structured output vs. function calling:** Structured output formats the final reply as validated JSON; function calling requests execution of a Python function so the LLM can answer with real data.
- **Tool call ID & `role="tool"`:** Matches each returned tool result back to the exact call that requested it, especially when multiple tools run in one turn.
- **LLM safety:** The LLM selects tools and writes JSON arguments; Python enforces allowlists, argument validation, read-only access, timeouts, and error handling.

## Verification (Real Backend + Mock LLM)
Ran `test_tools.py` starting the **live `d:\Gen AI\backend` server** + a mock `/v1/chat/completions` server:
- Verified all 5 single-tool calls returned real backend JSON (`cust_001` → `pro`, `pay_004` in history, `pay_001` → `succeeded`, `cust_002` refunds `[]`, `cust_003` ticket `tkt_003`).
- Verified **multiple tool calls** in one LLM turn (`get_customer_details` + `get_payment_history` for `cust_001`).
- Verified missing ID & greeting returned `tools_used: []`.
- Verified nonexistent customer `C999` returned real backend HTTP `404` dict to the LLM.
- Verified unknown tool, invalid JSON args, missing/unexpected args, unsupported tool-calling model (`502` clear message), backend connection failure, and blank input (`400`).
- Verified all 7 endpoints present in `app.openapi()` and `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM tool-calling and browser Swagger testing were not performed from the sandbox because outbound network access is disabled (and `.env` secrets were not read).

## Run Both Services Locally
Terminal 1 (business backend, port `8000`):
```powershell
cd "d:\Gen AI\backend"
.\.venv\Scripts\Activate.ps1
python -m uvicorn main:app --port 8000 --reload
```
Terminal 2 (AI service, port `8001`):
```powershell
cd "d:\Gen AI\ai_service"
.\.venv\Scripts\Activate.ps1
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs` → `POST /chat/tools`
