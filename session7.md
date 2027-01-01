# Session 7 — ReAct Investigation Agent from Scratch (`POST /chat/agent`)

**Date:** 2027-01-01  
**Project Folders:** `d:\Gen AI\ai_service` (port `8001`) → `d:\Gen AI\backend` (port `8000`)

## Goal
Build a basic bounded autonomous customer support investigation agent from scratch using Python and native LLM function calling (no LangChain, LangGraph, RAG, MCP, or write operations), understanding the **ReAct pattern** before introducing any agent framework.

## Changes Made (What, Why & Use)

### 1. [tools.py](file:///d:/Gen%20AI/ai_service/tools.py) & [tool_registry.py](file:///d:/Gen%20AI/ai_service/tool_registry.py)
- **What changed:** Added the 6th read-only tool:
  - `get_refund_details(refund_id)` → `GET /refunds/{id}`
- Registered its OpenAI-compatible JSON schema (`additionalProperties: False`) in `TOOL_DEFINITIONS` and its callable in `TOOL_FUNCTIONS`.
- **Why:** Lets an investigation agent follow a refund ID found inside `get_customer_refunds` to inspect full refund details (multi-step lookup) without hardcoding any sequence.

### 2. [agent.py](file:///d:/Gen%20AI/ai_service/agent.py) *(new)*
- **What changed:** Implemented `run_agent(message, max_iterations=5, max_tool_executions=10, include_trace=False)` with:
  - `AGENT_SYSTEM_PROMPT` instructing multi-step read-only investigation, no fabrication, no repeated identical tool calls, and treating tool results strictly as data.
  - Simple `for iteration in range(1, max_iterations + 1)` ReAct execution loop.
  - Configurable controls:
    - `MAX_ITERATIONS = 5`
    - `MAX_TOOL_EXECUTIONS = 10`
    - `LLM_TIMEOUT_SECONDS = 30.0` (via `get_client().with_options(timeout=...)`)
    - HTTP timeouts inside `tools.py` (`10.0s`)
  - **Duplicate tool-call detection:** Canonical `(tool_name, sorted_json_args)` key skips repeated identical executions and feeds back a `skipped_duplicate` observation instead.
  - **Observable execution trace** (no private chain-of-thought/reasoning): records `iteration`, `selected_tool`, `tool_arguments`, `tool_status`, `latency_ms`, `token_usage`, and `termination_reason`.
  - Clear termination statuses: `"completed"`, `"max_iterations_reached"`, `"max_tool_executions_reached"`.
  - Keeps the `jiter`-free `client.post("/chat/completions", ..., cast_to=ChatCompletion)` pattern.

### 3. [schemas.py](file:///d:/Gen%20AI/ai_service/schemas.py), [main.py](file:///d:/Gen%20AI/ai_service/main.py), [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- Added `AgentRequest` (`message`, optional `include_trace: bool = False`), `AgentTraceStep`, and `AgentResponse` (`response`, `iterations`, `tools_used`, `status`, `termination_reason`, optional `trace`).
- Added `POST /chat/agent` preserving all 7 existing endpoints untouched.
- Documented `POST /chat/agent`, `get_refund_details`, and sample `curl`/JSON in `README.md`.

## Key Concepts Learned
- **Agent vs. chatbot:** A chatbot replies once; an agent investigates using tools across multiple steps before replying.
- **Agent vs. single-round function calling:** Single-round runs tools once and forces a final reply; an agent loops so step 1's output drives step 2's tool choice.
- **ReAct pattern:** Repeat **Action** (tool call) → **Observation** (tool result) until enough facts are gathered.
- **Working memory:** The request-local `messages` list tracks the question, requested tool calls, and observations for that investigation.
- **Autonomy & budgets:** Python enforces read-only allowlists, duplicate skipping, timeouts, iteration caps, and tool-call caps to prevent infinite loops and runaway token costs.

## Verification (Real Backend + Mock LLM)
Ran `test_agent.py` against the live local `d:\Gen AI\backend` server + mock `/v1/chat/completions` server:
- Duplicate payment investigation (`cust_001`): 4 iterations (`get_payment_history` → `get_customer_refunds` → `get_refund_details` → final reply) with real `ref_001` observation.
- Failed payment + refund check (`pay_007`, `cust_002`): 3 iterations, `completed`.
- Account/payments/tickets summary (`cust_003`): 3 parallel tool calls in 2 iterations.
- Refund → payment cross-check (`ref_001` → `pay_004`): `completed`.
- Invalid customer `C999`: real HTTP `404` logged with `tool_status="error"`, agent finished cleanly.
- Missing customer ID & general greeting: 1 iteration, `tools_used=[]`.
- Unavailable backend: `error` observation (`2054 ms`), agent explained gracefully.
- Repeated identical tool call: 2nd execution skipped (`tool_status="duplicate_skipped"`), `tools_used` contained only 1 entry.
- `max_iterations_reached` (5 iterations) & `max_tool_executions_reached` (10 tool calls) terminated cleanly with explicit status.
- All 8 endpoints present in `app.openapi()`; blank input returned `400`; `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM agent loops and browser Swagger testing were not performed from the sandbox because outbound network access is disabled (and `.env` secrets were not read).

## Run & Test Locally
```powershell
# Terminal 1 — Business Backend (port 8000)
cd "d:\Gen AI\backend"
.\.venv\Scripts\Activate.ps1
python -m uvicorn main:app --port 8000 --reload

# Terminal 2 — AI Service (port 8001)
cd "d:\Gen AI\ai_service"
.\.venv\Scripts\Activate.ps1
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs` → `POST /chat/agent`
