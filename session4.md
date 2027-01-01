# Session 4 — Conversation Memory (Sliding Window)

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Add basic per-session conversation memory using an in-memory Python dictionary so the CloudDesk chatbot remembers prior turns within a session while keeping sessions isolated and token usage bounded.

## Changes Made (What, Why & Use)

### 1. [memory.py](file:///d:/Gen%20AI/ai_service/memory.py)
- **What changed:** Created a dictionary-backed store `conversations: dict[str, list[dict[str, str]]]` with `MAX_HISTORY_MESSAGES = 10` and three functions:
  - `get_history(session_id)` — returns copies of stored messages so callers cannot accidentally mutate internal memory.
  - `add_message(session_id, role, content)` — appends only `"user"` or `"assistant"` messages and trims old entries with `history[-MAX_HISTORY_MESSAGES:]`.
  - `clear_history(session_id)` — removes a session's stored history.
- **Why we did it:**
  - **LLMs are stateless:** Each HTTP request to NVIDIA NIM starts fresh—the model has no built-in memory of previous API calls.
  - **Conversation memory vs. model knowledge:** Model knowledge is fixed from pre-training; conversation memory is temporary text we pass back in every new request.
  - **Context window & token cost:** Models have a hard limit on tokens per request, and longer histories cost more `prompt_tokens` on every turn.
  - **Sliding-window memory:** Keeping only the latest 10 `user`/`assistant` messages bounds memory size and token usage automatically.
  - **System prompt kept separate:** Storing only `user`/`assistant` turns guarantees the CloudDesk instructions are never evicted when old turns drop off.

### 2. [llm.py](file:///d:/Gen%20AI/ai_service/llm.py)
- **What changed:** Added optional `history: list[dict[str, str]] | None = None` to `generate_response(...)`, sending messages in the order:
  1. `system` message (always first, never trimmed)
  2. Prior `user` / `assistant` history messages
  3. Current `user` message
- **Why we did it:** Keeps `GET /hello` and `python llm.py` working without changes while letting `POST /chat` inject conversation context.
- **Still preserves:** The `jiter`-free `client.post("/chat/completions", ..., cast_to=ChatCompletion)` call and terminal token usage logging (`prompt`, `completion`, `total`).

### 3. [main.py](file:///d:/Gen%20AI/ai_service/main.py)
- **What changed:**
  - Extended `ChatRequest` with `session_id` + `message` and `ChatResponse` with `session_id` + `response`.
  - Added `HelloResponse` so `GET /hello` keeps returning just `{"response": "..."}`.
  - In `POST /chat`, fetches history before calling NVIDIA NIM and saves both `user` and `assistant` messages **only after** the LLM call succeeds.
  - Added `GET /sessions/{session_id}/history` to inspect stored messages for a session.
  - Added `DELETE /sessions/{session_id}` to clear stored history for a session.
- **Why save history only after success?** If NVIDIA NIM fails (`502`), we don't want a dangling unanswered user message corrupting the session history.
- **Why reject blank `session_id` / `message` with `400`?** Prevents storing whitespace-only entries or wasting API calls.

### 4. [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- **What changed:** Added `memory.py` to the structure diagram, documented `/chat`, `GET /sessions/{session_id}/history`, and `DELETE /sessions/{session_id}`, noted single-worker in-memory behavior (lost on restart), and added multi-turn `curl` examples.

## Verification
Verified via local mock `/v1/chat/completions` server (no live NVIDIA NIM call from the sandbox):
- `session-001` remembered `"My name is Rahul."` on the next turn and sent 4 messages (`system` + prior `user` + prior `assistant` + current `user`).
- Prompt tokens grew as history grew (turn 1: `40`, turn 2: `52`).
- `session-002` stayed isolated from `session-001`.
- Failed LLM call (`401` → `502`) left session history unchanged.
- After 7 turns (14 messages), sliding window kept strictly the latest 10 messages (`Msg 2` through `Ack: Msg 6`), and the next call sent 12 messages (`system` + 10 history + current `user`).
- `DELETE /sessions/session-001` cleared only `session-001`, leaving `session-002` intact.
- Blank `session_id`/`message` returned `400`.
- Confirmed `jiter` was not loaded (`jiter loaded: False`).

## Startup & Test Commands
```powershell
cd "d:\Gen AI\ai_service"
.\.venv\Scripts\Activate.ps1
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs`
