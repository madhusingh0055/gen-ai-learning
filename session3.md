# Session 3 — NVIDIA NIM AI Service & CloudDesk Chatbot

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
1. Create a minimal standalone FastAPI service connecting to NVIDIA NIM via the OpenAI-compatible Python SDK (`/health` and `/hello`).
2. Fix the Windows Application Control `jiter` DLL error encountered when calling the SDK.
3. Extend the service with a `POST /chat` CloudDesk customer support chatbot using system and user prompts.

## Project Structure Created
```text
ai_service/
├── main.py
├── llm.py
├── config.py
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```
**Why split `config.py`, `llm.py`, and `main.py`?**
- `config.py` knows **where settings come from** (environment variables).
- `llm.py` knows **how to talk to the AI model** (NVIDIA NIM via OpenAI SDK).
- `main.py` knows **how to expose HTTP endpoints** (FastAPI routes and validation).

Keeping these separate makes the code easy to test (you can run `python llm.py` directly without starting FastAPI) and easy to swap models or providers later.

## Part 1 — Initial NVIDIA NIM Service Setup (What, Why & Use)

### 1. [config.py](file:///d:/Gen%20AI/ai_service/config.py)
- **What changed:** Used `python-dotenv` (`load_dotenv`) to load `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, and `NVIDIA_MODEL` from `.env`, plus added `validate_config()`.
- **Why:** Never hardcode API keys in Python files—if code is shared or committed, keys leak. Checking for placeholders (`your_api_key`, `your_supported_model_id`) gives a clear, immediate error instead of a confusing authentication failure.
- **Use:** Single source of truth for all runtime configuration.

### 2. [llm.py](file:///d:/Gen%20AI/ai_service/llm.py)
- **What changed:** Added `get_client()` to initialize `OpenAI(base_url=NVIDIA_BASE_URL, api_key=NVIDIA_API_KEY)` lazily, `generate_response(...)` with error handling, and a `__main__` block for direct CLI testing.
- **Why lazy initialization?** If `OpenAI(...)` ran at module import time with an empty key, the entire FastAPI app would crash on startup—even `GET /health` and `/docs` wouldn't work. Initializing inside `get_client()` lets the server start cleanly and report missing configuration only when an LLM endpoint is called.
- **Why `if __name__ == "__main__":`?** Lets you test the LLM directly (`python llm.py`) without running FastAPI, while preventing the test prompt from firing automatically when `main.py` imports `llm`.

### 3. [main.py](file:///d:/Gen%20AI/ai_service/main.py)
- **What changed:** Added `GET /health` (`{"status": "ok"}`) and `GET /hello` (calls NVIDIA NIM and returns `{"response": "..."}`).
- **Why two different error codes (`500` vs `502`)?**
  - `500 Internal Server Error`: Your own server is misconfigured (e.g., missing `.env` value).
  - `502 Bad Gateway`: Your server is fine, but the upstream service it called (NVIDIA NIM) failed.
- **Use:** Lets clients distinguish local config problems from external API problems.

### 4. [.env](file:///d:/Gen%20AI/ai_service/.env), [.env.example](file:///d:/Gen%20AI/ai_service/.env.example), [.gitignore](file:///d:/Gen%20AI/ai_service/.gitignore)
- **Why have both `.env` and `.env.example`?** `.env` stores your private real key and is excluded from Git by `.gitignore`; `.env.example` is safe to commit and shows other developers which variables they need to fill in.

## Part 2 — Fixing the `jiter` DLL Application Control Error
- **Error seen on `GET /hello`:**
  ```text
  502 Bad Gateway
  Failed to call NVIDIA NIM: DLL load failed while importing jiter: An Application Control policy has blocked this file.
  ```
- **Why it happened:**
  - `openai 3.77.0` bundles `jiter 0.21.0` (`jiter.cp315-win_amd64.pyd`), a compiled Rust DLL for fast JSON parsing.
  - Even for non-streaming calls, `client.chat.completions.create(...)` imports `openai/lib/streaming/chat/_completions.py`, which unconditionally executes `from jiter import from_json`.
  - Windows Application Control blocked that `.pyd` file from loading.
- **Fix applied in [llm.py](file:///d:/Gen%20AI/ai_service/llm.py):**
  - Replaced `client.chat.completions.create(...)` with `client.post("/chat/completions", body={...}, cast_to=ChatCompletion)`.
- **Why this fix is ideal:**
  - Still uses the official `OpenAI` Python SDK and returns the exact same typed `ChatCompletion` object.
  - Skips importing `openai`'s streaming module, so `jiter` is never loaded (verified with `'jiter' in sys.modules == False`).
  - Does **not** tamper with `site-packages` or weaken Windows security policies.
- **Verification:** Tested against a local mock `/v1/chat/completions` server → returned `'Hello World, I am your assistant.'` with `jiter loaded: False`.

## Part 3 — Extending with `POST /chat` (CloudDesk Chatbot)

### Core LLM Concepts Learned & Implemented in [llm.py](file:///d:/Gen%20AI/ai_service/llm.py)
- **System message (`{"role": "system", ...}`):**
  - **Why:** Tells the model *who it is*, *how to behave*, and *what not to do* (here: CloudDesk support assistant, polite/concise, never invent policies or customer data).
  - **Use:** Keeps responses aligned with your brand and guardrails regardless of what the user types.
- **User message (`{"role": "user", ...}`):**
  - **Why:** Carries the actual question or instruction from the end user (separate from the system instructions).
  - **Use:** Lets the model clearly distinguish trusted rules (`system`) from untrusted/dynamic input (`user`).
- **Chat completion (`POST /chat/completions`):**
  - **Why:** Modern instruction-tuned LLMs take a list of role-labeled messages and return a structured completion object containing generated choices, finish reasons, and token usage.
  - **Use:** Standard API contract shared by OpenAI, NVIDIA NIM, and many other providers.
- **Temperature (`0.3`):**
  - **Why:** Controls randomness when picking the next token. `0.0` is maximally predictable; `1.0+` is more varied/creative.
  - **Use:** `0.3` keeps customer support answers consistent, factual, and professional while still sounding natural.
- **Max tokens (`512`):**
  - **Why:** Limits how many tokens (roughly word pieces) the model can generate in a single reply.
  - **Use:** Prevents runaway long responses, keeps latency low, and controls API cost.
- **Response extraction (`completion.choices[0].message.content.strip()`):**
  - **Why:** The API returns metadata (`id`, `model`, `usage`, list of `choices`). Checking `choices` and `content` avoids `IndexError`/`AttributeError` if the API ever returns an empty reply.
  - **Use:** Extracts just the clean answer string to send back to the user.
- **Token usage logging (`completion.usage`):**
  - **Why:** LLMs bill and rate-limit by **tokens** (`prompt_tokens` = input sent, `completion_tokens` = output generated, `total_tokens` = sum).
  - **Use:** Helps you measure cost, debug prompt size, and monitor response length right in the terminal.

### Endpoint & Validation Changes in [main.py](file:///d:/Gen%20AI/ai_service/main.py)
- **What changed:** Added `SYSTEM_PROMPT`, Pydantic models `ChatRequest` and `ChatResponse`, and `POST /chat` calling `generate_response(prompt=payload.message, system_prompt=SYSTEM_PROMPT, temperature=0.3, max_tokens=512)`.
- **Why Pydantic models (`ChatRequest` / `ChatResponse`)?**
  - Guarantees every request has a non-empty `message` string and every response has a `response` string.
  - Automatically renders the exact JSON example inside Swagger UI.
- **Why an explicit `.strip()` check returning `400`?**
  - Pydantic's `min_length=1` allows `"   "` (spaces only). Stripping catches blank messages before wasting an API call to NVIDIA NIM.
- **Updated [README.md](file:///d:/Gen%20AI/ai_service/README.md):** Added `POST /chat` documentation and a sample `curl` command.

## Verification (Part 3)
- Tested against a local mock `/v1/chat/completions` server:
  - Verified `system` (CloudDesk persona) + `user` messages, `temperature: 0.3`, and `max_tokens: 512`.
  - Verified terminal output: `Token usage - prompt: 35, completion: 15, total: 50`.
  - Verified whitespace-only message returns `400`.
  - Verified `/chat`, `ChatRequest`, and `ChatResponse` appear in `main.app.openapi()`.
  - Confirmed `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM requests and browser Swagger UI execution were not performed from the sandbox because outbound network access is disabled (and `.env` was not read).

## Startup & Test Commands
```powershell
cd "d:\Gen AI\ai_service"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python llm.py
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs`

Sample `curl`:
```bash
curl -X POST "http://127.0.0.1:8001/chat" \
  -H "Content-Type: application/json" \
  -d '{"message": "How can you help me?"}'
```
