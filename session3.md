# Session 3 — NVIDIA NIM AI Service (Initial Setup & jiter Fix)

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
1. Create a minimal standalone FastAPI service connecting to NVIDIA NIM via the OpenAI-compatible Python SDK (`/health` and `/hello`).
2. Fix the Windows Application Control `jiter` DLL error encountered when calling the SDK.

## Part 1 — Initial NVIDIA NIM Service Setup (What, Why & Use)
- `config.py`: Loads `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, and `NVIDIA_MODEL` from `.env` using `python-dotenv`, with `validate_config()` to catch missing or placeholder values.
- `llm.py`: Lazily initializes `OpenAI(base_url=NVIDIA_BASE_URL, api_key=NVIDIA_API_KEY)` inside `get_client()`, implements `generate_response(prompt: str)`, and provides a `__main__` CLI block.
- `main.py`: Exposes `GET /health` (`{"status": "ok"}`) and `GET /hello` (`{"response": "<generated text>"}`), mapping missing config to `500` and upstream API errors to `502`.
- `.env.example`, `.gitignore`, `requirements.txt`, `README.md`: Keep secrets out of Git while documenting setup cleanly.

## Part 2 — Fixing the `jiter` DLL Application Control Error
- **Error seen on `GET /hello`:** `DLL load failed while importing jiter: An Application Control policy has blocked this file.`
- **Root cause:** `client.chat.completions.create(...)` imports `openai/lib/streaming/chat/_completions.py`, which unconditionally executes `from jiter import from_json`.
- **Fix:** Called `/chat/completions` using `client.post(..., cast_to=ChatCompletion)` to stay on the official OpenAI SDK while never loading `jiter` and without touching `site-packages` or Windows security policies.
- **Verification:** Tested against a local mock `/v1/chat/completions` server (`jiter loaded: False`).
