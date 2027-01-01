# Session 5 — Structured Outputs & Intent Classification

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Extend the existing FastAPI AI service with `POST /classify` so the LLM returns **validated, machine-readable JSON** for customer support intent classification instead of plain text.

## Changes Made (What, Why & Use)

### 1. [schemas.py](file:///d:/Gen%20AI/ai_service/schemas.py)
- **What changed:**
  - Defined `(str, Enum)` classes for:
    - `Intent`: `account`, `billing`, `refund`, `subscription`, `technical`, `general`, `unknown`
    - `Priority`: `low`, `normal`, `high`, `critical`
    - `Sentiment`: `positive`, `neutral`, `negative`
  - Defined `ClassifyRequest` and `ClassificationResult` Pydantic models with `ConfigDict(extra="forbid")`, `Field(min_length=1)`, and a `@field_validator` blocking whitespace-only `sub_intent` / `summary`.
- **Why we did it & what it's used for:**
  - **Structured vs. unstructured outputs:** Free-form text is fine for chatting with humans, but application code needs predictable JSON fields (`intent`, `priority`, `requires_action`) to route tickets or trigger workflows safely.
  - **Enums:** Prevent the LLM from inventing near-duplicate labels like `"urgent"` or `"payments"` when your app only knows `"critical"` or `"billing"`.
  - **Pydantic validation & `extra="forbid"`:** Catches missing keys, wrong types (`"true"` instead of `true`), and **hallucinated extra fields** before bad data reaches your application.

### 2. [classifier.py](file:///d:/Gen%20AI/ai_service/classifier.py)
- **What changed:**
  - Reused `get_client()` and `NVIDIA_MODEL` from `llm.py` / `config.py` (keeping the `jiter`-free `client.post(..., cast_to=ChatCompletion)` call).
  - Created `CLASSIFICATION_SYSTEM_PROMPT` instructing the model to return only raw JSON matching the schema and to treat user input strictly as data (defending against prompt injection).
  - Used `temperature=0`, `max_tokens=256`, `json.loads()`, and `ClassificationResult.model_validate()`.
  - Added a **1-time retry mechanism**: if `json.loads()` fails (`JSONDecodeError`) or Pydantic fails (`ValidationError`), it appends the invalid reply plus the exact error message and asks the model to fix its JSON once before raising `ClassificationError`.
  - Added optional demonstration helpers (for models that support native structured modes):
    - `classify_with_json_mode()` → `response_format={"type": "json_object"}`
    - `classify_with_json_schema()` → `response_format={"type": "json_schema", ...}` using `ClassificationResult.model_json_schema()` (which includes `additionalProperties: false` automatically).
  - Added `TEST_MESSAGES` (all 10 cases) and a `__main__` CLI block (`python classifier.py`).
- **Why each concept matters:**
  - **Why `temperature=0` does NOT guarantee valid JSON:** It picks the highest-probability next token (more deterministic), but models can still emit Markdown fences, obey prompt injection, or misspell an enum.
  - **JSON mode vs. JSON schema:** JSON mode encourages valid JSON syntax only; JSON schema constrains keys, types, and enums when the provider/model supports it. Because not every NVIDIA NIM model supports native modes, prompting + `json.loads()` + Pydantic + retry is the portable baseline.
  - **Independent of memory:** Classification always sends a fresh `[system, user]` pair without reading or writing `memory.py`, so previous chat turns cannot bias a standalone ticket classification.

### 3. [main.py](file:///d:/Gen%20AI/ai_service/main.py)
- **What changed:** Added `POST /classify` returning `ClassificationResult`, preserving all existing endpoints (`/health`, `/hello`, `/chat`, `/sessions/{session_id}/history`, `/sessions/{session_id}`) untouched.
- **Error codes:** `400` for whitespace-only `message`, `500` for missing `.env` config (`ValueError`), `502` for invalid LLM JSON/schema after retry (`ClassificationError`) or upstream API errors (`RuntimeError`).

### 4. [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- **What changed:** Added `classifier.py` and `schemas.py` to the directory tree, documented `POST /classify`, listed supported enum values, and added `python classifier.py` and sample `curl` usage.

## Verification
Verified via local mock `/v1/chat/completions` server (`test_classifier.py`):
- All 10 test messages validated against `ClassificationResult` with `temperature=0` and zero memory coupling (`memory.conversations == {}`).
- Retry recovered cleanly from invalid JSON (`JSONDecodeError`) and from schema failure (`ValidationError`: invalid enum `"urgent"` + extra hallucinated field `"confidence"`).
- Repeated invalid output returned HTTP `502`.
- `classify_with_json_mode()` sent `{"type": "json_object"}` and `classify_with_json_schema()` sent `strict: True` with `additionalProperties: False`.
- Blank message returned `400`; all 6 endpoints present in `app.openapi()`; `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM requests and browser Swagger UI execution were not performed from the sandbox because outbound network access is disabled (and `.env` was not read).

## Test Commands
```powershell
cd "d:\Gen AI\ai_service"
.\.venv\Scripts\Activate.ps1
python classifier.py
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs`

Sample `curl`:
```bash
curl -X POST "http://127.0.0.1:8001/classify" \
  -H "Content-Type: application/json" \
  -d '{"message": "I was charged twice for my subscription."}'
```
