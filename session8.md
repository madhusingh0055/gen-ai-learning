# Session 8 — LangChain Fundamentals with NVIDIA NIM

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Introduce LangChain alongside our existing native OpenAI SDK implementation (preserving every native file and endpoint for side-by-side learning and comparison).

## Installed Packages (Python 3.15.3)
- `langchain 1.7.1`
- `langchain-core 1.9.8`
- `langchain-nvidia-ai-endpoints 1.5.0`
- `httpx 0.29.0` (also now available natively for `tools.py`)

## Changes Made (What, Why & Use)

### 1. [langchain_service/__init__.py](file:///d:/Gen%20AI/ai_service/langchain_service/__init__.py)
- Explains what LangChain is and why it exists (standardized chat model, message, prompt, parser, and LCEL abstractions).

### 2. [langchain_service/model.py](file:///d:/Gen%20AI/ai_service/langchain_service/model.py)
- Initializes `ChatNVIDIA` lazily from `config.py` (`NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_MODEL`).
- Implements and documents all 4 Runnable execution modes:
  - `invoke_model()` (`invoke`) — sync single call → `AIMessage`
  - `ainvoke_model()` (`ainvoke`) — async single call → `AIMessage`
  - `batch_model()` (`batch`) — list of inputs → `list[AIMessage]`
  - `stream_model()` (`stream`) — yields `AIMessageChunk` tokens progressively

### 3. [langchain_service/prompts.py](file:///d:/Gen%20AI/ai_service/langchain_service/prompts.py)
- Uses modern `langchain_core.prompts` (no deprecated `LLMChain` / `ConversationChain`):
  - `PromptTemplate` (`basic_prompt_template`)
  - `ChatPromptTemplate` (`customer_support_prompt`, `classification_prompt`, `summarization_prompt`)
  - `MessagesPlaceholder` (`customer_support_with_history_prompt`)
- Separates prompt construction from model execution.

### 4. [langchain_service/chains.py](file:///d:/Gen%20AI/ai_service/langchain_service/chains.py)
- Composes chains with **LCEL (`|`)**:
  - `build_support_chain()` — `customer_support_prompt | llm | StrOutputParser()`
  - `build_classification_chain()` — `classification_prompt.partial(format_instructions=...) | llm | PydanticOutputParser(pydantic_object=ClassificationResult)`
  - `build_json_classification_chain()` — alternative using `JsonOutputParser()`
  - `build_summarization_chain()` — `summarization_prompt | llm | StrOutputParser()`
  - `run_structured_classification()` — demonstrates `llm.with_structured_output(ClassificationResult)` when supported by the model.
- Also exposes `run_support_batch()` using `.batch()`.

### 5. [langchain_service/examples.py](file:///d:/Gen%20AI/ai_service/langchain_service/examples.py)
- Independently executable script demonstrating:
  - `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`
  - `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder`
  - `StrOutputParser`, `JsonOutputParser`, `PydanticOutputParser`
  - Live `invoke()`, `ainvoke()`, `batch()`, `stream()`, LCEL chains, and `with_structured_output()` with `--live`.

### 6. [schemas.py](file:///d:/Gen%20AI/ai_service/schemas.py), [main.py](file:///d:/Gen%20AI/ai_service/main.py), [requirements.txt](file:///d:/Gen%20AI/ai_service/requirements.txt), [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- Added 4 new endpoints while preserving all 8 prior endpoints untouched:
  - `POST /langchain/chat`
  - `POST /langchain/classify`
  - `POST /langchain/summarize`
  - `POST /langchain/batch`
- Added side-by-side comparison table (OpenAI SDK vs. LangChain) in `README.md`.

## Native OpenAI SDK vs. LangChain Summary

| Concept | Native Implementation | LangChain Implementation |
|---|---|---|
| Model client | `OpenAI(base_url=..., api_key=...)` | `ChatNVIDIA(model=..., api_key=..., base_url=...)` |
| Messages | `{"role": "...", "content": "..."}` dicts | `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage` |
| Prompts | Python f-strings / constants | `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder` |
| Parsing | `json.loads()` + `model_validate()` | `StrOutputParser`, `JsonOutputParser`, `PydanticOutputParser`, `with_structured_output()` |
| Composition | Sequential Python calls | LCEL pipe operator: `prompt \| llm \| parser` |
| Async / Batch / Stream | Sync `client.post(...)` | `ainvoke()`, `batch()`, `stream()` |

## Verification
Ran `test_langchain.py`:
- Verified `ChatNVIDIA` imports cleanly with `jiter loaded: False`.
- Verified offline demos for message types, prompt templates, `MessagesPlaceholder`, `StrOutputParser`, `JsonOutputParser`, and `PydanticOutputParser`.
- Verified LCEL chains with `invoke()`, `ainvoke()`, `batch()`, and `stream()`.
- Verified all 4 `/langchain/*` FastAPI handlers, blank-input `400` checks, and all 12 endpoints present in `app.openapi()`.
- **Limitation:** Live NVIDIA NIM calls and browser Swagger testing were not performed from the sandbox because outbound network access is disabled (and `.env` secrets were not read). Note that `langchain_nvidia_ai_endpoints` also logs/validates model capabilities at runtime if `with_structured_output()` isn't supported by a specific model.

## Run Locally
```powershell
cd "d:\Gen AI\ai_service"
.\.venv\Scripts\Activate.ps1
python -m langchain_service.examples          # offline demos
python -m langchain_service.examples --live   # live NVIDIA NIM calls
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs` (section **LangChain**)
