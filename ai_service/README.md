# NVIDIA NIM AI Service

Minimal standalone FastAPI service that connects to NVIDIA NIM using its OpenAI-compatible API.

## Project Structure

```text
ai_service/
├── main.py
├── llm.py
├── memory.py
├── classifier.py
├── schemas.py
├── config.py
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Configuration

Edit `.env` and fill in your NVIDIA NIM API key and a supported model ID (do not commit `.env`):

```env
NVIDIA_API_KEY=your_api_key
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=your_supported_model_id
```

## Installation

### Linux / macOS

```bash
cd ai_service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
cd ai_service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> Using `python -m pip` and `python -m uvicorn` avoids Windows launcher path issues when folders contain spaces.

## Execution

Test the LLM directly:

```bash
python llm.py
```

Start FastAPI on port `8001`:

```bash
python -m uvicorn main:app --port 8001 --reload
```

Swagger UI: http://127.0.0.1:8001/docs

## Endpoints

- `GET /health` — Returns `{"status": "ok"}`
- `GET /hello` — Calls NVIDIA NIM and returns `{"response": "<actual generated text>"}`
- `POST /chat` — Sends the CloudDesk system prompt, prior session history (latest 10 messages), and current user `message` to NVIDIA NIM (`temperature=0.3`, `max_tokens=512`), stores both turns in memory, and returns `{"session_id": "...", "response": "..."}`
- `GET /sessions/{session_id}/history` — Returns stored conversation history for a session
- `DELETE /sessions/{session_id}` — Clears stored conversation history for a session
- `POST /classify` — Classifies a single customer `message` into validated JSON (`intent`, `sub_intent`, `priority`, `sentiment`, `summary`, `requires_action`) independently of conversation memory (`temperature=0`, retries once on invalid JSON/schema)

> Conversation memory is stored in an in-memory Python dictionary inside a single worker, so it resets whenever the server restarts.

### Supported Classification Values

- **intent:** `account`, `billing`, `refund`, `subscription`, `technical`, `general`, `unknown`
- **priority:** `low`, `normal`, `high`, `critical`
- **sentiment:** `positive`, `neutral`, `negative`

Run all 10 built-in classification test cases directly from the CLI:

```bash
python classifier.py
```

`classifier.py` also includes optional helpers `classify_with_json_mode()` and `classify_with_json_schema()` for models that natively support `response_format`.

### Sample `curl` Requests

```bash
# Classify a customer support message
curl -X POST "http://127.0.0.1:8001/classify" \
  -H "Content-Type: application/json" \
  -d '{"message": "I was charged twice for my subscription."}'

# Expected response shape:
# {
#   "intent": "billing",
#   "sub_intent": "duplicate_payment",
#   "priority": "high",
#   "sentiment": "negative",
#   "summary": "Customer reports a duplicate subscription charge.",
#   "requires_action": true
# }

# Turn 1 (chat with memory)
curl -X POST "http://127.0.0.1:8001/chat" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "session-001", "message": "My name is Rahul."}'

# Turn 2 (same session remembers prior context)
curl -X POST "http://127.0.0.1:8001/chat" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "session-001", "message": "What is my name?"}'

# Inspect history
curl "http://127.0.0.1:8001/sessions/session-001/history"

# Clear session history
curl -X DELETE "http://127.0.0.1:8001/sessions/session-001"
```
