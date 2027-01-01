# NVIDIA NIM AI Service

Minimal standalone FastAPI service that connects to NVIDIA NIM using its OpenAI-compatible API.

## Project Structure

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
- `POST /chat` — Sends the CloudDesk system prompt and user `message` to NVIDIA NIM (`temperature=0.3`, `max_tokens=512`) and returns `{"response": "<actual generated text>"}`

### Sample `curl` Request

```bash
curl -X POST "http://127.0.0.1:8001/chat" \
  -H "Content-Type: application/json" \
  -d '{"message": "How can you help me?"}'
```
