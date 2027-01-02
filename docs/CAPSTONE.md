# CloudDesk Capstone — Unified AI Customer Support Platform

**Primary FastAPI Entrypoint:** `capstone/app.py` (`python -m uvicorn capstone.app:app --port 8001`)

## Local Startup (JSON Mode, No Kubernetes Required)
```powershell
# 1. Start JSON Business Backend (port 8000)
cd "d:\Gen AI\backend"
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m uvicorn main:app --port 8000

# 2. Start Unified CloudDesk Capstone API (port 8001)
cd "d:\Gen AI"
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m uvicorn capstone.app:app --port 8001
```

## Unified API (`/api/v1/*`)
- `POST /api/v1/chat` · `POST /api/v1/chat/stream` (SSE)
- `POST /api/v1/files` (magic-byte validated private upload)
- `GET /api/v1/conversations` · `GET /api/v1/conversations/{id}`
- `GET /api/v1/tasks/{id}` · `POST /api/v1/tasks/{id}/{approve,reject,cancel}`
- Ops: `GET /health/{live,ready,startup}`, `GET /metrics`, `GET /version`
- Mounted routers: `/context`, `/multimodal`, `/fine-tuning`, `/security`, `/a2a-demo`

## Verification
```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\capstone\tests" -v
```
