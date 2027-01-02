# CloudDesk Architecture Overview

```mermaid
flowchart TD
    U["Customer / Approver"] --> API["capstone/app.py (/api/v1/*)"]
    API --> AUTH["security/authentication.py + input_guardrails.py"]
    AUTH --> SUP["UnifiedCloudDeskOrchestrator"]
    SUP --> CTX["context_engineering/ (Sliding Window + Security)"]
    SUP --> RAG["mcp_service/resources/ (Policies) + Troubleshooting"]
    SUP --> TG["security/tool_gateway.py + approval_engine.py"]
    SUP --> MM["multimodal_service/ (Pillow + PyMuPDF + WAV)"]
    SUP --> A2A["a2a_service/ (Remote Billing/Refund Agents)"]
    TG --> DB["backend/data/*.json (or optional PostgreSQL)"]
    SUP --> STORE["capstone/data/capstone.sqlite (Conversations/Tasks/Traces)"]
```

- **Production runtime** (`capstone/app.py`) is decoupled from learning demos (`ai_service/examples`, `a2a_service/demos`, `context_engineering/examples.py`).
- **Dual-entrypoint note:** `ai_service/main.py` preserves all historical LangChain/LangGraph/RAG endpoints (affected by the host's Windows Application Control block on `ormsgpack`). `capstone/app.py` starts cleanly without loading blocked native DLLs.
