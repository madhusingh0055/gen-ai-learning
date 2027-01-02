# CloudDesk Feature Matrix (Factual Audit)

| Feature | Primary Modules | Status | Verified Test Suite | Notes |
|---|---|---|---|---|
| Business REST API (JSON DB) | `backend/` | Implemented and verified | `backend/tests` (earlier sessions) | Single-worker local JSON only |
| Unified Capstone API (`/api/v1/*`) | `capstone/` | Implemented and verified | `capstone/tests/test_customer_journeys.py` | CJ-01..CJ-18 |
| MCP Servers (Basic + Split 3-Server) | `mcp_service/` | Implemented and verified | `mcp_service/tests/` (49 passed, 3 skipped) | 3 skipped due to OS `ormsgpack` DLL block |
| A2A Protocol (`a2a-sdk 1.4.1`) | `a2a_service/` | Implemented and verified | `a2a_service/tests/` (10 passed) | Live local HTTP servers verified |
| Context Engineering | `context_engineering/` | Implemented and verified | `context_engineering/tests/` (16 passed) | 6-strategy benchmark measured |
| Multimodal AI (PNG/JPEG/PDF/WAV) | `multimodal_service/` | Implemented and verified | `multimodal_service/tests/` (11 passed) | Live VLM/STT/TTS require provider env |
| Fine-Tuning (Hardware/Dataset/Baseline) | `fine_tuning/` | Implemented and verified | `fine_tuning/tests/` (8 passed) | GPU QLoRA blocked on CPU-only host |
| Evaluation & Observability | `evaluation/` | Implemented and verified | `evaluation/tests/` (5 passed) | RAGAS/DeepEval optional/not installed |
| AI Security & Guardrails + Red Team | `security/` | Implemented and verified | `security/tests/` (8 passed + 11/11 RT) | Release gate passed |
| Deployment (Docker/Compose/K8s/CI/Ops) | `deployment/`, `.github/` | Implemented, container runtime blocked | `deployment/tests/` (4 passed) + 13/13 YAML | Docker/`kubectl` not installed locally |
| Legacy LangGraph/Qdrant endpoints | `ai_service/` | Partially blocked by OS policy | Verified in earlier commits | `jiter`/`cygrpc`/`ormsgpack` DLL blocks |
