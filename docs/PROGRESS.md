# Capstone Progress Tracker

| Task ID | Description | Status | Verification Command | Remaining Issues |
|---|---|---|---|---|
| CAP-01 | Repository audit & inventory | Done | `git log --oneline -12` | None |
| CAP-02 | Unified FastAPI app & `/api/v1/*` | Done | `pytest capstone/tests -v` | Live LLM off |
| CAP-03 | Durable SQLite store & HITL recovery | Done | `test_cj14_to_cj18` | Single-node SQLite |
| CAP-04 | CJ-01..CJ-18 E2E integration tests | Done | `pytest capstone/tests -v` | None |
| CAP-05 | Cross-module regression verification | Done | See `docs/TEST_REPORT.md` | `ormsgpack` OS block |
| CAP-06 | Live Docker/K8s/NVIDIA NIM verification | Blocked (env) | Run on Linux/Docker host | Needs Docker & creds |
