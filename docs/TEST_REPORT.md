# Capstone Test Report

*(Updated after running the consolidated regression suite below.)*

- **`capstone/tests/`** (`CJ-01`..`CJ-18`, `capstone.app:app` with **49 OpenAPI ops**): **3 passed, 0 failed, 2 upstream warnings in `19.95s`**.
- **`mcp_service/tests/`**: 49 passed, 3 skipped (`ormsgpack` block) across Sessions 29–30.
- **`a2a_service/tests/`**: 10 passed (Session 31).
- **`context_engineering/tests/`**: 16 passed (Session 32).
- **`multimodal_service/tests/`**: 11 passed (Session 33).
- **`fine_tuning/tests/`**: 8 passed (Session 34).
- **`evaluation/tests/`**: 5 passed (Session 35).
- **`security/tests/`**: 8 passed + red-team 11/11 blocked (Session 36).
- **`deployment/tests/`**: 4 passed + 13/13 YAML valid + load test `37.2 RPS` (Sessions 37–38).
