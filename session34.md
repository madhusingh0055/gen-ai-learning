# Session 34 — Evaluation & Observability Framework

*(Git commit: Session 35)*

## Objective

Extend the CloudDesk AI Customer Support Platform with a local-first **evaluation and observability framework** (`evaluation/`) covering golden datasets, retrieval/generation/agent/safety/latency/cost metrics, judge rubrics & calibration, honest adapters for **RAGAS**, **DeepEval**, and **LangSmith**, lightweight tracing, regression detection, HTML reporting, documentation, and tests.

---

## Installed Library Check
- Already installed: `langsmith: true`, `sklearn: true`, `opentelemetry (api): true`
- Not installed (and not force-installed on 0.97 GB free RAM CPU box): `ragas: false`, `deepeval: false`, `pandas: false`
- All external adapters report actual status (`unavailable` / `disabled_no_credentials`) and **never fabricate scores**.

---

## What Was Built (`evaluation/`)
- **Core & Golden Datasets:** `config.py`, `schemas.py`, `datasets/generate_golden.py`, `validate.py`, generated `{rag,agent,safety}_cases.jsonl` covering all 8 categories (RAG, tool calling, multi-agent routing, HITL, MCP, A2A, multimodal, safety).
- **Metrics (`metrics/`):** `retrieval.py` (`Precision@K`, `Recall@K`, `Hit Rate@K`, `MRR`, `MAP`, `NDCG@K` with explicit `None` handling for no-relevant-doc queries), `generation.py` (EM, JSON/schema validity, citation verification, lexical groundedness), `agent.py`, `safety.py`, `performance.py` (`p50`/`p95`/`max`), `cost.py` (never fabricates unconfigured rates).
- **Judges (`judges/`):** `rubric.py`, `llm_judge.py`, `calibration.py`.
- **Framework Adapters (`frameworks/`):** `ragas_runner.py`, `deepeval_runner.py`, `langsmith_runner.py`.
- **Tracing & Reports (`tracing/`, `reports/`):** `spans.py`, `callbacks.py`, `exporters.py`, `compare.py`, `regression.py`, `html_report.py`, plus `runner.py` generating `reports_output/latest_eval.{json,html}`.
- **Docs:** [docs/evaluation_and_observability.md](docs/evaluation_and_observability.md) and [evaluation/README.md](evaluation/README.md).

---

## Actual Test & Runner Results
- **`python -m evaluation.runner`:** All 3 golden datasets validated (`rag=3`, `agent=6`, `safety=3`), retrieval fixture `MRR=1.0`, `MAP=1.0`, `NDCG@3=1.0`, `queries_without_relevant_docs=1`, RAGAS & DeepEval reported `unavailable` (`metrics: null`), LangSmith reported `disabled_no_credentials`.
- **`pytest evaluation/tests -v`:** **5 passed, 0 failed in 0.29s**.
