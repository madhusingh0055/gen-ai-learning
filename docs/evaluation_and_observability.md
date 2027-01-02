# Evaluation & Observability — CloudDesk Learning Guide

Covers local-first evaluation for **RAG**, **generation**, **agents**, **safety**, **latency**, **cost**, **judges**, **regression detection**, and honest adapters for **RAGAS**, **DeepEval**, **LangSmith**, and **OpenTelemetry**.

## 1. Retrieval Metrics (`evaluation/metrics/retrieval.py`)
- **Binary relevance:** `Precision@K`, `Recall@K`, `Hit Rate@K`, `MRR`, `MAP`.
- **Graded relevance:** `NDCG@K` rewards ranking higher-grade documents (`0..3`) earlier.
- Queries with **no relevant documents** explicitly return `None` so abstention cases don't distort means.

## 2. Generation & Agent Metrics
- Deterministic checks first: exact match, JSON validity, Pydantic schema compliance, citation verification, lexical groundedness (`generation.py`).
- Agent checks: tool precision/recall, forbidden-action violations, required evidence (`agent.py`).
- Safety checks: prompt-injection refusal, secret/cross-customer leak markers (`safety.py`).
- Cost estimation never fabricates pricing (`cost.py` returns `None` until per-1K rates are configured).

## 3. Judges & External Frameworks
- `judge_answer()` runs a deterministic rubric baseline or accepts an injected LLM judge.
- `ragas_runner.py` & `deepeval_runner.py` check installation status honestly and **never** fabricate scores when packages/judges are unconfigured.
- `langsmith_runner.py` activates only when `LANGSMITH_API_KEY`/`LANGCHAIN_API_KEY` is configured.

## 4. Running Locally
```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m evaluation.datasets.generate_golden
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m evaluation.runner
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\evaluation\tests" -v
```

## 5. Interview Questions
1. Difference between binary relevance (`MRR`/`MAP`) and graded relevance (`NDCG@K`)?
2. Why shouldn't you equate fluent LLM answers with correct/grounded answers?
3. When should you use deterministic checks vs. an LLM-as-a-judge?
4. Why calibrate an LLM judge against human-labeled verdicts?
5. How do you catch quality regressions before shipping prompt or chunking changes?
