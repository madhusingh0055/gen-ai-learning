# CloudDesk Evaluation & Observability

Local-first evaluation framework covering RAG retrieval metrics (`Precision@K`, `Recall@K`, `Hit Rate@K`, `MRR`, `MAP`, `NDCG@K`), deterministic generation checks, agent tool/safety evaluation, judge calibration, regression detection, HTML reporting, and honest adapters for **RAGAS**, **DeepEval**, and **LangSmith**.

## Run

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m evaluation.datasets.generate_golden
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m evaluation.runner
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\evaluation\tests" -v
```
