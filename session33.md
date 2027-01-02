# Session 33 — Small-Model Fine-Tuning, LoRA, QLoRA, Quantization & Distillation

*(Git commit: Session 34)*

## Objective

Extend the CloudDesk AI Customer Support Platform with an educational **fine-tuning and evaluation module** (`fine_tuning/`): hardware detection first, leakage-free synthetic JSONL dataset, real CPU-compatible baseline evaluation, explicit SFT/LoRA/QLoRA/quantization/distillation pipelines with honest hardware guards, inference-only FastAPI endpoints, documentation, and unit tests.

---

## Hardware Detection (Run First!)

```json
{
  "os": "Windows-11-10.0.26300-SP0",
  "python_version": "3.15.3",
  "cpu_count": 4,
  "ram_total_gb": 7.79,
  "ram_available_gb": 0.97,
  "nvidia_smi_path": null,
  "cuda_available": false,
  "mps_available": false,
  "recommended_path": "cpu_tiny_baseline",
  "qlora_supported": false
}
```

Because this machine has **CPU-only, ~0.97 GB available RAM, Python 3.15.3, and no CUDA/bitsandbytes**, no multi-GB checkpoints or `torch`/`bitsandbytes` wheels were downloaded, and `qlora.py` explicitly raises rather than silently substituting another algorithm.

---

## Real Dataset & Held-Out Baseline Evaluation

Generated with fixed seed (`42`), grouped by `template_group` (`0` duplicates, `0` leaked groups):
- `train.jsonl`: 24 · `validation.jsonl`: 24 · `test.jsonl`: 24 (12 examples per category)

`local-tfidf-linear-baseline` evaluated on held-out `test.jsonl` (`n=24`):
- **JSON validity:** `1.0000`
- **Category accuracy:** `0.5833`
- **Macro F1:** `0.5889`
- **Priority accuracy:** `0.3333`
- **Human-escalation accuracy:** `1.0000`
- **Total latency (24 examples):** `0.89 ms`

*(Saved to `fine_tuning/artifacts/baseline_metrics.json`. No LLM or GPU fine-tuning improvements were fabricated.)*

---

## What Was Built (`fine_tuning/`)

- **Core:** `config.py` (labeling policy + `MODEL_CATALOG`), `hardware.py`, `schemas.py`
- **Datasets:** `generate_synthetic.py`, `split_dataset.py`, `validate_dataset.py`, `format_chat.py`, plus generated `fine_tuning/data/{train,validation,test}.jsonl`
- **Training:** `baseline.py`, `callbacks.py` (non-finite loss detection & early stopping), `sft.py`, `lora.py` (architecture-aware `discover_target_modules`), `qlora.py` (honest CUDA/bitsandbytes guard)
- **Optimization:** `quantization.py`, `distillation.py` (teacher JSON validation), `benchmarks.py`
- **Evaluation:** `metrics.py`, `evaluate_base.py`, `evaluate_tuned.py`, `compare.py`
- **Inference & API (inference-only — no public training endpoints):** `loader.py` (process singleton), `generator.py`, `adapter.py`, `api.py` (mounted in `ai_service/main.py`: `POST /fine-tuning/classify`, `GET /fine-tuning/{models,metrics,health}`)
- **Docs:** [docs/fine_tuning.md](docs/fine_tuning.md), [fine_tuning/README.md](fine_tuning/README.md), and updated [ai_service/README.md](ai_service/README.md)

---

## Tests Executed & Results

Ran `& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\fine_tuning\tests" -v`:
- **8 passed, 0 failed in 1.02s** (`test_dataset.py`, `test_training_config.py`, `test_inference.py`, `test_evaluation.py`).
