# CloudDesk Fine-Tuning Module

Educational small-model fine-tuning, LoRA/QLoRA guardrails, synthetic dataset generation, baseline evaluation, and inference API.

## Quickstart (CPU-compatible learning path)

```powershell
# 1. Detect OS, RAM, GPU, CUDA, MPS & installed packages
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m fine_tuning.hardware

# 2. Generate leakage-free synthetic train/validation/test JSONL splits
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m fine_tuning.datasets.generate_synthetic

# 3. Train & evaluate the local centroid baseline on held-out test.jsonl
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m fine_tuning.evaluation.evaluate_base

# 4. Run unit tests
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\fine_tuning\tests" -v
```

## GPU Training Path (Separate CUDA Machine)

On a CUDA host with >=6 GB VRAM and compatible Python (3.11/3.12 recommended):

```bash
pip install torch transformers datasets tokenizers peft trl accelerate safetensors bitsandbytes
```

See [docs/fine_tuning.md](../docs/fine_tuning.md) for full theory and interview questions.
